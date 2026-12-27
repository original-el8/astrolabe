pub mod amd;
pub mod local;
pub mod mdns;
pub mod nvml;
pub mod orbit;
pub mod ssh;

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use tokio_util::sync::CancellationToken;

use crate::client::FlareClient;
use crate::models::{
    ClusterTopology, DiscoveredInstance, DiscoverySource, GpuRunAggregate, GpuTelemetry,
    HostTopology, MdnsAdvertisement, TelemetrySummary,
};

use self::orbit::OrbitClient;

#[derive(Clone, Debug, Default)]
pub struct DiscoveryOptions {
    pub manual_urls: Vec<String>,
    pub api_key: Option<String>,
    pub model_override: Option<String>,
    pub orbit_config: Option<std::path::PathBuf>,
    pub cluster: Option<String>,
    pub group: Option<String>,
    pub ssh_host: Option<String>,
    pub ssh_user: Option<String>,
    pub ssh_telemetry: bool,
    pub mdns_timeout_ms: u64,
}

/// 5-layer Hyperflare instance discovery:
/// 1) mDNS `_ai-gateway._tcp.local.` (PR #657)
/// 2) Local `/proc` + `/proc/net/tcp{,6}` scan (catches loopback / `--no-advertise`)
/// 3) Orbit controller (`~/.config/flare/orbit.toml`) multi-host topology & rank-0 hints
/// 4) Explicit `--url` flags + saved servers (`~/.config/astrolabe/servers.txt`)
/// 5) Loopback fallback probes (:8000, :8080, :30000) & concrete `~/.ssh/config` hosts (:8000)
pub async fn discover_instances(opts: &DiscoveryOptions) -> Vec<DiscoveredInstance> {
    let mut candidates: BTreeMap<String, CandidateBuilder> = BTreeMap::new();

    for url in &opts.manual_urls {
        let norm = normalize_url(url);
        if !norm.is_empty() {
            candidates
                .entry(norm.clone())
                .or_insert_with(|| CandidateBuilder::new(norm))
                .sources
                .push(DiscoverySource::Manual);
        }
    }
    for url in load_saved_servers() {
        let norm = normalize_url(&url);
        if !norm.is_empty() {
            candidates
                .entry(norm.clone())
                .or_insert_with(|| CandidateBuilder::new(norm))
                .sources
                .push(DiscoverySource::Manual);
        }
    }

    // Layer 1: mDNS `_ai-gateway._tcp.local.` (runs in blocking thread because mdns-sd is sync)
    let mdns_timeout = Duration::from_millis(opts.mdns_timeout_ms.max(250));
    let mdns_results = tokio::task::spawn_blocking(move || mdns::browse_ai_gateways(mdns_timeout))
        .await
        .unwrap_or_default();

    for adv in mdns_results {
        if let Some(addr) = adv.addresses.first() {
            let scheme = if adv.tls { "https" } else { "http" };
            let path = adv.path.trim_end_matches('/');
            let url = normalize_url(&format!("{scheme}://{addr}:{}{path}", adv.port));
            let entry = candidates
                .entry(url.clone())
                .or_insert_with(|| CandidateBuilder::new(url));
            entry.sources.push(DiscoverySource::Mdns);
            entry.auth_hint |= adv.auth_required;
            entry.mdns = Some(adv);
        }
    }

    // Layer 2: Local `/proc` scan for `flare` / `helios` processes
    let local_procs = tokio::task::spawn_blocking(local::scan_local_flare_processes)
        .await
        .unwrap_or_default();
    for proc in local_procs {
        for raw_url in proc.listen_urls {
            let url = normalize_url(&raw_url);
            let entry = candidates
                .entry(url.clone())
                .or_insert_with(|| CandidateBuilder::new(url));
            entry.sources.push(DiscoverySource::LocalProc);
            entry.local_pid = Some(proc.pid);
            entry.local_cmdline = Some(proc.cmdline.clone());
            entry.local_cuda_visible_devices = proc.cuda_visible_devices.clone();
            entry.local_gpus_arg = proc.gpus_arg.clone();
        }
    }

    // Layer 3: Orbit multi-host configuration & topology
    let orbit_client = OrbitClient::try_load(
        opts.orbit_config.as_deref(),
        opts.cluster.clone(),
        opts.group.clone(),
    );
    let orbit_topology = if let Some(ref oc) = orbit_client {
        for hint in oc.discover_rank0_endpoints() {
            let url = normalize_url(&hint.url);
            let entry = candidates
                .entry(url.clone())
                .or_insert_with(|| CandidateBuilder::new(url));
            entry.sources.push(DiscoverySource::Orbit);
        }
        let oc_clone = oc.clone();
        tokio::task::spawn_blocking(move || oc_clone.poll_topology())
            .await
            .ok()
    } else {
        None
    };

    // Layer 5: Lightweight localhost fallback probes + concrete `~/.ssh/config` hosts on :8000
    // (all probed concurrently and silently filtered out if nothing responds).
    for port in [8000u16, 8080, 30000] {
        let url = format!("http://127.0.0.1:{port}");
        candidates.entry(url.clone()).or_insert_with(|| {
            let mut b = CandidateBuilder::new(url);
            b.sources.push(DiscoverySource::PortProbe);
            b
        });
    }
    if opts.ssh_telemetry {
        for host in read_ssh_config_hosts() {
            let url = format!("http://{host}:8000");
            candidates.entry(url.clone()).or_insert_with(|| {
                let mut b = CandidateBuilder::new(url);
                b.sources.push(DiscoverySource::PortProbe);
                b
            });
        }
    }

    let hostname = read_hostname();
    let probe_futs = candidates.into_values().map(|cand| {
        let hostname = hostname.clone();
        let orbit_topology = orbit_topology.clone();
        let opts = opts.clone();
        async move {
            let client = FlareClient::new(&cand.url, opts.api_key.clone()).ok()?;

            let healthy = client.check_health().await.unwrap_or(false);
            let initial_metrics = client.fetch_metrics().await.ok();
            let (model, auth_required_probe) = match client.fetch_models().await {
                Ok((mut models, _)) => {
                    let selected = if let Some(ref wanted) = opts.model_override {
                        models
                            .iter()
                            .find(|m| m.id == *wanted)
                            .cloned()
                            .or_else(|| {
                                let mut m = models.pop().unwrap_or_default();
                                m.id = wanted.clone();
                                Some(m)
                            })
                    } else {
                        models.into_iter().next()
                    };
                    (selected, false)
                }
                Err(e) => {
                    let auth_err = e.to_string().contains("401") || e.to_string().contains("403");
                    (None, auth_err)
                }
            };

            // Ignore fallback probes that aren't actually responding.
            let is_probe_only =
                cand.sources.len() == 1 && cand.sources[0] == DiscoverySource::PortProbe;
            if is_probe_only && !healthy && model.is_none() && initial_metrics.is_none() {
                return None;
            }

            let (topology, ssh_target) =
                resolve_topology(&cand, &hostname, orbit_topology.as_ref(), &opts).await;

            let mut sources = cand.sources;
            sources.dedup();

            Some(DiscoveredInstance {
                base_url: cand.url,
                sources,
                healthy,
                auth_required: cand.auth_hint || auth_required_probe,
                local_pid: cand.local_pid,
                local_cmdline: cand.local_cmdline,
                local_cuda_visible_devices: cand.local_cuda_visible_devices,
                ssh_target,
                mdns: cand.mdns,
                model,
                initial_metrics,
                topology,
            })
        }
    });
    let mut instances: Vec<DiscoveredInstance> = futures_util::future::join_all(probe_futs)
        .await
        .into_iter()
        .flatten()
        .collect();

    // Prioritize healthy instances, then `product=flare` mDNS / manual / Orbit / local.
    instances.sort_by_key(|inst| {
        let is_manual = inst.sources.contains(&DiscoverySource::Manual);
        let is_flare_mdns = inst
            .mdns
            .as_ref()
            .and_then(|m| m.product.as_deref())
            == Some("flare");
        (!is_manual, !inst.healthy, !is_flare_mdns, inst.base_url.clone())
    });

    instances
}

fn extract_url_host(url: &str) -> Option<&str> {
    let without_scheme = url
        .strip_prefix("http://")
        .or_else(|| url.strip_prefix("https://"))
        .unwrap_or(url);
    let authority = without_scheme.split('/').next().unwrap_or("");
    if authority.is_empty() {
        return None;
    }
    if let Some(rest) = authority.strip_prefix('[') {
        rest.split(']').next().filter(|s| !s.is_empty())
    } else {
        authority.split(':').next().filter(|s| !s.is_empty())
    }
}

fn orbit_owns_candidate(
    cand: &CandidateBuilder,
    hostname: &str,
    is_local: bool,
    ot: &ClusterTopology,
    opts: &DiscoveryOptions,
) -> bool {
    // An idle or unreachable `~/.config/flare/orbit.toml` must never hijack standalone
    // `flare run` hardware telemetry (local NVML or remote SSH NVML).
    let active = ot.active_flare_gpus();
    if active.is_empty() {
        return false;
    }

    // Explicit Orbit CLI selection always wins when Orbit reports active GPUs.
    if opts.orbit_config.is_some() || opts.cluster.is_some() || opts.group.is_some() {
        return true;
    }

    if cand.sources.contains(&DiscoverySource::Orbit) {
        return true;
    }

    let cand_host = extract_url_host(&cand.url);
    ot.hosts.iter().any(|h| {
        if !h.gpus.iter().any(|g| g.used_by_flare) {
            return false;
        }
        if is_local {
            return h.host.eq_ignore_ascii_case(hostname);
        }
        if let Some(target) = cand_host {
            if h.host.eq_ignore_ascii_case(target) {
                return true;
            }
            if let Some(ref addr) = h.address {
                let addr_host = addr.split(':').next().unwrap_or(addr);
                if addr_host.eq_ignore_ascii_case(target) {
                    return true;
                }
            }
        }
        false
    })
}

async fn resolve_topology(
    cand: &CandidateBuilder,
    hostname: &str,
    orbit_topology: Option<&ClusterTopology>,
    opts: &DiscoveryOptions,
) -> (ClusterTopology, Option<String>) {
    let mdns_is_self = cand.mdns.as_ref().is_some_and(|adv| {
        let srv = adv.srv_target.trim().trim_end_matches('.');
        let short = srv.strip_suffix(".local").unwrap_or(srv);
        !short.is_empty() && short.eq_ignore_ascii_case(hostname)
    });
    let is_local = cand.local_pid.is_some()
        || mdns_is_self
        || cand.url.contains("127.0.0.1")
        || cand.url.contains("localhost")
        || cand.url.contains("[::1]");

    if let Some(ot) = orbit_topology
        && orbit_owns_candidate(cand, hostname, is_local, ot, opts)
    {
        return (ot.clone(), None);
    }

    if is_local {
        let topo = sample_local_topology(
            hostname,
            cand.local_pid,
            cand.local_cuda_visible_devices.as_deref(),
            cand.local_gpus_arg.as_deref(),
        );
        return (topo, None);
    }

    if opts.ssh_telemetry {
        let targets = ssh::candidate_ssh_targets(
            &cand.url,
            cand.mdns.as_ref(),
            opts.ssh_host.as_deref(),
            opts.ssh_user.as_deref(),
        );
        let timeout_secs = if targets.iter().any(|t| t.contains(',')) {
            8
        } else {
            6
        };
        if !targets.is_empty()
            && let Ok(Ok(Some((winning, topo)))) = tokio::time::timeout(
                Duration::from_secs(timeout_secs),
                tokio::task::spawn_blocking(move || ssh::probe_remote_topology(&targets)),
            )
            .await
        {
            return (topo, Some(winning));
        }
    }

    (
        ClusterTopology {
            mode: "remote-http-only".into(),
            cluster_name: None,
            group_name: None,
            group_id: None,
            hosts: Vec::new(),
        },
        None,
    )
}

struct CandidateBuilder {
    url: String,
    sources: Vec<DiscoverySource>,
    auth_hint: bool,
    local_pid: Option<u32>,
    local_cmdline: Option<String>,
    local_cuda_visible_devices: Option<String>,
    local_gpus_arg: Option<String>,
    mdns: Option<MdnsAdvertisement>,
}

impl CandidateBuilder {
    fn new(url: String) -> Self {
        Self {
            url,
            sources: Vec::new(),
            auth_hint: false,
            local_pid: None,
            local_cmdline: None,
            local_cuda_visible_devices: None,
            local_gpus_arg: None,
            mdns: None,
        }
    }
}

pub fn normalize_url(url: &str) -> String {
    let trimmed = url.trim().trim_end_matches('/');
    if trimmed.is_empty() {
        return String::new();
    }
    if trimmed.starts_with("http://") || trimmed.starts_with("https://") {
        trimmed.to_string()
    } else if trimmed.contains(':') || trimmed.contains('/') {
        format!("http://{trimmed}")
    } else {
        // Bare hostname like `gracie` -> default Flare port 8000
        format!("http://{trimmed}:8000")
    }
}

pub fn saved_servers_path() -> Option<std::path::PathBuf> {
    std::env::var_os("HOME")
        .map(std::path::PathBuf::from)
        .map(|h| h.join(".config/astrolabe/servers.txt"))
}

pub fn load_saved_servers() -> Vec<String> {
    let Some(path) = saved_servers_path() else {
        return Vec::new();
    };
    let Ok(text) = std::fs::read_to_string(path) else {
        return Vec::new();
    };
    text.lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .map(normalize_url)
        .filter(|u| !u.is_empty())
        .collect()
}

pub fn save_server_url(raw: &str) -> anyhow::Result<String> {
    let norm = normalize_url(raw);
    if norm.is_empty() {
        anyhow::bail!("empty server URL");
    }
    let Some(path) = saved_servers_path() else {
        return Ok(norm);
    };
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let mut existing = load_saved_servers();
    if !existing.contains(&norm) {
        existing.push(norm.clone());
        let mut body = String::from("# Saved Hyperflare endpoints for Astrolabe (one URL per line)\n");
        for u in &existing {
            body.push_str(u);
            body.push('\n');
        }
        std::fs::write(&path, body)?;
    }
    Ok(norm)
}

fn read_ssh_config_hosts() -> Vec<String> {
    let Some(home) = std::env::var_os("HOME").map(std::path::PathBuf::from) else {
        return Vec::new();
    };
    let Ok(text) = std::fs::read_to_string(home.join(".ssh/config")) else {
        return Vec::new();
    };
    let mut hosts = Vec::new();
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let mut parts = trimmed.split_whitespace();
        let Some(key) = parts.next() else {
            continue;
        };
        if key.eq_ignore_ascii_case("host") {
            for alias in parts {
                if alias.contains('*') || alias.contains('?') || alias.starts_with('!') {
                    continue;
                }
                let lower = alias.to_ascii_lowercase();
                if matches!(
                    lower.as_str(),
                    "github.com" | "gitlab.com" | "bitbucket.org" | "localhost" | "127.0.0.1"
                ) {
                    continue;
                }
                if !hosts.contains(&alias.to_string()) {
                    hosts.push(alias.to_string());
                }
            }
        }
    }
    hosts
}

pub fn read_hostname() -> String {
    std::fs::read_to_string("/etc/hostname")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .or_else(|| std::env::var("HOSTNAME").ok())
        .unwrap_or_else(|| "localhost".to_string())
}

/// Reads `MemTotal` and `MemAvailable` from `/proc/meminfo` in bytes.
pub(crate) fn read_host_meminfo() -> (u64, u64) {
    let Ok(text) = std::fs::read_to_string("/proc/meminfo") else {
        return (0, 0);
    };
    let mut total = 0u64;
    let mut avail = 0u64;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            total = parse_kib_bytes(rest);
        } else if let Some(rest) = line.strip_prefix("MemAvailable:") {
            avail = parse_kib_bytes(rest);
        }
    }
    (total, avail)
}

fn parse_kib_bytes(s: &str) -> u64 {
    s.split_whitespace()
        .next()
        .and_then(|v| v.parse::<u64>().ok())
        .map(|kib| kib.saturating_mul(1024))
        .unwrap_or(0)
}

/// Samples local NVIDIA GPUs (NVML) and local AMD GPUs/APUs (`amdgpu` sysfs).
pub fn sample_local_topology(
    hostname: &str,
    target_pid: Option<u32>,
    cuda_visible_devices: Option<&str>,
    gpus_arg: Option<&str>,
) -> ClusterTopology {
    let nv_res = nvml::sample_local_gpus(hostname, target_pid, cuda_visible_devices, gpus_arg);
    let mut gpus = Vec::new();
    let mut has_nvml = false;
    let mut nv_err = None;
    match nv_res {
        Ok(nv_gpus) => {
            has_nvml = !nv_gpus.is_empty();
            gpus.extend(nv_gpus);
        }
        Err(e) => nv_err = Some(e),
    }

    let amd_res = amd::sample_local_amd_gpus(hostname, target_pid, gpus.len() as u32, has_nvml);
    let mut has_amd = false;
    let mut amd_err = None;
    match amd_res {
        Ok(amd_gpus) => {
            has_amd = !amd_gpus.is_empty();
            gpus.extend(amd_gpus);
        }
        Err(e) => amd_err = Some(e),
    }

    if gpus.is_empty() {
        let err = match (nv_err, amd_err) {
            (Some(a), Some(b)) => format!("{a}; {b}"),
            (Some(a), None) => a,
            (None, Some(b)) => b,
            (None, None) => "no local NVIDIA or AMD GPUs found".into(),
        };
        return ClusterTopology {
            mode: "local-no-nvml".into(),
            cluster_name: None,
            group_name: None,
            group_id: None,
            hosts: vec![HostTopology {
                host: hostname.to_string(),
                address: Some("127.0.0.1".into()),
                source: "local-nvml".into(),
                reachable: false,
                error: Some(err),
                gpus: Vec::new(),
            }],
        };
    }

    let mode = match (has_nvml, has_amd) {
        (true, true) => "local-hybrid",
        (false, true) => "local-amd",
        _ => "local-nvml",
    };

    reconcile_local_attribution(&mut gpus, has_nvml);

    ClusterTopology {
        mode: mode.into(),
        cluster_name: None,
        group_name: None,
        group_id: None,
        hosts: vec![HostTopology {
            host: hostname.to_string(),
            address: Some("127.0.0.1".into()),
            source: mode.into(),
            reachable: true,
            error: None,
            gpus,
        }],
    }
}

/// Reconciles fallback `used_by_flare` attribution once NVIDIA and AMD GPUs are combined so a
/// local hybrid box running on AMD never falsely marks its idle NVIDIA card active, and an idle
/// AMD-only host still populates `active_flare_gpus()`.
fn reconcile_local_attribution(gpus: &mut [GpuTelemetry], has_nvml: bool) {
    if !gpus.is_empty() && !gpus.iter().any(|g| g.used_by_flare) {
        if gpus.len() == 1 {
            gpus[0].used_by_flare = true;
        } else if !has_nvml {
            for g in gpus.iter_mut() {
                g.used_by_flare = true;
            }
        }
    }
}

/// Background hardware telemetry sampler supporting Orbit, local NVML/AMD, and SSH NVML/AMD.
pub struct TelemetrySampler {
    samples: Arc<Mutex<Vec<ClusterTopology>>>,
    cancel: CancellationToken,
    handle: Option<tokio::task::JoinHandle<()>>,
}

impl TelemetrySampler {
    pub fn start(
        instance: &DiscoveredInstance,
        orbit_config: Option<&Path>,
        cluster: Option<String>,
        group: Option<String>,
        latest_cb: Option<Arc<dyn Fn(ClusterTopology) + Send + Sync>>,
    ) -> Self {
        let samples = Arc::new(Mutex::new(Vec::new()));
        let cancel = CancellationToken::new();

        let mode = instance.topology.mode.clone();
        let orbit_client = if mode == "orbit" {
            OrbitClient::try_load(orbit_config, cluster, group)
        } else {
            None
        };
        let local_pid = instance.local_pid;
        let cuda_vis = instance.local_cuda_visible_devices.clone();
        let ssh_target = instance.ssh_target.clone();
        let hostname = read_hostname();

        let samples_bg = Arc::clone(&samples);
        let cancel_bg = cancel.clone();

        let handle = tokio::spawn(async move {
            let mut ticker = tokio::time::interval(Duration::from_secs(1));
            loop {
                tokio::select! {
                    _ = cancel_bg.cancelled() => break,
                    _ = ticker.tick() => {
                        let topo_opt = if let Some(ref oc) = orbit_client {
                            let oc2 = oc.clone();
                            tokio::task::spawn_blocking(move || oc2.poll_topology()).await.ok()
                        } else if mode.starts_with("local-") && mode != "local-no-nvml" {
                            let h = hostname.clone();
                            let cv = cuda_vis.clone();
                            tokio::task::spawn_blocking(move || {
                                let topo = sample_local_topology(&h, local_pid, cv.as_deref(), None);
                                (topo.mode != "local-no-nvml").then_some(topo)
                            }).await.ok().flatten()
                        } else if mode.starts_with("ssh-")
                            && let Some(ref target) = ssh_target
                        {
                            let t = target.clone();
                            tokio::task::spawn_blocking(move || ssh::sample_remote_topology(&t).ok())
                                .await
                                .ok()
                                .flatten()
                        } else {
                            None
                        };

                        if let Some(topo) = topo_opt {
                            if let Some(ref cb) = latest_cb {
                                cb(topo.clone());
                            }
                            if let Ok(mut guard) = samples_bg.lock() {
                                guard.push(topo);
                            }
                        }
                    }
                }
            }
        });

        Self {
            samples,
            cancel,
            handle: Some(handle),
        }
    }

    pub async fn stop_and_summarize(mut self) -> TelemetrySummary {
        self.cancel.cancel();
        if let Some(h) = self.handle.take() {
            let _ = h.await;
        }
        let guard = self.samples.lock().unwrap_or_else(|e| e.into_inner());
        aggregate_telemetry(&guard)
    }
}

pub fn aggregate_telemetry(samples: &[ClusterTopology]) -> TelemetrySummary {
    if samples.is_empty() {
        return TelemetrySummary::default();
    }

    #[derive(Default)]
    struct Acc {
        host: String,
        index: u32,
        uuid: String,
        name: String,
        revision: String,
        used_by_flare: bool,
        utils: Vec<f64>,
        temps: Vec<u32>,
        clocks: Vec<u32>,
        powers: Vec<f64>,
        throttles: BTreeSet<String>,
    }

    let mut map: BTreeMap<(String, String), Acc> = BTreeMap::new();
    let mut global_throttles = BTreeSet::new();

    for sample in samples {
        for host in &sample.hosts {
            for gpu in &host.gpus {
                let key = (gpu.host.clone(), gpu.uuid.clone());
                let entry = map.entry(key).or_insert_with(|| Acc {
                    host: gpu.host.clone(),
                    index: gpu.index,
                    uuid: gpu.uuid.clone(),
                    name: gpu.name.clone(),
                    revision: gpu.revision.clone(),
                    used_by_flare: gpu.used_by_flare,
                    ..Default::default()
                });
                entry.used_by_flare |= gpu.used_by_flare;
                if let Some(u) = gpu.utilization_pct {
                    entry.utils.push(u as f64);
                }
                if let Some(t) = gpu.temperature_c {
                    entry.temps.push(t);
                }
                if let Some(c) = gpu.clock_mhz {
                    entry.clocks.push(c);
                }
                if let Some(p) = gpu.power_watts {
                    entry.powers.push(p);
                }
                for r in &gpu.throttle_reasons {
                    entry.throttles.insert(r.clone());
                    if gpu.used_by_flare {
                        global_throttles.insert(format!("{}:gpu{}:{r}", gpu.host, gpu.index));
                    }
                }
            }
        }
    }

    let per_gpu: Vec<GpuRunAggregate> = map
        .into_values()
        .map(|a| GpuRunAggregate {
            host: a.host,
            index: a.index,
            uuid: a.uuid,
            name: a.name,
            revision: a.revision,
            used_by_flare: a.used_by_flare,
            avg_util_pct: mean_opt(&a.utils),
            peak_temp_c: a.temps.iter().copied().max(),
            min_clock_mhz: a.clocks.iter().copied().min(),
            avg_clock_mhz: (!a.clocks.is_empty())
                .then(|| a.clocks.iter().map(|&c| c as f64).sum::<f64>() / a.clocks.len() as f64),
            avg_power_w: mean_opt(&a.powers),
            peak_power_w: a.powers.iter().copied().reduce(f64::max),
            throttle_reasons_seen: a.throttles.into_iter().collect(),
        })
        .collect();

    TelemetrySummary {
        samples: samples.len(),
        any_throttled: !global_throttles.is_empty(),
        throttle_events: global_throttles.into_iter().collect(),
        per_gpu,
    }
}

fn mean_opt(vals: &[f64]) -> Option<f64> {
    if vals.is_empty() {
        None
    } else {
        Some(vals.iter().sum::<f64>() / vals.len() as f64)
    }
}

pub fn format_gpu_summary(g: &GpuTelemetry) -> String {
    let role = if g.used_by_flare {
        match g.orbit_rank {
            Some(r) => format!("[FLARE r{r}]"),
            None => "[FLARE]".to_string(),
        }
    } else {
        "[idle]".to_string()
    };
    let util = g
        .utilization_pct
        .map(|u| format!("{u:>3}%"))
        .unwrap_or_else(|| " --%".into());
    let temp = g
        .temperature_c
        .map(|t| format!("{t:>2}C"))
        .unwrap_or_else(|| "--C".into());
    let clk = g
        .clock_mhz
        .map(|c| format!("{c:>4}MHz"))
        .unwrap_or_else(|| "  --MHz".into());
    let pwr = g
        .power_watts
        .map(|w| format!("{w:>5.1}W"))
        .unwrap_or_else(|| "   --W".into());
    let thr = if g.throttle_reasons.is_empty() {
        String::new()
    } else {
        format!(" THROTTLE({})", g.throttle_reasons.join(","))
    };
    format!(
        "{}:gpu{} {} {} ({}) {util} {temp} {clk} {pwr}{thr}",
        g.host, g.index, role, g.name, g.revision
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_gpu(host: &str, used_by_flare: bool) -> GpuTelemetry {
        GpuTelemetry {
            host: host.into(),
            index: 0,
            uuid: format!("GPU-{host}-0"),
            name: "NVIDIA GB300".into(),
            revision: "gb300".into(),
            used_by_flare,
            ..Default::default()
        }
    }

    #[test]
    fn idle_orbit_toml_does_not_hijack_local_or_remote() {
        let mut cand = CandidateBuilder::new("http://127.0.0.1:8000".into());
        cand.sources.push(DiscoverySource::Manual);
        let idle_orbit = ClusterTopology {
            mode: "orbit".into(),
            cluster_name: Some("lab".into()),
            group_name: None,
            group_id: None,
            hosts: vec![HostTopology {
                host: "volta".into(),
                address: Some("192.168.1.50:9090".into()),
                source: "orbit".into(),
                reachable: false,
                error: Some("connection refused".into()),
                gpus: Vec::new(),
            }],
        };
        let opts = DiscoveryOptions::default();
        assert!(!orbit_owns_candidate(&cand, "volta", true, &idle_orbit, &opts));
    }

    #[test]
    fn active_orbit_on_other_host_does_not_hijack_local_standalone() {
        let mut cand = CandidateBuilder::new("http://127.0.0.1:8000".into());
        cand.sources.push(DiscoverySource::Manual);
        let remote_orbit = ClusterTopology {
            mode: "orbit".into(),
            cluster_name: Some("lab".into()),
            group_name: Some("grp0".into()),
            group_id: Some("id0".into()),
            hosts: vec![HostTopology {
                host: "gracie".into(),
                address: Some("192.168.1.99:9090".into()),
                source: "orbit".into(),
                reachable: true,
                error: None,
                gpus: vec![mk_gpu("gracie", true)],
            }],
        };
        let opts = DiscoveryOptions::default();
        assert!(!orbit_owns_candidate(&cand, "volta", true, &remote_orbit, &opts));

        let mut remote_cand = CandidateBuilder::new("http://gracie:8000".into());
        remote_cand.sources.push(DiscoverySource::Manual);
        assert!(orbit_owns_candidate(
            &remote_cand,
            "volta",
            false,
            &remote_orbit,
            &opts
        ));
    }

    #[test]
    fn reconciles_local_hybrid_and_amd_only_attribution() {
        // Hybrid (1 idle RTX + 1 active AMD): RTX must stay idle.
        let mut hybrid = vec![mk_gpu("host", false), mk_gpu("host", true)];
        reconcile_local_attribution(&mut hybrid, true);
        assert!(!hybrid[0].used_by_flare);
        assert!(hybrid[1].used_by_flare);

        // Single NVIDIA with no PID match: fallback marks it active.
        let mut single_nv = vec![mk_gpu("host", false)];
        reconcile_local_attribution(&mut single_nv, true);
        assert!(single_nv[0].used_by_flare);

        // Multi-GPU AMD-only with no PID match: marks all active.
        let mut multi_amd = vec![mk_gpu("host", false), mk_gpu("host", false)];
        reconcile_local_attribution(&mut multi_amd, false);
        assert!(multi_amd.iter().all(|g| g.used_by_flare));

        // Multi-GPU NVIDIA-only with no PID match: leaves unmarked (preserves upstream behavior).
        let mut multi_nv = vec![mk_gpu("host", false), mk_gpu("host", false)];
        reconcile_local_attribution(&mut multi_nv, true);
        assert!(multi_nv.iter().all(|g| !g.used_by_flare));
    }
}
