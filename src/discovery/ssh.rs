use std::collections::HashSet;
use std::process::{Command, Stdio};

use crate::discovery::amd::parse_amd_ssh_section;
use crate::discovery::nvml::{decode_throttle_reasons, infer_revision};
use crate::models::{ClusterTopology, GpuTelemetry, HostTopology, MdnsAdvertisement};

/// Single-roundtrip POSIX `sh -c` remote probe collecting hostname, `nvidia-smi` GPU metrics
/// (with fallback to legacy `clocks_throttle_reasons.active`), Linux `amdgpu` sysfs metrics
/// (for AMD Strix Halo APUs and discrete AMD GPUs without `amd-smi`/`rocm-smi`), `/proc/meminfo`,
/// and active compute process attribution for both NVIDIA and AMD.
const REMOTE_TELEMETRY_CMD: &str = "\
sh -c \"\
hostname 2>/dev/null || echo remote; \
echo ---GPU---; \
nvidia-smi --query-gpu=index,uuid,name,compute_cap,memory.total,memory.free,utilization.gpu,utilization.memory,temperature.gpu,clocks.current.sm,clocks.max.sm,power.draw,clocks_event_reasons.active --format=csv,noheader,nounits 2>/dev/null \
|| nvidia-smi --query-gpu=index,uuid,name,compute_cap,memory.total,memory.free,utilization.gpu,utilization.memory,temperature.gpu,clocks.current.sm,clocks.max.sm,power.draw,clocks_throttle_reasons.active --format=csv,noheader,nounits 2>/dev/null \
|| nvidia-smi --query-gpu=index,uuid,name,memory.total,memory.free,utilization.gpu,utilization.memory,temperature.gpu,clocks.current.sm,clocks.max.sm,power.draw,clocks_throttle_reasons.active --format=csv,noheader,nounits 2>/dev/null \
|| true; \
echo ---AMDGPU---; \
amd_found=; \
for d in /sys/class/drm/card*/device; do \
  [ -d \\\"\\$d\\\" ] || continue; \
  base=\\$(basename \\\"\\$(dirname \\\"\\$d\\\")\\\"); \
  case \\\"\\$base\\\" in card[0-9]|card[0-9][0-9]) ;; *) continue ;; esac; \
  v=\\$(cat \\\"\\$d/vendor\\\" 2>/dev/null || true); \
  [ \\\"\\$v\\\" = 0x1002 ] || continue; \
  drv=\\$(basename \\\"\\$(readlink -f \\\"\\$d/driver\\\" 2>/dev/null)\\\" 2>/dev/null || true); \
  [ \\\"\\$drv\\\" = amdgpu ] || continue; \
  amd_found=1; \
  echo CARD_START; \
  echo card=\\$base; \
  for r in \\\"\\$d\\\"/drm/renderD*; do [ -e \\\"\\$r\\\" ] && echo render=\\$(basename \\\"\\$r\\\") && break; done; \
  echo pci_dev=\\$(cat \\\"\\$d/device\\\" 2>/dev/null || true); \
  [ -r \\\"\\$d/unique_id\\\" ] && echo unique_id=\\$(cat \\\"\\$d/unique_id\\\" 2>/dev/null || true); \
  [ -r \\\"\\$d/product_name\\\" ] && echo \\\"product_name=\\$(cat \\\"\\$d/product_name\\\" 2>/dev/null || true)\\\"; \
  [ -r \\\"\\$d/gpu_busy_percent\\\" ] && echo busy=\\$(cat \\\"\\$d/gpu_busy_percent\\\" 2>/dev/null || true); \
  [ -r \\\"\\$d/mem_busy_percent\\\" ] && echo mem_busy=\\$(cat \\\"\\$d/mem_busy_percent\\\" 2>/dev/null || true); \
  [ -r \\\"\\$d/mem_info_vram_total\\\" ] && echo vram_total=\\$(cat \\\"\\$d/mem_info_vram_total\\\" 2>/dev/null || true); \
  [ -r \\\"\\$d/mem_info_vram_used\\\" ] && echo vram_used=\\$(cat \\\"\\$d/mem_info_vram_used\\\" 2>/dev/null || true); \
  [ -r \\\"\\$d/mem_info_gtt_total\\\" ] && echo gtt_total=\\$(cat \\\"\\$d/mem_info_gtt_total\\\" 2>/dev/null || true); \
  [ -r \\\"\\$d/mem_info_gtt_used\\\" ] && echo gtt_used=\\$(cat \\\"\\$d/mem_info_gtt_used\\\" 2>/dev/null || true); \
  [ -r \\\"\\$d/pp_dpm_sclk\\\" ] && printf 'pp_dpm_sclk=%s\\n' \\\"\\$(tr '\\n' ' ' < \\\"\\$d/pp_dpm_sclk\\\" 2>/dev/null || true)\\\"; \
  for h in \\\"\\$d\\\"/hwmon/hwmon*; do \
    [ -d \\\"\\$h\\\" ] || continue; \
    hn=\\$(cat \\\"\\$h/name\\\" 2>/dev/null || true); \
    [ \\\"\\$hn\\\" = amdgpu ] || continue; \
    tc=; tj=; \
    for t in 1 2 3 4; do \
      [ -r \\\"\\$h/temp\\$t\\\"_input ] || continue; \
      tl=\\$(cat \\\"\\$h/temp\\$t\\\"_label 2>/dev/null || true); \
      case \\\"\\$tl\\\" in edge) tc=\\$(cat \\\"\\$h/temp\\$t\\\"_input 2>/dev/null || true) ;; junction) tj=\\$(cat \\\"\\$h/temp\\$t\\\"_input 2>/dev/null || true) ;; esac; \
    done; \
    if [ -n \\\"\\$tc\\\" ]; then echo temp_mc=\\$tc; \
    elif [ -n \\\"\\$tj\\\" ]; then echo temp_mc=\\$tj; \
    elif [ -r \\\"\\$h/temp1_input\\\" ]; then echo temp_mc=\\$(cat \\\"\\$h/temp1_input\\\" 2>/dev/null || true); fi; \
    if [ -r \\\"\\$h/power1_average\\\" ]; then echo power_uw=\\$(cat \\\"\\$h/power1_average\\\" 2>/dev/null || true); \
    elif [ -r \\\"\\$h/power1_input\\\" ]; then echo power_uw=\\$(cat \\\"\\$h/power1_input\\\" 2>/dev/null || true); fi; \
    [ -r \\\"\\$h/freq1_input\\\" ] && echo freq_hz=\\$(cat \\\"\\$h/freq1_input\\\" 2>/dev/null || true); \
    break; \
  done; \
done; \
echo ---MEM---; \
grep -E \\\"^MemTotal:|^MemAvailable:\\\" /proc/meminfo 2>/dev/null || true; \
echo ---PROC---; \
nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name --format=csv,noheader 2>/dev/null || true; \
echo ---AMDPROC---; \
if [ -n \\\"\\$amd_found\\\" ]; then \
  for p in /proc/[0-9]*; do \
    [ -r \\\"\\$p/comm\\\" ] || continue; \
    c=\\$(cat \\\"\\$p/comm\\\" 2>/dev/null || true); \
    case \\\"\\$c\\\" in *gufo*|*llama-server*|*flare*|*helios*) ;; *) continue ;; esac; \
    for fd in \\\"\\$p\\\"/fd/*; do \
      t=\\$(readlink \\\"\\$fd\\\" 2>/dev/null || true); \
      case \\\"\\$t\\\" in /dev/dri/renderD*) basename \\\"\\$t\\\" ;; /dev/kfd) echo kfd ;; esac; \
    done; \
  done 2>/dev/null | sort -u || true; \
fi\"";

/// Builds ordered candidate SSH destinations for a remote Flare instance.
///
/// - If `explicit_ssh_host` is provided, uses only that destination (supporting `user@host` or
///   any `~/.ssh/config` alias).
/// - Otherwise derives candidates from mDNS `srv_target` (short hostname first so `~/.ssh/config`
///   aliases match cleanly) and the URL's host/IP, applying `ssh_user` if specified.
pub fn candidate_ssh_targets(
    base_url: &str,
    mdns: Option<&MdnsAdvertisement>,
    explicit_ssh_host: Option<&str>,
    ssh_user: Option<&str>,
) -> Vec<String> {
    if let Some(explicit) = explicit_ssh_host
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        if explicit.contains(',') {
            let joined = explicit
                .split(',')
                .map(|part| apply_user(part, ssh_user))
                .filter(|s| !s.is_empty())
                .collect::<Vec<_>>()
                .join(",");
            if !joined.is_empty() {
                return vec![joined];
            }
        }
        return vec![apply_user(explicit, ssh_user)];
    }

    let mut targets = Vec::new();
    let mut push_unique = |raw: String| {
        let formatted = apply_user(&raw, ssh_user);
        if !formatted.is_empty() && !targets.contains(&formatted) {
            targets.push(formatted);
        }
    };

    if let Some(adv) = mdns {
        let srv = adv.srv_target.trim().trim_end_matches('.');
        if !srv.is_empty() {
            // Try short hostname first (e.g. `spark2` from `spark2.local`) so `~/.ssh/config`
            // entries with custom User/IdentityFile match before falling back to raw IP.
            if let Some(short) = srv.strip_suffix(".local")
                && !short.is_empty()
            {
                push_unique(short.to_string());
            }
            push_unique(srv.to_string());
        }
    }

    if let Some(host) = extract_url_host(base_url) {
        push_unique(host);
    }

    targets
}

fn apply_user(host: &str, ssh_user: Option<&str>) -> String {
    let trimmed = host.trim();
    if trimmed.is_empty() || trimmed.contains('@') {
        return trimmed.to_string();
    }
    match ssh_user.map(str::trim).filter(|u| !u.is_empty()) {
        Some(u) => format!("{u}@{trimmed}"),
        None => trimmed.to_string(),
    }
}

pub fn extract_url_host(url: &str) -> Option<String> {
    let rest = url
        .trim()
        .strip_prefix("http://")
        .or_else(|| url.trim().strip_prefix("https://"))
        .unwrap_or(url.trim());
    let authority = rest.split('/').next()?.trim();
    if authority.is_empty() {
        return None;
    }
    // Strip optional userinfo@
    let hostport = authority.rsplit('@').next().unwrap_or(authority);
    if hostport.starts_with('[') {
        // IPv6 literal: [::1]:8000
        let end = hostport.find(']')?;
        let inner = &hostport[1..end];
        (!inner.is_empty()).then(|| inner.to_string())
    } else {
        let host = hostport.split(':').next()?;
        (!host.is_empty()).then(|| host.to_string())
    }
}

/// Probes candidate SSH targets in order and returns the first working `(ssh_target, topology)`.
pub fn probe_remote_topology(targets: &[String]) -> Option<(String, ClusterTopology)> {
    for target in targets {
        if let Ok(topo) = sample_remote_topology(target)
            && !topo.hosts.is_empty()
            && topo.hosts.iter().any(|h| !h.gpus.is_empty())
        {
            return Some((target.clone(), topo));
        }
    }
    None
}

/// Ensures a persistent OpenSSH ControlMaster socket exists for `ssh_target`.
///
/// Crucially, all stdio handles are directed to `/dev/null` so the backgrounded master daemon
/// (`-f -N -o ControlPersist=60`) never inherits stdout/stderr pipes from subsequent `.output()`
/// calls (which would otherwise block for 60s waiting on pipe EOF).
fn ensure_control_master(ssh_target: &str) -> bool {
    let check = Command::new("ssh")
        .args([
            "-n",
            "-O",
            "check",
            "-o",
            "ControlPath=/tmp/astrolabe-ssh-%C",
            "-o",
            "LogLevel=ERROR",
            ssh_target,
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status();
    if check.is_ok_and(|s| s.success()) {
        return true;
    }

    Command::new("ssh")
        .args([
            "-n",
            "-f",
            "-N",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=2",
            "-o",
            "StrictHostKeyChecking=accept-new",
            "-o",
            "ControlMaster=yes",
            "-o",
            "ControlPersist=60",
            "-o",
            "ControlPath=/tmp/astrolabe-ssh-%C",
            "-o",
            "LogLevel=ERROR",
            ssh_target,
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|s| s.success())
}

/// Queries GPU telemetry from one host or a comma-separated list of hosts over SSH using
/// OpenSSH ControlMaster multiplexing (`BatchMode=yes`, `ConnectTimeout=2`, stdin `/dev/null`).
pub fn sample_remote_topology(ssh_target: &str) -> Result<ClusterTopology, String> {
    if ssh_target.contains(',') {
        let targets: Vec<&str> = ssh_target
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect();
        if targets.len() > 1 {
            let results: Vec<(&str, Result<ClusterTopology, String>)> = std::thread::scope(|s| {
                let handles: Vec<_> = targets
                    .iter()
                    .map(|&t| (t, s.spawn(move || sample_single_remote_topology(t))))
                    .collect();
                handles
                    .into_iter()
                    .map(|(t, h)| {
                        let res = h
                            .join()
                            .unwrap_or_else(|_| Err(format!("ssh thread panicked for {t}")));
                        (t, res)
                    })
                    .collect()
            });
            return merge_remote_topologies(results);
        } else if let Some(&only) = targets.first() {
            return sample_single_remote_topology(only);
        }
    }
    sample_single_remote_topology(ssh_target)
}

fn merge_remote_topologies(
    results: Vec<(&str, Result<ClusterTopology, String>)>,
) -> Result<ClusterTopology, String> {
    let mut hosts = Vec::new();
    let mut has_nvml = false;
    let mut has_amd = false;
    let mut any_gpus = false;
    let mut errors = Vec::new();

    for (target, res) in results {
        match res {
            Ok(topo) => {
                match topo.mode.as_str() {
                    "ssh-nvml" => has_nvml = true,
                    "ssh-amd" => has_amd = true,
                    "ssh-hybrid" => {
                        has_nvml = true;
                        has_amd = true;
                    }
                    _ => {}
                }
                for h in topo.hosts {
                    if !h.gpus.is_empty() {
                        any_gpus = true;
                    }
                    hosts.push(h);
                }
            }
            Err(err) => {
                errors.push(err.clone());
                hosts.push(HostTopology {
                    host: target.rsplit('@').next().unwrap_or(target).to_string(),
                    address: Some(target.to_string()),
                    source: "ssh".into(),
                    reachable: false,
                    error: Some(err),
                    gpus: Vec::new(),
                });
            }
        }
    }

    if !any_gpus {
        return Err(if errors.is_empty() {
            "no GPUs parsed from remote SSH hosts".into()
        } else {
            errors.join("; ")
        });
    }

    let mode = match (has_nvml, has_amd) {
        (true, true) => "ssh-hybrid",
        (false, true) => "ssh-amd",
        _ => "ssh-nvml",
    };

    Ok(ClusterTopology {
        mode: mode.into(),
        cluster_name: None,
        group_name: None,
        group_id: None,
        hosts,
    })
}

fn sample_single_remote_topology(ssh_target: &str) -> Result<ClusterTopology, String> {
    let has_master = ensure_control_master(ssh_target);
    let mut cmd = Command::new("ssh");
    cmd.args([
        "-n",
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=2",
        "-o",
        "StrictHostKeyChecking=accept-new",
        "-o",
        "ControlMaster=no",
        "-o",
        "LogLevel=ERROR",
    ]);
    if has_master {
        cmd.args(["-o", "ControlPath=/tmp/astrolabe-ssh-%C"]);
    }
    let output = cmd
        .arg(ssh_target)
        .arg(REMOTE_TELEMETRY_CMD)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .map_err(|e| format!("failed to spawn ssh: {e}"))?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
        return Err(if stderr.is_empty() {
            format!("ssh {ssh_target} exited with {}", output.status)
        } else {
            format!("ssh {ssh_target}: {stderr}")
        });
    }

    let stdout = String::from_utf8_lossy(&output.stdout);
    parse_remote_telemetry(&stdout, ssh_target)
}

pub(crate) fn parse_remote_telemetry(
    raw: &str,
    ssh_target: &str,
) -> Result<ClusterTopology, String> {
    let mut section = "HOST";
    let mut remote_host = String::new();
    let mut gpu_lines: Vec<&str> = Vec::new();
    let mut amd_lines: Vec<&str> = Vec::new();
    let mut mem_total_bytes = 0u64;
    let mut mem_avail_bytes = 0u64;
    let mut flare_gpu_uuids: HashSet<String> = HashSet::new();
    let mut active_amd_renders: HashSet<String> = HashSet::new();
    let mut amd_kfd_active = false;

    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        match trimmed {
            "---GPU---" => {
                section = "GPU";
                continue;
            }
            "---AMDGPU---" => {
                section = "AMDGPU";
                continue;
            }
            "---MEM---" => {
                section = "MEM";
                continue;
            }
            "---PROC---" => {
                section = "PROC";
                continue;
            }
            "---AMDPROC---" => {
                section = "AMDPROC";
                continue;
            }
            _ => {}
        }

        match section {
            "HOST" => {
                if remote_host.is_empty() {
                    remote_host = trimmed.to_string();
                }
            }
            "GPU" => gpu_lines.push(trimmed),
            "AMDGPU" => amd_lines.push(trimmed),
            "MEM" => {
                let mut parts = trimmed.split_whitespace();
                let key = parts.next().unwrap_or("");
                let val_kib = parts
                    .next()
                    .and_then(|v| v.parse::<u64>().ok())
                    .unwrap_or(0);
                if key == "MemTotal:" {
                    mem_total_bytes = val_kib.saturating_mul(1024);
                } else if key == "MemAvailable:" {
                    mem_avail_bytes = val_kib.saturating_mul(1024);
                }
            }
            "PROC" => {
                let cols: Vec<&str> = trimmed.split(',').map(str::trim).collect();
                if cols.len() >= 3 {
                    let uuid = cols[0];
                    let proc_name = cols[2].to_ascii_lowercase();
                    if proc_name.contains("flare")
                        || proc_name.contains("helios")
                        || proc_name.contains("llama-server")
                        || proc_name.contains("gufo")
                    {
                        flare_gpu_uuids.insert(uuid.to_string());
                    }
                }
            }
            "AMDPROC" => {
                if trimmed == "kfd" {
                    amd_kfd_active = true;
                } else if trimmed.starts_with("renderD") {
                    active_amd_renders.insert(trimmed.to_string());
                } else if !trimmed.is_empty() {
                    amd_kfd_active = true;
                }
            }
            _ => {}
        }
    }

    if remote_host.is_empty() {
        remote_host = ssh_target
            .rsplit('@')
            .next()
            .unwrap_or(ssh_target)
            .to_string();
    }

    let mut nvidia_gpus = Vec::new();
    for line in gpu_lines {
        if let Some(gpu) = parse_nvidia_smi_csv_line(
            line,
            &remote_host,
            mem_total_bytes,
            mem_avail_bytes,
            &flare_gpu_uuids,
        ) {
            nvidia_gpus.push(gpu);
        }
    }

    let has_nvidia = !nvidia_gpus.is_empty();
    let amd_gpus = parse_amd_ssh_section(
        &amd_lines,
        &remote_host,
        nvidia_gpus.len() as u32,
        mem_total_bytes,
        &active_amd_renders,
        amd_kfd_active,
        has_nvidia,
    );
    let has_amd = !amd_gpus.is_empty();

    let mut gpus = nvidia_gpus;
    gpus.extend(amd_gpus);

    if gpus.is_empty() {
        return Err(format!("no NVIDIA or AMD GPUs parsed from {ssh_target}"));
    }

    // If neither NVIDIA nor AMD process attribution matched, treat all GPUs on the remote serving
    // box as active so live telemetry cards and Discord summaries populate cleanly.
    if !gpus.iter().any(|g| g.used_by_flare) {
        for g in &mut gpus {
            g.used_by_flare = true;
        }
    }

    let mode = match (has_nvidia, has_amd) {
        (true, true) => "ssh-hybrid",
        (false, true) => "ssh-amd",
        _ => "ssh-nvml",
    };

    Ok(ClusterTopology {
        mode: mode.into(),
        cluster_name: None,
        group_name: None,
        group_id: None,
        hosts: vec![HostTopology {
            host: remote_host,
            address: Some(ssh_target.to_string()),
            source: mode.into(),
            reachable: true,
            error: None,
            gpus,
        }],
    })
}

fn parse_nvidia_smi_csv_line(
    line: &str,
    remote_host: &str,
    host_mem_total: u64,
    host_mem_avail: u64,
    flare_uuids: &HashSet<String>,
) -> Option<GpuTelemetry> {
    let cols: Vec<&str> = line.split(',').map(str::trim).collect();
    // 13 columns with compute_cap, or 12 columns in legacy fallback without compute_cap
    let (has_cap, offset) = if cols.len() >= 13 {
        (true, 1usize)
    } else if cols.len() >= 12 {
        (false, 0usize)
    } else {
        return None;
    };

    let index: u32 = cols[0].parse().ok()?;
    let uuid = cols[1].to_string();
    let name = cols[2].to_string();
    let revision = if has_cap {
        let mut cap_parts = cols[3].split('.');
        let major = cap_parts.next().and_then(|v| v.parse::<i32>().ok());
        let minor = cap_parts.next().and_then(|v| v.parse::<i32>().ok());
        match (major, minor) {
            (Some(maj), Some(min)) => infer_revision(&name, maj, min),
            _ => infer_revision_from_name(&name),
        }
    } else {
        infer_revision_from_name(&name)
    };

    let mem_total_mib = parse_opt_f64(cols[3 + offset]);
    let mem_free_mib = parse_opt_f64(cols[4 + offset]);
    let (memory_total_bytes, memory_free_bytes) = match (mem_total_mib, mem_free_mib) {
        (Some(tot), Some(free)) if tot > 0.0 => (
            (tot * 1024.0 * 1024.0).round() as u64,
            (free * 1024.0 * 1024.0).round() as u64,
        ),
        _ => (host_mem_total, host_mem_avail),
    };

    let utilization_pct = parse_opt_f64(cols[5 + offset]).map(|v| v.round() as u32);
    let memory_utilization_pct = parse_opt_f64(cols[6 + offset]).map(|v| v.round() as u32);
    let temperature_c = parse_opt_f64(cols[7 + offset]).map(|v| v.round() as u32);
    let clock_mhz = parse_opt_f64(cols[8 + offset]).map(|v| v.round() as u32);
    let max_clock_mhz = parse_opt_f64(cols[9 + offset]).map(|v| v.round() as u32);
    let power_watts = parse_opt_f64(cols[10 + offset]);
    let throttle_reasons = parse_hex_mask(cols[11 + offset])
        .map(decode_throttle_reasons)
        .unwrap_or_default();

    let used_by_flare = flare_uuids.contains(&uuid);

    Some(GpuTelemetry {
        host: remote_host.to_string(),
        index,
        uuid,
        name,
        revision,
        memory_total_bytes,
        memory_free_bytes,
        utilization_pct,
        memory_utilization_pct,
        temperature_c,
        clock_mhz,
        max_clock_mhz,
        power_watts,
        throttle_reasons,
        used_by_flare,
        orbit_group: None,
        orbit_rank: None,
    })
}

fn parse_opt_f64(s: &str) -> Option<f64> {
    let t = s.trim();
    if t.is_empty() || t.starts_with('[') || t.eq_ignore_ascii_case("n/a") {
        return None;
    }
    t.parse::<f64>().ok().filter(|v| v.is_finite())
}

fn parse_hex_mask(s: &str) -> Option<u64> {
    let t = s.trim();
    let hex = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X"))?;
    u64::from_str_radix(hex, 16).ok()
}

fn infer_revision_from_name(name: &str) -> String {
    let lower = name.to_ascii_lowercase();
    if lower.contains("gb10") || lower.contains("spark") {
        "gb10".into()
    } else if lower.contains("gb300") {
        "gb300".into()
    } else if lower.contains("5090") || lower.contains("rtx pro 6000") {
        "gb202".into()
    } else if lower.contains("b200") || lower.contains("gb200") || lower.contains("b100") {
        "sm100".into()
    } else if lower.contains("h100") || lower.contains("h200") {
        "sm90".into()
    } else if lower.contains("4090") || lower.contains("l40") {
        "sm89".into()
    } else if lower.contains("a100") {
        "sm80".into()
    } else {
        "unknown".into()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_gb10_unified_memory_and_float_temp() {
        let raw = "\
spark-b
---GPU---
0, GPU-e45aa375-2474-564a-b692-53bbf326ee08, NVIDIA RTX Spark N1X (6144-core Blackwell RTX GPU), 12.1, [N/A], [N/A], 64, 12, 54.59, 2340, 3003, 44.80, 0x0000000000000004
---MEM---
MemTotal: 126029516
MemAvailable: 52000000
---PROC---
GPU-e45aa375-2474-564a-b692-53bbf326ee08, 4210, /usr/local/bin/flare
";
        let topo = parse_remote_telemetry(raw, "spark-b").unwrap();
        assert_eq!(topo.mode, "ssh-nvml");
        assert_eq!(topo.hosts.len(), 1);
        assert_eq!(topo.hosts[0].host, "spark-b");
        let g = &topo.hosts[0].gpus[0];
        assert_eq!(g.revision, "gb10");
        assert_eq!(g.temperature_c, Some(55));
        assert_eq!(g.utilization_pct, Some(64));
        assert_eq!(g.clock_mhz, Some(2340));
        assert_eq!(g.power_watts, Some(44.8));
        assert_eq!(g.memory_total_bytes, 126029516 * 1024);
        assert_eq!(g.memory_free_bytes, 52000000 * 1024);
        assert_eq!(g.throttle_reasons, vec!["sw-power-cap"]);
        assert!(g.used_by_flare);
    }

    #[test]
    fn parses_multi_gpu_discrete_and_attributes_flare_subset() {
        let raw = "\
titan
---GPU---
0, GPU-aaa, NVIDIA GeForce RTX 5090, 12.0, 32607, 1200, 99, 88, 71, 2745, 3090, 482.5, 0x0000000000000000
1, GPU-bbb, NVIDIA GeForce RTX 5090, 12.0, 32607, 32000, 0, 0, 38, 210, 3090, 18.2, 0x0000000000000001
---MEM---
MemTotal: 264000000
MemAvailable: 200000000
---PROC---
GPU-aaa, 9123, flare
";
        let topo = parse_remote_telemetry(raw, "jason@192.168.1.99").unwrap();
        assert_eq!(topo.hosts[0].gpus.len(), 2);
        let g0 = &topo.hosts[0].gpus[0];
        let g1 = &topo.hosts[0].gpus[1];
        assert_eq!(g0.revision, "gb202");
        assert!(g0.used_by_flare);
        assert!(!g1.used_by_flare);
        assert!(g0.throttle_reasons.is_empty());
        assert!(g1.throttle_reasons.is_empty()); // 0x1 = gpu_idle ignored
        assert_eq!(g0.memory_total_bytes, 32607 * 1024 * 1024);
    }

    #[test]
    fn parses_hybrid_nvidia_and_amd_telemetry() {
        let raw = "\
hybrid-node
---GPU---
0, GPU-4090, NVIDIA GeForce RTX 4090, 8.9, 49140, 12000, 95, 70, 62, 2520, 3105, 340.5, 0x0000000000000000
---AMDGPU---
CARD_START
card=card2
render=renderD128
pci_dev=0x1586
busy=0
vram_total=536870912
vram_used=433963008
gtt_total=134299607040
gtt_used=58019840
temp_mc=26000
power_uw=4986000
freq_hz=623000000
pp_dpm_sclk=0: 600Mhz  1: 623Mhz * 2: 2900Mhz
---MEM---
MemTotal: 131151968
MemAvailable: 120000000
---PROC---
GPU-4090, 1234, /usr/local/bin/llama-server
---AMDPROC---
";
        let topo = parse_remote_telemetry(raw, "hybrid-node").unwrap();
        assert_eq!(topo.mode, "ssh-hybrid");
        assert_eq!(topo.hosts[0].gpus.len(), 2);
        let nv = &topo.hosts[0].gpus[0];
        let amd = &topo.hosts[0].gpus[1];
        assert_eq!(nv.revision, "sm89");
        assert!(nv.used_by_flare);
        assert_eq!(amd.revision, "gfx1151");
        assert_eq!(amd.index, 1);
        assert!(!amd.used_by_flare);

        // Now flip attribution to gufo on AMD APU via its render node
        let raw_amd_active = raw
            .replace("GPU-4090, 1234, /usr/local/bin/llama-server", "")
            .replace("---AMDPROC---\n", "---AMDPROC---\nrenderD128\n");
        let topo2 = parse_remote_telemetry(&raw_amd_active, "hybrid-node").unwrap();
        assert!(!topo2.hosts[0].gpus[0].used_by_flare);
        assert!(topo2.hosts[0].gpus[1].used_by_flare);
    }

    #[test]
    fn merges_multi_host_ssh_targets() {
        let cands = candidate_ssh_targets("http://node0:8080", None, Some("node0,node1"), None);
        assert_eq!(cands, vec!["node0,node1"]);
        let cands_user =
            candidate_ssh_targets("http://node0:8080", None, Some("node0, alice@node1"), Some("ops"));
        assert_eq!(cands_user, vec!["ops@node0,alice@node1"]);

        let t1 = parse_remote_telemetry(
            "node0\n---AMDGPU---\nCARD_START\ncard=card1\npci_dev=0x1586\nbusy=80\nvram_total=536870912\nvram_used=450000000\ngtt_total=134299615232\ngtt_used=40000000000\ntemp_mc=61000\npower_uw=85000000\nfreq_hz=2400000000\npp_dpm_sclk=0: 600Mhz 1: 2400Mhz * 2: 2900Mhz\n---AMDPROC---\ngufo\n",
            "node0",
        );
        let t2 = parse_remote_telemetry(
            "node1\n---AMDGPU---\nCARD_START\ncard=card2\npci_dev=0x1586\nbusy=78\nvram_total=536870912\nvram_used=430000000\ngtt_total=134299607040\ngtt_used=39000000000\ntemp_mc=58000\npower_uw=82000000\nfreq_hz=2380000000\npp_dpm_sclk=0: 600Mhz 1: 2380Mhz * 2: 2900Mhz\n---AMDPROC---\ngufo\n",
            "node1",
        );
        let merged = merge_remote_topologies(vec![("node0", t1), ("node1", t2)]).unwrap();
        assert_eq!(merged.mode, "ssh-amd");
        assert_eq!(merged.hosts.len(), 2);
        assert_eq!(merged.active_flare_gpus().len(), 2);
    }

    #[test]
    fn builds_ssh_candidates_from_mdns_and_url() {
        let adv = MdnsAdvertisement {
            srv_target: "spark2.local.".into(),
            ..Default::default()
        };
        let cands = candidate_ssh_targets("http://192.168.1.55:8000", Some(&adv), None, Some("jasonc"));
        assert_eq!(
            cands,
            vec!["jasonc@spark2", "jasonc@spark2.local", "jasonc@192.168.1.55"]
        );

        let explicit = candidate_ssh_targets(
            "http://192.168.1.55:8000",
            Some(&adv),
            Some("gpu-box"),
            None,
        );
        assert_eq!(explicit, vec!["gpu-box"]);
    }
}
