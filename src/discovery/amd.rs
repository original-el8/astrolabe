use std::collections::HashSet;
use std::fs;
use std::path::Path;

use crate::discovery::read_host_meminfo;
use crate::models::GpuTelemetry;

const FOUR_GIB: u64 = 4 * 1024 * 1024 * 1024;
const TWO_GIB: u64 = 2 * 1024 * 1024 * 1024;

#[derive(Clone, Debug, Default)]
pub(crate) struct AmdCardRaw {
    pub card_name: String,
    pub render_node: String,
    pub pci_dev: String,
    pub unique_id: String,
    pub product_name: String,
    pub busy_pct: Option<u32>,
    pub mem_busy_pct: Option<u32>,
    pub vram_total: u64,
    pub vram_used: u64,
    pub gtt_total: u64,
    pub gtt_used: u64,
    pub temp_mc: Option<i64>,
    pub power_uw: Option<u64>,
    pub freq_hz: Option<u64>,
    pub pp_dpm_sclk: String,
}

impl AmdCardRaw {
    pub fn is_apu(&self) -> bool {
        self.gtt_total > self.vram_total.saturating_mul(4) && self.vram_total <= FOUR_GIB
    }
}

/// Enumerate local AMD GPUs/APUs directly from Linux `amdgpu` sysfs (`/sys/class/drm/card*/device`).
pub fn sample_local_amd_gpus(
    hostname: &str,
    target_pid: Option<u32>,
    index_offset: u32,
    has_nvidia_gpus: bool,
) -> Result<Vec<GpuTelemetry>, String> {
    let drm_dir = Path::new("/sys/class/drm");
    let entries = fs::read_dir(drm_dir).map_err(|e| format!("cannot read /sys/class/drm: {e}"))?;

    let mut card_names: Vec<String> = entries
        .flatten()
        .filter_map(|e| {
            let name = e.file_name().to_str()?.to_string();
            is_numeric_drm_card(&name).then_some(name)
        })
        .collect();
    card_names.sort();

    let mut amd_cards = Vec::new();
    for card_name in card_names {
        let dev = drm_dir.join(&card_name).join("device");
        let vendor = read_trimmed(dev.join("vendor")).unwrap_or_default();
        if !vendor.eq_ignore_ascii_case("0x1002") {
            continue;
        }
        let driver = fs::read_link(dev.join("driver"))
            .ok()
            .and_then(|p| p.file_name().map(|n| n.to_string_lossy().into_owned()))
            .unwrap_or_default();
        if driver != "amdgpu" {
            continue;
        }
        amd_cards.push((card_name, dev));
    }

    if amd_cards.is_empty() {
        return Err("no amdgpu devices found in /sys/class/drm".into());
    }

    let (host_mem_total, _) = read_host_meminfo();
    let mut local_attr = AmdProcAttribution::default();
    match target_pid {
        Some(pid) => collect_pid_amd_devices(pid, &mut local_attr),
        None => collect_serving_procs_amd_devices(&mut local_attr),
    }

    let mut gpus = Vec::new();
    for (card_name, dev) in amd_cards {

        let mut raw = AmdCardRaw {
            card_name: card_name.clone(),
            render_node: read_card_render_node(&dev),
            pci_dev: read_trimmed(dev.join("device")).unwrap_or_default(),
            unique_id: read_trimmed(dev.join("unique_id")).unwrap_or_default(),
            product_name: read_trimmed(dev.join("product_name"))
                .or_else(|| read_trimmed(dev.join("marketing_name")))
                .unwrap_or_default(),
            busy_pct: read_trimmed(dev.join("gpu_busy_percent"))
                .and_then(|s| s.parse::<u32>().ok()),
            mem_busy_pct: read_trimmed(dev.join("mem_busy_percent"))
                .and_then(|s| s.parse::<u32>().ok()),
            vram_total: read_u64(dev.join("mem_info_vram_total")),
            vram_used: read_u64(dev.join("mem_info_vram_used")),
            gtt_total: read_u64(dev.join("mem_info_gtt_total")),
            gtt_used: read_u64(dev.join("mem_info_gtt_used")),
            pp_dpm_sclk: fs::read_to_string(dev.join("pp_dpm_sclk")).unwrap_or_default(),
            ..Default::default()
        };

        if let Ok(hwmons) = fs::read_dir(dev.join("hwmon")) {
            for entry in hwmons.flatten() {
                let h = entry.path();
                if read_trimmed(h.join("name")).as_deref() != Some("amdgpu") {
                    continue;
                }
                raw.temp_mc = read_preferred_temp_mc(&h);
                raw.power_uw = read_trimmed(h.join("power1_average"))
                    .or_else(|| read_trimmed(h.join("power1_input")))
                    .and_then(|s| s.parse::<u64>().ok());
                raw.freq_hz = read_trimmed(h.join("freq1_input"))
                    .and_then(|s| s.parse::<u64>().ok());
                break;
            }
        }

        let used = local_attr.matches_card(&raw.render_node)
            || (!has_nvidia_gpus
                && (raw.busy_pct.is_some_and(|b| b > 5)
                    || (raw.is_apu() && raw.gtt_used > TWO_GIB)));
        let idx = index_offset + gpus.len() as u32;
        gpus.push(amd_card_to_telemetry(
            &raw,
            hostname,
            idx,
            host_mem_total,
            used,
        ));
    }

    if gpus.is_empty() {
        return Err("no amdgpu devices found in /sys/class/drm".into());
    }
    Ok(gpus)
}

/// Parse the `---AMDGPU---` section produced by the SSH remote telemetry probe.
pub(crate) fn parse_amd_ssh_section(
    lines: &[&str],
    remote_host: &str,
    index_offset: u32,
    host_mem_total: u64,
    active_renders: &HashSet<String>,
    amd_kfd_active: bool,
    has_nvidia_gpus: bool,
) -> Vec<GpuTelemetry> {
    let mut cards: Vec<AmdCardRaw> = Vec::new();
    let mut current: Option<AmdCardRaw> = None;

    for raw_line in lines {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        if line == "CARD_START" {
            if let Some(c) = current.take()
                && !c.card_name.is_empty()
            {
                cards.push(c);
            }
            current = Some(AmdCardRaw::default());
            continue;
        }
        let Some(card) = current.as_mut() else {
            continue;
        };
        let Some((key, val)) = line.split_once('=') else {
            continue;
        };
        let val = val.trim();
        match key.trim() {
            "card" => card.card_name = val.to_string(),
            "render" => card.render_node = val.to_string(),
            "pci_dev" => card.pci_dev = val.to_string(),
            "unique_id" => card.unique_id = val.to_string(),
            "product_name" => card.product_name = val.to_string(),
            "busy" => card.busy_pct = val.parse::<u32>().ok(),
            "mem_busy" => card.mem_busy_pct = val.parse::<u32>().ok(),
            "vram_total" => card.vram_total = val.parse::<u64>().unwrap_or(0),
            "vram_used" => card.vram_used = val.parse::<u64>().unwrap_or(0),
            "gtt_total" => card.gtt_total = val.parse::<u64>().unwrap_or(0),
            "gtt_used" => card.gtt_used = val.parse::<u64>().unwrap_or(0),
            "temp_mc" => card.temp_mc = val.parse::<i64>().ok(),
            "power_uw" => card.power_uw = val.parse::<u64>().ok(),
            "freq_hz" => card.freq_hz = val.parse::<u64>().ok(),
            "pp_dpm_sclk" => {
                if !card.pp_dpm_sclk.is_empty() {
                    card.pp_dpm_sclk.push('\n');
                }
                card.pp_dpm_sclk.push_str(val);
            }
            _ => {}
        }
    }
    if let Some(c) = current.take()
        && !c.card_name.is_empty()
    {
        cards.push(c);
    }

    let attr = AmdProcAttribution {
        render_nodes: active_renders.clone(),
        uses_kfd: amd_kfd_active,
    };
    cards
        .iter()
        .enumerate()
        .map(|(i, raw)| {
            let used = attr.matches_card(&raw.render_node)
                || (!has_nvidia_gpus
                    && (raw.busy_pct.is_some_and(|b| b > 5)
                        || (raw.is_apu() && raw.gtt_used > TWO_GIB)));
            amd_card_to_telemetry(
                raw,
                remote_host,
                index_offset + i as u32,
                host_mem_total,
                used,
            )
        })
        .collect()
}

pub(crate) fn amd_card_to_telemetry(
    card: &AmdCardRaw,
    host: &str,
    index: u32,
    host_mem_total: u64,
    used_by_flare: bool,
) -> GpuTelemetry {
    let (name, revision) = infer_amd_name_and_revision(
        &card.pci_dev,
        (!card.product_name.is_empty()).then_some(card.product_name.as_str()),
    );
    let uuid = if !card.unique_id.is_empty() {
        format!("amd-{}", card.unique_id)
    } else {
        format!("amd-{host}-{}", card.card_name)
    };

    let (memory_total_bytes, memory_free_bytes) = if card.is_apu() {
        let mut total = card.vram_total.saturating_add(card.gtt_total);
        if host_mem_total > 0 {
            total = total.min(host_mem_total);
        }
        let used = card.vram_used.saturating_add(card.gtt_used);
        (total, total.saturating_sub(used))
    } else {
        let total = card.vram_total;
        (total, total.saturating_sub(card.vram_used))
    };

    let (sclk_active, sclk_max) = parse_pp_dpm_sclk(&card.pp_dpm_sclk);
    let clock_mhz = card
        .freq_hz
        .map(|hz| (hz as f64 / 1_000_000.0).round() as u32)
        .filter(|&c| c > 0)
        .or(sclk_active);
    let temperature_c = card
        .temp_mc
        .filter(|&mc| mc >= 0)
        .map(|mc| (mc as f64 / 1000.0).round() as u32);
    let power_watts = card.power_uw.map(|uw| uw as f64 / 1_000_000.0);

    GpuTelemetry {
        host: host.to_string(),
        index,
        uuid,
        name,
        revision,
        memory_total_bytes,
        memory_free_bytes,
        utilization_pct: card.busy_pct,
        memory_utilization_pct: card.mem_busy_pct,
        temperature_c,
        clock_mhz,
        max_clock_mhz: sclk_max,
        power_watts,
        throttle_reasons: Vec::new(),
        used_by_flare,
        orbit_group: None,
        orbit_rank: None,
    }
}

pub(crate) fn infer_amd_name_and_revision(
    pci_dev: &str,
    product_name: Option<&str>,
) -> (String, String) {
    let dev = pci_dev
        .trim()
        .trim_start_matches("0x")
        .trim_start_matches("0X")
        .to_ascii_lowercase();
    let (known_name, known_rev) = match dev.as_str() {
        "1586" => (Some("AMD Radeon Graphics (Strix Halo)"), "gfx1151"),
        "150e" => (Some("AMD Radeon 890M (Strix Point)"), "gfx1150"),
        "744c" => (Some("AMD Radeon RX 7900"), "gfx1100"),
        "74a1" => (Some("AMD Instinct MI300X"), "gfx942"),
        "74a2" => (Some("AMD Instinct MI308X"), "gfx942"),
        "74a5" => (Some("AMD Instinct MI325X"), "gfx942"),
        "7550" => (Some("AMD Radeon RX 9070"), "gfx1201"),
        _ => (None, "amdgpu"),
    };

    let name = product_name
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .or_else(|| known_name.map(str::to_owned))
        .unwrap_or_else(|| {
            if dev.is_empty() {
                "AMD GPU".into()
            } else {
                format!("AMD GPU (1002:{dev})")
            }
        });
    (name, known_rev.to_string())
}

/// Parses `pp_dpm_sclk` text such as `0: 600Mhz  1: 622Mhz * 2: 2900Mhz` into `(active, max)` MHz.
pub(crate) fn parse_pp_dpm_sclk(text: &str) -> (Option<u32>, Option<u32>) {
    let mut active = None;
    let mut max_mhz: Option<u32> = None;

    // Normalize single-line flattened output (`0: 600Mhz  1: 622Mhz * 2: 2900Mhz`) into tokens.
    let tokens: Vec<&str> = text.split_whitespace().collect();
    let mut last_mhz: Option<u32> = None;
    for tok in tokens {
        if tok == "*" {
            if active.is_none() {
                active = last_mhz;
            }
            continue;
        }
        let cleaned = tok.trim_end_matches('*');
        let had_star = tok.ends_with('*');
        let lower = cleaned.to_ascii_lowercase();
        if let Some(num) = lower.strip_suffix("mhz")
            && let Ok(mhz) = num.parse::<u32>()
        {
            last_mhz = Some(mhz);
            max_mhz = Some(max_mhz.map_or(mhz, |cur| cur.max(mhz)));
            if had_star {
                active = Some(mhz);
            }
        }
    }
    (active, max_mhz)
}

fn is_numeric_drm_card(name: &str) -> bool {
    name.strip_prefix("card")
        .is_some_and(|rest| !rest.is_empty() && rest.chars().all(|c| c.is_ascii_digit()))
}

fn read_trimmed(path: impl AsRef<Path>) -> Option<String> {
    fs::read_to_string(path)
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

fn read_u64(path: impl AsRef<Path>) -> u64 {
    read_trimmed(path)
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or(0)
}

fn read_preferred_temp_mc(hwmon: &Path) -> Option<i64> {
    let mut junction = None;
    for idx in 1..=4 {
        let label = read_trimmed(hwmon.join(format!("temp{idx}_label")))
            .unwrap_or_default()
            .to_ascii_lowercase();
        if label == "edge"
            && let Some(v) = read_trimmed(hwmon.join(format!("temp{idx}_input")))
                .and_then(|s| s.parse::<i64>().ok())
        {
            return Some(v);
        }
        if label == "junction" && junction.is_none() {
            junction = read_trimmed(hwmon.join(format!("temp{idx}_input")))
                .and_then(|s| s.parse::<i64>().ok());
        }
    }
    junction.or_else(|| read_trimmed(hwmon.join("temp1_input")).and_then(|s| s.parse::<i64>().ok()))
}

#[derive(Clone, Debug, Default)]
struct AmdProcAttribution {
    render_nodes: HashSet<String>,
    uses_kfd: bool,
}

impl AmdProcAttribution {
    fn matches_card(&self, render_node: &str) -> bool {
        self.uses_kfd
            || (!render_node.is_empty() && self.render_nodes.contains(render_node))
            || (render_node.is_empty() && !self.render_nodes.is_empty())
    }
}

fn read_card_render_node(dev: &Path) -> String {
    let Ok(entries) = fs::read_dir(dev.join("drm")) else {
        return String::new();
    };
    for entry in entries.flatten() {
        let name = entry.file_name();
        let s = name.to_string_lossy();
        if s.starts_with("renderD") {
            return s.into_owned();
        }
    }
    String::new()
}

fn collect_pid_amd_devices(pid: u32, out: &mut AmdProcAttribution) {
    let Ok(fds) = fs::read_dir(format!("/proc/{pid}/fd")) else {
        return;
    };
    for fd in fds.flatten() {
        if let Ok(target) = fs::read_link(fd.path())
            && let Some(s) = target.to_str()
        {
            if let Some(node) = s.strip_prefix("/dev/dri/")
                && node.starts_with("renderD")
            {
                out.render_nodes.insert(node.to_string());
            } else if s == "/dev/kfd" {
                out.uses_kfd = true;
            }
        }
    }
}

fn collect_serving_procs_amd_devices(out: &mut AmdProcAttribution) {
    let Ok(entries) = fs::read_dir("/proc") else {
        return;
    };
    for entry in entries.flatten() {
        let Some(pid) = entry.file_name().to_str().and_then(|s| s.parse::<u32>().ok()) else {
            continue;
        };
        let comm = read_trimmed(entry.path().join("comm"))
            .unwrap_or_default()
            .to_ascii_lowercase();
        let is_server = comm.contains("gufo")
            || comm.contains("llama-server")
            || comm.contains("flare")
            || comm.contains("helios");
        if is_server {
            collect_pid_amd_devices(pid, out);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_pp_dpm_sclk_variants() {
        assert_eq!(
            parse_pp_dpm_sclk("0: 600Mhz  1: 622Mhz * 2: 2900Mhz"),
            (Some(622), Some(2900))
        );
        assert_eq!(
            parse_pp_dpm_sclk("0: 600Mhz\n1: 1850Mhz*\n2: 2900Mhz"),
            (Some(1850), Some(2900))
        );
    }

    #[test]
    fn parses_strix_halo_apu_section() {
        let lines = vec![
            "CARD_START",
            "card=card1",
            "pci_dev=0x1586",
            "busy=0",
            "vram_total=536870912",
            "vram_used=453980160",
            "gtt_total=134299615232",
            "gtt_used=513081344",
            "temp_mc=37000",
            "power_uw=6635000",
            "freq_hz=622000000",
            "pp_dpm_sclk=0: 600Mhz  1: 622Mhz * 2: 2900Mhz",
        ];
        let mem_total = 131_151_968u64 * 1024;
        let gpus = parse_amd_ssh_section(
            &lines,
            "apu-node",
            0,
            mem_total,
            &HashSet::new(),
            true,
            false,
        );
        assert_eq!(gpus.len(), 1);
        let g = &gpus[0];
        assert_eq!(g.host, "apu-node");
        assert_eq!(g.index, 0);
        assert_eq!(g.revision, "gfx1151");
        assert!(g.name.contains("Strix Halo"));
        assert_eq!(g.temperature_c, Some(37));
        assert!((g.power_watts.unwrap() - 6.635).abs() < 1e-6);
        assert_eq!(g.clock_mhz, Some(622));
        assert_eq!(g.max_clock_mhz, Some(2900));
        assert_eq!(g.memory_total_bytes, mem_total); // clamped to host_mem_total
        assert_eq!(
            g.memory_free_bytes,
            mem_total - (453_980_160 + 513_081_344)
        );
        assert!(g.used_by_flare);
    }

    #[test]
    fn discrete_amd_gpu_uses_pure_vram_and_prefers_product_name() {
        let raw = AmdCardRaw {
            card_name: "card0".into(),
            pci_dev: "0x744c".into(),
            product_name: "AMD Radeon RX 7900 XTX".into(),
            vram_total: 24 * 1024 * 1024 * 1024,
            vram_used: 16 * 1024 * 1024 * 1024,
            gtt_total: 64 * 1024 * 1024 * 1024,
            gtt_used: 1024 * 1024 * 1024,
            busy_pct: Some(92),
            temp_mc: Some(68000),
            power_uw: Some(315_000_000),
            pp_dpm_sclk: "0: 500Mhz 1: 2400Mhz * 2: 2600Mhz".into(),
            ..Default::default()
        };
        assert!(!raw.is_apu());
        let g = amd_card_to_telemetry(&raw, "box", 0, 128 * 1024 * 1024 * 1024, true);
        assert_eq!(g.name, "AMD Radeon RX 7900 XTX");
        assert_eq!(g.revision, "gfx1100");
        assert_eq!(g.memory_total_bytes, 24 * 1024 * 1024 * 1024);
        assert_eq!(g.memory_free_bytes, 8 * 1024 * 1024 * 1024);
        assert_eq!(g.clock_mhz, Some(2400));
        assert_eq!(g.max_clock_mhz, Some(2600));
    }

    #[test]
    fn attributes_multi_amd_cards_per_render_node() {
        let lines = vec![
            "CARD_START",
            "card=card0",
            "render=renderD128",
            "pci_dev=0x744c",
            "busy=0",
            "vram_total=25769803776",
            "vram_used=1000000000",
            "CARD_START",
            "card=card1",
            "render=renderD129",
            "pci_dev=0x744c",
            "busy=0",
            "vram_total=25769803776",
            "vram_used=1000000000",
        ];
        let mut renders = HashSet::new();
        renders.insert("renderD128".to_string());
        let gpus = parse_amd_ssh_section(&lines, "multi-amd", 0, 0, &renders, false, false);
        assert_eq!(gpus.len(), 2);
        assert!(gpus[0].used_by_flare);
        assert!(!gpus[1].used_by_flare);

        // `/dev/kfd` is shared across AMD devices, so it marks both active.
        let gpus_kfd =
            parse_amd_ssh_section(&lines, "multi-amd", 0, 0, &HashSet::new(), true, false);
        assert!(gpus_kfd[0].used_by_flare);
        assert!(gpus_kfd[1].used_by_flare);
    }
}
