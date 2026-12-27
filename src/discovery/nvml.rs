use std::collections::HashSet;
use std::ffi::{CStr, c_char, c_int, c_uint, c_ulonglong, c_void};
use std::fs;
use std::sync::OnceLock;

use libloading::Library;

use crate::models::GpuTelemetry;

const LIBRARY: &str = "libnvidia-ml.so.1";
const TEXT_BUFFER: usize = 96;
const NVML_SUCCESS: c_int = 0;
const NVML_ERROR_INSUFFICIENT_SIZE: c_int = 7;

type Device = *mut c_void;

#[repr(C)]
struct NvmlMemory {
    total: c_ulonglong,
    free: c_ulonglong,
    used: c_ulonglong,
}

#[repr(C)]
struct NvmlUtilization {
    gpu: c_uint,
    memory: c_uint,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct NvmlProcessInfo {
    pid: c_uint,
    used_gpu_memory: c_ulonglong,
    gpu_instance_id: c_uint,
    compute_instance_id: c_uint,
}

static NVML: OnceLock<Result<&'static Library, String>> = OnceLock::new();

fn nvml() -> Result<&'static Library, String> {
    NVML.get_or_init(|| {
        // SAFETY: Only loads system libnvidia-ml.so.1 once per process to avoid NVML FD leaks.
        let lib = unsafe { Library::new(LIBRARY) }
            .map_err(|e| format!("cannot load {LIBRARY}: {e}"))?;
        let lib: &'static Library = Box::leak(Box::new(lib));
        unsafe {
            let init = lib
                .get::<unsafe extern "C" fn() -> c_int>(b"nvmlInit_v2\0")
                .map_err(|e| e.to_string())?;
            let rc = init();
            if rc != NVML_SUCCESS {
                return Err(format!("nvmlInit_v2 failed with code {rc}"));
            }
        }
        Ok(lib)
    })
    .clone()
}

/// Enumerate local GPUs through NVML and mark which GPUs are used by `flare_pid`
/// (matching compute PIDs first, falling back to `CUDA_VISIBLE_DEVICES` / `--gpus`).
pub fn sample_local_gpus(
    hostname: &str,
    flare_pid: Option<u32>,
    cuda_visible_devices: Option<&str>,
    gpus_arg: Option<&str>,
) -> Result<Vec<GpuTelemetry>, String> {
    let lib = nvml()?;
    let (host_mem_total, host_mem_avail) = read_host_meminfo();

    unsafe {
        let get_count = lib
            .get::<unsafe extern "C" fn(*mut c_uint) -> c_int>(b"nvmlDeviceGetCount_v2\0")
            .map_err(|e| e.to_string())?;
        let get_handle = lib
            .get::<unsafe extern "C" fn(c_uint, *mut Device) -> c_int>(
                b"nvmlDeviceGetHandleByIndex_v2\0",
            )
            .map_err(|e| e.to_string())?;
        let get_uuid = lib
            .get::<unsafe extern "C" fn(Device, *mut c_char, c_uint) -> c_int>(
                b"nvmlDeviceGetUUID\0",
            )
            .map_err(|e| e.to_string())?;
        let get_name = lib
            .get::<unsafe extern "C" fn(Device, *mut c_char, c_uint) -> c_int>(
                b"nvmlDeviceGetName\0",
            )
            .map_err(|e| e.to_string())?;
        let get_mem = lib
            .get::<unsafe extern "C" fn(Device, *mut NvmlMemory) -> c_int>(
                b"nvmlDeviceGetMemoryInfo\0",
            )
            .ok();
        let get_cap = lib
            .get::<unsafe extern "C" fn(Device, *mut c_int, *mut c_int) -> c_int>(
                b"nvmlDeviceGetCudaComputeCapability\0",
            )
            .ok();
        let get_util = lib
            .get::<unsafe extern "C" fn(Device, *mut NvmlUtilization) -> c_int>(
                b"nvmlDeviceGetUtilizationRates\0",
            )
            .ok();
        let get_temp = lib
            .get::<unsafe extern "C" fn(Device, c_uint, *mut c_uint) -> c_int>(
                b"nvmlDeviceGetTemperature\0",
            )
            .ok();
        let get_clock = lib
            .get::<unsafe extern "C" fn(Device, c_uint, *mut c_uint) -> c_int>(
                b"nvmlDeviceGetClockInfo\0",
            )
            .ok();
        let get_max_clock = lib
            .get::<unsafe extern "C" fn(Device, c_uint, *mut c_uint) -> c_int>(
                b"nvmlDeviceGetMaxClockInfo\0",
            )
            .ok();
        let get_power = lib
            .get::<unsafe extern "C" fn(Device, *mut c_uint) -> c_int>(
                b"nvmlDeviceGetPowerUsage\0",
            )
            .ok();
        let get_clocks_events = lib
            .get::<unsafe extern "C" fn(Device, *mut c_ulonglong) -> c_int>(
                b"nvmlDeviceGetCurrentClocksEventReasons\0",
            )
            .or_else(|_| {
                lib.get::<unsafe extern "C" fn(Device, *mut c_ulonglong) -> c_int>(
                    b"nvmlDeviceGetCurrentClocksThrottleReasons\0",
                )
            })
            .ok();
        let get_procs = lib
            .get::<unsafe extern "C" fn(Device, *mut c_uint, *mut NvmlProcessInfo) -> c_int>(
                b"nvmlDeviceGetComputeRunningProcesses_v3\0",
            )
            .ok();

        let mut count: c_uint = 0;
        if get_count(&mut count) != NVML_SUCCESS {
            return Err("nvmlDeviceGetCount_v2 failed".into());
        }

        let mut gpus = Vec::with_capacity(count as usize);
        let mut any_pid_match = false;

        for idx in 0..count {
            let mut dev: Device = std::ptr::null_mut();
            if get_handle(idx, &mut dev) != NVML_SUCCESS {
                continue;
            }

            let mut uuid_buf = [0 as c_char; TEXT_BUFFER];
            let uuid = if get_uuid(dev, uuid_buf.as_mut_ptr(), TEXT_BUFFER as c_uint) == NVML_SUCCESS
            {
                CStr::from_ptr(uuid_buf.as_ptr())
                    .to_string_lossy()
                    .into_owned()
            } else {
                format!("gpu-{idx}")
            };

            let mut name_buf = [0 as c_char; TEXT_BUFFER];
            let name = if get_name(dev, name_buf.as_mut_ptr(), TEXT_BUFFER as c_uint) == NVML_SUCCESS
            {
                CStr::from_ptr(name_buf.as_ptr())
                    .to_string_lossy()
                    .into_owned()
            } else {
                "NVIDIA GPU".into()
            };

            let revision = if let Some(ref f) = get_cap {
                let (mut major, mut minor) = (0, 0);
                if f(dev, &mut major, &mut minor) == NVML_SUCCESS {
                    infer_revision(&name, major, minor)
                } else {
                    "unknown".into()
                }
            } else {
                "unknown".into()
            };

            let (memory_total_bytes, memory_free_bytes) = if let Some(ref f) = get_mem {
                let mut m = NvmlMemory {
                    total: 0,
                    free: 0,
                    used: 0,
                };
                if f(dev, &mut m) == NVML_SUCCESS && m.total > 0 {
                    (m.total, m.free)
                } else {
                    (host_mem_total, host_mem_avail)
                }
            } else {
                (host_mem_total, host_mem_avail)
            };

            let (utilization_pct, memory_utilization_pct) = if let Some(ref f) = get_util {
                let mut u = NvmlUtilization { gpu: 0, memory: 0 };
                if f(dev, &mut u) == NVML_SUCCESS {
                    (Some(u.gpu), Some(u.memory))
                } else {
                    (None, None)
                }
            } else {
                (None, None)
            };

            let temperature_c = get_temp.as_ref().and_then(|f| {
                let mut t: c_uint = 0;
                // NVML_TEMPERATURE_GPU == 0
                (f(dev, 0, &mut t) == NVML_SUCCESS).then_some(t)
            });

            // NVML_CLOCK_SM == 1
            let clock_mhz = get_clock.as_ref().and_then(|f| {
                let mut c: c_uint = 0;
                (f(dev, 1, &mut c) == NVML_SUCCESS).then_some(c)
            });
            let max_clock_mhz = get_max_clock.as_ref().and_then(|f| {
                let mut c: c_uint = 0;
                (f(dev, 1, &mut c) == NVML_SUCCESS).then_some(c)
            });

            let power_watts = get_power.as_ref().and_then(|f| {
                let mut mw: c_uint = 0;
                (f(dev, &mut mw) == NVML_SUCCESS).then_some(mw as f64 / 1000.0)
            });

            let throttle_reasons = get_clocks_events
                .as_ref()
                .and_then(|f| {
                    let mut mask: c_ulonglong = 0;
                    (f(dev, &mut mask) == NVML_SUCCESS).then(|| decode_throttle_reasons(mask))
                })
                .unwrap_or_default();

            let mut used_by_flare = false;
            if let Some(f) = get_procs.as_ref() {
                let mut cap: c_uint = 32;
                let mut infos = vec![
                    NvmlProcessInfo {
                        pid: 0,
                        used_gpu_memory: 0,
                        gpu_instance_id: 0,
                        compute_instance_id: 0,
                    };
                    cap as usize
                ];
                let rc = f(dev, &mut cap, infos.as_mut_ptr());
                if rc == NVML_SUCCESS || rc == NVML_ERROR_INSUFFICIENT_SIZE {
                    let n = (cap as usize).min(infos.len());
                    let matched_exact =
                        flare_pid.is_some_and(|pid| infos[..n].iter().any(|p| p.pid == pid));
                    let matched_cmdline =
                        !matched_exact && infos[..n].iter().any(|p| proc_cmdline_is_flare(p.pid));
                    if matched_exact || matched_cmdline {
                        used_by_flare = true;
                        any_pid_match = true;
                    }
                }
            }

            gpus.push(GpuTelemetry {
                host: hostname.to_string(),
                index: idx,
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
            });
        }

        // Fallback GPU attribution when NVML process query isn't populated or Flare runs in a child process:
        if !any_pid_match {
            let visible = parse_device_filter(cuda_visible_devices);
            let explicit_gpus = parse_device_filter(gpus_arg);
            if !visible.is_empty() {
                for gpu in &mut gpus {
                    if visible.contains(&gpu.uuid) || visible.contains(&gpu.index.to_string()) {
                        gpu.used_by_flare = true;
                    }
                }
            } else if !explicit_gpus.is_empty() {
                for gpu in &mut gpus {
                    if explicit_gpus.contains(&gpu.uuid)
                        || explicit_gpus.contains(&gpu.index.to_string())
                    {
                        gpu.used_by_flare = true;
                    }
                }
            } else if gpus.len() == 1 {
                gpus[0].used_by_flare = true;
            }
        }

        Ok(gpus)
    }
}

fn proc_cmdline_is_flare(pid: u32) -> bool {
    let Ok(raw) = fs::read(format!("/proc/{pid}/cmdline")) else {
        return false;
    };
    let lower = String::from_utf8_lossy(&raw).to_ascii_lowercase();
    (lower.contains("flare")
        || lower.contains("helios")
        || lower.contains("llama-server")
        || lower.contains("gufo"))
        && !lower.contains("astrolabe")
}

fn parse_device_filter(raw: Option<&str>) -> HashSet<String> {
    raw.unwrap_or("")
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .collect()
}

pub(crate) fn infer_revision(name: &str, major: c_int, minor: c_int) -> String {
    let lower = name.to_ascii_lowercase();
    if lower.contains("gb10") || lower.contains("spark") {
        "gb10".into()
    } else if lower.contains("gb300") {
        "gb300".into()
    } else if major == 12 && minor == 0 {
        "gb202".into()
    } else {
        format!("sm{major}{minor}")
    }
}

/// Decodes NVML clocks event/throttle bitmask, excluding normal `gpu_idle` (bit 0x1).
pub(crate) fn decode_throttle_reasons(mask: u64) -> Vec<String> {
    const REASONS: &[(u64, &str)] = &[
        (0x0000_0000_0000_0002, "app-clocks"),
        (0x0000_0000_0000_0004, "sw-power-cap"),
        (0x0000_0000_0000_0008, "hw-slowdown"),
        (0x0000_0000_0000_0010, "sync-boost"),
        (0x0000_0000_0000_0020, "sw-thermal"),
        (0x0000_0000_0000_0040, "hw-thermal"),
        (0x0000_0000_0000_0080, "hw-power-brake"),
    ];
    REASONS
        .iter()
        .filter(|&&(bit, _)| (mask & bit) != 0)
        .map(|&(_, label)| label.to_string())
        .collect()
}

fn read_host_meminfo() -> (u64, u64) {
    let Ok(text) = fs::read_to_string("/proc/meminfo") else {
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
        .map(|kib| kib * 1024)
        .unwrap_or(0)
}
