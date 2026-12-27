use std::collections::{HashMap, HashSet};
use std::fs;
use std::net::{Ipv4Addr, Ipv6Addr};
use std::path::Path;

#[derive(Clone, Debug)]
pub struct LocalFlareProcess {
    pub pid: u32,
    pub cmdline: String,
    pub cuda_visible_devices: Option<String>,
    pub gpus_arg: Option<String>,
    pub listen_urls: Vec<String>,
}

/// Discover locally running `flare` / `helios` server processes on Linux via `/proc`.
pub fn scan_local_flare_processes() -> Vec<LocalFlareProcess> {
    let listening_inodes = parse_listening_tcp_inodes();
    let mut results = Vec::new();
    let my_pid = std::process::id();

    let Ok(entries) = fs::read_dir("/proc") else {
        return results;
    };

    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(pid_str) = name.to_str() else {
            continue;
        };
        let Ok(pid) = pid_str.parse::<u32>() else {
            continue;
        };
        if pid == my_pid {
            continue;
        }

        let proc_dir = entry.path();
        let Ok(raw_cmd) = fs::read(proc_dir.join("cmdline")) else {
            continue;
        };
        if raw_cmd.is_empty() {
            continue;
        }
        let args: Vec<String> = raw_cmd
            .split(|&b| b == 0)
            .filter(|s| !s.is_empty())
            .map(|s| String::from_utf8_lossy(s).into_owned())
            .collect();
        if args.is_empty() {
            continue;
        }

        let exe_name = Path::new(&args[0])
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("");
        let is_flare = matches!(
            exe_name,
            "flare"
                | "flare-cli"
                | "helios"
                | "flare-helios"
                | "flare-server"
                | "llama-server"
                | "gufo"
        ) || (exe_name.starts_with("flare")
            && !exe_name.contains("astrolabe"));
        if !is_flare {
            continue;
        }

        // Ignore subcommands that are clearly not serving (e.g. `flare orbit dashboard`, `gufo pull`).
        let cmdline = args.join(" ");
        if args.get(1).is_some_and(|sub| {
            matches!(
                sub.as_str(),
                "status" | "ls" | "dashboard" | "stop" | "pull" | "inspect" | "cache"
            )
        }) {
            continue;
        }
        if exe_name == "gufo" && args.get(1).is_some_and(|sub| sub != "serve") {
            continue;
        }

        let mut listen_urls = find_process_listening_urls(&proc_dir, &listening_inodes);

        // Also inspect explicit --host / --port flags if socket inode matching wasn't permitted.
        let mut parsed_host: Option<String> = None;
        let mut parsed_port: Option<u16> = None;
        let mut gpus_arg: Option<String> = None;
        for i in 0..args.len() {
            if args[i] == "--port"
                && let Some(p) = args.get(i + 1).and_then(|v| v.parse::<u16>().ok())
            {
                parsed_port = Some(p);
            } else if let Some(rest) = args[i].strip_prefix("--port=")
                && let Ok(p) = rest.parse::<u16>()
            {
                parsed_port = Some(p);
            } else if args[i] == "--host" {
                parsed_host = args.get(i + 1).cloned();
            } else if let Some(rest) = args[i].strip_prefix("--host=") {
                parsed_host = Some(rest.to_string());
            } else if args[i] == "--gpus" {
                gpus_arg = args.get(i + 1).cloned();
            } else if let Some(rest) = args[i].strip_prefix("--gpus=") {
                gpus_arg = Some(rest.to_string());
            }
        }

        if listen_urls.is_empty()
            && let Some(port) = parsed_port
        {
            let host = match parsed_host.as_deref() {
                None | Some("0.0.0.0") | Some("::") => "127.0.0.1",
                Some(h) => h,
            };
            listen_urls.push(format!("http://{host}:{port}"));
        }

        // Skip orbit agent port 29900 (binary protocol, not HTTP serving API).
        listen_urls.retain(|u| !u.ends_with(":29900"));
        if listen_urls.is_empty() {
            continue;
        }

        let cuda_visible_devices = read_proc_env(&proc_dir, "CUDA_VISIBLE_DEVICES");

        results.push(LocalFlareProcess {
            pid,
            cmdline,
            cuda_visible_devices,
            gpus_arg,
            listen_urls,
        });
    }

    results
}

fn read_proc_env(proc_dir: &Path, key: &str) -> Option<String> {
    let raw = fs::read(proc_dir.join("environ")).ok()?;
    let prefix = format!("{key}=");
    for entry in raw.split(|&b| b == 0) {
        if let Ok(s) = std::str::from_utf8(entry)
            && let Some(val) = s.strip_prefix(&prefix)
        {
            return Some(val.to_string());
        }
    }
    None
}

fn find_process_listening_urls(
    proc_dir: &Path,
    listening_inodes: &HashMap<u64, String>,
) -> Vec<String> {
    let mut urls = Vec::new();
    let mut seen = HashSet::new();
    let Ok(fds) = fs::read_dir(proc_dir.join("fd")) else {
        return urls;
    };
    for fd in fds.flatten() {
        let Ok(target) = fs::read_link(fd.path()) else {
            continue;
        };
        let Some(text) = target.to_str() else {
            continue;
        };
        if let Some(rest) = text.strip_prefix("socket:[").and_then(|s| s.strip_suffix(']'))
            && let Ok(inode) = rest.parse::<u64>()
            && let Some(url) = listening_inodes.get(&inode)
            && seen.insert(url.clone())
        {
            urls.push(url.clone());
        }
    }
    urls
}

/// Parses `/proc/net/tcp` and `/proc/net/tcp6` for sockets in TCP_LISTEN (state `0A`).
fn parse_listening_tcp_inodes() -> HashMap<u64, String> {
    let mut map = HashMap::new();
    if let Ok(text) = fs::read_to_string("/proc/net/tcp") {
        parse_proc_net_table(&text, false, &mut map);
    }
    if let Ok(text) = fs::read_to_string("/proc/net/tcp6") {
        parse_proc_net_table(&text, true, &mut map);
    }
    map
}

fn parse_proc_net_table(text: &str, ipv6: bool, out: &mut HashMap<u64, String>) {
    for line in text.lines().skip(1) {
        let cols: Vec<&str> = line.split_whitespace().collect();
        if cols.len() < 10 {
            continue;
        }
        // State 0A == TCP_LISTEN
        if cols[3] != "0A" {
            continue;
        }
        let Ok(inode) = cols[9].parse::<u64>() else {
            continue;
        };
        let Some((addr_hex, port_hex)) = cols[1].split_once(':') else {
            continue;
        };
        let Ok(port) = u16::from_str_radix(port_hex, 16) else {
            continue;
        };
        if port == 0 {
            continue;
        }

        let host = if !ipv6 {
            let Ok(raw) = u32::from_str_radix(addr_hex, 16) else {
                continue;
            };
            let ip = Ipv4Addr::from(raw.to_be());
            if ip.is_unspecified() {
                "127.0.0.1".to_string()
            } else {
                ip.to_string()
            }
        } else {
            if addr_hex.len() != 32 {
                continue;
            }
            let mut bytes = [0u8; 16];
            let mut ok = true;
            for i in 0..4 {
                if let Ok(word) = u32::from_str_radix(&addr_hex[i * 8..(i + 1) * 8], 16) {
                    bytes[i * 4..(i + 1) * 4].copy_from_slice(&word.to_ne_bytes());
                } else {
                    ok = false;
                    break;
                }
            }
            if !ok {
                continue;
            }
            let ip = Ipv6Addr::from(bytes);
            if ip.is_unspecified() || ip.is_loopback() {
                "127.0.0.1".to_string()
            } else {
                format!("[{ip}]")
            }
        };

        out.insert(inode, format!("http://{host}:{port}"));
    }
}
