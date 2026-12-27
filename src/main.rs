mod cli;
mod client;
mod compare;
mod discord;
mod discovery;
mod hygiene;
mod models;
mod prompts;
mod stats;
mod suites;
mod tui;
mod update;

use std::sync::Arc;

use anyhow::{Result, bail};
use clap::Parser;
use tokio_util::sync::CancellationToken;

use crate::cli::{Cli, Command, RunConfig, SuiteKind};
use crate::discovery::{DiscoveryOptions, discover_instances, format_gpu_summary};
use crate::suites::{SuiteEvent, mixed, run_all_suites};

#[tokio::main]
async fn main() -> Result<()> {
    let mut cli = Cli::parse();
    if cli.api_key.is_none() {
        cli.api_key = std::env::var("FLARE_API_KEY")
            .ok()
            .or_else(|| std::env::var("OPENAI_API_KEY").ok())
            .filter(|s| !s.is_empty());
    }

    match cli.command.clone() {
        None => tui::run_tui(cli, None).await,
        Some(Command::Tui { baseline }) => tui::run_tui(cli, baseline).await,
        Some(Command::Discover { as_json }) => cmd_discover(&cli, as_json).await,
        Some(Command::Run { suites }) => cmd_run(&cli, suites).await,
        Some(Command::Compare {
            baseline,
            candidate,
            as_json,
        }) => {
            let b = compare::load_report(&baseline)?;
            let c = compare::load_report(&candidate)?;
            let diff = compare::compare_reports(&b, &c);
            if as_json {
                println!("{}", serde_json::to_string_pretty(&diff)?);
            } else {
                print!("{}", compare::format_comparison_table(&diff));
            }
            Ok(())
        }
        Some(Command::GenerateTrace { path, users, turns }) => {
            let events = mixed::generate_mixed_trace(cli.seed, users, turns, cli.max_prefill);
            let sha = mixed::hash_trace(&events);
            mixed::save_trace_jsonl(&path, &events)?;
            println!(
                "Generated {} deterministic mixed-traffic events (seed={}, sha256={}) -> {}",
                events.len(),
                cli.seed,
                &sha[..16],
                path.display()
            );
            Ok(())
        }
        Some(Command::Discord { report, copy }) => {
            let mut loaded = compare::load_report(&report)?;
            loaded.provenance.config.agg_mode = cli.agg_mode;
            let summary = discord::format_from_report(&loaded);
            if copy {
                let backend = discord::copy_to_clipboard(&summary)?;
                eprintln!(
                    "Copied Discord summary ({} chars) to clipboard via {backend}.",
                    summary.chars().count()
                );
            }
            println!("{summary}");
            Ok(())
        }
        Some(Command::Update { force }) => {
            println!("Checking GitHub Releases for Astrolabe updates...");
            match update::perform_self_update(force).await? {
                update::UpdateOutcome::AlreadyUpToDate { current, latest } => {
                    println!("✓ Astrolabe v{current} is already up to date (latest: v{latest}).");
                }
                update::UpdateOutcome::Updated { from, to, exe_path } => {
                    println!(
                        "✓ Updated Astrolabe v{from} -> v{to} ({})",
                        exe_path.display()
                    );
                }
            }
            Ok(())
        }
    }
}

async fn cmd_discover(cli: &Cli, as_json: bool) -> Result<()> {
    let opts = DiscoveryOptions {
        manual_urls: cli.url.clone(),
        api_key: cli.api_key.clone(),
        model_override: cli.model.clone(),
        orbit_config: cli.orbit_config.clone(),
        cluster: cli.cluster.clone(),
        group: cli.group.clone(),
        ssh_host: cli.ssh_host.clone(),
        ssh_user: cli.ssh_user.clone(),
        ssh_telemetry: !cli.no_ssh_telemetry,
        mdns_timeout_ms: 1500,
    };
    let instances = discover_instances(&opts).await;
    if as_json {
        println!("{}", serde_json::to_string_pretty(&instances)?);
        return Ok(());
    }
    if instances.is_empty() {
        println!("No Hyperflare instances discovered (mDNS, local /proc, Orbit, localhost probe).");
        return Ok(());
    }
    for (i, inst) in instances.iter().enumerate() {
        println!(
            "[{}] {}  healthy={}  auth={}  sources={:?}",
            i, inst.base_url, inst.healthy, inst.auth_required, inst.sources
        );
        if let Some(ref m) = inst.model {
            let temp_str = m
                .resolve_temperature(None)
                .discover_label()
                .map(|t| format!("  temp={t}"))
                .unwrap_or_default();
            println!(
                "    model={}  max_len={:?}  chunk={:?}  max_c={:?}  modalities={:?}{temp_str}",
                m.id, m.max_model_len, m.prefill_chunk_size, m.max_concurrency, m.input_modalities
            );
        }
        if let Some(ref mdns) = inst.mdns {
            println!(
                "    mDNS: instance={} product={:?} id={:?} protocols={}",
                mdns.instance_name,
                mdns.product,
                mdns.run_id,
                mdns.protocols.join(",")
            );
        }
        println!("    topology mode: {}", inst.topology.mode);
        for host in &inst.topology.hosts {
            for gpu in &host.gpus {
                println!("      {}", format_gpu_summary(gpu));
            }
        }
    }
    Ok(())
}

async fn cmd_run(cli: &Cli, suites: Vec<SuiteKind>) -> Result<()> {
    let opts = DiscoveryOptions {
        manual_urls: cli.url.clone(),
        api_key: cli.api_key.clone(),
        model_override: cli.model.clone(),
        orbit_config: cli.orbit_config.clone(),
        cluster: cli.cluster.clone(),
        group: cli.group.clone(),
        ssh_host: cli.ssh_host.clone(),
        ssh_user: cli.ssh_user.clone(),
        ssh_telemetry: !cli.no_ssh_telemetry,
        mdns_timeout_ms: 1500,
    };
    let instances = discover_instances(&opts).await;
    let Some(inst) = instances.into_iter().next() else {
        bail!("No reachable Hyperflare instance found. Start Flare or specify --url.");
    };

    let cfg = RunConfig::from_cli(cli, suites);
    let temp_hdr = inst
        .model
        .as_ref()
        .map(|m| m.resolve_temperature(cfg.decode_temperature).header_label())
        .unwrap_or_else(|| {
            cfg.decode_temperature
                .map(|t| format!("T={t:.2}"))
                .unwrap_or_else(|| "T=core default".into())
        });
    println!(
        "✦ Astrolabe v{} | target={} | model={} | profile={:?} | seed={} | maxC={} | c1={} tok | dec={} tok | {}",
        env!("CARGO_PKG_VERSION"),
        inst.base_url,
        inst.model.as_ref().map(|m| m.id.as_str()).unwrap_or("?"),
        cfg.profile,
        cfg.seed,
        cfg.max_concurrency,
        cfg.decode_tokens_for(1),
        cfg.decode_tokens,
        temp_hdr
    );

    let cancel = CancellationToken::new();
    let cancel_ctrlc = cancel.clone();
    tokio::spawn(async move {
        if tokio::signal::ctrl_c().await.is_ok() {
            eprintln!("\n! Ctrl-C received — stopping gracefully and saving partial results...");
            cancel_ctrlc.cancel();
        }
    });

    let emit: Arc<dyn Fn(SuiteEvent) + Send + Sync> = Arc::new(|ev| match ev {
        SuiteEvent::Status(s) => println!("  • {s}"),
        SuiteEvent::Error(e) => eprintln!("  [ERR ] {e}"),
        SuiteEvent::WarmupDone(ms) => println!("  ✓ Warm-up complete ({ms:.1} ms)"),
        SuiteEvent::SmokeCheck(c) => {
            let tag = if c.skipped {
                "SKIP"
            } else if !c.passed {
                "FAIL"
            } else if c.soft_warning {
                "WARN"
            } else {
                "PASS"
            };
            println!(
                "  [{tag:4}] {:<32} {:>7.1} ms  {}",
                c.name, c.latency_ms, c.detail
            );
        }
        SuiteEvent::PrefillPoint(p) => {
            println!(
                "  [PRE ] {:<16} actual={:<6} ttft={:<9} rate={:<12} cold={} needle={}",
                p.label,
                p.actual_prompt_tokens
                    .map(|n| n.to_string())
                    .unwrap_or_else(|| "?".into()),
                p.ttft_ms
                    .map(|v| format!("{v:.1}ms"))
                    .unwrap_or_else(|| "--".into()),
                p.prefill_tok_s
                    .map(|v| format!("{v:.0} tok/s"))
                    .unwrap_or_else(|| "--".into()),
                if p.verified_cold {
                    "YES".to_string()
                } else {
                    format!("HIT({})", p.reused_tokens_delta + p.host_reused_tokens_delta)
                },
                if p.needle_matched { "OK" } else { "MISS" }
            );
        }
        SuiteEvent::PrefixCache(pc) => {
            println!("  [PFX ] {} -> {}", pc.label, pc.detail);
        }
        SuiteEvent::DeepContextPoint(d) => {
            println!(
                "  [DEEP] @{:<6} tok | decode={} | raw={} steps/s | MTP={}",
                d.actual_prompt_tokens.unwrap_or(d.context_tokens_target as u64),
                d.decode_tok_s
                    .map(|v| format!("{v:.1} tok/s"))
                    .unwrap_or_else(|| "--".into()),
                d.verify_steps_per_sec
                    .map(|v| format!("{v:.1}"))
                    .unwrap_or_else(|| "--".into()),
                d.mtp_acceptance_rate
                    .map(|v| format!("{:.1}%", v * 100.0))
                    .unwrap_or_else(|| "--".into()),
            );
        }
        SuiteEvent::DecodeCell(c) => {
            println!(
                "  [DEC ] {:<8} C{:<2} agg={:>6.1} (req={:>5.1}, 3s-pk={:>6}) | ans={:>6} (1s-pk={:>6}, {:>3}%) | raw={:<5} steps/s | MTP={:<4} | ITL p95/max={:.1}/{:.1}ms",
                c.domain.label(),
                c.concurrency,
                c.aggregate_tok_s,
                c.request_decode_tok_s.mean,
                c.peak_3s_agg_tok_s
                    .map(|v| format!("{v:.1}"))
                    .unwrap_or_else(|| "--".into()),
                c.answer_agg_tok_s
                    .map(|v| format!("{v:.1}"))
                    .unwrap_or_else(|| "--".into()),
                c.answer_peak_1s_agg_tok_s
                    .map(|v| format!("{v:.1}"))
                    .unwrap_or_else(|| "--".into()),
                c.answer_share_pct
                    .map(|v| format!("{v:.0}"))
                    .unwrap_or_else(|| "--".into()),
                c.verify_steps_per_sec
                    .map(|v| format!("{v:.1}"))
                    .unwrap_or_else(|| "--".into()),
                c.mtp_acceptance_rate
                    .map(|v| format!("{:.0}%", v * 100.0))
                    .unwrap_or_else(|| "--".into()),
                c.itl_ms.p95,
                c.itl_ms.max
            );
            for err in &c.error_samples {
                println!("         ERR: {err}");
            }
        }
        SuiteEvent::MixedFinished(m) => {
            let req_dec = if m.decode_tok_s.count > 0 {
                format!(", req={:.1}", m.decode_tok_s.mean)
            } else {
                String::new()
            };
            let itl_part = if m.itl_ms.count > 0 {
                format!(
                    "{:.1}/{:.1}/{:.1}/{:.1}ms",
                    m.itl_ms.p50, m.itl_ms.p95, m.itl_ms.p99, m.itl_ms.max
                )
            } else {
                "--".into()
            };
            println!(
                "  [MIX ] C{} ({} events, sha={}): {:.1} agg ({} 1s-pk{req_dec}) tok/s | raw={} ({} pk) steps/s | ITL p50/p95/p99/max={itl_part} | ok={}/{} | peak_pending={}",
                m.concurrency,
                m.trace_events_total,
                &m.trace_sha256[..m.trace_sha256.len().min(10)],
                m.aggregate_tok_s,
                m.peak_1s_agg_tok_s
                    .map(|v| format!("{v:.1}"))
                    .unwrap_or_else(|| "--".into()),
                m.verify_steps_per_sec
                    .map(|v| format!("{v:.1}"))
                    .unwrap_or_else(|| "--".into()),
                m.peak_1s_verify_steps_per_sec
                    .map(|v| format!("{v:.1}"))
                    .unwrap_or_else(|| "--".into()),
                m.requests_ok,
                m.requests_ok + m.requests_failed,
                m.peak_pending
            );
        }
        SuiteEvent::TetrisFinished(t) => {
            println!(
                "  [TETR] {} tok in {:.1}s | dec={} (1s-pk={}) | raw={} steps/s | MTP={} | finish={} | HTML={} Canvas={} Audio={} | {}",
                t.completion_tokens,
                t.wall_s,
                t.decode_tok_s
                    .map(|v| format!("{v:.1} t/s"))
                    .unwrap_or_else(|| "--".into()),
                t.answer_peak_1s_tok_s
                    .or(t.peak_1s_tok_s)
                    .map(|v| format!("{v:.1}"))
                    .unwrap_or_else(|| "--".into()),
                t.verify_steps_per_sec
                    .map(|v| format!("{v:.1}"))
                    .unwrap_or_else(|| "--".into()),
                t.mtp_acceptance_rate
                    .map(|v| format!("{:.0}%", v * 100.0))
                    .unwrap_or_else(|| "--".into()),
                t.finish_reason.as_deref().unwrap_or("?"),
                if t.has_html_doc { "OK" } else { "NO" },
                if t.has_canvas_or_svg { "OK" } else { "NO" },
                if t.has_web_audio { "OK" } else { "NO" },
                t.saved_html_path.as_deref().unwrap_or("(not saved)"),
            );
        }
        SuiteEvent::EvalFinished(e) => {
            let labels: Vec<String> = e
                .label_counts
                .iter()
                .map(|(k, v)| format!("{}={v}", k.to_uppercase()))
                .collect();
            let ci = e
                .wilson_ci_95
                .map(|(lo, hi)| format!(" [95% CI {lo:.1}–{hi:.1}%]"))
                .unwrap_or_default();
            println!(
                "  [EVAL] {:<14} {}/{} ({:.1}%){ci} | C{} | tok p50/p95={:.0}/{:.0} | {:.1} agg tok/s | {}",
                e.profile_id,
                e.correct_count,
                e.completed_runs,
                e.pass_rate_pct,
                e.concurrency,
                e.completion_tokens.p50,
                e.completion_tokens.p95,
                e.aggregate_tok_s,
                labels.join(" ")
            );
            for err in &e.error_samples {
                println!("         ERR: {err}");
            }
        }
        SuiteEvent::ToolEvalFinished(te) => {
            if te.ok {
                println!(
                    "  [TOOL] tool-eval-bench: {}/100 {} | pass={}/{} partial={} fail={} | deploy={} resp={} | {:.1}s",
                    te.final_score
                        .map(|v| format!("{v:.0}"))
                        .unwrap_or_else(|| "--".into()),
                    te.rating.as_deref().unwrap_or(""),
                    te.pass_count,
                    te.graded_count,
                    te.partial_count,
                    te.fail_count,
                    te.deployability
                        .map(|v| format!("{v:.0}"))
                        .unwrap_or_else(|| "--".into()),
                    te.responsiveness
                        .map(|v| format!("{v:.0}"))
                        .unwrap_or_else(|| "--".into()),
                    te.wall_s
                );
                if !te.safety_warnings.is_empty() {
                    println!("         Safety warnings ({}):", te.safety_warnings.len());
                    for w in te.safety_warnings.iter().take(5) {
                        println!("           ! {w}");
                    }
                }
                if let Some(ref dir) = te.artifacts_dir {
                    println!("         Artifacts: {dir}");
                }
            } else {
                eprintln!(
                    "  [TOOL] tool-eval-bench FAILED: {}",
                    te.error.as_deref().unwrap_or("unknown error")
                );
            }
        }
        SuiteEvent::SpeedBenchQualitativeCell(c) => {
            println!(
                "  [SPDQ] {:<14} C{:<2} {}/{} ok | τ={:<5} | MTP={:<4} | dec={:>5.1} t/s | raw={:<5} stp/s | ITL p95={:.1}ms",
                c.category,
                c.concurrency,
                c.prompts_ok,
                c.prompts_total,
                c.mean_acceptance_len
                    .map(|v| format!("{v:.2}"))
                    .unwrap_or_else(|| "--".into()),
                c.mtp_acceptance_rate
                    .map(|v| format!("{:.0}%", v * 100.0))
                    .unwrap_or_else(|| "--".into()),
                c.request_decode_tok_s.mean,
                c.verify_steps_per_sec
                    .map(|v| format!("{v:.1}"))
                    .unwrap_or_else(|| "--".into()),
                c.itl_ms.p95
            );
            for err in &c.error_samples {
                println!("         ERR: {err}");
            }
        }
        SuiteEvent::SpeedBenchThroughputCell(c) => {
            println!(
                "  [SPDT] {:<4} {:<12} C{:<2} agg={:>6.1} (req={:>5.1}) | τ={:<5} | MTP={:<4} | raw={:<5} stp/s | TTFT p50={:.0}ms | ITL p95={:.1}ms",
                c.isl_label,
                c.entropy_tier,
                c.concurrency,
                c.aggregate_tok_s,
                c.request_decode_tok_s.mean,
                c.mean_acceptance_len
                    .map(|v| format!("{v:.2}"))
                    .unwrap_or_else(|| "--".into()),
                c.mtp_acceptance_rate
                    .map(|v| format!("{:.0}%", v * 100.0))
                    .unwrap_or_else(|| "--".into()),
                c.verify_steps_per_sec
                    .map(|v| format!("{v:.1}"))
                    .unwrap_or_else(|| "--".into()),
                c.ttft_ms.p50,
                c.itl_ms.p95
            );
        }
        SuiteEvent::SpeedBenchFinished(sb) => {
            if sb.ok {
                println!(
                    "  [SPDB] SPEED-Bench complete in {:.1}s | qual={} domains (macro τ={}, MTP={}, dec={}) | tp={} cells{}",
                    sb.wall_s,
                    sb.qualitative.len(),
                    sb.macro_acceptance_len
                        .map(|v| format!("{v:.2}"))
                        .unwrap_or_else(|| "--".into()),
                    sb.macro_mtp_acceptance_rate
                        .map(|v| format!("{:.1}%", v * 100.0))
                        .unwrap_or_else(|| "--".into()),
                    sb.macro_decode_tok_s
                        .map(|v| format!("{v:.1} t/s"))
                        .unwrap_or_else(|| "--".into()),
                    sb.throughput.len(),
                    if sb.skipped_placeholder_count > 0 {
                        format!(" | skipped_gated={}", sb.skipped_placeholder_count)
                    } else {
                        String::new()
                    }
                );
            } else {
                eprintln!(
                    "  [SPDB] SPEED-Bench FAILED: {}",
                    sb.error.as_deref().unwrap_or("unknown error")
                );
            }
        }
        SuiteEvent::LiveTick(_) | SuiteEvent::TopologySample(_) | SuiteEvent::Finished(_) => {}
    });

    let report = run_all_suites(
        &inst,
        cli.api_key.clone(),
        &cfg,
        cli.orbit_config.as_deref(),
        cli.cluster.clone(),
        cli.group.clone(),
        cancel,
        emit,
    )
    .await;

    if report.telemetry.any_throttled {
        println!(
            "\n! WARNING: GPU throttling detected during run: {}",
            report.telemetry.throttle_events.join(", ")
        );
    }
    if let Some(ref p) = cfg.json_out {
        println!("\nSaved JSON report -> {}", p.display());
    }
    Ok(())
}

#[cfg(test)]
mod integration_tests {
    use super::*;
    use axum::extract::State;
    use axum::response::IntoResponse;
    use axum::routing::{get, post};
    use axum::{Json, Router};
    use serde_json::{Value, json};
    use std::sync::atomic::{AtomicU64, Ordering};

    #[derive(Default)]
    struct MockState {
        verify_steps: AtomicU64,
        generated_tokens: AtomicU64,
        accepted_drafts: AtomicU64,
        verification_drafts: AtomicU64,
        prefill_tokens: AtomicU64,
        reused_tokens: AtomicU64,
        completed: AtomicU64,
    }

    async fn spawn_mock_helios() -> String {
        let state = Arc::new(MockState::default());

        let app = Router::new()
            .route("/health", get(|| async { Json(json!({"status": "ok"})) }))
            .route(
                "/metrics",
                get(|State(s): State<Arc<MockState>>| async move {
                    Json(json!({
                        "prefill_tokens": s.prefill_tokens.load(Ordering::Relaxed),
                        "generated_tokens": s.generated_tokens.load(Ordering::Relaxed),
                        "draft_steps": s.verify_steps.load(Ordering::Relaxed) * 3,
                        "verify_steps": s.verify_steps.load(Ordering::Relaxed),
                        "verification_drafts": s.verification_drafts.load(Ordering::Relaxed),
                        "verification_rounds": s.verify_steps.load(Ordering::Relaxed),
                        "accepted_drafts": s.accepted_drafts.load(Ordering::Relaxed),
                        "draft_rounds": s.verify_steps.load(Ordering::Relaxed),
                        "active": 0,
                        "pending": 0,
                        "completed": s.completed.load(Ordering::Relaxed),
                        "failed": 0,
                        "reused_tokens": s.reused_tokens.load(Ordering::Relaxed),
                        "cached_pages": 4,
                        "free_pages": 124,
                        "total_pages": 128,
                        "page_tokens": 64,
                        "host_hits": 0,
                        "host_reused_tokens": 0,
                        "decode_weight_bytes": 14_000_000_000u64,
                        "learned_drafter": true
                    }))
                }),
            )
            .route(
                "/v1/models",
                get(|| async {
                    Json(json!({
                        "object": "list",
                        "data": [{
                            "id": "mock-flare-model",
                            "object": "model",
                            "max_model_len": 8192,
                            "permission": [{"allow_logprobs": true}],
                            "flare": {
                                "max_top_logprobs": 5,
                                "max_concurrency": 16,
                                "prefill_chunk_size": 1024,
                                "input_modalities": ["text"]
                            }
                        }]
                    }))
                }),
            )
            .route(
                "/v1/messages/count_tokens",
                post(|Json(body): Json<Value>| async move {
                    let chars: usize = body["messages"]
                        .as_array()
                        .into_iter()
                        .flatten()
                        .filter_map(|m| m["content"].as_str())
                        .map(|s| s.len())
                        .sum();
                    Json(json!({"input_tokens": (chars / 4).max(1)}))
                }),
            )
            .route(
                "/v1/chat/completions",
                post(
                    |State(s): State<Arc<MockState>>, Json(body): Json<Value>| async move {
                        let stream = body["stream"].as_bool().unwrap_or(false);
                        let has_tools = body.get("tools").is_some();
                        let has_schema = body.get("response_format").is_some();
                        let prompt_text = body["messages"]
                            .as_array()
                            .into_iter()
                            .flatten()
                            .filter_map(|m| m["content"].as_str())
                            .collect::<Vec<_>>()
                            .join(" ");
                        let pt = (prompt_text.len() / 4).max(8) as u64;
                        s.prefill_tokens.fetch_add(pt, Ordering::Relaxed);
                        s.verify_steps.fetch_add(10, Ordering::Relaxed);
                        s.verification_drafts.fetch_add(30, Ordering::Relaxed);
                        s.accepted_drafts.fetch_add(21, Ordering::Relaxed);
                        s.generated_tokens.fetch_add(31, Ordering::Relaxed);
                        s.completed.fetch_add(1, Ordering::Relaxed);

                        let needle = prompt_text
                            .find("ASTRO-")
                            .and_then(|i| prompt_text.get(i..i + 12))
                            .unwrap_or("ASTROLABE");

                        let reply = if has_schema {
                            r#"{"star":"Sirius","spectral_class":"A1V","distance_ly":8.6}"#.to_string()
                        } else if body.get("stop").is_some() {
                            "1, 2, 3, 4, ".to_string()
                        } else {
                            format!("Calibration response referencing {needle} cleanly.")
                        };

                        if !stream {
                            let msg = if has_tools && !prompt_text.contains("temp_c") {
                                json!({
                                    "role": "assistant",
                                    "content": null,
                                    "tool_calls": [{
                                        "id": "call_1",
                                        "type": "function",
                                        "function": {
                                            "name": "get_observatory_telemetry",
                                            "arguments": "{\"site\":\"Mauna Kea\",\"unit\":\"celsius\"}"
                                        }
                                    }]
                                })
                            } else {
                                json!({"role": "assistant", "content": reply})
                            };
                            return Json(json!({
                                "id": "chatcmpl-mock",
                                "choices": [{
                                    "index": 0,
                                    "message": msg,
                                    "finish_reason": "stop",
                                    "logprobs": {"content": [{"token": "Cal", "logprob": -0.05}]}
                                }],
                                "usage": {"prompt_tokens": pt, "completion_tokens": 31}
                            }))
                            .into_response();
                        }

                        let sse = format!(
                            "data: {}\n\ndata: {}\n\ndata: {}\n\ndata: [DONE]\n\n",
                            json!({"id":"chatcmpl-mock","choices":[{"delta":{"reasoning_content":"checking..."},"finish_reason":null}]}),
                            json!({"id":"chatcmpl-mock","choices":[{"delta":{"content":reply},"finish_reason":"stop"}]}),
                            json!({"id":"chatcmpl-mock","choices":[],"usage":{"prompt_tokens":pt,"completion_tokens":31}})
                        );
                        ([("content-type", "text/event-stream")], sse).into_response()
                    },
                ),
            )
            .route(
                "/v1/completions",
                post(|Json(body): Json<Value>| async move {
                    let stream = body["stream"].as_bool().unwrap_or(false);
                    if !stream {
                        return Json(json!({
                            "id": "cmpl-mock",
                            "choices": [{"text": " Paris.", "finish_reason": "stop"}],
                            "usage": {"prompt_tokens": 6, "completion_tokens": 2}
                        }))
                        .into_response();
                    }
                    let sse = format!(
                        "data: {}\n\ndata: {}\n\ndata: [DONE]\n\n",
                        json!({"id":"cmpl-mock","choices":[{"text":" Paris.","finish_reason":"stop"}]}),
                        json!({"id":"cmpl-mock","choices":[],"usage":{"prompt_tokens":6,"completion_tokens":2}})
                    );
                    ([("content-type", "text/event-stream")], sse).into_response()
                }),
            )
            .route(
                "/v1/messages",
                post(|Json(body): Json<Value>| async move {
                    let stream = body["stream"].as_bool().unwrap_or(false);
                    let has_tools = body.get("tools").is_some();
                    if !stream {
                        let content = if has_tools {
                            json!([{"type":"tool_use","id":"tu_1","name":"get_observatory_telemetry","input":{"site":"Paranal"}}])
                        } else {
                            json!([{"type":"text","text":"Hello from Flare!"}])
                        };
                        return Json(json!({
                            "id": "msg_mock",
                            "content": content,
                            "stop_reason": "end_turn",
                            "usage": {"input_tokens": 12, "output_tokens": 6}
                        }))
                        .into_response();
                    }
                    let sse = format!(
                        "event: message_start\ndata: {}\n\nevent: content_block_delta\ndata: {}\n\nevent: message_delta\ndata: {}\n\n",
                        json!({"type":"message_start","message":{"id":"msg_mock","usage":{"input_tokens":12}}}),
                        json!({"type":"content_block_delta","delta":{"type":"text_delta","text":"Hello from Flare!"}}),
                        json!({"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":6}})
                    );
                    ([("content-type", "text/event-stream")], sse).into_response()
                }),
            )
            .route(
                "/v1/responses",
                post(|| async {
                    let sse = format!(
                        "data: {}\n\ndata: {}\n\n",
                        json!({"type":"response.output_text.delta","delta":"Betelgeuse"}),
                        json!({"type":"response.completed","response":{"id":"resp_mock","status":"completed","usage":{"input_tokens":8,"output_tokens":3}}})
                    );
                    ([("content-type", "text/event-stream")], sse).into_response()
                }),
            )
            .with_state(state);

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        format!("http://{addr}")
    }

    #[tokio::test]
    async fn full_end_to_end_pipeline_against_mock_helios() {
        let base_url = spawn_mock_helios().await;
        let opts = DiscoveryOptions {
            manual_urls: vec![base_url.clone()],
            mdns_timeout_ms: 50,
            ..Default::default()
        };
        let discovered = discover_instances(&opts).await;
        let matches: Vec<_> = discovered
            .iter()
            .filter(|i| i.base_url == base_url)
            .collect();
        assert_eq!(matches.len(), 1, "mock helios server should be discovered once");
        let inst = matches[0];
        assert!(inst.healthy);
        assert_eq!(inst.model.as_ref().unwrap().id, "mock-flare-model");

        let tmp = tempfile::tempdir().unwrap();
        let json_out = tmp.path().join("report.json");
        let trace_path = tmp.path().join("trace.jsonl");

        let cfg = RunConfig {
            seed: 42,
            profile: crate::cli::Profile::Quick,
            max_concurrency: 2,
            concurrency_levels: vec![1, 2],
            max_prefill_tokens: 2048,
            decode_tokens: 64,
            c1_decode_tokens: 64,
            decode_temperature: None,
            no_thinking: false,
            thinking_budget: None,
            agg_mode: crate::cli::AggMode::Overlap,
            suites: vec![
                SuiteKind::Smoke,
                SuiteKind::Prefill,
                SuiteKind::Decode,
                SuiteKind::Mixed,
            ],
            save_trace: Some(trace_path.clone()),
            replay_trace: None,
            json_out: Some(json_out.clone()),
            eval: Default::default(),
        };

        let report = run_all_suites(
            inst,
            None,
            &cfg,
            None,
            None,
            None,
            CancellationToken::new(),
            Arc::new(|_| {}),
        )
        .await;

        let smoke = report.smoke.as_ref().unwrap();
        assert!(smoke.checks.iter().all(|c| c.passed));

        let prefill = report.prefill.as_ref().unwrap();
        assert!(!prefill.points.is_empty());
        assert!(prefill.points.iter().all(|p| p.ok && p.verified_cold && p.needle_matched));

        let decode = report.decode.as_ref().unwrap();
        assert_eq!(decode.cells.len(), 8); // 4 domains x 2 concurrency levels
        assert!(decode.cells.iter().all(|c| c.verify_steps_per_sec.is_some()));

        let mixed_res = report.mixed.as_ref().unwrap();
        assert_eq!(mixed_res.requests_failed, 0);
        assert!(trace_path.is_file());
        assert!(json_out.is_file());

        // Verify replay trace + compare self-diff
        let loaded = compare::load_report(&json_out).unwrap();
        let diff = compare::compare_reports(&loaded, &report);
        assert!(diff.warnings.is_empty());
        assert!(!diff.diffs.is_empty());

        // Verify opt-in NVIDIA SPEED-Bench Qualitative end-to-end against mock Helios
        let sb_jsonl = tmp.path().join("qualitative.jsonl");
        std::fs::write(
            &sb_jsonl,
            concat!(
                r#"{"question_id":"q1","category":"coding","turns":["Write a binary search in Rust.","Now add unit tests."]}"#,
                "\n",
                r#"{"question_id":"q2","category":"writing","turns":["Write a haiku about observatories."]}"#,
                "\n"
            ),
        )
        .unwrap();
        let mut sb_cfg = cfg.clone();
        sb_cfg.suites = vec![SuiteKind::SpeedBench];
        sb_cfg.json_out = None;
        sb_cfg.eval.speed_bench.data_path = Some(sb_jsonl);
        sb_cfg.eval.speed_bench.max_tokens = Some(32);

        let sb_report = run_all_suites(
            inst,
            None,
            &sb_cfg,
            None,
            None,
            None,
            CancellationToken::new(),
            Arc::new(|_| {}),
        )
        .await;
        let sb = sb_report.speed_bench.as_ref().unwrap();
        assert!(sb.ok);
        assert_eq!(sb.qualitative.len(), 2);
        assert_eq!(sb.qualitative[0].category, "coding");
        assert_eq!(sb.qualitative[0].turns_completed, 2);
        assert_eq!(sb.qualitative[1].category, "writing");
        assert!(sb.macro_acceptance_len.is_some());
    }
}
