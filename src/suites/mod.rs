pub mod decode;
pub mod evals;
pub mod mixed;
pub mod prefill;
pub mod smoke;
pub mod speed_bench;
pub mod speed_bench_data;
pub mod tetris;
pub mod tool_eval;

use std::collections::VecDeque;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use chrono::Utc;
use rand::Rng;
use tokio_util::sync::CancellationToken;

use crate::cli::{RunConfig, SuiteKind};
use crate::client::{ChatRequest, FlareClient, LiveCounters};
use crate::discovery::{TelemetrySampler, read_hostname};
use crate::models::{
    AstrolabeReport, CORPUS_VERSION, ClusterTopology, DecodeCellResult, DeepContextDecodePoint,
    DiscoveredInstance, EvalProfileResult, HeliosMetrics, LiveSnapshot, MixedSuiteResult,
    ModelInfo, PrefillPointResult, PrefixCacheCheckResult, Provenance, REPORT_SCHEMA_VERSION,
    SmokeCheckResult, SpeedBenchCategoryCell, SpeedBenchResult, SpeedBenchThroughputCell,
    TetrisSuiteResult, ToolEvalResult,
};

#[derive(Clone, Debug)]
pub enum SuiteEvent {
    Status(String),
    Error(String),
    WarmupDone(f64),
    LiveTick(LiveSnapshot),
    SmokeCheck(SmokeCheckResult),
    PrefillPoint(PrefillPointResult),
    PrefixCache(PrefixCacheCheckResult),
    DeepContextPoint(DeepContextDecodePoint),
    DecodeCell(DecodeCellResult),
    MixedFinished(MixedSuiteResult),
    TetrisFinished(Box<TetrisSuiteResult>),
    EvalFinished(Box<EvalProfileResult>),
    ToolEvalFinished(Box<ToolEvalResult>),
    SpeedBenchQualitativeCell(SpeedBenchCategoryCell),
    SpeedBenchThroughputCell(SpeedBenchThroughputCell),
    SpeedBenchFinished(Box<SpeedBenchResult>),
    TopologySample(ClusterTopology),
    Finished(Box<AstrolabeReport>),
}

/// Executes the configured suites with explicit warm-up, 250ms live streaming meter,
/// background hardware telemetry (Orbit multi-host or local NVML), and clean partial-save cancellation.
#[allow(clippy::too_many_arguments)]
pub async fn run_all_suites(
    instance: &DiscoveredInstance,
    api_key: Option<String>,
    config: &RunConfig,
    orbit_config: Option<&Path>,
    cluster: Option<String>,
    group: Option<String>,
    cancel: CancellationToken,
    emit: Arc<dyn Fn(SuiteEvent) + Send + Sync>,
) -> AstrolabeReport {
    let started_at = Utc::now();
    // Fresh per-execution OS-random nonce guarantees zero cross-run GPU or Selene host
    // prefix-cache hits even when re-running with the exact same `--seed` against the same server.
    let run_nonce: u64 = rand::thread_rng().r#gen();
    let live_counters = Arc::new(LiveCounters::default());
    let client = FlareClient::new(&instance.base_url, api_key.clone())
        .expect("discovered base_url must construct reqwest client")
        .with_live_counters(Arc::clone(&live_counters));
    let model = instance.model.clone().unwrap_or_else(|| ModelInfo {
        id: "default".into(),
        ..Default::default()
    });

    // Surface effective sampling temperature & any Helios fixed/clamped range right at run start.
    let eff_temp = model.resolve_temperature(config.decode_temperature);
    if eff_temp.clamped {
        emit(SuiteEvent::Status(format!(
            "Sampling note: {} (Helios enforces model-card sampling range).",
            eff_temp.header_label()
        )));
    } else if eff_temp.fixed_default {
        emit(SuiteEvent::Status(format!(
            "Sampling: {} (model-card reference).",
            eff_temp.header_label()
        )));
    }

    // Start background hardware telemetry sampler (Orbit multi-host or local NVML).
    let emit_topo = Arc::clone(&emit);
    let sampler = TelemetrySampler::start(
        instance,
        orbit_config,
        cluster,
        group,
        Some(Arc::new(move |topo| {
            emit_topo(SuiteEvent::TopologySample(topo));
        })),
    );

    // Start 250ms real-time streaming meter (client SSE counters + Helios /metrics rolling 1s window).
    let live_cancel = CancellationToken::new();
    let live_handle = {
        let lc = Arc::clone(&live_counters);
        let c_poll = client.clone();
        let emit_live = Arc::clone(&emit);
        let pc = live_cancel.clone();
        tokio::spawn(async move {
            let mut ticker = tokio::time::interval(Duration::from_millis(250));
            let mut client_ring: VecDeque<(Instant, u64, u64)> = VecDeque::new();
            let mut metrics_ring: VecDeque<(Instant, HeliosMetrics)> = VecDeque::new();
            let mut tick_idx: u64 = 0;

            loop {
                tokio::select! {
                    _ = pc.cancelled() => break,
                    _ = ticker.tick() => {
                        let now = Instant::now();
                        tick_idx += 1;

                        let tot_c = lc.total_chunks.load(Ordering::Relaxed);
                        let ans_c = lc.answer_chunks.load(Ordering::Relaxed);
                        client_ring.push_back((now, tot_c, ans_c));
                        while client_ring.len() > 8
                            && client_ring.front().is_some_and(|(t, _, _)| now.duration_since(*t) > Duration::from_millis(1250))
                        {
                            client_ring.pop_front();
                        }

                        // Poll Helios /metrics every 500ms (every 2nd tick)
                        if tick_idx % 2 == 1
                            && let Ok(m) = c_poll.fetch_metrics().await
                        {
                            metrics_ring.push_back((now, m));
                            while metrics_ring.len() > 6
                                && metrics_ring.front().is_some_and(|(t, _)| now.duration_since(*t) > Duration::from_millis(1600))
                            {
                                metrics_ring.pop_front();
                            }
                        }

                        let (client_tok_s, client_ans_tok_s) = match (client_ring.front(), client_ring.back()) {
                            (Some((t0, c0, a0)), Some((t1, c1, a1))) => {
                                let dt = t1.duration_since(*t0).as_secs_f64();
                                if dt >= 0.2 {
                                    (
                                        c1.saturating_sub(*c0) as f64 / dt,
                                        a1.saturating_sub(*a0) as f64 / dt,
                                    )
                                } else {
                                    (0.0, 0.0)
                                }
                            }
                            _ => (0.0, 0.0),
                        };

                        let mut live_steps_s = 0.0;
                        let mut live_prefill_tok_s = 0.0;
                        let mut server_tok_s = 0.0;
                        let mut live_mtp_pct = None;
                        let mut live_tok_per_step = None;
                        let mut server_active = 0;
                        let mut server_pending = 0;
                        let mut kv_used_pct = None;

                        if let Some((_, latest)) = metrics_ring.back() {
                            server_active = latest.active;
                            server_pending = latest.pending;
                            if latest.total_pages > 0 {
                                let used = latest.total_pages.saturating_sub(latest.free_pages);
                                kv_used_pct = Some((used as f64 / latest.total_pages as f64) * 100.0);
                            }
                        }
                        if let (Some((t0, m0)), Some((t1, m1))) = (metrics_ring.front(), metrics_ring.back()) {
                            let dt = t1.duration_since(*t0).as_secs_f64();
                            if dt >= 0.4 {
                                let d_steps = m1.verify_steps.saturating_sub(m0.verify_steps);
                                let d_gen = m1.generated_tokens.saturating_sub(m0.generated_tokens);
                                let d_pre = m1.prefill_tokens.saturating_sub(m0.prefill_tokens);
                                let d_vd = m1.verification_drafts.saturating_sub(m0.verification_drafts);
                                let d_ad = m1.accepted_drafts.saturating_sub(m0.accepted_drafts);
                                live_steps_s = d_steps as f64 / dt;
                                server_tok_s = d_gen as f64 / dt;
                                live_prefill_tok_s = d_pre as f64 / dt;
                                if d_vd > 0 {
                                    live_mtp_pct = Some((d_ad as f64 / d_vd as f64) * 100.0);
                                }
                                if d_steps > 0 {
                                    live_tok_per_step = Some(d_gen as f64 / d_steps as f64);
                                }
                            }
                        }

                        // Prefer live client SSE rate when streaming (instantaneous 250ms response),
                        // blending cleanly with server rate when chunks are batched.
                        let live_tok_s = if client_tok_s > 0.0 {
                            client_tok_s.max(server_tok_s * 0.9)
                        } else {
                            server_tok_s
                        };

                        emit_live(SuiteEvent::LiveTick(LiveSnapshot {
                            live_tok_s,
                            live_answer_tok_s: client_ans_tok_s,
                            live_prefill_tok_s,
                            live_steps_s,
                            live_mtp_pct,
                            live_tok_per_step,
                            active_requests: lc.active_requests.load(Ordering::Relaxed),
                            server_active,
                            server_pending,
                            kv_used_pct,
                            cell_reasoning_tokens: lc.cell_reasoning.load(Ordering::Relaxed),
                            cell_answer_tokens: lc.cell_answer.load(Ordering::Relaxed),
                            cell_target_tokens: lc.cell_target_tokens.load(Ordering::Relaxed),
                        }));
                    }
                }
            }
        })
    };

    // Explicit discarded warm-up phase (GPU P-state ramp, allocator stabilization, & thinking-model probe).
    emit(SuiteEvent::Status("Running warm-up & reasoning capability probe...".into()));
    let mut effective_thinking_budget = match config.thinking_budget {
        Some(0) => None, // explicit 0 = uncapped thinking
        other => other,
    };
    let warmup_ms = if !cancel.is_cancelled() {
        let t0 = Instant::now();
        let mut req = ChatRequest::simple(&model.id, "Warm up: reply OK.", 32);
        req.stream = true;
        let obs = client.chat_completions(&req, Some(&cancel)).await;
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        emit(SuiteEvent::WarmupDone(ms));

        // Auto-detect thinking models and cap reasoning at 64 tokens by default so decode suites
        // measure actual Prose/STEM/Business/Coding content rather than 100% <think> monologues.
        if config.suites.contains(&SuiteKind::Decode)
            && config.thinking_budget.is_none()
            && !config.no_thinking
            && obs.reasoning_tokens_est > 0
        {
            let mut probe = ChatRequest::simple(&model.id, "Reply OK.", 48);
            probe.stream = false;
            let mut extra = serde_json::Map::new();
            model.apply_thinking_controls(&mut extra, false, Some(32));
            if !extra.is_empty() {
                probe.extra = Some(extra);
            }
            let probe_obs = client.chat_completions(&probe, Some(&cancel)).await;
            if probe_obs.ok {
                effective_thinking_budget = Some(64);
                emit(SuiteEvent::Status(
                    "Thinking model detected — auto-capping reasoning at 64 tok (use --thinking-budget 0 for uncapped)."
                        .into(),
                ));
            }
        }
        Some(ms)
    } else {
        None
    };

    let smoke_res = if config.suites.contains(&SuiteKind::Smoke) && !cancel.is_cancelled() {
        emit(SuiteEvent::Status("Running smoke suite...".into()));
        Some(smoke::run_smoke_suite(&client, &model, config.seed, &cancel, emit.as_ref()).await)
    } else {
        None
    };

    let prefill_res = if config.suites.contains(&SuiteKind::Prefill) && !cancel.is_cancelled() {
        emit(SuiteEvent::Status("Running cold-prefill & deep-context suite...".into()));
        Some(
            prefill::run_prefill_suite(
                &client,
                &model,
                instance.initial_metrics.as_ref(),
                config.seed,
                run_nonce,
                config.profile,
                config.max_prefill_tokens,
                &cancel,
                emit.as_ref(),
            )
            .await,
        )
    } else {
        None
    };

    let decode_res = if config.suites.contains(&SuiteKind::Decode) && !cancel.is_cancelled() {
        emit(SuiteEvent::Status("Running 4-domain decode sweep...".into()));
        // Clamp concurrency sweep to server's max_concurrency if advertised.
        let levels: Vec<usize> = match model.max_concurrency {
            Some(cap) if cap > 0 => {
                let mut v: Vec<usize> = config
                    .concurrency_levels
                    .iter()
                    .copied()
                    .filter(|&c| c <= cap)
                    .collect();
                if v.is_empty() {
                    v.push(1);
                }
                v
            }
            _ => config.concurrency_levels.clone(),
        };
        Some(
            decode::run_decode_suite(
                &client,
                &model,
                config.seed,
                run_nonce,
                &levels,
                decode::DecodeOptions {
                    c1_decode_tokens: config.decode_tokens_for(1),
                    batched_decode_tokens: config.decode_tokens,
                    temperature: config.decode_temperature,
                    no_thinking: config.no_thinking,
                    thinking_budget: effective_thinking_budget,
                    agg_mode: config.agg_mode,
                },
                &cancel,
                emit.as_ref(),
            )
            .await,
        )
    } else {
        None
    };

    let mixed_res = if config.suites.contains(&SuiteKind::Mixed) && !cancel.is_cancelled() {
        let mixed_c = model
            .max_concurrency
            .map(|cap| config.max_concurrency.min(cap).max(1))
            .unwrap_or(config.max_concurrency);
        Some(
            mixed::run_mixed_suite(
                &client,
                &model,
                config.seed,
                run_nonce,
                config.profile,
                mixed_c,
                config.save_trace.as_deref(),
                config.replay_trace.as_deref(),
                &cancel,
                emit.as_ref(),
            )
            .await,
        )
    } else {
        None
    };

    let tetris_res = if config.suites.contains(&SuiteKind::Tetris) && !cancel.is_cancelled() {
        Some(
            tetris::run_tetris_suite(
                &client,
                &model,
                config.seed,
                run_nonce,
                tetris::TetrisOptions {
                    temperature: config.decode_temperature,
                    no_thinking: config.no_thinking,
                    explicit_thinking_budget: config.thinking_budget.filter(|&b| b > 0),
                },
                &cancel,
                emit.as_ref(),
            )
            .await,
        )
    } else {
        None
    };

    // Opt-in reasoning & consistency eval profiles (never part of default `All`)
    let mut eval_results = Vec::new();
    for &suite in &config.suites {
        if cancel.is_cancelled() {
            break;
        }
        if let Some(eval_kind) = evals::EvalProfileKind::from_suite_kind(suite) {
            let res = evals::run_eval_profile(
                &client,
                &model,
                eval_kind,
                evals::EvalRunOptions {
                    runs_override: config.eval.runs,
                    concurrency_override: config.eval.concurrency,
                    max_tokens_override: config.eval.max_tokens,
                    temperature: config.decode_temperature,
                    no_thinking: config.no_thinking,
                    explicit_thinking_budget: config.thinking_budget.filter(|&b| b > 0),
                    base_seed: config.seed,
                },
                &cancel,
                emit.as_ref(),
            )
            .await;
            eval_results.push(res);
        }
    }

    // Opt-in external `tool-eval-bench` runner (never part of default `All`)
    let tool_eval_res = if config.suites.contains(&SuiteKind::ToolEval) && !cancel.is_cancelled() {
        Some(
            tool_eval::run_tool_eval_suite(
                &instance.base_url,
                &model,
                api_key.as_deref(),
                config.seed,
                &config.eval,
                config.json_out.as_deref(),
                &cancel,
                emit.as_ref(),
            )
            .await,
        )
    } else {
        None
    };

    // Opt-in NVIDIA SPEED-Bench (Qualitative and/or Throughput tracks; never part of default `All`)
    let run_sb_qual = config.suites.contains(&SuiteKind::SpeedBench);
    let run_sb_tp = config.suites.contains(&SuiteKind::SpeedBenchThroughput);
    let speed_bench_res = if (run_sb_qual || run_sb_tp) && !cancel.is_cancelled() {
        Some(
            speed_bench::run_speed_bench_suite(
                &client,
                &model,
                speed_bench::SpeedBenchRunConfig {
                    run_qualitative: run_sb_qual,
                    run_throughput: run_sb_tp,
                    profile: config.profile,
                    seed: config.seed,
                    concurrency_levels: config.concurrency_levels.clone(),
                    temperature: config.decode_temperature,
                    no_thinking: config.no_thinking,
                    explicit_thinking_budget: config.thinking_budget.filter(|&b| b > 0),
                    opts: config.eval.speed_bench.clone(),
                },
                &cancel,
                emit.as_ref(),
            )
            .await,
        )
    } else {
        None
    };

    live_cancel.cancel();
    let _ = live_handle.await;
    let telemetry = sampler.stop_and_summarize().await;
    let report = AstrolabeReport {
        provenance: Provenance {
            schema_version: REPORT_SCHEMA_VERSION,
            astrolabe_version: env!("CARGO_PKG_VERSION").to_string(),
            corpus_version: CORPUS_VERSION.to_string(),
            run_nonce,
            started_at,
            finished_at: Some(Utc::now()),
            client_hostname: read_hostname(),
            target_url: instance.base_url.clone(),
            discovery_sources: instance.sources.clone(),
            mdns_run_id: instance.mdns.as_ref().and_then(|m| m.run_id.clone()),
            model: Some(model),
            topology: instance.topology.clone(),
            config: config.clone(),
            cancelled_early: cancel.is_cancelled(),
        },
        warmup_ms,
        smoke: smoke_res,
        prefill: prefill_res,
        decode: decode_res,
        mixed: mixed_res,
        tetris: tetris_res,
        evals: eval_results,
        tool_eval: tool_eval_res,
        speed_bench: speed_bench_res,
        telemetry,
    };

    if let Some(ref out_path) = config.json_out {
        if let Some(parent) = out_path.parent()
            && !parent.as_os_str().is_empty()
        {
            let _ = std::fs::create_dir_all(parent);
        }
        if let Ok(pretty) = serde_json::to_string_pretty(&report) {
            let _ = std::fs::write(out_path, pretty);
        }
    }

    emit(SuiteEvent::Finished(Box::new(report.clone())));
    report
}
