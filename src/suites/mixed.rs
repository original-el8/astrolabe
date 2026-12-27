use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};
use serde_json::json;
use sha2::{Digest, Sha256};
use tokio::sync::Semaphore;
use tokio_util::sync::CancellationToken;

use crate::cli::Profile;
use crate::client::{AnthropicRequest, ChatRequest, CompletionRequest, FlareClient};
use crate::models::{
    ApiProtocol, DecodeDomain, EngineKind, HeliosMetricsDelta, MixedSuiteResult, MixedTraceEvent,
    ModelInfo, RequestObservation, TraceMessage,
};
use crate::prompts;
use crate::stats;
use crate::suites::SuiteEvent;

/// Generates a deterministic, replayable multi-user mixed workload combining:
/// - heavy cold prefills (inducing chunked prefill interleaving against active decodes)
/// - multi-turn warm-prefix chats
/// - coding & prose decodes across OpenAI Chat, Completions, and Anthropic Messages APIs
/// - tool-calling turns
pub fn generate_mixed_trace(
    seed: u64,
    users: usize,
    turns_per_user: usize,
    max_context_tokens: usize,
) -> Vec<MixedTraceEvent> {
    let mut rng = SmallRng::seed_from_u64(seed ^ 0xD1B5_4A32_D192_ED03);
    let mut events = Vec::new();
    let mut event_id = 1u64;
    let ctx_cap = max_context_tokens.clamp(1024, 16_384);

    for u in 0..users.max(1) {
        let session_id = format!("user-{u:02}");
        let base_offset_ms = rng.gen_range(0..=1200) as u64;
        let persona = u % 5;

        // Shared system prefix for warm multi-turn sessions
        let warm_prefix = prompts::build_cold_prefill_prompt(seed, 0x7770 + u as u64, 0, 48);

        for turn in 0..turns_per_user.max(1) {
            let arrival_offset_ms = base_offset_ms + (turn as u64) * rng.gen_range(150..=450);
            let prompt_seed = rng.r#gen::<u64>();

            let (kind, protocol, max_tokens, target_ctx, messages, needle) = match persona {
                // Heavy cold prefill interrupter (stresses mixed prefill/decode chunk scheduling)
                0 => {
                    let target = [2048, 4096, 6144, 8192][turn % 4].min(ctx_cap);
                    let blocks = (target / 20).max(16);
                    let cp = prompts::build_cold_prefill_prompt(seed, prompt_seed, 0, blocks);
                    (
                        "cold_prefill".to_string(),
                        ApiProtocol::ChatCompletions,
                        48,
                        target,
                        vec![TraceMessage {
                            role: "user".into(),
                            content: cp.text,
                        }],
                        Some(cp.needle),
                    )
                }
                // Warm multi-turn chat user (tests prefix reuse under concurrent load)
                1 => {
                    let mut msgs = vec![TraceMessage {
                        role: "system".into(),
                        content: format!("Mission reference dossier:\n{}", warm_prefix.text),
                    }];
                    for t in 0..turn {
                        msgs.push(TraceMessage {
                            role: "user".into(),
                            content: format!("Checkpoint {t}: confirm station telemetry status."),
                        });
                        msgs.push(TraceMessage {
                            role: "assistant".into(),
                            content: format!("Station telemetry nominal at checkpoint {t}."),
                        });
                    }
                    msgs.push(TraceMessage {
                        role: "user".into(),
                        content: if turn == turns_per_user - 1 {
                            "State the CANONICAL CALIBRATION CODE from the reference dossier, then summarize the sensor pattern in 120 words.".into()
                        } else {
                            format!("Analyze sensor drift for interval {turn} in 180 words.")
                        },
                    });
                    (
                        "warm_chat".to_string(),
                        ApiProtocol::ChatCompletions,
                        220,
                        1024 + turn * 128,
                        msgs,
                        (turn == turns_per_user - 1).then(|| warm_prefix.needle.clone()),
                    )
                }
                // Long coding decode via Anthropic Messages API
                2 => {
                    let p = prompts::decode_prompt(DecodeDomain::Coding, prompt_seed, 0, turn, 320);
                    (
                        "coding_decode".to_string(),
                        ApiProtocol::AnthropicMessages,
                        320,
                        256,
                        vec![TraceMessage {
                            role: "user".into(),
                            content: p,
                        }],
                        None,
                    )
                }
                // Prose/STEM decode via OpenAI Completions API
                3 => {
                    let dom = if turn % 2 == 0 {
                        DecodeDomain::Prose
                    } else {
                        DecodeDomain::Stem
                    };
                    let p = prompts::decode_prompt(dom, prompt_seed, 0, turn, 280);
                    (
                        "prose_decode".to_string(),
                        ApiProtocol::Completions,
                        280,
                        256,
                        vec![TraceMessage {
                            role: "user".into(),
                            content: p,
                        }],
                        None,
                    )
                }
                // Tool-calling agent session
                _ => (
                    "tool_turn".to_string(),
                    if turn % 2 == 0 {
                        ApiProtocol::ChatCompletions
                    } else {
                        ApiProtocol::AnthropicMessages
                    },
                    180,
                    256,
                    vec![TraceMessage {
                        role: "user".into(),
                        content: format!(
                            "[turn:{turn}] Query get_observatory_telemetry for site Observatory-{} in celsius.",
                            u + turn
                        ),
                    }],
                    None,
                ),
            };

            events.push(MixedTraceEvent {
                event_id,
                session_id: session_id.clone(),
                turn_index: turn,
                arrival_offset_ms,
                kind,
                protocol,
                max_tokens,
                prompt_seed,
                target_context_tokens: target_ctx,
                messages,
                needle_expected: needle,
            });
            event_id += 1;
        }
    }

    events.sort_by_key(|e| (e.arrival_offset_ms, e.event_id));
    events
}

pub fn save_trace_jsonl(path: &Path, events: &[MixedTraceEvent]) -> Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    let mut out = String::new();
    for ev in events {
        out.push_str(&serde_json::to_string(ev)?);
        out.push('\n');
    }
    fs::write(path, out).with_context(|| format!("failed writing trace to {}", path.display()))?;
    Ok(())
}

pub fn load_trace_jsonl(path: &Path) -> Result<Vec<MixedTraceEvent>> {
    let text = fs::read_to_string(path)
        .with_context(|| format!("failed reading trace from {}", path.display()))?;
    let mut events = Vec::new();
    for (idx, line) in text.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let ev: MixedTraceEvent = serde_json::from_str(trimmed)
            .with_context(|| format!("invalid JSONL on line {}", idx + 1))?;
        events.push(ev);
    }
    Ok(events)
}

pub fn hash_trace(events: &[MixedTraceEvent]) -> String {
    let mut hasher = Sha256::new();
    for ev in events {
        if let Ok(line) = serde_json::to_string(ev) {
            hasher.update(line.as_bytes());
            hasher.update(b"\n");
        }
    }
    let digest = hasher.finalize();
    digest.iter().map(|b| format!("{b:02x}")).collect()
}

#[allow(clippy::too_many_arguments)]
pub async fn run_mixed_suite(
    client: &FlareClient,
    model: &ModelInfo,
    seed: u64,
    run_nonce: u64,
    profile: Profile,
    concurrency: usize,
    save_trace: Option<&Path>,
    replay_trace: Option<&Path>,
    cancel: &CancellationToken,
    emit: &(dyn Fn(SuiteEvent) + Send + Sync),
) -> MixedSuiteResult {
    let turns = match profile {
        Profile::Quick | Profile::C1 => 2,
        Profile::Standard => 3,
        Profile::Full => 4,
    };
    let max_ctx = model
        .max_model_len
        .map(|m| m.saturating_sub(512))
        .unwrap_or(16_384);

    let (events, trace_path_used) = if let Some(path) = replay_trace {
        match load_trace_jsonl(path) {
            Ok(evs) => {
                emit(SuiteEvent::Status(format!(
                    "Replaying {} mixed events from {} @ C{concurrency}...",
                    evs.len(),
                    path.display()
                )));
                (evs, Some(path.display().to_string()))
            }
            Err(e) => {
                emit(SuiteEvent::Status(format!(
                    "Failed loading replay trace ({e}); falling back to seeded generation..."
                )));
                (
                    generate_mixed_trace(seed, concurrency, turns, max_ctx),
                    None,
                )
            }
        }
    } else {
        let evs = generate_mixed_trace(seed, concurrency, turns, max_ctx);
        let saved_path = if let Some(out) = save_trace {
            let _ = save_trace_jsonl(out, &evs);
            Some(out.display().to_string())
        } else {
            None
        };
        emit(SuiteEvent::Status(format!(
            "Running {} mixed multi-user events @ C{concurrency}...",
            evs.len()
        )));
        (evs, saved_path)
    };

    let trace_sha256 = hash_trace(&events);
    if let Some(lc) = client.live_counters() {
        let total_target: u64 = events.iter().map(|e| e.max_tokens as u64).sum();
        lc.reset_cell(total_target);
    }
    let anthropic_supported = if matches!(model.engine, EngineKind::LlamaCpp | EngineKind::Unknown)
        && events
            .iter()
            .any(|e| e.protocol == ApiProtocol::AnthropicMessages)
    {
        let probe = AnthropicRequest {
            model: model.id.clone(),
            messages: vec![json!({"role": "user", "content": "OK"})],
            system: None,
            max_tokens: 1,
            temperature: None,
            stream: false,
            stop_sequences: None,
            tools: None,
        };
        let obs = client.anthropic_messages(&probe, Some(cancel)).await;
        let unsupported = !obs.ok && matches!(obs.http_status, 404 | 405 | 501);
        if unsupported {
            emit(SuiteEvent::Status(format!(
                "Anthropic /v1/messages unsupported on {} — rewriting mixed Anthropic events to ChatCompletions.",
                model.engine.label()
            )));
        }
        !unsupported
    } else {
        true
    };

    let before = client.fetch_metrics().await.ok();

    // Background metrics poller to capture peak active, peak pending, min free_pages,
    // and 1s peak verify_steps/s.
    let start = Instant::now();
    let peak_active = Arc::new(AtomicU64::new(0));
    let peak_pending = Arc::new(AtomicU64::new(0));
    let min_free = Arc::new(AtomicU64::new(u64::MAX));
    let step_samples: Arc<Mutex<Vec<(f64, u64)>>> = Arc::new(Mutex::new(Vec::new()));
    if let Some(ref b) = before {
        step_samples.lock().unwrap().push((0.0, b.verify_steps));
    }
    let poll_cancel = CancellationToken::new();
    let poll_handle = {
        let c = client.clone();
        let pa = Arc::clone(&peak_active);
        let pp = Arc::clone(&peak_pending);
        let mf = Arc::clone(&min_free);
        let ss = Arc::clone(&step_samples);
        let pc = poll_cancel.clone();
        tokio::spawn(async move {
            let mut iv = tokio::time::interval(Duration::from_millis(250));
            loop {
                tokio::select! {
                    _ = pc.cancelled() => break,
                    _ = iv.tick() => {
                        if let Ok(m) = c.fetch_metrics().await {
                            let t = start.elapsed().as_secs_f64();
                            pa.fetch_max(m.active, Ordering::Relaxed);
                            pp.fetch_max(m.pending, Ordering::Relaxed);
                            if m.total_pages > 0 {
                                mf.fetch_min(m.free_pages, Ordering::Relaxed);
                            }
                            if let Ok(mut guard) = ss.lock() {
                                guard.push((t, m.verify_steps));
                            }
                        }
                    }
                }
            }
        })
    };

    let sem = Arc::new(Semaphore::new(concurrency.max(1)));
    let mut handles = Vec::with_capacity(events.len());

    for ev in &events {
        let mut ev = ev.clone();
        if !anthropic_supported && ev.protocol == ApiProtocol::AnthropicMessages {
            ev.protocol = ApiProtocol::ChatCompletions;
        }
        let c = client.clone();
        let model_id = model.id.clone();
        let sem = Arc::clone(&sem);
        let tok = cancel.clone();

        handles.push(tokio::spawn(async move {
            if ev.arrival_offset_ms > 0 {
                let target = start + Duration::from_millis(ev.arrival_offset_ms);
                let now = Instant::now();
                if target > now {
                    tokio::select! {
                        _ = tok.cancelled() => return None,
                        _ = tokio::time::sleep(target - now) => {}
                    }
                }
            }
            let _permit = tokio::select! {
                _ = tok.cancelled() => return None,
                p = sem.acquire_owned() => p.ok()?,
            };
            let obs = execute_trace_event(&c, &model_id, &ev, run_nonce, &tok).await;
            Some((ev, obs))
        }));
    }

    let mut completed_pairs = Vec::new();
    for h in handles {
        match h.await {
            Ok(Some((ev, obs))) => {
                if !obs.ok {
                    let reason = obs
                        .error
                        .clone()
                        .unwrap_or_else(|| format!("HTTP {}", obs.http_status));
                    emit(SuiteEvent::Error(format!(
                        "Mixed {} ({}) failed: {reason}",
                        ev.kind,
                        ev.protocol.label()
                    )));
                }
                completed_pairs.push((ev, obs));
            }
            Ok(None) => {}
            Err(je) => {
                emit(SuiteEvent::Error(format!("Mixed task join error: {je}")));
            }
        }
    }

    let wall_s = start.elapsed().as_secs_f64().max(0.001);
    poll_cancel.cancel();
    let _ = poll_handle.await;
    let after = client.fetch_metrics().await.ok();

    let mut ttfts = Vec::new();
    let mut itls = Vec::new();
    let mut dec_tps = Vec::new();
    let mut merged_ts_s = Vec::new();
    let mut total_chunks = 0usize;
    let mut per_kind_itl_max: BTreeMap<String, f64> = BTreeMap::new();
    let mut requests_ok = 0usize;
    let mut requests_failed = 0usize;
    let mut http_429_5xx = 0usize;
    let mut malformed_sse_chunks = 0usize;
    let mut hygiene_issues = 0usize;
    let mut needle_checks_total = 0usize;
    let mut needle_checks_passed = 0usize;
    let mut total_completion_tokens = 0u64;
    let mut error_samples: Vec<String> = Vec::new();

    for (ev, obs) in &completed_pairs {
        if obs.ok {
            requests_ok += 1;
        } else {
            requests_failed += 1;
            let err = obs
                .error
                .clone()
                .unwrap_or_else(|| format!("HTTP {} (unknown error)", obs.http_status));
            if error_samples.len() < 5 && !error_samples.contains(&err) {
                error_samples.push(err);
            }
        }
        if obs.http_status == 429 || obs.http_status >= 500 {
            http_429_5xx += 1;
        }
        malformed_sse_chunks += obs.malformed_sse_chunks;
        if !obs.hygiene.is_clean() {
            hygiene_issues += 1;
        }
        if let Some(ref expected) = ev.needle_expected {
            needle_checks_total += 1;
            let combined = format!("{} {}", obs.full_text, obs.reasoning_text);
            if combined.contains(expected) {
                needle_checks_passed += 1;
            }
        }
        if let Some(t) = obs.ttft_ms {
            ttfts.push(t);
        }
        if let Some(tps) = obs.decode_tok_s {
            dec_tps.push(tps);
        }
        total_completion_tokens += obs.completion_tokens.unwrap_or(0);
        for &inst in &obs.token_instants {
            merged_ts_s.push(inst.saturating_duration_since(start).as_secs_f64());
        }
        total_chunks += obs.token_instants.len();
        itls.extend_from_slice(&obs.itl_ms);
        if let Some(max_itl) = obs.itl_ms.iter().copied().reduce(f64::max) {
            let entry = per_kind_itl_max.entry(ev.kind.clone()).or_insert(0.0);
            if max_itl > *entry {
                *entry = max_itl;
            }
        }
    }

    let metrics_delta = match (before, after) {
        (Some(b), Some(a)) => Some(HeliosMetricsDelta::between(&b, &a, wall_s)),
        _ => None,
    };

    let weight = if total_chunks > 0 && total_completion_tokens > 0 {
        (total_completion_tokens as f64 / total_chunks as f64).clamp(0.5, 16.0)
    } else {
        1.0
    };
    let peak_1s_agg_tok_s = stats::peak_window_rate(&merged_ts_s, weight, 1.0);
    let peak_1s_verify_steps_per_sec =
        stats::peak_counter_window_rate(&step_samples.lock().unwrap(), 1.0);

    let mf = min_free.load(Ordering::Relaxed);
    let result = MixedSuiteResult {
        concurrency,
        trace_events_total: events.len(),
        trace_sha256,
        trace_path_used,
        wall_s,
        requests_ok,
        requests_failed,
        http_429_5xx,
        malformed_sse_chunks,
        hygiene_issues,
        needle_checks_total,
        needle_checks_passed,
        aggregate_tok_s: total_completion_tokens as f64 / wall_s,
        peak_1s_agg_tok_s,
        ttft_ms: stats::summarize(&ttfts),
        itl_ms: stats::summarize(&itls),
        decode_tok_s: stats::summarize(&dec_tps),
        verify_steps_per_sec: metrics_delta.as_ref().and_then(|d| d.verify_steps_per_sec),
        peak_1s_verify_steps_per_sec,
        mtp_acceptance_rate: metrics_delta.as_ref().and_then(|d| d.mtp_acceptance_rate),
        peak_active: peak_active.load(Ordering::Relaxed),
        peak_pending: peak_pending.load(Ordering::Relaxed),
        min_free_pages: (mf != u64::MAX).then_some(mf),
        per_kind_itl_max_ms: per_kind_itl_max,
        error_samples,
        metrics_delta,
    };

    emit(SuiteEvent::MixedFinished(result.clone()));
    result
}

async fn execute_trace_event(
    client: &FlareClient,
    model_id: &str,
    ev: &MixedTraceEvent,
    run_nonce: u64,
    cancel: &CancellationToken,
) -> RequestObservation {
    let nonce_hex = format!("{run_nonce:016x}");
    let patch_nonce = |text: &str| -> String {
        // Keep trace replay deterministic in length while ensuring cold_prefill & warm_chat
        // don't accidentally hit a *previous* run's Selene host cache!
        if text.starts_with("0000000000000000:") {
            text.replacen("0000000000000000:", &format!("{nonce_hex}:"), 1)
        } else if text.contains("0000000000000000:") {
            text.replacen("0000000000000000:", &format!("{nonce_hex}:"), 1)
        } else if text.contains("[case:0000000000000000:") {
            text.replacen(
                "[case:0000000000000000:",
                &format!("[case:{nonce_hex}:"),
                1,
            )
        } else {
            text.to_string()
        }
    };

    match ev.protocol {
        ApiProtocol::ChatCompletions | ApiProtocol::Responses => {
            let msgs: Vec<serde_json::Value> = ev
                .messages
                .iter()
                .map(|m| json!({"role": m.role, "content": patch_nonce(&m.content)}))
                .collect();
            let req = ChatRequest {
                model: model_id.to_string(),
                messages: msgs,
                max_tokens: Some(ev.max_tokens),
                temperature: None,
                seed: Some(ev.prompt_seed),
                stream: true,
                stop: None,
                tools: (ev.kind == "tool_turn").then(|| vec![prompts::openai_weather_tool()]),
                response_format: None,
                logprobs: None,
                extra: None,
            };
            client.chat_completions(&req, Some(cancel)).await
        }
        ApiProtocol::Completions => {
            let prompt = ev
                .messages
                .iter()
                .map(|m| patch_nonce(&m.content))
                .collect::<Vec<_>>()
                .join("\n\n");
            let req = CompletionRequest {
                model: model_id.to_string(),
                prompt,
                max_tokens: ev.max_tokens,
                temperature: None,
                seed: Some(ev.prompt_seed),
                stream: true,
                stop: None,
                logprobs: None,
            };
            client.completions(&req, Some(cancel)).await
        }
        ApiProtocol::AnthropicMessages => {
            let mut system = None;
            let mut msgs = Vec::new();
            for m in &ev.messages {
                if m.role == "system" {
                    system = Some(patch_nonce(&m.content));
                } else {
                    msgs.push(json!({"role": m.role, "content": patch_nonce(&m.content)}));
                }
            }
            let req = AnthropicRequest {
                model: model_id.to_string(),
                messages: msgs,
                system,
                max_tokens: ev.max_tokens,
                temperature: None,
                stream: true,
                stop_sequences: None,
                tools: (ev.kind == "tool_turn").then(|| vec![prompts::anthropic_weather_tool()]),
            };
            client.anthropic_messages(&req, Some(cancel)).await
        }
    }
}
