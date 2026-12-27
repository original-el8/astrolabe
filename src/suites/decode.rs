use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use tokio::sync::Barrier;
use tokio_util::sync::CancellationToken;

use crate::cli::AggMode;
use crate::client::{ChatRequest, FlareClient};
use crate::models::{
    DecodeCellResult, DecodeDomain, DecodeSuiteResult, HeliosMetricsDelta, ModelInfo,
};
use crate::prompts;
use crate::stats;
use crate::suites::SuiteEvent;

#[derive(Clone, Copy, Debug)]
pub struct DecodeOptions {
    pub c1_decode_tokens: usize,
    pub batched_decode_tokens: usize,
    pub temperature: Option<f64>,
    pub no_thinking: bool,
    pub thinking_budget: Option<u32>,
    pub agg_mode: AggMode,
}

/// Runs Prose, STEM, Business, and Coding decode benchmarks from C1 up through the configured
/// concurrency sweep, measuring:
/// - TTFT, TTFA (first visible answer token), ITL (`min/mean/stddev/p50/p75/p95/p99/max`)
/// - Overall AND content-only (answer vs reasoning) decode tok/s, 1s peak, and 3s sustained peak
/// - Raw forward-pass `verify_steps/sec` (average + 1s peak) & `draft_steps/sec` independent of MTP
/// - MTP acceptance rate, tokens/verify_step, and effective weight bandwidth (GB/s)
#[allow(clippy::too_many_arguments)]
pub async fn run_decode_suite(
    client: &FlareClient,
    model: &ModelInfo,
    seed: u64,
    run_nonce: u64,
    concurrency_levels: &[usize],
    opts: DecodeOptions,
    cancel: &CancellationToken,
    emit: &(dyn Fn(SuiteEvent) + Send + Sync),
) -> DecodeSuiteResult {
    let mut cells = Vec::new();
    let total_cells = DecodeDomain::ALL.len() * concurrency_levels.len();
    let mut idx = 0usize;

    // Dedicated discarded decode warm-up before the first timed cell:
    // 1) If C > 1 is in the sweep, prime HTTP keep-alive pool sockets & multi-slot scheduler paths.
    // 2) Run a 96-token C1 decode pass so GPU P-state clocks, CUDA graph replay, and MTP drafter
    //    are fully hot right before `[1/N] Prose @ C1` starts.
    if !cancel.is_cancelled() && !concurrency_levels.is_empty() {
        warmup_decode_engine(client, model, run_nonce, concurrency_levels, opts, cancel, emit).await;
    }

    for &domain in &DecodeDomain::ALL {
        for &c in concurrency_levels {
            if cancel.is_cancelled() {
                break;
            }
            idx += 1;
            let target_decode_tokens = if c == 1 && opts.c1_decode_tokens > 0 {
                opts.c1_decode_tokens
            } else {
                opts.batched_decode_tokens
            };
            emit(SuiteEvent::Status(format!(
                "Decode [{idx}/{total_cells}] {} @ C{c} ({target_decode_tokens} tok{})...",
                domain.label(),
                if opts.no_thinking {
                    ", no-think".to_string()
                } else if let Some(b) = opts.thinking_budget {
                    format!(", think≤{b}")
                } else {
                    String::new()
                }
            )));

            let cell = run_decode_cell(
                client,
                model,
                domain,
                c,
                target_decode_tokens,
                opts,
                seed,
                run_nonce,
                cancel,
                emit,
            )
            .await;

            emit(SuiteEvent::DecodeCell(cell.clone()));
            cells.push(cell);
        }
    }

    DecodeSuiteResult { cells }
}

async fn warmup_decode_engine(
    client: &FlareClient,
    model: &ModelInfo,
    run_nonce: u64,
    concurrency_levels: &[usize],
    opts: DecodeOptions,
    cancel: &CancellationToken,
    emit: &(dyn Fn(SuiteEvent) + Send + Sync),
) {
    let max_c = concurrency_levels.iter().copied().max().unwrap_or(1);
    let prime_c = max_c.min(16);

    if prime_c > 1 && !cancel.is_cancelled() {
        emit(SuiteEvent::Status(format!(
            "Warming decode pool & batch paths (C{prime_c} × 24 tok, discarded)..."
        )));
        if let Some(lc) = client.live_counters() {
            lc.reset_cell((prime_c * 24) as u64);
        }
        let barrier = Arc::new(Barrier::new(prime_c));
        let mut handles = Vec::with_capacity(prime_c);
        for slot in 0..prime_c {
            let c = client.clone();
            let bar = Arc::clone(&barrier);
            let tok = cancel.clone();
            let prompt = format!(
                "[warmup:{run_nonce:016x}:pool:{slot}] Count upward from 1 to 60 separated by commas with no commentary."
            );
            let model_info = model.clone();
            handles.push(tokio::spawn(async move {
                bar.wait().await;
                let req = build_decode_request(&model_info, prompt, 24, opts, Some(slot as u64));
                let _ = c.chat_completions(&req, Some(&tok)).await;
            }));
        }
        for h in handles {
            let _ = h.await;
        }
    }

    if !cancel.is_cancelled() {
        emit(SuiteEvent::Status(
            "Warming C1 decode clocks & CUDA graphs (96 tok, discarded)...".into(),
        ));
        if let Some(lc) = client.live_counters() {
            lc.reset_cell(96);
        }
        let prompt = format!(
            "[warmup:{run_nonce:016x}:c1] Count upward from 1 to 150 separated by commas with no extra commentary."
        );
        let req = build_decode_request(model, prompt, 96, opts, Some(0));
        let _ = client.chat_completions(&req, Some(cancel)).await;
    }

    if let Some(lc) = client.live_counters() {
        lc.reset_cell(0);
    }
}

fn build_decode_request(
    model: &ModelInfo,
    prompt: String,
    max_tokens: usize,
    opts: DecodeOptions,
    seed: Option<u64>,
) -> ChatRequest {
    let mut req = ChatRequest::simple(model.id.clone(), prompt, max_tokens);
    req.temperature = opts.temperature;
    req.seed = seed;
    req.stream = true;
    let mut extra = serde_json::Map::new();
    model.apply_thinking_controls(&mut extra, opts.no_thinking, opts.thinking_budget);
    if !extra.is_empty() {
        req.extra = Some(extra);
    }
    req
}

#[allow(clippy::too_many_arguments)]
async fn run_decode_cell(
    client: &FlareClient,
    model: &ModelInfo,
    domain: DecodeDomain,
    concurrency: usize,
    target_decode_tokens: usize,
    opts: DecodeOptions,
    seed: u64,
    run_nonce: u64,
    cancel: &CancellationToken,
    emit: &(dyn Fn(SuiteEvent) + Send + Sync),
) -> DecodeCellResult {
    let before = client.fetch_metrics().await.ok();
    if let Some(lc) = client.live_counters() {
        lc.reset_cell((concurrency * target_decode_tokens) as u64);
    }
    let barrier = Arc::new(Barrier::new(concurrency));
    let wall_start = Instant::now();

    // Periodic Helios `/metrics` sampler (every 500ms) for exact 1s peak verify_steps/sec
    // and server-side 1s peak generated_tokens/sec.
    let step_samples: Arc<Mutex<Vec<(f64, u64)>>> = Arc::new(Mutex::new(Vec::new()));
    let gen_samples: Arc<Mutex<Vec<(f64, u64)>>> = Arc::new(Mutex::new(Vec::new()));
    if let Some(ref b) = before {
        step_samples.lock().unwrap().push((0.0, b.verify_steps));
        gen_samples.lock().unwrap().push((0.0, b.generated_tokens));
    }
    let poll_cancel = CancellationToken::new();
    let poll_handle = {
        let c = client.clone();
        let ss = Arc::clone(&step_samples);
        let gs = Arc::clone(&gen_samples);
        let pc = poll_cancel.clone();
        tokio::spawn(async move {
            let mut iv = tokio::time::interval(Duration::from_millis(500));
            iv.tick().await;
            loop {
                tokio::select! {
                    _ = pc.cancelled() => break,
                    _ = iv.tick() => {
                        if let Ok(m) = c.fetch_metrics().await {
                            let t = wall_start.elapsed().as_secs_f64();
                            if let Ok(mut guard) = ss.lock() {
                                guard.push((t, m.verify_steps));
                            }
                            if let Ok(mut guard) = gs.lock() {
                                guard.push((t, m.generated_tokens));
                            }
                        }
                    }
                }
            }
        })
    };

    let mut handles = Vec::with_capacity(concurrency);
    for slot in 0..concurrency {
        let c = client.clone();
        let bar = Arc::clone(&barrier);
        let tok = cancel.clone();
        let prompt = prompts::decode_prompt(domain, seed, run_nonce, slot, target_decode_tokens);
        let req_seed = seed
            .wrapping_add((domain as u64) * 1009)
            .wrapping_add((concurrency as u64) * 131)
            .wrapping_add(slot as u64);

        let model_info = model.clone();
        handles.push(tokio::spawn(async move {
            bar.wait().await;
            let req = build_decode_request(
                &model_info,
                prompt,
                target_decode_tokens,
                opts,
                Some(req_seed),
            );
            c.chat_completions(&req, Some(&tok)).await
        }));
    }

    let mut observations = Vec::with_capacity(concurrency);
    let mut join_errors: Vec<String> = Vec::new();
    for h in handles {
        match h.await {
            Ok(obs) => {
                if !obs.ok {
                    let reason = obs
                        .error
                        .clone()
                        .unwrap_or_else(|| format!("HTTP {}", obs.http_status));
                    emit(SuiteEvent::Error(format!(
                        "Decode {} C{} failed: {reason}",
                        domain.label(),
                        concurrency
                    )));
                }
                observations.push(obs);
            }
            Err(je) => {
                let msg = format!("task join error: {je}");
                emit(SuiteEvent::Error(format!(
                    "Decode {} C{} failed: {msg}",
                    domain.label(),
                    concurrency
                )));
                join_errors.push(msg);
            }
        }
    }

    let wall_s = wall_start.elapsed().as_secs_f64().max(0.0001);
    poll_cancel.cancel();
    let _ = poll_handle.await;
    let after = client.fetch_metrics().await.ok();
    if let Some(ref a) = after {
        step_samples.lock().unwrap().push((wall_s, a.verify_steps));
        gen_samples.lock().unwrap().push((wall_s, a.generated_tokens));
    }

    let mut ttfts = Vec::new();
    let mut ttfas = Vec::new();
    let mut all_itls = Vec::new();
    let mut req_tok_s = Vec::new();
    let mut req_peak_1s = Vec::new();
    let mut merged_token_ts_s = Vec::new();
    let mut merged_answer_ts_s = Vec::new();
    let mut total_chunks = 0usize;
    let mut total_reasoning_chunks = 0usize;
    let mut total_answer_chunks = 0usize;
    let mut total_completion_tokens = 0u64;
    let mut streams_with_tokens = 0usize;
    let mut ok_streams_with_tokens = 0usize;
    let mut first_token_s: Option<f64> = None;
    let mut max_ttft_s: Option<f64> = None;
    let mut last_token_s: Option<f64> = None;
    let mut earliest_finish_s: Option<f64> = None;
    let mut ok_streams_with_answers = 0usize;
    let mut max_first_ans_s: Option<f64> = None;
    let mut earliest_ans_finish_s: Option<f64> = None;
    let mut requests_ok = 0usize;
    let mut requests_failed = join_errors.len();
    let mut early_stops = 0usize;
    let mut hygiene_issues = 0usize;
    let mut error_samples: Vec<String> = join_errors.into_iter().take(5).collect();

    for obs in &observations {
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
        if !obs.hygiene.is_clean() {
            hygiene_issues += 1;
        }
        if let Some(t) = obs.ttft_ms {
            ttfts.push(t);
        }
        if let Some(t) = obs.ttfa_ms {
            ttfas.push(t);
        }
        all_itls.extend_from_slice(&obs.itl_ms);
        if let Some(tps) = obs.decode_tok_s {
            req_tok_s.push(tps);
        }
        if let Some(pk) = obs.peak_1s_tok_s {
            req_peak_1s.push(pk);
        }
        if let (Some(&first_inst), Some(&last_inst)) =
            (obs.token_instants.first(), obs.token_instants.last())
        {
            streams_with_tokens += 1;
            let f_s = first_inst.saturating_duration_since(wall_start).as_secs_f64();
            let l_s = last_inst.saturating_duration_since(wall_start).as_secs_f64();
            first_token_s = Some(first_token_s.map_or(f_s, |cur| cur.min(f_s)));
            last_token_s = Some(last_token_s.map_or(l_s, |cur| cur.max(l_s)));
            if obs.ok {
                ok_streams_with_tokens += 1;
                max_ttft_s = Some(max_ttft_s.map_or(f_s, |cur| cur.max(f_s)));
                earliest_finish_s = Some(earliest_finish_s.map_or(l_s, |cur| cur.min(l_s)));
            }
        }
        if obs.ok
            && let (Some(&first_ans), Some(&last_ans)) =
                (obs.answer_instants.first(), obs.answer_instants.last())
        {
            ok_streams_with_answers += 1;
            let fa_s = first_ans.saturating_duration_since(wall_start).as_secs_f64();
            let la_s = last_ans.saturating_duration_since(wall_start).as_secs_f64();
            max_first_ans_s = Some(max_first_ans_s.map_or(fa_s, |cur| cur.max(fa_s)));
            earliest_ans_finish_s = Some(earliest_ans_finish_s.map_or(la_s, |cur| cur.min(la_s)));
        }
        for &inst in &obs.token_instants {
            merged_token_ts_s.push(inst.saturating_duration_since(wall_start).as_secs_f64());
        }
        for &inst in &obs.answer_instants {
            merged_answer_ts_s.push(inst.saturating_duration_since(wall_start).as_secs_f64());
        }
        total_chunks += obs.token_instants.len();
        total_reasoning_chunks += obs.reasoning_instants.len();
        total_answer_chunks += obs.answer_instants.len();

        let ct = obs.completion_tokens.unwrap_or(0);
        total_completion_tokens += ct;
        if obs.ok && (ct as usize) < (target_decode_tokens * 8) / 10 {
            early_stops += 1;
        }
    }

    let ttft_stats = stats::summarize(&ttfts);
    let ttfa_stats = stats::summarize(&ttfas);
    let itl_stats = stats::summarize(&all_itls);
    let req_decode_stats = stats::summarize(&req_tok_s);
    let peak_1s_req_stats = stats::summarize(&req_peak_1s);

    let weight = if total_chunks > 0 && total_completion_tokens > 0 {
        (total_completion_tokens as f64 / total_chunks as f64).clamp(0.5, 16.0)
    } else {
        1.0
    };
    let client_peak_1s = stats::peak_window_rate(&merged_token_ts_s, weight, 1.0);
    let server_peak_1s_tok = stats::peak_counter_window_rate(&gen_samples.lock().unwrap(), 1.0);
    let peak_1s_agg_tok_s = client_peak_1s.or(server_peak_1s_tok);
    let peak_3s_agg_tok_s = stats::peak_window_rate(&merged_token_ts_s, weight, 3.0);

    // Content-only (answer) throughput & 1s peak, completely excluding `<think>` / reasoning blocks!
    let answer_peak_1s_agg_tok_s = stats::peak_window_rate(&merged_answer_ts_s, weight, 1.0);
    let answer_agg_tok_s = if merged_answer_ts_s.len() >= 2 {
        let mut sorted = merged_answer_ts_s.clone();
        sorted.sort_by(|a, b| a.total_cmp(b));
        let span = sorted[sorted.len() - 1] - sorted[0];
        (span > 0.05).then(|| ((sorted.len() - 1) as f64 * weight) / span)
    } else {
        None
    };
    let answer_overlap_agg_tok_s = compute_overlap_rate(
        &merged_answer_ts_s,
        weight,
        ok_streams_with_answers,
        max_first_ans_s,
        earliest_ans_finish_s,
        None,
    )
    .map(|(_, rate)| rate);
    let answer_share_pct = if total_chunks > 0 {
        Some((total_answer_chunks as f64 / total_chunks as f64) * 100.0)
    } else {
        None
    };

    let peak_1s_verify_steps_per_sec =
        stats::peak_counter_window_rate(&step_samples.lock().unwrap(), 1.0);

    let median_ttft_s = (ttft_stats.count > 0).then_some(ttft_stats.p50 / 1000.0);
    let (decode_window_s, sustained_agg_tok_s) = compute_decode_phase_metrics(
        wall_s,
        total_completion_tokens,
        streams_with_tokens,
        first_token_s,
        last_token_s,
        earliest_finish_s,
        median_ttft_s,
    );
    let overlap_result = compute_overlap_rate(
        &merged_token_ts_s,
        weight,
        ok_streams_with_tokens,
        max_ttft_s,
        earliest_finish_s,
        (ok_streams_with_tokens == 1 && total_completion_tokens > 1)
            .then_some((total_completion_tokens - 1) as f64),
    );
    let overlap_window_s = overlap_result.map(|(w, _)| w);
    let overlap_agg_tok_s = overlap_result.map(|(_, r)| r);
    let aggregate_tok_s = match opts.agg_mode {
        AggMode::Overlap => overlap_agg_tok_s.unwrap_or(sustained_agg_tok_s),
        AggMode::Sustained => sustained_agg_tok_s,
    };
    let metrics_delta = match (before, after) {
        (Some(b), Some(a)) => Some(HeliosMetricsDelta::between(&b, &a, decode_window_s)),
        _ => None,
    };

    DecodeCellResult {
        domain,
        concurrency,
        target_decode_tokens,
        wall_s,
        decode_window_s,
        overlap_window_s,
        requests_ok,
        requests_failed,
        early_stops,
        total_completion_tokens,
        total_reasoning_chunks,
        total_answer_chunks,
        answer_share_pct,
        aggregate_tok_s,
        overlap_agg_tok_s,
        sustained_agg_tok_s: Some(sustained_agg_tok_s),
        peak_1s_agg_tok_s,
        peak_3s_agg_tok_s,
        answer_agg_tok_s,
        answer_overlap_agg_tok_s,
        answer_peak_1s_agg_tok_s,
        peak_1s_req_tok_s: peak_1s_req_stats,
        ttft_ms: ttft_stats,
        ttfa_ms: ttfa_stats,
        itl_ms: itl_stats,
        request_decode_tok_s: req_decode_stats,
        verify_steps_per_sec: metrics_delta.as_ref().and_then(|d| d.verify_steps_per_sec),
        peak_1s_verify_steps_per_sec,
        draft_steps_per_sec: metrics_delta.as_ref().and_then(|d| d.draft_steps_per_sec),
        mtp_acceptance_rate: metrics_delta.as_ref().and_then(|d| d.mtp_acceptance_rate),
        tokens_per_verify_step: metrics_delta
            .as_ref()
            .and_then(|d| d.tokens_per_verify_step),
        effective_weight_bandwidth_gb_s: metrics_delta
            .as_ref()
            .and_then(|d| d.effective_weight_bandwidth_gb_s),
        hygiene_issues,
        error_samples,
        metrics_delta,
    }
}

/// Computes decode-phase-only aggregate throughput (excluding prefill / TTFT).
///
/// - When concurrent streams overlap (`median_ttft_s < earliest_finish_s`), uses the window
///   `[max(median_ttft_s, first_token_s), last_token_s]` so prefill time is excluded and
///   `aggregate_tok_s` aligns with server `verify_steps/s × tokens/step`.
/// - If requests were serialized / queued (`median_ttft_s >= earliest_finish_s`), falls back to
///   `[first_token_s, last_token_s]` so serialized execution is never overstated.
/// - Subtracts the 1 prefill-emitted first token per stream, matching per-request
///   `decode_tok_s = (completion_tokens - 1) / (end - first_token)`.
pub(crate) fn compute_decode_phase_metrics(
    wall_s: f64,
    total_completion_tokens: u64,
    streams_with_tokens: usize,
    first_token_s: Option<f64>,
    last_token_s: Option<f64>,
    earliest_finish_s: Option<f64>,
    median_ttft_s: Option<f64>,
) -> (f64, f64) {
    let end_s = last_token_s.unwrap_or(wall_s).max(0.0001);
    let start_s = match (first_token_s, earliest_finish_s, median_ttft_s) {
        (Some(ft), Some(ef), Some(med)) if med < ef => med.max(ft),
        (Some(ft), _, _) => ft,
        _ => 0.0,
    };
    let raw_span = end_s - start_s;
    let decode_window_s = if raw_span > 0.005 {
        raw_span
    } else {
        wall_s.max(0.0001)
    };
    let decode_tokens = if total_completion_tokens > streams_with_tokens as u64 && raw_span > 0.005 {
        total_completion_tokens - streams_with_tokens as u64
    } else {
        total_completion_tokens
    };
    (decode_window_s, decode_tokens as f64 / decode_window_s)
}

/// Computes aggregate throughput strictly inside the full-`C` overlap window
/// `(max_ttft_s, earliest_finish_s]` where all `ok_streams` are simultaneously decoding —
/// eliminating both prefill ramp-up and straggler tails.
///
/// Returns `None` when streams did not overlap cleanly (e.g. serialized/queued requests or
/// overlap span < 50ms), allowing callers to fall back to the sustained decode span.
pub(crate) fn compute_overlap_rate(
    timestamps_s: &[f64],
    weight: f64,
    ok_streams: usize,
    max_ttft_s: Option<f64>,
    earliest_finish_s: Option<f64>,
    exact_c1_decode_tokens: Option<f64>,
) -> Option<(f64, f64)> {
    if ok_streams == 0 || weight <= 0.0 {
        return None;
    }
    let (start_s, end_s) = (max_ttft_s?, earliest_finish_s?);
    let overlap_s = end_s - start_s;
    if overlap_s < 0.05 {
        return None;
    }
    if ok_streams == 1
        && let Some(exact_toks) = exact_c1_decode_tokens
    {
        return Some((overlap_s, exact_toks / overlap_s));
    }
    let in_window = timestamps_s
        .iter()
        .filter(|&&t| t > start_s && t <= end_s)
        .count();
    if in_window < 2 {
        return None;
    }
    Some((overlap_s, (in_window as f64 * weight) / overlap_s))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_phase_c1_matches_per_request_decode_rate() {
        // 1 stream: 257 tokens, TTFT = 0.22s, last token = 5.41s -> 256 / 5.19 = 49.3256 tok/s
        let (win, agg) = compute_decode_phase_metrics(
            5.42,
            257,
            1,
            Some(0.22),
            Some(5.41),
            Some(5.41),
            Some(0.22),
        );
        assert!((win - 5.19).abs() < 1e-6);
        assert!((agg - (256.0 / 5.19)).abs() < 1e-6);

        let (ovl_w, ovl_r) =
            compute_overlap_rate(&[], 1.0, 1, Some(0.22), Some(5.41), Some(256.0)).unwrap();
        assert!((ovl_w - 5.19).abs() < 1e-6);
        assert!((ovl_r - agg).abs() < 1e-6);
    }

    #[test]
    fn decode_phase_concurrent_c8_excludes_prefill() {
        // 8 concurrent streams: 2056 tokens, TTFT min=0.81s p50=1.36s, finishes 12.1..13.67s
        let (win, agg) = compute_decode_phase_metrics(
            13.67,
            2056,
            8,
            Some(0.81),
            Some(13.67),
            Some(12.10),
            Some(1.36),
        );
        assert!((win - 12.31).abs() < 1e-6);
        assert!((agg - (2048.0 / 12.31)).abs() < 1e-6);
        assert!(agg > 160.0);
    }

    #[test]
    fn overlap_window_excludes_ramp_up_and_straggler_tail() {
        // 4 streams each decoding at exactly 25 tok/s -> true full-C aggregate = 100 tok/s.
        // Stream 0 starts at 0.2s, ends at 4.2s (100 decode tok).
        // Stream 1 starts at 0.4s, ends at 4.4s (100 decode tok).
        // Stream 2 starts at 0.6s, ends at 4.6s (100 decode tok).
        // Stream 3 starts at 0.8s, ends at 8.8s (200 decode tok — big straggler tail!).
        let starts = [0.2_f64, 0.4, 0.6, 0.8];
        let counts = [100usize, 100, 100, 200];
        let mut ts = Vec::new();
        for (&s, &n) in starts.iter().zip(counts.iter()) {
            ts.push(s); // prefill first token
            for i in 1..=n {
                ts.push(s + i as f64 * 0.04); // 25 tok/s
            }
        }
        // max_ttft = 0.8s, earliest_finish = 4.2s -> overlap = 3.4s, all 4 streams active!
        let (ovl_w, ovl_r) =
            compute_overlap_rate(&ts, 1.0, 4, Some(0.8), Some(4.2), None).unwrap();
        assert!((ovl_w - 3.4).abs() < 1e-6);
        assert!(
            (98.5..=101.5).contains(&ovl_r),
            "expected ~100 tok/s steady-state overlap, got {ovl_r}"
        );

        // Sustained span includes the 4.6s single-stream straggler tail -> noticeably lower!
        let (_, sus_r) = compute_decode_phase_metrics(
            8.8,
            504,
            4,
            Some(0.2),
            Some(8.8),
            Some(4.2),
            Some(0.5),
        );
        assert!(sus_r < 70.0, "expected straggler tail to lower sustained rate, got {sus_r}");
    }

    #[test]
    fn decode_phase_serialized_batch_does_not_inflate() {
        // 4 serialized streams: req0 [0.2..5.2], req1 [5.4..10.4], req2 [10.6..15.6], req3 [15.8..20.8]
        // median TTFT (8.0s) >= earliest_finish (5.2s) -> must anchor at first_token (0.2s)
        let (win, agg) = compute_decode_phase_metrics(
            20.8,
            1028,
            4,
            Some(0.2),
            Some(20.8),
            Some(5.2),
            Some(8.0),
        );
        assert!((win - 20.6).abs() < 1e-6);
        assert!((agg - (1024.0 / 20.6)).abs() < 1e-6);
        assert!(agg < 55.0);

        // Overlap window is negative (max_ttft 15.8 > earliest_finish 5.2) -> None!
        assert!(compute_overlap_rate(&[], 1.0, 4, Some(15.8), Some(5.2), None).is_none());
    }
}
