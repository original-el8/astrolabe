//! NVIDIA SPEED-Bench runner for Hyperflare (Helios):
//! - **Qualitative Track**: 11 semantic domains (multi-turn conversations) measuring per-domain
//!   Mean Acceptance Length `τ` (`tokens_per_verify_step`), MTP acceptance %, decode tok/s,
//!   raw `verify_steps/s`, and macro-averaged `τ`.
//! - **Throughput Track**: ISL buckets (`1k`..`100k`) × entropy tiers (`low_entropy`, `mixed`,
//!   `high_entropy`) × concurrency sweep measuring `AGG:OVL`, `AGG:SUS`, per-request tok/s,
//!   `τ`, MTP%, `verify_steps/s`, TTFT, and ITL.

use std::sync::Arc;
use std::time::Instant;

use serde_json::json;
use tokio::sync::Semaphore;
use tokio_util::sync::CancellationToken;

use crate::cli::{Profile, SpeedBenchOptions};
use crate::client::{ChatRequest, FlareClient};
use crate::models::{
    HeliosMetricsDelta, ModelInfo, RequestObservation, SpeedBenchCategoryCell, SpeedBenchResult,
    SpeedBenchThroughputCell,
};
use crate::stats;
use crate::suites::SuiteEvent;
use crate::suites::speed_bench_data::{
    self, QUALITATIVE_CATEGORY_ORDER, SpeedBenchRecord, THROUGHPUT_ENTROPY_ORDER,
};

#[derive(Clone, Debug)]
pub struct SpeedBenchRunConfig {
    pub run_qualitative: bool,
    pub run_throughput: bool,
    pub profile: Profile,
    pub seed: u64,
    pub concurrency_levels: Vec<usize>,
    pub temperature: Option<f64>,
    pub no_thinking: bool,
    pub explicit_thinking_budget: Option<u32>,
    pub opts: SpeedBenchOptions,
}

pub async fn run_speed_bench_suite(
    client: &FlareClient,
    model: &ModelInfo,
    cfg: SpeedBenchRunConfig,
    cancel: &CancellationToken,
    emit: &(dyn Fn(SuiteEvent) + Send + Sync),
) -> SpeedBenchResult {
    let wall_start = Instant::now();
    let per_category_cap = match cfg.opts.per_category {
        Some(0) => None,
        Some(n) => Some(n),
        None => match cfg.profile {
            Profile::Quick => Some(3),
            Profile::C1 | Profile::Standard => Some(5),
            Profile::Full => None,
        },
    };
    let max_tokens_per_turn = cfg.opts.max_tokens.unwrap_or(match cfg.profile {
        Profile::Full => 4096,
        Profile::Quick | Profile::C1 | Profile::Standard => 1024,
    });

    let mut result = SpeedBenchResult {
        ok: true,
        error: None,
        dataset_source: String::new(),
        learned_drafter: false,
        max_tokens_per_turn,
        per_category_cap,
        skipped_placeholder_count: 0,
        skipped_isls: Vec::new(),
        wall_s: 0.0,
        macro_acceptance_len: None,
        macro_mtp_acceptance_rate: None,
        macro_decode_tok_s: None,
        qualitative: Vec::new(),
        throughput: Vec::new(),
    };

    let mut sources = Vec::new();

    if cfg.run_qualitative && !cancel.is_cancelled() {
        match run_qualitative_track(
            client,
            model,
            &cfg,
            per_category_cap,
            max_tokens_per_turn,
            cancel,
            emit,
        )
        .await
        {
            Ok((src, skipped, learned, cells)) => {
                sources.push(src);
                result.skipped_placeholder_count += skipped;
                result.learned_drafter |= learned;
                result.qualitative = cells;
            }
            Err(e) => {
                let msg = format!("SPEED-Bench Qualitative failed: {e:#}");
                emit(SuiteEvent::Error(msg.clone()));
                result.ok = false;
                result.error = Some(msg);
            }
        }
    }

    if cfg.run_throughput && !cancel.is_cancelled() {
        match run_throughput_track(
            client,
            model,
            &cfg,
            max_tokens_per_turn,
            cancel,
            emit,
        )
        .await
        {
            Ok((srcs, skipped, skipped_isls, learned, cells)) => {
                sources.extend(srcs);
                result.skipped_placeholder_count += skipped;
                result.skipped_isls = skipped_isls;
                result.learned_drafter |= learned;
                result.throughput = cells;
            }
            Err(e) => {
                let msg = format!("SPEED-Bench Throughput failed: {e:#}");
                emit(SuiteEvent::Error(msg.clone()));
                if result.qualitative.is_empty() {
                    result.ok = false;
                }
                result.error = Some(match result.error.take() {
                    Some(prev) => format!("{prev} | {msg}"),
                    None => msg,
                });
            }
        }
    }

    sources.sort();
    sources.dedup();
    result.dataset_source = sources.join(", ");
    result.wall_s = wall_start.elapsed().as_secs_f64();

    // Compute macro averages across Qualitative domains
    let taus: Vec<f64> = result
        .qualitative
        .iter()
        .filter_map(|c| c.mean_acceptance_len)
        .collect();
    if !taus.is_empty() {
        result.macro_acceptance_len = Some(taus.iter().sum::<f64>() / taus.len() as f64);
    }
    let mtps: Vec<f64> = result
        .qualitative
        .iter()
        .filter_map(|c| c.mtp_acceptance_rate)
        .collect();
    if !mtps.is_empty() {
        result.macro_mtp_acceptance_rate = Some(mtps.iter().sum::<f64>() / mtps.len() as f64);
    }
    let decs: Vec<f64> = result
        .qualitative
        .iter()
        .filter(|c| c.request_decode_tok_s.count > 0)
        .map(|c| c.request_decode_tok_s.mean)
        .collect();
    if !decs.is_empty() {
        result.macro_decode_tok_s = Some(decs.iter().sum::<f64>() / decs.len() as f64);
    }

    emit(SuiteEvent::SpeedBenchFinished(Box::new(result.clone())));
    result
}

async fn run_qualitative_track(
    client: &FlareClient,
    model: &ModelInfo,
    cfg: &SpeedBenchRunConfig,
    per_category_cap: Option<usize>,
    max_tokens_per_turn: usize,
    cancel: &CancellationToken,
    emit: &(dyn Fn(SuiteEvent) + Send + Sync),
) -> anyhow::Result<(String, usize, bool, Vec<SpeedBenchCategoryCell>)> {
    let loaded = speed_bench_data::load_speed_bench_split(
        "qualitative",
        cfg.opts.data_path.as_deref(),
        cfg.opts.skip_gated,
        emit,
    )
    .await?;

    if loaded.skipped_placeholder_count > 0 {
        emit(SuiteEvent::Status(format!(
            "SPEED-Bench Qualitative: skipped {} gated placeholder row(s) (--speed-bench-skip-gated).",
            loaded.skipped_placeholder_count
        )));
    }

    let grouped = speed_bench_data::group_and_select_by_category(
        &loaded.records,
        QUALITATIVE_CATEGORY_ORDER,
        &cfg.opts.categories,
        per_category_cap,
    );
    if grouped.is_empty() {
        anyhow::bail!("no Qualitative prompts matched the selected category filter");
    }

    let raw_c = cfg.opts.qualitative_concurrency.unwrap_or(1).max(1);
    let concurrency = model
        .max_concurrency
        .map(|cap| raw_c.min(cap).max(1))
        .unwrap_or(raw_c);
    let total_prompts: usize = grouped.iter().map(|(_, v)| v.len()).sum();

    emit(SuiteEvent::Status(format!(
        "SPEED-Bench Qualitative: {} domains, {} prompts @ C{} (max_tokens={})...",
        grouped.len(),
        total_prompts,
        concurrency,
        max_tokens_per_turn
    )));

    let mut cells = Vec::with_capacity(grouped.len());
    let mut learned_drafter = false;

    for (cat_idx, (category, records)) in grouped.into_iter().enumerate() {
        if cancel.is_cancelled() {
            break;
        }
        emit(SuiteEvent::Status(format!(
            "SPEED-Bench Qualitative [{}/{}]: {} ({} prompts @ C{})...",
            cat_idx + 1,
            cells.capacity(),
            category,
            records.len(),
            concurrency
        )));

        if let Some(lc) = client.live_counters() {
            lc.reset_cell((records.len() * max_tokens_per_turn) as u64);
        }

        let before = client.fetch_metrics().await.ok();
        let cat_start = Instant::now();
        let sem = Arc::new(Semaphore::new(concurrency));
        let mut handles = Vec::with_capacity(records.len());

        for (i, rec) in records.iter().cloned().enumerate() {
            if cancel.is_cancelled() {
                break;
            }
            let permit = match Arc::clone(&sem).acquire_owned().await {
                Ok(p) => p,
                Err(_) => break,
            };
            let c = client.clone();
            let model_info = model.clone();
            let seed = cfg.seed.wrapping_add(((cat_idx as u64) << 16) + i as u64);
            let temp = cfg.temperature;
            let no_thinking = cfg.no_thinking;
            let explicit_budget = cfg.explicit_thinking_budget;
            let cancel_req = cancel.clone();
            handles.push(tokio::spawn(async move {
                let res = execute_multiturn_record(
                    &c,
                    &model_info,
                    &rec,
                    max_tokens_per_turn,
                    temp,
                    seed,
                    no_thinking,
                    explicit_budget,
                    &cancel_req,
                )
                .await;
                drop(permit);
                res
            }));
        }

        let mut prompts_ok = 0usize;
        let mut prompts_failed = 0usize;
        let mut turns_completed = 0usize;
        let mut total_prompt_tokens = 0u64;
        let mut total_completion_tokens = 0u64;
        let mut ttfts = Vec::new();
        let mut itls = Vec::new();
        let mut dec_tps = Vec::new();
        let mut error_samples = Vec::new();

        for h in handles {
            let Ok(turn_obs) = h.await else {
                prompts_failed += 1;
                continue;
            };
            let all_ok = !turn_obs.is_empty() && turn_obs.iter().all(|o| o.ok);
            if all_ok {
                prompts_ok += 1;
            } else {
                prompts_failed += 1;
            }
            for obs in turn_obs {
                if obs.ok {
                    turns_completed += 1;
                } else {
                    let err = obs
                        .error
                        .clone()
                        .unwrap_or_else(|| format!("HTTP {}", obs.http_status));
                    if error_samples.len() < 4 && !error_samples.contains(&err) {
                        error_samples.push(err);
                    }
                }
                total_prompt_tokens += obs.prompt_tokens.unwrap_or(0);
                total_completion_tokens += obs
                    .completion_tokens
                    .unwrap_or((obs.reasoning_tokens_est + obs.answer_tokens_est) as u64);
                if let Some(t) = obs.ttft_ms {
                    ttfts.push(t);
                }
                if let Some(d) = obs.decode_tok_s {
                    dec_tps.push(d);
                }
                itls.extend_from_slice(&obs.itl_ms);
            }
        }

        let wall_s = cat_start.elapsed().as_secs_f64().max(0.001);
        let after = client.fetch_metrics().await.ok();
        let metrics_delta = match (before, after) {
            (Some(b), Some(a)) => Some(HeliosMetricsDelta::between(&b, &a, wall_s)),
            _ => None,
        };
        if metrics_delta.as_ref().is_some_and(|d| d.learned_drafter) {
            learned_drafter = true;
        }

        let cell = SpeedBenchCategoryCell {
            category,
            prompts_total: records.len(),
            prompts_ok,
            prompts_failed,
            turns_completed,
            concurrency,
            wall_s,
            total_prompt_tokens,
            total_completion_tokens,
            aggregate_tok_s: total_completion_tokens as f64 / wall_s,
            request_decode_tok_s: stats::summarize(&dec_tps),
            ttft_ms: stats::summarize(&ttfts),
            itl_ms: stats::summarize(&itls),
            mean_acceptance_len: metrics_delta
                .as_ref()
                .and_then(|d| d.tokens_per_verify_step),
            mtp_acceptance_rate: metrics_delta.as_ref().and_then(|d| d.mtp_acceptance_rate),
            verify_steps_per_sec: metrics_delta.as_ref().and_then(|d| d.verify_steps_per_sec),
            effective_weight_bandwidth_gb_s: metrics_delta
                .as_ref()
                .and_then(|d| d.effective_weight_bandwidth_gb_s),
            metrics_delta,
            error_samples,
        };

        emit(SuiteEvent::SpeedBenchQualitativeCell(cell.clone()));
        cells.push(cell);
    }

    Ok((
        loaded.source_label,
        loaded.skipped_placeholder_count,
        learned_drafter,
        cells,
    ))
}

async fn run_throughput_track(
    client: &FlareClient,
    model: &ModelInfo,
    cfg: &SpeedBenchRunConfig,
    max_tokens_per_turn: usize,
    cancel: &CancellationToken,
    emit: &(dyn Fn(SuiteEvent) + Send + Sync),
) -> anyhow::Result<(Vec<String>, usize, Vec<String>, bool, Vec<SpeedBenchThroughputCell>)> {
    let requested_isls: Vec<(&'static str, &'static str, usize)> = if cfg.opts.isls.is_empty() {
        match cfg.profile {
            Profile::Quick => vec![
                ("1k", "throughput_1k", 1_024),
                ("8k", "throughput_8k", 8_192),
            ],
            Profile::C1 | Profile::Standard => vec![
                ("1k", "throughput_1k", 1_024),
                ("2k", "throughput_2k", 2_048),
                ("8k", "throughput_8k", 8_192),
                ("16k", "throughput_16k", 16_384),
                ("32k", "throughput_32k", 32_768),
            ],
            Profile::Full => speed_bench_data::THROUGHPUT_ISLS.to_vec(),
        }
    } else {
        cfg.opts
            .isls
            .iter()
            .filter_map(|s| speed_bench_data::normalize_isl_spec(s))
            .collect()
    };

    if requested_isls.is_empty() {
        anyhow::bail!("no valid SPEED-Bench throughput ISL buckets requested (valid: 1k,2k,8k,16k,32k,100k)");
    }

    let levels: Vec<usize> = match model.max_concurrency {
        Some(cap) if cap > 0 => {
            let mut v: Vec<usize> = cfg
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
        _ => cfg.concurrency_levels.clone(),
    };

    let mut sources = Vec::new();
    let mut skipped_placeholders = 0usize;
    let mut skipped_isls = Vec::new();
    let mut learned_drafter = false;
    let mut cells = Vec::new();

    for (isl_label, config_name, isl_tokens) in requested_isls {
        if cancel.is_cancelled() {
            break;
        }
        if let Some(max_len) = model.max_model_len
            && isl_tokens + max_tokens_per_turn > max_len
        {
            skipped_isls.push(format!("{isl_label} (exceeds max_model_len={max_len})"));
            emit(SuiteEvent::Status(format!(
                "SPEED-Bench Throughput: skipping {isl_label} ({isl_tokens} + {max_tokens_per_turn} > max_model_len {max_len})."
            )));
            continue;
        }

        let loaded = speed_bench_data::load_speed_bench_split(
            config_name,
            cfg.opts.data_path.as_deref(),
            cfg.opts.skip_gated,
            emit,
        )
        .await?;
        sources.push(loaded.source_label);
        skipped_placeholders += loaded.skipped_placeholder_count;

        let grouped = speed_bench_data::group_and_select_by_category(
            &loaded.records,
            THROUGHPUT_ENTROPY_ORDER,
            &cfg.opts.entropies,
            None,
        );

        for (entropy_tier, records) in grouped {
            if cancel.is_cancelled() {
                break;
            }
            for &conc in &levels {
                if cancel.is_cancelled() {
                    break;
                }
                let batch_n = match cfg.opts.per_category {
                    Some(0) => records.len(),
                    Some(n) => n.max(conc).min(records.len()),
                    None => match cfg.profile {
                        Profile::Quick => conc,
                        Profile::C1 | Profile::Standard => conc.max(2).min(records.len()),
                        Profile::Full => (conc * 2).max(8).min(records.len()),
                    },
                };

                emit(SuiteEvent::Status(format!(
                    "SPEED-Bench Throughput: {isl_label} · {entropy_tier} @ C{conc} ({batch_n} req, max_tokens={max_tokens_per_turn})..."
                )));

                if let Some(lc) = client.live_counters() {
                    lc.reset_cell((batch_n * max_tokens_per_turn) as u64);
                }

                let before = client.fetch_metrics().await.ok();
                let cell_start = Instant::now();
                let sem = Arc::new(Semaphore::new(conc));
                let mut handles = Vec::with_capacity(batch_n);

                for i in 0..batch_n {
                    if cancel.is_cancelled() {
                        break;
                    }
                    let permit = match Arc::clone(&sem).acquire_owned().await {
                        Ok(p) => p,
                        Err(_) => break,
                    };
                    let rec = records[i % records.len()].clone();
                    let c = client.clone();
                    let model_info = model.clone();
                    let seed = cfg.seed.wrapping_add((isl_tokens as u64) + (conc as u64 * 997) + i as u64);
                    let temp = cfg.temperature;
                    let no_thinking = cfg.no_thinking;
                    let explicit_budget = cfg.explicit_thinking_budget;
                    let cancel_req = cancel.clone();
                    handles.push(tokio::spawn(async move {
                        // Throughput split prompts are single-turn (use turn 0)
                        let turn0 = rec.turns.into_iter().next().unwrap_or_default();
                        let req = build_turn_request(
                            &model_info,
                            vec![json!({"role": "user", "content": turn0})],
                            max_tokens_per_turn,
                            temp,
                            seed,
                            no_thinking,
                            explicit_budget,
                        );
                        let obs = c.chat_completions(&req, Some(&cancel_req)).await;
                        drop(permit);
                        obs
                    }));
                }

                let mut obs_list = Vec::with_capacity(handles.len());
                for h in handles {
                    if let Ok(o) = h.await {
                        obs_list.push(o);
                    }
                }

                let wall_s = cell_start.elapsed().as_secs_f64().max(0.001);
                let after = client.fetch_metrics().await.ok();
                let metrics_delta = match (before, after) {
                    (Some(b), Some(a)) => Some(HeliosMetricsDelta::between(&b, &a, wall_s)),
                    _ => None,
                };
                if metrics_delta.as_ref().is_some_and(|d| d.learned_drafter) {
                    learned_drafter = true;
                }

                let (agg_ovl, agg_sus) =
                    compute_batch_decode_rates(&obs_list, cell_start, wall_s);

                let mut prompts_ok = 0usize;
                let mut prompts_failed = 0usize;
                let mut total_prompt_tokens = 0u64;
                let mut total_completion_tokens = 0u64;
                let mut ttfts = Vec::new();
                let mut itls = Vec::new();
                let mut dec_tps = Vec::new();
                let mut error_samples = Vec::new();

                for obs in &obs_list {
                    if obs.ok {
                        prompts_ok += 1;
                    } else {
                        prompts_failed += 1;
                        let err = obs
                            .error
                            .clone()
                            .unwrap_or_else(|| format!("HTTP {}", obs.http_status));
                        if error_samples.len() < 4 && !error_samples.contains(&err) {
                            error_samples.push(err);
                        }
                    }
                    total_prompt_tokens += obs.prompt_tokens.unwrap_or(0);
                    total_completion_tokens += obs
                        .completion_tokens
                        .unwrap_or((obs.reasoning_tokens_est + obs.answer_tokens_est) as u64);
                    if let Some(t) = obs.ttft_ms {
                        ttfts.push(t);
                    }
                    if let Some(d) = obs.decode_tok_s {
                        dec_tps.push(d);
                    }
                    itls.extend_from_slice(&obs.itl_ms);
                }

                let cell = SpeedBenchThroughputCell {
                    isl_label: isl_label.to_string(),
                    isl_target_tokens: isl_tokens,
                    entropy_tier: entropy_tier.clone(),
                    concurrency: conc,
                    prompts_total: batch_n,
                    prompts_ok,
                    prompts_failed,
                    wall_s,
                    total_prompt_tokens,
                    total_completion_tokens,
                    aggregate_tok_s: agg_ovl,
                    sustained_agg_tok_s: agg_sus,
                    request_decode_tok_s: stats::summarize(&dec_tps),
                    ttft_ms: stats::summarize(&ttfts),
                    itl_ms: stats::summarize(&itls),
                    mean_acceptance_len: metrics_delta
                        .as_ref()
                        .and_then(|d| d.tokens_per_verify_step),
                    mtp_acceptance_rate: metrics_delta.as_ref().and_then(|d| d.mtp_acceptance_rate),
                    verify_steps_per_sec: metrics_delta
                        .as_ref()
                        .and_then(|d| d.verify_steps_per_sec),
                    effective_weight_bandwidth_gb_s: metrics_delta
                        .as_ref()
                        .and_then(|d| d.effective_weight_bandwidth_gb_s),
                    metrics_delta,
                    error_samples,
                };

                emit(SuiteEvent::SpeedBenchThroughputCell(cell.clone()));
                cells.push(cell);
            }
        }
    }

    Ok((
        sources,
        skipped_placeholders,
        skipped_isls,
        learned_drafter,
        cells,
    ))
}

#[allow(clippy::too_many_arguments)]
async fn execute_multiturn_record(
    client: &FlareClient,
    model: &ModelInfo,
    rec: &SpeedBenchRecord,
    max_tokens_per_turn: usize,
    temperature: Option<f64>,
    seed: u64,
    no_thinking: bool,
    explicit_thinking_budget: Option<u32>,
    cancel: &CancellationToken,
) -> Vec<RequestObservation> {
    let mut messages: Vec<serde_json::Value> = Vec::new();
    let mut observations = Vec::with_capacity(rec.turns.len());

    for (turn_idx, user_turn) in rec.turns.iter().enumerate() {
        if cancel.is_cancelled() {
            break;
        }
        messages.push(json!({"role": "user", "content": user_turn}));
        let req = build_turn_request(
            model,
            messages.clone(),
            max_tokens_per_turn,
            temperature,
            seed.wrapping_add(turn_idx as u64),
            no_thinking,
            explicit_thinking_budget,
        );
        let obs = client.chat_completions(&req, Some(cancel)).await;
        let ok = obs.ok;
        let assistant_reply = obs.full_text.clone();
        observations.push(obs);
        if !ok {
            break;
        }
        messages.push(json!({"role": "assistant", "content": assistant_reply}));
    }
    observations
}

fn build_turn_request(
    model: &ModelInfo,
    messages: Vec<serde_json::Value>,
    max_tokens: usize,
    temperature: Option<f64>,
    seed: u64,
    no_thinking: bool,
    explicit_thinking_budget: Option<u32>,
) -> ChatRequest {
    let mut extra = serde_json::Map::new();
    model.apply_thinking_controls(&mut extra, no_thinking, explicit_thinking_budget);
    ChatRequest {
        model: model.id.clone(),
        messages,
        max_tokens: Some(max_tokens),
        temperature,
        seed: Some(seed),
        stream: true,
        stop: None,
        tools: None,
        response_format: None,
        logprobs: None,
        extra: (!extra.is_empty()).then_some(extra),
    }
}

/// Computes `(agg_ovl, agg_sus)` decode-phase-only throughput matching `suites::decode`.
fn compute_batch_decode_rates(
    obs_list: &[RequestObservation],
    batch_start: Instant,
    wall_s: f64,
) -> (f64, f64) {
    let mut first_ts = Vec::new();
    let mut last_ts = Vec::new();
    let mut all_events: Vec<(f64, f64)> = Vec::new();
    let mut total_toks = 0.0_f64;

    for obs in obs_list {
        if !obs.ok || obs.token_instants.len() < 2 {
            continue;
        }
        let n_chunks = obs.token_instants.len();
        let toks = obs
            .completion_tokens
            .map(|t| t as f64)
            .unwrap_or(n_chunks as f64);
        let weight = if n_chunks > 1 {
            (toks - 1.0).max(0.0) / (n_chunks - 1) as f64
        } else {
            1.0
        };
        let t0 = obs.token_instants[0]
            .saturating_duration_since(batch_start)
            .as_secs_f64();
        let t1 = obs.token_instants[n_chunks - 1]
            .saturating_duration_since(batch_start)
            .as_secs_f64();
        first_ts.push(t0);
        last_ts.push(t1);
        total_toks += toks;
        for inst in &obs.token_instants[1..] {
            let t = inst.saturating_duration_since(batch_start).as_secs_f64();
            all_events.push((t, weight));
        }
    }

    if first_ts.is_empty() {
        let fallback = total_toks / wall_s.max(0.001);
        return (fallback, fallback);
    }

    first_ts.sort_by(f64::total_cmp);
    last_ts.sort_by(f64::total_cmp);

    let med_start = first_ts[first_ts.len() / 2];
    let max_end = *last_ts.last().unwrap();
    let sus_span = (max_end - med_start).max(0.001);
    let sus_toks: f64 = all_events
        .iter()
        .filter(|&&(t, _)| t >= med_start && t <= max_end)
        .map(|&(_, w)| w)
        .sum();
    let agg_sus = sus_toks / sus_span;

    let ovl_start = *first_ts.last().unwrap();
    let ovl_end = first_ts
        .len()
        .gt(&1)
        .then_some(last_ts[0])
        .unwrap_or(max_end);
    let agg_ovl = if ovl_end > ovl_start + 0.05 {
        let ovl_toks: f64 = all_events
            .iter()
            .filter(|&&(t, _)| t > ovl_start && t <= ovl_end)
            .map(|&(_, w)| w)
            .sum();
        ovl_toks / (ovl_end - ovl_start)
    } else {
        agg_sus
    };

    (agg_ovl, agg_sus)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn computes_decode_overlap_and_sustained_rates() {
        let base = Instant::now();
        let mk = |start_ms: u64, steps: usize, step_ms: u64| {
            let instants: Vec<Instant> = (0..steps)
                .map(|i| base + std::time::Duration::from_millis(start_ms + i as u64 * step_ms))
                .collect();
            RequestObservation {
                ok: true,
                completion_tokens: Some(steps as u64),
                token_instants: instants,
                ..Default::default()
            }
        };
        // Two streams at 50 tok/s each (20ms/tok) -> 100 tok/s combined during full overlap
        let obs = vec![mk(100, 51, 20), mk(200, 51, 20)];
        let (ovl, sus) = compute_batch_decode_rates(&obs, base, 1.5);
        assert!((ovl - 100.0).abs() < 5.0, "ovl={ovl}");
        assert!(sus > 75.0 && sus <= 105.0, "sus={sus}");
    }
}
