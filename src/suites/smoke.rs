use std::time::{Duration, Instant};

use serde_json::json;
use tokio_util::sync::CancellationToken;

use crate::client::{AnthropicRequest, ChatRequest, CompletionRequest, FlareClient, ResponsesRequest};
use crate::models::{
    ApiProtocol, EngineKind, HeliosMetricsDelta, ModelInfo, SmokeCheckResult, SmokeSuiteResult,
};
use crate::prompts;
use crate::suites::SuiteEvent;

/// Runs comprehensive smoke tests across all Hyperflare APIs, streaming & non-streaming,
/// tool calling, structured outputs, stop sequences, logprobs/batch-invariance, cancellation+KV
/// page recovery, and optional vision if advertised by `/v1/models`.
pub async fn run_smoke_suite(
    client: &FlareClient,
    model: &ModelInfo,
    seed: u64,
    cancel: &CancellationToken,
    emit: &(dyn Fn(SuiteEvent) + Send + Sync),
) -> SmokeSuiteResult {
    let mut checks = Vec::new();
    let before = client.fetch_metrics().await.ok();
    let start_all = Instant::now();

    let push = |checks: &mut Vec<SmokeCheckResult>, res: SmokeCheckResult| {
        emit(SuiteEvent::SmokeCheck(res.clone()));
        checks.push(res);
    };

    // 1. /v1/completions (streaming + non-streaming)
    for &stream in &[false, true] {
        if cancel.is_cancelled() {
            break;
        }
        let req = CompletionRequest {
            model: model.id.clone(),
            prompt: "The capital of France is".into(),
            max_tokens: 16,
            temperature: None,
            seed: Some(seed),
            stream,
            stop: None,
            logprobs: None,
        };
        let obs = client.completions(&req, Some(cancel)).await;
        let passed = obs.ok && obs.hygiene.is_clean() && obs.malformed_sse_chunks == 0;
        let detail = if passed {
            format!(
                "tok={} ttft={} preview={:?}",
                obs.completion_tokens.unwrap_or(0),
                fmt_opt_ms(obs.ttft_ms),
                obs.text_preview
            )
        } else {
            obs.error
                .clone()
                .unwrap_or_else(|| obs.hygiene.notes.join("; "))
        };
        push(
            &mut checks,
            SmokeCheckResult {
                name: format!(
                    "Completions ({})",
                    if stream { "stream" } else { "non-stream" }
                ),
                protocol: Some(ApiProtocol::Completions),
                passed,
                skipped: false,
                soft_warning: false,
                latency_ms: obs.total_ms,
                detail,
            },
        );
    }

    // 2. /v1/chat/completions (non-stream + stream)
    for &stream in &[false, true] {
        if cancel.is_cancelled() {
            break;
        }
        let mut req = ChatRequest::simple(
            &model.id,
            "Reply with the single word ASTROLABE and nothing else.",
            32,
        );
        req.stream = stream;
        req.seed = Some(seed);
        let obs = client.chat_completions(&req, Some(cancel)).await;
        let has_usage = obs.prompt_tokens.is_some() && obs.completion_tokens.is_some();
        let passed = obs.ok && obs.hygiene.is_clean() && obs.malformed_sse_chunks == 0;
        let detail = if passed {
            format!(
                "prompt={} comp={} usage_ok={} ttft={} preview={:?}",
                obs.prompt_tokens.unwrap_or(0),
                obs.completion_tokens.unwrap_or(0),
                has_usage,
                fmt_opt_ms(obs.ttft_ms),
                obs.text_preview
            )
        } else {
            obs.error
                .clone()
                .unwrap_or_else(|| obs.hygiene.notes.join("; "))
        };
        push(
            &mut checks,
            SmokeCheckResult {
                name: format!(
                    "Chat Completions ({})",
                    if stream { "stream" } else { "non-stream" }
                ),
                protocol: Some(ApiProtocol::ChatCompletions),
                passed,
                skipped: false,
                soft_warning: !has_usage,
                latency_ms: obs.total_ms,
                detail,
            },
        );
    }

    // 3. /v1/messages (Anthropic API stream + non-stream) + /v1/messages/count_tokens
    for &stream in &[false, true] {
        if cancel.is_cancelled() {
            break;
        }
        let req = AnthropicRequest {
            model: model.id.clone(),
            messages: vec![json!({"role": "user", "content": "Say hello in three words."})],
            system: Some("You are a concise observatory assistant.".into()),
            max_tokens: 48,
            temperature: None,
            stream,
            stop_sequences: None,
            tools: None,
        };
        let obs = client.anthropic_messages(&req, Some(cancel)).await;
        let passed = obs.ok && obs.hygiene.is_clean() && obs.malformed_sse_chunks == 0;
        let skip = !passed && should_skip_optional_status(model, obs.http_status);
        let detail = if skip {
            format!("not supported by {}", model.engine.label())
        } else if passed {
            format!(
                "in={} out={} ttft={} preview={:?}",
                obs.prompt_tokens.unwrap_or(0),
                obs.completion_tokens.unwrap_or(0),
                fmt_opt_ms(obs.ttft_ms),
                obs.text_preview
            )
        } else {
            obs.error
                .clone()
                .unwrap_or_else(|| obs.hygiene.notes.join("; "))
        };
        push(
            &mut checks,
            SmokeCheckResult {
                name: format!(
                    "Anthropic Messages ({})",
                    if stream { "stream" } else { "non-stream" }
                ),
                protocol: Some(ApiProtocol::AnthropicMessages),
                passed: passed || skip,
                skipped: skip,
                soft_warning: false,
                latency_ms: obs.total_ms,
                detail,
            },
        );
    }

    if !cancel.is_cancelled() {
        let t0 = Instant::now();
        let ct_res = client
            .count_tokens(
                &model.id,
                &[json!({"role": "user", "content": "Measure exact token count for Astrolabe."})],
            )
            .await;
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        let (passed, skipped, detail) = match ct_res {
            Ok(n) if n > 0 => (true, false, format!("input_tokens={n}")),
            Ok(n) => (false, false, format!("unexpected token count {n}")),
            Err(e) => {
                let msg = e.to_string();
                if should_skip_optional_error(model, &msg) {
                    (true, true, format!("not supported by {}", model.engine.label()))
                } else {
                    (false, false, msg)
                }
            }
        };
        push(
            &mut checks,
            SmokeCheckResult {
                name: "Anthropic count_tokens".into(),
                protocol: Some(ApiProtocol::AnthropicMessages),
                passed,
                skipped,
                soft_warning: false,
                latency_ms: ms,
                detail,
            },
        );
    }

    // 4. /v1/responses (OpenAI Responses API)
    if !cancel.is_cancelled() {
        let req = ResponsesRequest {
            model: model.id.clone(),
            input: "Name one bright star in Orion.".into(),
            max_output_tokens: 48,
            temperature: None,
            stream: true,
        };
        let obs = client.responses(&req, Some(cancel)).await;
        let passed = obs.ok && obs.hygiene.is_clean();
        let skip = !passed && should_skip_optional_status(model, obs.http_status);
        push(
            &mut checks,
            SmokeCheckResult {
                name: "Responses API (stream)".into(),
                protocol: Some(ApiProtocol::Responses),
                passed: passed || skip,
                skipped: skip,
                soft_warning: false,
                latency_ms: obs.total_ms,
                detail: if skip {
                    format!("not supported by {}", model.engine.label())
                } else if passed {
                    format!("ttft={} preview={:?}", fmt_opt_ms(obs.ttft_ms), obs.text_preview)
                } else {
                    obs.error.unwrap_or_else(|| obs.hygiene.notes.join("; "))
                },
            },
        );
    }

    // 5. OpenAI Chat Tool Call + Multi-Turn tool_result round-trip
    if !cancel.is_cancelled() {
        let mut req1 = ChatRequest::simple(
            &model.id,
            "Use get_observatory_telemetry to check Mauna Kea in celsius.",
            160,
        );
        req1.stream = false;
        req1.seed = Some(seed);
        req1.tools = Some(vec![prompts::openai_weather_tool()]);
        let obs1 = client.chat_completions(&req1, Some(cancel)).await;
        let called_tool = obs1.ok && obs1.tool_calls_seen > 0;

        let (passed, soft_warning, total_ms, detail) = if called_tool {
            // Execute turn 2 with a tool_result message
            let req2 = ChatRequest {
                model: model.id.clone(),
                messages: vec![
                    json!({"role": "user", "content": "Use get_observatory_telemetry to check Mauna Kea in celsius."}),
                    json!({
                        "role": "assistant",
                        "content": null,
                        "tool_calls": [{
                            "id": "call_astro_1",
                            "type": "function",
                            "function": {
                                "name": "get_observatory_telemetry",
                                "arguments": "{\"site\":\"Mauna Kea\",\"unit\":\"celsius\"}"
                            }
                        }]
                    }),
                    json!({
                        "role": "tool",
                        "tool_call_id": "call_astro_1",
                        "content": "{\"site\":\"Mauna Kea\",\"temp_c\":2.4,\"seeing_arcsec\":0.45}"
                    }),
                ],
                max_tokens: Some(96),
                temperature: None,
                seed: Some(seed),
                stream: false,
                stop: None,
                tools: Some(vec![prompts::openai_weather_tool()]),
                response_format: None,
                logprobs: None,
                extra: None,
            };
            let obs2 = client.chat_completions(&req2, Some(cancel)).await;
            let ok2 = obs2.ok && obs2.hygiene.is_clean();
            (
                ok2,
                false,
                obs1.total_ms + obs2.total_ms,
                if ok2 {
                    format!(
                        "tool_calls={} -> turn2 ok: {:?}",
                        obs1.tool_calls_seen, obs2.text_preview
                    )
                } else {
                    format!(
                        "turn1 tool_call ok, turn2 failed: {}",
                        obs2.error.unwrap_or_default()
                    )
                },
            )
        } else if obs1.ok {
            (
                true,
                true,
                obs1.total_ms,
                format!(
                    "HTTP 200 but model emitted text instead of tool_call (model-dependent): {:?}",
                    obs1.text_preview
                ),
            )
        } else {
            (
                false,
                false,
                obs1.total_ms,
                obs1.error.unwrap_or_else(|| "tool call failed".into()),
            )
        };

        push(
            &mut checks,
            SmokeCheckResult {
                name: "Tool Call Roundtrip (Chat)".into(),
                protocol: Some(ApiProtocol::ChatCompletions),
                passed,
                skipped: false,
                soft_warning,
                latency_ms: total_ms,
                detail,
            },
        );
    }

    // 6. Anthropic Tool Call
    if !cancel.is_cancelled() {
        let req = AnthropicRequest {
            model: model.id.clone(),
            messages: vec![json!({
                "role": "user",
                "content": "Call get_observatory_telemetry for Paranal in celsius."
            })],
            system: None,
            max_tokens: 160,
            temperature: None,
            stream: false,
            stop_sequences: None,
            tools: Some(vec![prompts::anthropic_weather_tool()]),
        };
        let obs = client.anthropic_messages(&req, Some(cancel)).await;
        let called = obs.ok && obs.tool_calls_seen > 0;
        let (passed, skipped, soft_warning, detail) = if called {
            (true, false, false, format!("tool_use blocks={}", obs.tool_calls_seen))
        } else if obs.ok {
            (
                true,
                false,
                true,
                format!(
                    "HTTP 200 without tool_use (model-dependent): {:?}",
                    obs.text_preview
                ),
            )
        } else if should_skip_optional_status(model, obs.http_status) {
            (
                true,
                true,
                false,
                format!("not supported by {}", model.engine.label()),
            )
        } else {
            (false, false, false, obs.error.unwrap_or_default())
        };
        push(
            &mut checks,
            SmokeCheckResult {
                name: "Tool Call (Anthropic)".into(),
                protocol: Some(ApiProtocol::AnthropicMessages),
                passed,
                skipped,
                soft_warning,
                latency_ms: obs.total_ms,
                detail,
            },
        );
    }

    // 7. Structured Output (JSON Schema)
    if !cancel.is_cancelled() {
        let mut req = ChatRequest::simple(
            &model.id,
            "Return Sirius as a JSON object with star, spectral_class, and distance_ly.",
            512,
        );
        req.stream = false;
        req.seed = Some(seed);
        req.response_format = Some(prompts::smoke_json_schema());
        let obs = client.chat_completions(&req, Some(cancel)).await;
        let valid_json = obs.ok
            && serde_json::from_str::<serde_json::Value>(obs.full_text.trim())
                .ok()
                .is_some_and(|v| {
                    v.get("star").is_some()
                        && v.get("spectral_class").is_some()
                        && v.get("distance_ly").is_some()
                });
        let detail = if valid_json {
            format!("valid schema JSON: {:?}", obs.text_preview)
        } else if !obs.ok {
            obs.error.unwrap_or_default()
        } else {
            format!("output did not parse as expected schema: {:?}", obs.text_preview)
        };
        push(
            &mut checks,
            SmokeCheckResult {
                name: "Structured Output (json_schema)".into(),
                protocol: Some(ApiProtocol::ChatCompletions),
                passed: valid_json,
                skipped: false,
                soft_warning: false,
                latency_ms: obs.total_ms,
                detail,
            },
        );
    }

    // 8. Stop Sequence enforcement
    if !cancel.is_cancelled() {
        let mut req = ChatRequest::simple(
            &model.id,
            "Count from 1 to 10 separated by commas: 1, 2, 3, 4, 5, 6, 7, 8, 9, 10",
            64,
        );
        req.stream = false;
        req.seed = Some(seed);
        req.stop = Some(vec!["5".into()]);
        let obs = client.chat_completions(&req, Some(cancel)).await;
        let stop_honored = obs.ok && !obs.full_text.contains('5');
        push(
            &mut checks,
            SmokeCheckResult {
                name: "Stop Sequence Enforcement".into(),
                protocol: Some(ApiProtocol::ChatCompletions),
                passed: stop_honored,
                skipped: false,
                soft_warning: false,
                latency_ms: obs.total_ms,
                detail: if stop_honored {
                    format!("stopped cleanly: {:?}", obs.text_preview)
                } else {
                    obs.error
                        .unwrap_or_else(|| format!("stop string '5' leaked into {:?}", obs.text_preview))
                },
            },
        );
    }

    // 9. Logprobs & Batch-Invariance / Greedy Determinism
    if !cancel.is_cancelled() {
        let mut req_a = ChatRequest::simple(
            &model.id,
            "List the first six prime numbers separated by spaces.",
            32,
        );
        req_a.stream = false;
        req_a.temperature = None;
        req_a.seed = Some(seed);
        if model.allow_logprobs {
            req_a.logprobs = Some(model.max_top_logprobs.unwrap_or(2).min(2));
        }

        let obs_c1 = client.chat_completions(&req_a, Some(cancel)).await;
        // Run identical request concurrently with 2 sibling requests to probe batch invariance.
        let sibling = ChatRequest::simple(
            &model.id,
            "Describe solar granulation in two concise sentences.",
            64,
        );
        let (obs_batched, _, _) = tokio::join!(
            client.chat_completions(&req_a, Some(cancel)),
            client.chat_completions(&sibling, Some(cancel)),
            client.chat_completions(&sibling, Some(cancel)),
        );

        let finite_lps = obs_c1
            .top_logprobs_sample
            .iter()
            .chain(obs_batched.top_logprobs_sample.iter())
            .all(|(_, lp)| lp.is_finite());
        let exact_match = obs_c1.ok && obs_batched.ok && obs_c1.full_text == obs_batched.full_text;
        let both_ok = obs_c1.ok && obs_batched.ok && finite_lps;
        let detail = if both_ok {
            format!(
                "c1==batched:{} logprobs_sampled:{} finite:{}",
                exact_match,
                obs_c1.top_logprobs_sample.len(),
                finite_lps
            )
        } else {
            obs_c1
                .error
                .or(obs_batched.error)
                .unwrap_or_else(|| "non-finite logprob detected".into())
        };
        push(
            &mut checks,
            SmokeCheckResult {
                name: "Seed Determinism & Logprobs".into(),
                protocol: Some(ApiProtocol::ChatCompletions),
                passed: both_ok,
                skipped: false,
                soft_warning: both_ok && !exact_match,
                latency_ms: obs_c1.total_ms + obs_batched.total_ms,
                detail,
            },
        );
    }

    // 10. Mid-Stream Client Cancellation & KV Page Recovery
    if !cancel.is_cancelled() {
        let m_before = client.fetch_metrics().await.ok();
        let t0 = Instant::now();
        let mut req = ChatRequest::simple(
            &model.id,
            "Write a long 800-word essay about radio interferometry.",
            512,
        );
        req.stream = true;
        let _aborted = client.chat_abort_mid_stream(&req, 5).await;
        tokio::time::sleep(Duration::from_millis(400)).await;
        let still_healthy = client.check_health().await.unwrap_or(false);
        let m_after = client.fetch_metrics().await.ok();
        let elapsed = t0.elapsed().as_secs_f64() * 1000.0;

        let (pages_ok, page_note) = match (m_before, m_after) {
            (Some(b), Some(a)) if a.total_pages > 0 && a.page_tokens == 0 => {
                let used_pct = (a.total_pages.saturating_sub(a.free_pages) as f64
                    / a.total_pages as f64)
                    * 100.0;
                let ok = a.active == 0 && a.free_pages > 0;
                (
                    ok,
                    format!(
                        "active:{}->{} kv_used:{used_pct:.1}%",
                        b.active, a.active
                    ),
                )
            }
            (Some(b), Some(a)) if a.total_pages > 0 => {
                let accounted_after = a.free_pages + a.cached_pages;
                let ok = a.active == 0 && accounted_after <= a.total_pages && a.free_pages > 0;
                (
                    ok,
                    format!(
                        "active:{}->{} free:{}/{} cached:{}",
                        b.active, a.active, a.free_pages, a.total_pages, a.cached_pages
                    ),
                )
            }
            (Some(b), Some(a)) => (
                a.active == 0,
                format!("active:{}->{} (no KV pool telemetry)", b.active, a.active),
            ),
            _ => (true, "metrics unavailable; health ok".into()),
        };

        push(
            &mut checks,
            SmokeCheckResult {
                name: "Mid-Stream Cancel & KV Recovery".into(),
                protocol: Some(ApiProtocol::ChatCompletions),
                passed: still_healthy && pages_ok,
                skipped: false,
                soft_warning: false,
                latency_ms: elapsed,
                detail: format!("healthy={still_healthy} {page_note}"),
            },
        );
    }

    // 11. Optional Vision Smoke (auto-runs only when /v1/models advertises "image" modality)
    if !cancel.is_cancelled() {
        if model.supports_vision() {
            let png = prompts::tiny_red_png_data_uri();
            let req = ChatRequest {
                model: model.id.clone(),
                messages: vec![json!({
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "What single color is this image?"},
                        {"type": "image_url", "image_url": {"url": png}}
                    ]
                })],
                max_tokens: Some(32),
                temperature: None,
                seed: Some(seed),
                stream: false,
                stop: None,
                tools: None,
                response_format: None,
                logprobs: None,
                extra: None,
            };
            let obs = client.chat_completions(&req, Some(cancel)).await;
            push(
                &mut checks,
                SmokeCheckResult {
                    name: "Vision Input Smoke".into(),
                    protocol: Some(ApiProtocol::ChatCompletions),
                    passed: obs.ok && obs.hygiene.is_clean(),
                    skipped: false,
                    soft_warning: false,
                    latency_ms: obs.total_ms,
                    detail: if obs.ok {
                        format!("preview={:?}", obs.text_preview)
                    } else {
                        obs.error.unwrap_or_default()
                    },
                },
            );
        } else {
            push(
                &mut checks,
                SmokeCheckResult {
                    name: "Vision Input Smoke".into(),
                    protocol: Some(ApiProtocol::ChatCompletions),
                    passed: true,
                    skipped: true,
                    soft_warning: false,
                    latency_ms: 0.0,
                    detail: "skipped (text-only model)".into(),
                },
            );
        }
    }

    let after = client.fetch_metrics().await.ok();
    let metrics_delta = match (before, after) {
        (Some(b), Some(a)) => Some(HeliosMetricsDelta::between(
            &b,
            &a,
            start_all.elapsed().as_secs_f64(),
        )),
        _ => None,
    };

    SmokeSuiteResult {
        checks,
        metrics_delta,
    }
}

fn should_skip_optional_status(model: &ModelInfo, status: u16) -> bool {
    !matches!(model.engine, EngineKind::Flare | EngineKind::Gufo)
        && matches!(status, 404 | 405 | 501)
}

fn should_skip_optional_error(model: &ModelInfo, err: &str) -> bool {
    if matches!(model.engine, EngineKind::Flare | EngineKind::Gufo) {
        return false;
    }
    let lower = err.to_ascii_lowercase();
    lower.contains("http 404")
        || lower.contains("http 405")
        || lower.contains("http 501")
        || lower.contains("not implemented")
        || lower.contains("not found")
}

fn fmt_opt_ms(v: Option<f64>) -> String {
    v.map(|m| format!("{m:.1}ms"))
        .unwrap_or_else(|| "--".into())
}
