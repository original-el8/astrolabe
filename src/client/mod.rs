pub mod calibrate;

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow, bail};
use futures_util::StreamExt;
use reqwest::header::{ACCEPT, AUTHORIZATION, CONTENT_TYPE, HeaderMap, HeaderValue};
use serde_json::{Value, json};
use tokio_util::sync::CancellationToken;

use crate::hygiene;
use crate::models::{
    ApiProtocol, HeliosMetrics, ModelInfo, ObservedToolCall, RequestObservation,
};
use crate::stats;

/// Lock-free atomic counters updated on every streamed SSE chunk so the TUI can render
/// real-time tok/s, thinking-vs-content phase, and progress bars without waiting for completion.
#[derive(Default, Debug)]
pub struct LiveCounters {
    pub active_requests: AtomicU64,
    pub total_chunks: AtomicU64,
    pub reasoning_chunks: AtomicU64,
    pub answer_chunks: AtomicU64,
    pub cell_reasoning: AtomicU64,
    pub cell_answer: AtomicU64,
    pub cell_target_tokens: AtomicU64,
}

impl LiveCounters {
    pub fn reset_cell(&self, target_tokens: u64) {
        self.cell_reasoning.store(0, Ordering::Relaxed);
        self.cell_answer.store(0, Ordering::Relaxed);
        self.cell_target_tokens
            .store(target_tokens, Ordering::Relaxed);
    }
}

struct ActiveGuard(Option<Arc<LiveCounters>>);
impl Drop for ActiveGuard {
    fn drop(&mut self) {
        if let Some(ref c) = self.0 {
            c.active_requests.fetch_sub(1, Ordering::Relaxed);
        }
    }
}

#[derive(Clone)]
pub struct FlareClient {
    base_url: String,
    api_key: Option<String>,
    http: reqwest::Client,
    live: Option<Arc<LiveCounters>>,
}

#[derive(Clone, Debug)]
pub struct ChatRequest {
    pub model: String,
    pub messages: Vec<Value>,
    /// When `None`, `max_tokens` is omitted from the request body so generation runs unbounded to EOS.
    pub max_tokens: Option<usize>,
    /// When `None`, `temperature` is omitted so the server uses its model-card reference default.
    pub temperature: Option<f64>,
    pub seed: Option<u64>,
    pub stream: bool,
    pub stop: Option<Vec<String>>,
    pub tools: Option<Vec<Value>>,
    pub response_format: Option<Value>,
    pub logprobs: Option<usize>,
    pub extra: Option<serde_json::Map<String, Value>>,
}

impl ChatRequest {
    pub fn simple(model: impl Into<String>, user_prompt: impl Into<String>, max_tokens: usize) -> Self {
        Self {
            model: model.into(),
            messages: vec![json!({"role": "user", "content": user_prompt.into()})],
            max_tokens: Some(max_tokens),
            temperature: None,
            seed: Some(42),
            stream: true,
            stop: None,
            tools: None,
            response_format: None,
            logprobs: None,
            extra: None,
        }
    }

    pub fn unbounded(
        model: impl Into<String>,
        system_prompt: impl Into<String>,
        user_prompt: impl Into<String>,
    ) -> Self {
        Self {
            model: model.into(),
            messages: vec![
                json!({"role": "system", "content": system_prompt.into()}),
                json!({"role": "user", "content": user_prompt.into()}),
            ],
            max_tokens: None,
            temperature: None,
            seed: Some(42),
            stream: true,
            stop: None,
            tools: None,
            response_format: None,
            logprobs: None,
            extra: None,
        }
    }
}

#[derive(Clone, Debug)]
pub struct CompletionRequest {
    pub model: String,
    pub prompt: String,
    pub max_tokens: usize,
    /// When `None`, `temperature` is omitted so the server uses its model-card reference default.
    pub temperature: Option<f64>,
    pub seed: Option<u64>,
    pub stream: bool,
    pub stop: Option<Vec<String>>,
    pub logprobs: Option<usize>,
}

#[derive(Clone, Debug)]
pub struct AnthropicRequest {
    pub model: String,
    pub messages: Vec<Value>,
    pub system: Option<String>,
    pub max_tokens: usize,
    /// When `None`, `temperature` is omitted so the server uses its model-card reference default.
    pub temperature: Option<f64>,
    pub stream: bool,
    pub stop_sequences: Option<Vec<String>>,
    pub tools: Option<Vec<Value>>,
}

#[derive(Clone, Debug)]
pub struct ResponsesRequest {
    pub model: String,
    pub input: String,
    pub max_output_tokens: usize,
    /// When `None`, `temperature` is omitted so the server uses its model-card reference default.
    pub temperature: Option<f64>,
    pub stream: bool,
}

impl FlareClient {
    pub fn new(base_url: &str, api_key: Option<String>) -> Result<Self> {
        let http = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(10))
            .timeout(Duration::from_secs(1800))
            .pool_max_idle_per_host(64)
            .build()
            .context("failed to build reqwest client")?;
        Ok(Self {
            base_url: base_url.trim_end_matches('/').to_string(),
            api_key,
            http,
            live: None,
        })
    }

    pub fn with_live_counters(mut self, live: Arc<LiveCounters>) -> Self {
        self.live = Some(live);
        self
    }

    pub fn live_counters(&self) -> Option<&Arc<LiveCounters>> {
        self.live.as_ref()
    }

    #[allow(dead_code)]
    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    fn auth_headers(&self, anthropic: bool) -> HeaderMap {
        let mut h = HeaderMap::new();
        h.insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
        if let Some(ref key) = self.api_key {
            if let Ok(v) = HeaderValue::from_str(&format!("Bearer {key}")) {
                h.insert(AUTHORIZATION, v);
            }
            if anthropic && let Ok(v) = HeaderValue::from_str(key) {
                h.insert("x-api-key", v);
            }
        }
        if anthropic {
            h.insert("anthropic-version", HeaderValue::from_static("2023-06-01"));
        }
        h
    }

    pub async fn check_health(&self) -> Result<bool> {
        let url = format!("{}/health", self.base_url);
        let resp = self
            .http
            .get(&url)
            .timeout(Duration::from_secs(3))
            .send()
            .await?;
        Ok(resp.status().is_success())
    }

    pub async fn fetch_metrics(&self) -> Result<HeliosMetrics> {
        let url = format!("{}/metrics?format=json", self.base_url);
        let resp = self
            .http
            .get(&url)
            .header(ACCEPT, "application/json")
            .timeout(Duration::from_secs(3))
            .send()
            .await?;
        if !resp.status().is_success() {
            bail!("GET /metrics returned HTTP {}", resp.status());
        }
        let metrics: HeliosMetrics = resp.json().await?;
        Ok(metrics)
    }

    pub async fn fetch_models(&self) -> Result<(Vec<ModelInfo>, Value)> {
        let url = format!("{}/v1/models", self.base_url);
        let resp = self
            .http
            .get(&url)
            .headers(self.auth_headers(false))
            .timeout(Duration::from_secs(5))
            .send()
            .await?;
        let status = resp.status();
        if !status.is_success() {
            let body = resp.text().await.unwrap_or_default();
            bail!("GET /v1/models returned HTTP {status}: {body}");
        }
        let raw: Value = resp.json().await?;
        let mut models = Vec::new();
        for card in raw["data"].as_array().into_iter().flatten() {
            let flare = &card["flare"];
            let allow_logprobs = card["permission"]
                .as_array()
                .and_then(|arr| arr.first())
                .and_then(|p| p["allow_logprobs"].as_bool())
                .unwrap_or(false)
                || flare["max_top_logprobs"].as_u64().unwrap_or(0) > 0;
            let input_modalities = flare["input_modalities"]
                .as_array()
                .map(|arr| {
                    arr.iter()
                        .filter_map(|v| v.as_str().map(str::to_owned))
                        .collect()
                })
                .unwrap_or_else(|| vec!["text".into()]);

            let default_temperature = flare["sampling_defaults"]["temperature"].as_f64();
            let has_sampling_ranges = flare.get("sampling_ranges").is_some_and(|v| v.is_object());
            let temperature_range = flare["sampling_ranges"]["temperature"]
                .as_object()
                .and_then(|obj| Some((obj.get("min")?.as_f64()?, obj.get("max")?.as_f64()?)));

            models.push(ModelInfo {
                id: card["id"].as_str().unwrap_or_default().to_string(),
                root: card["root"].as_str().map(str::to_owned),
                max_model_len: card["max_model_len"].as_u64().map(|v| v as usize),
                allow_logprobs,
                max_top_logprobs: flare["max_top_logprobs"].as_u64().map(|v| v as usize),
                max_concurrency: flare["max_concurrency"].as_u64().map(|v| v as usize),
                prefill_chunk_size: flare["prefill_chunk_size"].as_u64().map(|v| v as usize),
                default_max_tokens: flare["default_max_tokens"].as_u64().map(|v| v as usize),
                thinking_token_budget: flare["thinking_token_budget"].as_u64().map(|v| v as u32),
                input_modalities,
                vocab_size: flare["vocab_size"].as_u64().map(|v| v as usize),
                default_temperature,
                temperature_range,
                has_sampling_ranges,
            });
        }
        Ok((models, raw))
    }

    /// Calls Anthropic `POST /v1/messages/count_tokens` to get exact server-side token count.
    pub async fn count_tokens(&self, model: &str, messages: &[Value]) -> Result<usize> {
        let url = format!("{}/v1/messages/count_tokens", self.base_url);
        let body = json!({
            "model": model,
            "messages": messages,
        });
        let resp = self
            .http
            .post(&url)
            .headers(self.auth_headers(true))
            .json(&body)
            .timeout(Duration::from_secs(30))
            .send()
            .await?;
        let status = resp.status();
        if !status.is_success() {
            let txt = resp.text().await.unwrap_or_default();
            bail!("count_tokens HTTP {status}: {txt}");
        }
        let val: Value = resp.json().await?;
        val["input_tokens"]
            .as_u64()
            .map(|n| n as usize)
            .ok_or_else(|| anyhow!("count_tokens response missing input_tokens: {val}"))
    }

    pub async fn chat_completions(
        &self,
        req: &ChatRequest,
        cancel: Option<&CancellationToken>,
    ) -> RequestObservation {
        let mut body = json!({
            "model": req.model,
            "messages": req.messages,
            "stream": req.stream,
        });
        let obj = body.as_object_mut().unwrap();
        if let Some(t) = req.temperature {
            obj.insert("temperature".into(), json!(t));
        }
        if let Some(mt) = req.max_tokens {
            obj.insert("max_tokens".into(), json!(mt));
        }
        if req.stream {
            obj.insert("stream_options".into(), json!({"include_usage": true}));
        }
        if let Some(seed) = req.seed {
            obj.insert("seed".into(), json!(clamp_openai_seed(seed)));
        }
        if let Some(ref stop) = req.stop {
            obj.insert("stop".into(), json!(stop));
        }
        if let Some(ref tools) = req.tools {
            obj.insert("tools".into(), json!(tools));
        }
        if let Some(ref rf) = req.response_format {
            obj.insert("response_format".into(), rf.clone());
        }
        if let Some(top_lp) = req.logprobs {
            obj.insert("logprobs".into(), json!(true));
            if top_lp > 0 {
                obj.insert("top_logprobs".into(), json!(top_lp));
            }
        }
        if let Some(ref extra) = req.extra {
            for (k, v) in extra {
                obj.insert(k.clone(), v.clone());
            }
        }

        self.execute_request(
            ApiProtocol::ChatCompletions,
            "/v1/chat/completions",
            false,
            req.stream,
            body,
            cancel,
            None,
        )
        .await
    }

    pub async fn completions(
        &self,
        req: &CompletionRequest,
        cancel: Option<&CancellationToken>,
    ) -> RequestObservation {
        let mut body = json!({
            "model": req.model,
            "prompt": req.prompt,
            "max_tokens": req.max_tokens,
            "stream": req.stream,
        });
        let obj = body.as_object_mut().unwrap();
        if let Some(t) = req.temperature {
            obj.insert("temperature".into(), json!(t));
        }
        if req.stream {
            obj.insert("stream_options".into(), json!({"include_usage": true}));
        }
        if let Some(seed) = req.seed {
            obj.insert("seed".into(), json!(clamp_openai_seed(seed)));
        }
        if let Some(ref stop) = req.stop {
            obj.insert("stop".into(), json!(stop));
        }
        if let Some(lp) = req.logprobs {
            obj.insert("logprobs".into(), json!(lp));
        }

        self.execute_request(
            ApiProtocol::Completions,
            "/v1/completions",
            false,
            req.stream,
            body,
            cancel,
            None,
        )
        .await
    }

    pub async fn anthropic_messages(
        &self,
        req: &AnthropicRequest,
        cancel: Option<&CancellationToken>,
    ) -> RequestObservation {
        let mut body = json!({
            "model": req.model,
            "messages": req.messages,
            "max_tokens": req.max_tokens,
            "stream": req.stream,
        });
        let obj = body.as_object_mut().unwrap();
        if let Some(t) = req.temperature {
            obj.insert("temperature".into(), json!(t));
        }
        if let Some(ref sys) = req.system {
            obj.insert("system".into(), json!(sys));
        }
        if let Some(ref stops) = req.stop_sequences {
            obj.insert("stop_sequences".into(), json!(stops));
        }
        if let Some(ref tools) = req.tools {
            obj.insert("tools".into(), json!(tools));
        }

        self.execute_request(
            ApiProtocol::AnthropicMessages,
            "/v1/messages",
            true,
            req.stream,
            body,
            cancel,
            None,
        )
        .await
    }

    pub async fn responses(
        &self,
        req: &ResponsesRequest,
        cancel: Option<&CancellationToken>,
    ) -> RequestObservation {
        let mut body = json!({
            "model": req.model,
            "input": req.input,
            "max_output_tokens": req.max_output_tokens,
            "stream": req.stream,
        });
        if let Some(t) = req.temperature {
            body.as_object_mut()
                .unwrap()
                .insert("temperature".into(), json!(t));
        }

        self.execute_request(
            ApiProtocol::Responses,
            "/v1/responses",
            false,
            req.stream,
            body,
            cancel,
            None,
        )
        .await
    }

    /// Deliberately aborts an SSE stream after receiving `abort_after_chunks` chunks to test
    /// Helios cancellation handling and KV-page release.
    pub async fn chat_abort_mid_stream(
        &self,
        req: &ChatRequest,
        abort_after_chunks: usize,
    ) -> RequestObservation {
        let mut body = json!({
            "model": req.model,
            "messages": req.messages,
            "stream": true,
        });
        let obj = body.as_object_mut().unwrap();
        if let Some(mt) = req.max_tokens {
            obj.insert("max_tokens".into(), json!(mt));
        }
        if let Some(t) = req.temperature {
            obj.insert("temperature".into(), json!(t));
        }
        self.execute_request(
            ApiProtocol::ChatCompletions,
            "/v1/chat/completions",
            false,
            true,
            body,
            None,
            Some(abort_after_chunks),
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    async fn execute_request(
        &self,
        protocol: ApiProtocol,
        path: &str,
        anthropic: bool,
        stream: bool,
        body: Value,
        cancel: Option<&CancellationToken>,
        abort_after_chunks: Option<usize>,
    ) -> RequestObservation {
        let mut obs = RequestObservation {
            protocol: Some(protocol),
            streamed: stream,
            ..Default::default()
        };
        let _active_guard = {
            if let Some(ref lc) = self.live {
                lc.active_requests.fetch_add(1, Ordering::Relaxed);
            }
            ActiveGuard(self.live.clone())
        };
        let url = format!("{}{}", self.base_url, path);
        let start = Instant::now();

        let send_fut = self
            .http
            .post(&url)
            .headers(self.auth_headers(anthropic))
            .json(&body)
            .send();

        let resp = if let Some(tok) = cancel {
            tokio::select! {
                _ = tok.cancelled() => {
                    obs.total_ms = start.elapsed().as_secs_f64() * 1000.0;
                    obs.error = Some("cancelled".into());
                    return obs;
                }
                res = send_fut => res,
            }
        } else {
            send_fut.await
        };

        let resp = match resp {
            Ok(r) => r,
            Err(e) => {
                obs.total_ms = start.elapsed().as_secs_f64() * 1000.0;
                obs.error = Some(format!("request error: {:#}", anyhow::Error::from(e)));
                return obs;
            }
        };

        obs.http_status = resp.status().as_u16();
        if !resp.status().is_success() {
            let err_body = resp.text().await.unwrap_or_default();
            obs.total_ms = start.elapsed().as_secs_f64() * 1000.0;
            obs.error = Some(format!(
                "HTTP {}: {}",
                obs.http_status,
                truncate(&err_body, 300)
            ));
            return obs;
        }

        if !stream {
            let text_body = match resp.text().await {
                Ok(t) => t,
                Err(e) => {
                    obs.total_ms = start.elapsed().as_secs_f64() * 1000.0;
                    obs.error = Some(format!("read body failed: {e}"));
                    return obs;
                }
            };
            let end = Instant::now();
            obs.total_ms = (end - start).as_secs_f64() * 1000.0;
            match serde_json::from_str::<Value>(&text_body) {
                Ok(val) => {
                    parse_non_streaming(protocol, &val, &mut obs);
                    obs.ok = true;
                }
                Err(e) => {
                    obs.error = Some(format!("invalid JSON response: {e}"));
                }
            }
            finalize_observation(&mut obs, start, None, end);
            return obs;
        }

        // Streaming SSE parser
        let mut byte_stream = resp.bytes_stream();
        let mut buf = Vec::<u8>::new();
        let mut first_token_at: Option<Instant> = None;
        let mut first_answer_at: Option<Instant> = None;
        let mut prev_token_at: Option<Instant> = None;
        let mut content_chunks_seen = 0usize;
        let mut aborted_intentionally = false;

        loop {
            let next_item = if let Some(tok) = cancel {
                tokio::select! {
                    _ = tok.cancelled() => {
                        obs.error = Some("cancelled".into());
                        break;
                    }
                    item = byte_stream.next() => item,
                }
            } else {
                byte_stream.next().await
            };

            let Some(chunk_res) = next_item else {
                break;
            };
            let chunk = match chunk_res {
                Ok(c) => c,
                Err(e) => {
                    obs.error = Some(format!("stream read error: {:#}", anyhow::Error::from(e)));
                    break;
                }
            };
            buf.extend_from_slice(&chunk);

            // Process complete lines
            while let Some(pos) = buf.iter().position(|&b| b == b'\n') {
                let line_bytes: Vec<u8> = buf.drain(..=pos).collect();
                let line = String::from_utf8_lossy(&line_bytes);
                let line = line.trim();
                if line.is_empty() || line.starts_with(':') || line.starts_with("event:") {
                    continue;
                }
                let Some(data) = line.strip_prefix("data:") else {
                    continue;
                };
                let data = data.trim();
                if data == "[DONE]" {
                    continue;
                }
                let now = Instant::now();
                let parsed: Value = match serde_json::from_str(data) {
                    Ok(v) => v,
                    Err(_) => {
                        obs.malformed_sse_chunks += 1;
                        continue;
                    }
                };
                if let Some(err_obj) = parsed.get("error").filter(|v| !v.is_null()) {
                    let msg = err_obj["message"]
                        .as_str()
                        .map(str::to_owned)
                        .unwrap_or_else(|| truncate(&err_obj.to_string(), 240));
                    obs.error = Some(format!("SSE error: {msg}"));
                    continue;
                }

                let (got_any, got_answer) = parse_sse_chunk(protocol, &parsed, &mut obs);
                if got_any {
                    if first_token_at.is_none() {
                        first_token_at = Some(now);
                        obs.ttft_ms = Some((now - start).as_secs_f64() * 1000.0);
                    }
                    if let Some(prev) = prev_token_at {
                        obs.itl_ms.push((now - prev).as_secs_f64() * 1000.0);
                    }
                    obs.token_instants.push(now);
                    if got_answer {
                        obs.answer_instants.push(now);
                        if let Some(ref lc) = self.live {
                            lc.total_chunks.fetch_add(1, Ordering::Relaxed);
                            lc.answer_chunks.fetch_add(1, Ordering::Relaxed);
                            lc.cell_answer.fetch_add(1, Ordering::Relaxed);
                        }
                    } else {
                        obs.reasoning_instants.push(now);
                        if let Some(ref lc) = self.live {
                            lc.total_chunks.fetch_add(1, Ordering::Relaxed);
                            lc.reasoning_chunks.fetch_add(1, Ordering::Relaxed);
                            lc.cell_reasoning.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                    prev_token_at = Some(now);
                    content_chunks_seen += 1;
                }
                if got_answer && first_answer_at.is_none() {
                    first_answer_at = Some(now);
                    obs.ttfa_ms = Some((now - start).as_secs_f64() * 1000.0);
                }

                if let Some(limit) = abort_after_chunks
                    && content_chunks_seen >= limit
                {
                    aborted_intentionally = true;
                    break;
                }
            }
            if aborted_intentionally {
                break;
            }
        }

        let end = Instant::now();
        obs.ok = obs.error.is_none();
        finalize_observation(&mut obs, start, first_token_at, end);
        obs
    }
}

fn parse_sse_chunk(protocol: ApiProtocol, val: &Value, obs: &mut RequestObservation) -> (bool, bool) {
    let mut got_any = false;
    let mut got_answer = false;

    if obs.response_id.is_none()
        && let Some(id) = val["id"].as_str()
    {
        obs.response_id = Some(id.to_string());
    }

    match protocol {
        ApiProtocol::ChatCompletions => {
            if let Some(usage) = val.get("usage").filter(|u| u.is_object()) {
                if let Some(pt) = usage["prompt_tokens"].as_u64() {
                    obs.prompt_tokens = Some(pt);
                }
                if let Some(ct) = usage["completion_tokens"].as_u64() {
                    obs.completion_tokens = Some(ct);
                }
            }
            for choice in val["choices"].as_array().into_iter().flatten() {
                if let Some(fr) = choice["finish_reason"].as_str() {
                    obs.finish_reason = Some(fr.to_string());
                }
                if let Some(delta) = choice.get("delta") {
                    if let Some(r) = delta["reasoning_content"]
                        .as_str()
                        .or_else(|| delta["reasoning"].as_str())
                        && !r.is_empty()
                    {
                        obs.reasoning_text.push_str(r);
                        obs.reasoning_tokens_est += 1;
                        got_any = true;
                    }
                    if let Some(c) = delta["content"].as_str()
                        && !c.is_empty()
                    {
                        obs.full_text.push_str(c);
                        obs.answer_tokens_est += 1;
                        got_any = true;
                        got_answer = true;
                    }
                    if let Some(tcs) = delta["tool_calls"].as_array()
                        && !tcs.is_empty()
                    {
                        for (pos, tc) in tcs.iter().enumerate() {
                            let idx = tc["index"].as_u64().map(|v| v as usize).unwrap_or(pos);
                            if obs.tool_calls.len() <= idx {
                                obs.tool_calls.resize_with(idx + 1, ObservedToolCall::default);
                            }
                            if tc.get("id").and_then(|v| v.as_str()).is_some() {
                                obs.tool_calls_seen += 1;
                            }
                            if let Some(name) = tc["function"]["name"].as_str()
                                && !name.is_empty()
                            {
                                obs.tool_calls[idx].name.push_str(name);
                                got_any = true;
                            }
                            if let Some(args) = tc["function"]["arguments"].as_str()
                                && !args.is_empty()
                            {
                                obs.tool_calls[idx].arguments.push_str(args);
                                obs.full_text.push_str(args);
                                got_any = true;
                                got_answer = true;
                            }
                        }
                    }
                }
                extract_chat_logprobs(choice, &mut obs.top_logprobs_sample);
            }
        }
        ApiProtocol::Completions => {
            if let Some(usage) = val.get("usage").filter(|u| u.is_object()) {
                if let Some(pt) = usage["prompt_tokens"].as_u64() {
                    obs.prompt_tokens = Some(pt);
                }
                if let Some(ct) = usage["completion_tokens"].as_u64() {
                    obs.completion_tokens = Some(ct);
                }
            }
            for choice in val["choices"].as_array().into_iter().flatten() {
                if let Some(fr) = choice["finish_reason"].as_str() {
                    obs.finish_reason = Some(fr.to_string());
                }
                if let Some(t) = choice["text"].as_str()
                    && !t.is_empty()
                {
                    obs.full_text.push_str(t);
                    obs.answer_tokens_est += 1;
                    got_any = true;
                    got_answer = true;
                }
                extract_completion_logprobs(choice, &mut obs.top_logprobs_sample);
            }
        }
        ApiProtocol::AnthropicMessages => {
            let kind = val["type"].as_str().unwrap_or("");
            match kind {
                "message_start" => {
                    if let Some(id) = val["message"]["id"].as_str() {
                        obs.response_id = Some(id.to_string());
                    }
                    let u = &val["message"]["usage"];
                    let it = u["input_tokens"].as_u64().unwrap_or(0)
                        + u["cache_read_input_tokens"].as_u64().unwrap_or(0)
                        + u["cache_creation_input_tokens"].as_u64().unwrap_or(0);
                    if it > 0 || u["input_tokens"].is_u64() {
                        obs.prompt_tokens = Some(it);
                    }
                }
                "content_block_start" => {
                    if val["content_block"]["type"].as_str() == Some("tool_use") {
                        obs.tool_calls_seen += 1;
                    }
                }
                "content_block_delta" => {
                    let delta = &val["delta"];
                    match delta["type"].as_str().unwrap_or("") {
                        "text_delta" => {
                            if let Some(t) = delta["text"].as_str()
                                && !t.is_empty()
                            {
                                obs.full_text.push_str(t);
                                obs.answer_tokens_est += 1;
                                got_any = true;
                                got_answer = true;
                            }
                        }
                        "thinking_delta" => {
                            if let Some(t) = delta["thinking"].as_str()
                                && !t.is_empty()
                            {
                                obs.reasoning_text.push_str(t);
                                obs.reasoning_tokens_est += 1;
                                got_any = true;
                            }
                        }
                        "input_json_delta" => {
                            if let Some(t) = delta["partial_json"].as_str()
                                && !t.is_empty()
                            {
                                obs.full_text.push_str(t);
                                obs.answer_tokens_est += 1;
                                got_any = true;
                                got_answer = true;
                            }
                        }
                        _ => {}
                    }
                }
                "message_delta" => {
                    if let Some(sr) = val["delta"]["stop_reason"].as_str() {
                        obs.finish_reason = Some(sr.to_string());
                    }
                    if let Some(ot) = val["usage"]["output_tokens"].as_u64() {
                        obs.completion_tokens = Some(ot);
                    }
                }
                _ => {}
            }
        }
        ApiProtocol::Responses => {
            let kind = val["type"].as_str().unwrap_or("");
            match kind {
                "response.output_text.delta" => {
                    if let Some(t) = val["delta"].as_str()
                        && !t.is_empty()
                    {
                        obs.full_text.push_str(t);
                        obs.answer_tokens_est += 1;
                        got_any = true;
                        got_answer = true;
                    }
                }
                "response.reasoning_text.delta" | "response.reasoning_summary_text.delta" => {
                    if let Some(t) = val["delta"].as_str()
                        && !t.is_empty()
                    {
                        obs.reasoning_text.push_str(t);
                        obs.reasoning_tokens_est += 1;
                        got_any = true;
                    }
                }
                "response.completed" => {
                    let r = &val["response"];
                    if let Some(id) = r["id"].as_str() {
                        obs.response_id = Some(id.to_string());
                    }
                    if let Some(it) = r["usage"]["input_tokens"].as_u64() {
                        obs.prompt_tokens = Some(it);
                    }
                    if let Some(ot) = r["usage"]["output_tokens"].as_u64() {
                        obs.completion_tokens = Some(ot);
                    }
                    if let Some(st) = r["status"].as_str() {
                        obs.finish_reason = Some(st.to_string());
                    }
                }
                _ => {}
            }
        }
    }

    (got_any, got_answer)
}

fn parse_non_streaming(protocol: ApiProtocol, val: &Value, obs: &mut RequestObservation) {
    if let Some(id) = val["id"].as_str() {
        obs.response_id = Some(id.to_string());
    }
    match protocol {
        ApiProtocol::ChatCompletions => {
            obs.prompt_tokens = val["usage"]["prompt_tokens"].as_u64();
            obs.completion_tokens = val["usage"]["completion_tokens"].as_u64();
            if let Some(choice) = val["choices"].as_array().and_then(|a| a.first()) {
                obs.finish_reason = choice["finish_reason"].as_str().map(str::to_owned);
                let msg = &choice["message"];
                if let Some(r) = msg["reasoning_content"]
                    .as_str()
                    .or_else(|| msg["reasoning"].as_str())
                {
                    obs.reasoning_text.push_str(r);
                }
                if let Some(c) = msg["content"].as_str() {
                    obs.full_text.push_str(c);
                }
                if let Some(tcs) = msg["tool_calls"].as_array() {
                    obs.tool_calls_seen = tcs.len();
                    for tc in tcs {
                        let name = tc["function"]["name"].as_str().unwrap_or_default().to_string();
                        let args = tc["function"]["arguments"]
                            .as_str()
                            .unwrap_or_default()
                            .to_string();
                        obs.tool_calls.push(ObservedToolCall {
                            name,
                            arguments: args.clone(),
                        });
                        if !args.is_empty() {
                            obs.full_text.push_str(&args);
                        }
                    }
                }
                extract_chat_logprobs(choice, &mut obs.top_logprobs_sample);
            }
        }
        ApiProtocol::Completions => {
            obs.prompt_tokens = val["usage"]["prompt_tokens"].as_u64();
            obs.completion_tokens = val["usage"]["completion_tokens"].as_u64();
            if let Some(choice) = val["choices"].as_array().and_then(|a| a.first()) {
                obs.finish_reason = choice["finish_reason"].as_str().map(str::to_owned);
                if let Some(t) = choice["text"].as_str() {
                    obs.full_text.push_str(t);
                }
                extract_completion_logprobs(choice, &mut obs.top_logprobs_sample);
            }
        }
        ApiProtocol::AnthropicMessages => {
            let u = &val["usage"];
            let it = u["input_tokens"].as_u64().unwrap_or(0)
                + u["cache_read_input_tokens"].as_u64().unwrap_or(0)
                + u["cache_creation_input_tokens"].as_u64().unwrap_or(0);
            if it > 0 || u["input_tokens"].is_u64() {
                obs.prompt_tokens = Some(it);
            }
            obs.completion_tokens = val["usage"]["output_tokens"].as_u64();
            obs.finish_reason = val["stop_reason"].as_str().map(str::to_owned);
            for block in val["content"].as_array().into_iter().flatten() {
                match block["type"].as_str().unwrap_or("") {
                    "text" => {
                        if let Some(t) = block["text"].as_str() {
                            obs.full_text.push_str(t);
                        }
                    }
                    "thinking" => {
                        if let Some(t) = block["thinking"].as_str() {
                            obs.reasoning_text.push_str(t);
                        }
                    }
                    "tool_use" => {
                        obs.tool_calls_seen += 1;
                        obs.full_text.push_str(&block["input"].to_string());
                    }
                    _ => {}
                }
            }
        }
        ApiProtocol::Responses => {
            obs.prompt_tokens = val["usage"]["input_tokens"].as_u64();
            obs.completion_tokens = val["usage"]["output_tokens"].as_u64();
            obs.finish_reason = val["status"].as_str().map(str::to_owned);
            if let Some(t) = val["output_text"].as_str() {
                obs.full_text.push_str(t);
            } else {
                for item in val["output"].as_array().into_iter().flatten() {
                    for part in item["content"].as_array().into_iter().flatten() {
                        if let Some(t) = part["text"].as_str() {
                            obs.full_text.push_str(t);
                        }
                    }
                }
            }
        }
    }
}

fn extract_chat_logprobs(choice: &Value, out: &mut Vec<(String, f64)>) {
    if out.len() >= 16 {
        return;
    }
    if let Some(content) = choice["logprobs"]["content"].as_array() {
        for item in content {
            if out.len() >= 16 {
                break;
            }
            if let (Some(tok), Some(lp)) = (item["token"].as_str(), item["logprob"].as_f64()) {
                out.push((tok.to_string(), lp));
            }
        }
    }
}

fn extract_completion_logprobs(choice: &Value, out: &mut Vec<(String, f64)>) {
    if out.len() >= 16 {
        return;
    }
    let tokens = choice["logprobs"]["tokens"].as_array();
    let lps = choice["logprobs"]["token_logprobs"].as_array();
    if let (Some(ts), Some(ls)) = (tokens, lps) {
        for (t, l) in ts.iter().zip(ls.iter()) {
            if out.len() >= 16 {
                break;
            }
            if let (Some(tok), Some(lp)) = (t.as_str(), l.as_f64()) {
                out.push((tok.to_string(), lp));
            }
        }
    }
}

fn finalize_observation(
    obs: &mut RequestObservation,
    start: Instant,
    first_token_at: Option<Instant>,
    end: Instant,
) {
    obs.total_ms = (end - start).as_secs_f64() * 1000.0;
    let completion_tokens = obs.completion_tokens.unwrap_or_else(|| {
        let est = (obs.reasoning_tokens_est + obs.answer_tokens_est) as u64;
        if est > 0 { est } else { 0 }
    });
    if obs.completion_tokens.is_none() && completion_tokens > 0 {
        obs.completion_tokens = Some(completion_tokens);
    }

    if let Some(first) = first_token_at {
        let decode_s = (end - first).as_secs_f64();
        if decode_s > 0.0 && completion_tokens > 1 {
            obs.decode_tok_s = Some((completion_tokens - 1) as f64 / decode_s);
        } else if decode_s > 0.0 && completion_tokens == 1 {
            obs.decode_tok_s = Some(1.0 / decode_s);
        }
    }

    if !obs.itl_ms.is_empty() {
        obs.itl_stats = Some(stats::summarize(&obs.itl_ms));
    }
    let weight = if completion_tokens > 0 && !obs.token_instants.is_empty() {
        (completion_tokens as f64 / obs.token_instants.len() as f64).clamp(0.5, 16.0)
    } else {
        1.0
    };
    if obs.token_instants.len() >= 2 {
        let rel: Vec<f64> = obs
            .token_instants
            .iter()
            .map(|t| t.saturating_duration_since(start).as_secs_f64())
            .collect();
        obs.peak_1s_tok_s = stats::peak_window_rate(&rel, weight, 1.0);
        obs.peak_3s_tok_s = stats::peak_window_rate(&rel, weight, 3.0);
    }
    if obs.answer_instants.len() >= 2 {
        let ans_span = obs
            .answer_instants
            .last()
            .unwrap()
            .saturating_duration_since(*obs.answer_instants.first().unwrap())
            .as_secs_f64();
        if ans_span > 0.05 {
            obs.answer_decode_tok_s =
                Some(((obs.answer_instants.len() - 1) as f64 * weight) / ans_span);
        }
        let rel_ans: Vec<f64> = obs
            .answer_instants
            .iter()
            .map(|t| t.saturating_duration_since(start).as_secs_f64())
            .collect();
        obs.answer_peak_1s_tok_s = stats::peak_window_rate(&rel_ans, weight, 1.0);
    }

    obs.hygiene = hygiene::scan_output(&obs.full_text, &obs.reasoning_text, obs.ok);
    obs.text_preview = truncate(
        if !obs.full_text.is_empty() {
            &obs.full_text
        } else {
            &obs.reasoning_text
        },
        140,
    );
}

fn truncate(s: &str, max_chars: usize) -> String {
    let cleaned = s.replace('\n', " ");
    let mut out: String = cleaned.chars().take(max_chars).collect();
    if cleaned.chars().count() > max_chars {
        out.push_str("...");
    }
    out
}

pub(crate) fn clamp_openai_seed(seed: u64) -> i64 {
    (seed & (i64::MAX as u64)) as i64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clamps_u64_seed_to_signed_64_bit_range() {
        assert_eq!(clamp_openai_seed(42), 42);
        assert_eq!(clamp_openai_seed(i64::MAX as u64), i64::MAX);
        assert_eq!(clamp_openai_seed(u64::MAX), i64::MAX);
        assert_eq!(clamp_openai_seed(0x8000_0000_0000_0005), 5);
    }
}
