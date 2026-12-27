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
    ApiProtocol, EngineKind, HeliosMetrics, ModelInfo, ObservedToolCall, RequestObservation,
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
        // Probe `/health` first: Flare, llama.cpp, and Gufo all serve `/health` (Gufo returns
        // 503 across routes including `/health` while weights are still loading).
        let url = format!("{}/health", self.base_url);
        let resp = self
            .http
            .get(&url)
            .headers(self.auth_headers(false))
            .timeout(Duration::from_secs(3))
            .send()
            .await?;
        if resp.status().is_success() {
            return Ok(true);
        }
        if matches!(
            resp.status(),
            reqwest::StatusCode::NOT_FOUND | reqwest::StatusCode::METHOD_NOT_ALLOWED
        ) {
            let ready_url = format!("{}/ready", self.base_url);
            let ready_resp = self
                .http
                .get(&ready_url)
                .headers(self.auth_headers(false))
                .timeout(Duration::from_secs(3))
                .send()
                .await?;
            return Ok(ready_resp.status().is_success());
        }
        Ok(false)
    }

    pub async fn fetch_metrics(&self) -> Result<HeliosMetrics> {
        let url = format!("{}/metrics?format=json", self.base_url);
        let resp = self
            .http
            .get(&url)
            .headers(self.auth_headers(false))
            .header(ACCEPT, "application/json, text/plain")
            .timeout(Duration::from_secs(3))
            .send()
            .await?;
        if !resp.status().is_success() {
            bail!("GET /metrics returned HTTP {}", resp.status());
        }
        let text = resp.text().await?;
        let trimmed = text.trim_start();
        if trimmed.starts_with('{') {
            Ok(serde_json::from_str::<HeliosMetrics>(trimmed)?)
        } else if text.contains("llamacpp:") || text.contains("gufo_") {
            parse_metrics_prometheus(&text)
        } else {
            bail!("unrecognized /metrics payload")
        }
    }

    async fn fetch_metrics_has_gufo(&self) -> bool {
        let url = format!("{}/metrics", self.base_url);
        let Ok(resp) = self
            .http
            .get(&url)
            .headers(self.auth_headers(false))
            .timeout(Duration::from_secs(2))
            .send()
            .await
        else {
            return false;
        };
        if !resp.status().is_success() {
            return false;
        }
        resp.text().await.is_ok_and(|t| t.contains("gufo_"))
    }

    async fn fetch_props(&self) -> Option<PropsInfo> {
        let url = format!("{}/props", self.base_url);
        let resp = self
            .http
            .get(&url)
            .headers(self.auth_headers(false))
            .timeout(Duration::from_secs(2))
            .send()
            .await
            .ok()?;
        if !resp.status().is_success() {
            return None;
        }
        let val: Value = resp.json().await.ok()?;
        parse_props_json(&val)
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
        let cards = raw["data"].as_array().map(Vec::as_slice).unwrap_or(&[]);
        let has_flare = cards.iter().any(|card| card["flare"].is_object());
        let needs_props = !cards.is_empty() && !has_flare;
        let props = if needs_props {
            self.fetch_props().await
        } else {
            None
        };
        let has_gufo_card = cards
            .iter()
            .any(|card| card["gufo"].is_object() || card["owned_by"].as_str() == Some("gufo"));
        let has_llamacpp_card = cards
            .iter()
            .any(|card| card["owned_by"].as_str() == Some("llamacpp"));
        let has_gufo_metrics = if needs_props
            && !has_gufo_card
            && !has_llamacpp_card
            && !props.as_ref().is_some_and(|p| p.is_gufo_hint)
        {
            self.fetch_metrics_has_gufo().await
        } else {
            false
        };
        let models = parse_models_response(&raw, props.as_ref(), has_gufo_metrics);
        Ok((models, raw))
    }

    /// Calls Anthropic `POST /v1/messages/count_tokens` strictly, without falling back to
    /// `/tokenize`. Used by smoke checks so missing Anthropic endpoints are reported as skipped.
    pub async fn count_tokens_anthropic(
        &self,
        model: &str,
        messages: &[Value],
    ) -> std::result::Result<usize, CountTokensError> {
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
            .await
            .map_err(|e| CountTokensError::Other(e.into()))?;
        let status = resp.status();
        if status.is_success() {
            let val: Value = resp
                .json()
                .await
                .map_err(|e| CountTokensError::Other(e.into()))?;
            return val["input_tokens"]
                .as_u64()
                .map(|n| n as usize)
                .ok_or_else(|| {
                    CountTokensError::Other(anyhow!(
                        "count_tokens response missing input_tokens: {val}"
                    ))
                });
        }
        let txt = resp.text().await.unwrap_or_default();
        Err(CountTokensError::HttpStatus {
            status: status.as_u16(),
            body: txt,
        })
    }

    /// Gets server-side token count via `POST /v1/messages/count_tokens`, falling back to
    /// `POST /apply-template` + `POST /tokenize` (or text-only `POST /tokenize`) on `404`/`405`/`501`.
    pub async fn count_tokens(&self, model: &str, messages: &[Value]) -> Result<usize> {
        let (status, body) = match self.count_tokens_anthropic(model, messages).await {
            Ok(n) => return Ok(n),
            Err(CountTokensError::HttpStatus { status, body })
                if matches!(status, 404 | 405 | 501) =>
            {
                (status, body)
            }
            Err(e) => return Err(e.into_anyhow()),
        };

        // Prefer template-aware tokenization when `/apply-template` is available.
        let tpl_url = format!("{}/apply-template", self.base_url);
        let tpl_resp = self
            .http
            .post(&tpl_url)
            .headers(self.auth_headers(false))
            .json(&json!({ "messages": messages }))
            .timeout(Duration::from_secs(30))
            .send()
            .await;
        if let Ok(resp) = tpl_resp
            && resp.status().is_success()
            && let Ok(val) = resp.json::<Value>().await
            && let Some(prompt) = val["prompt"].as_str()
        {
            return self.post_tokenize(prompt, false, status).await;
        }

        // Fall back to direct text tokenization only when messages contain no non-text blocks.
        let Some(combined) = extract_plain_text_messages(messages) else {
            bail!(
                "count_tokens HTTP {status}: {body} (refusing lossy /tokenize fallback on multimodal content)"
            );
        };
        self.post_tokenize(&combined, true, status).await
    }

    async fn post_tokenize(
        &self,
        content: &str,
        add_special: bool,
        count_tokens_status: u16,
    ) -> Result<usize> {
        let tok_url = format!("{}/tokenize", self.base_url);
        let tok_body = json!({
            "content": content,
            "add_special": add_special,
        });
        let tok_resp = self
            .http
            .post(&tok_url)
            .headers(self.auth_headers(false))
            .json(&tok_body)
            .timeout(Duration::from_secs(30))
            .send()
            .await?;
        let tok_status = tok_resp.status();
        if tok_status.is_success() {
            let val: Value = tok_resp.json().await?;
            if let Some(arr) = val["tokens"].as_array() {
                return Ok(arr.len());
            }
            bail!("tokenize response missing tokens array: {val}");
        }
        let tok_txt = tok_resp.text().await.unwrap_or_default();
        bail!("count_tokens HTTP {count_tokens_status}; tokenize HTTP {tok_status}: {tok_txt}");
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
            obj.insert("seed".into(), json!(mask_openai_seed(seed)));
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
            obj.insert("seed".into(), json!(mask_openai_seed(seed)));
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

/// Structured error from strict `POST /v1/messages/count_tokens`.
#[derive(Debug)]
pub enum CountTokensError {
    HttpStatus { status: u16, body: String },
    Other(anyhow::Error),
}

impl CountTokensError {
    pub fn into_anyhow(self) -> anyhow::Error {
        match self {
            Self::HttpStatus { status, body } => anyhow!("count_tokens HTTP {status}: {body}"),
            Self::Other(e) => e,
        }
    }
}

impl std::fmt::Display for CountTokensError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::HttpStatus { status, body } => write!(f, "count_tokens HTTP {status}: {body}"),
            Self::Other(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for CountTokensError {}

fn extract_plain_text_messages(messages: &[Value]) -> Option<String> {
    let mut parts = Vec::new();
    for msg in messages {
        match msg.get("content") {
            Some(Value::String(s)) => parts.push(s.as_str()),
            Some(Value::Array(arr)) => {
                for item in arr {
                    let is_text = item["type"].as_str().is_none_or(|t| t == "text");
                    if is_text && let Some(s) = item["text"].as_str() {
                        parts.push(s);
                    } else {
                        return None;
                    }
                }
            }
            Some(Value::Null) | None => {}
            Some(_) => return None,
        }
    }
    Some(parts.join("\n"))
}

/// Masks a `u64` seed to the non-negative signed 64-bit integer range (`0..=i64::MAX`).
/// Masking is used instead of saturating clamp so `seed + slot` offsets retain 63 bits of
/// entropy and stay distinct across high-bit custom seeds.
pub(crate) fn mask_openai_seed(seed: u64) -> i64 {
    (seed & (i64::MAX as u64)) as i64
}

#[derive(Clone, Debug, Default)]
pub(crate) struct PropsInfo {
    pub n_ctx: Option<usize>,
    pub total_slots: Option<usize>,
    pub default_temperature: Option<f64>,
    pub vision: bool,
    pub is_gufo_hint: bool,
}

pub(crate) fn parse_props_json(val: &Value) -> Option<PropsInfo> {
    if !val.is_object() {
        return None;
    }
    let gen_settings = val.get("default_generation_settings").filter(|v| v.is_object());
    let has_total_slots = val["total_slots"].as_u64().is_some_and(|v| v > 0);
    let has_modalities = val.get("modalities").is_some_and(|v| v.is_object());
    let has_build_info = val.get("build_info").is_some_and(|v| v.is_string());
    if gen_settings.is_none() && !has_total_slots && !has_modalities && !has_build_info {
        return None;
    }
    let n_ctx = gen_settings
        .and_then(|g| g["n_ctx"].as_u64())
        .map(|v| v as usize)
        .filter(|&v| v > 0);
    let total_slots = val["total_slots"]
        .as_u64()
        .map(|v| v as usize)
        .filter(|&v| v > 0);
    let default_temperature = gen_settings.and_then(|g| g["params"]["temperature"].as_f64());
    let vision = val["modalities"]["vision"].as_bool().unwrap_or(false);
    let is_gufo_hint = val["build_info"]
        .as_str()
        .is_some_and(|s| s.to_ascii_lowercase().contains("gufo"));
    Some(PropsInfo {
        n_ctx,
        total_slots,
        default_temperature,
        vision,
        is_gufo_hint,
    })
}

/// Parses `llama.cpp` and `gufo` Prometheus text metrics into `HeliosMetrics`.
pub(crate) fn parse_metrics_prometheus(text: &str) -> Result<HeliosMetrics> {
    let mut found_any = false;
    let mut prefill_tokens: u64 = 0;
    let mut reused_tokens: u64 = 0;
    let mut generated_tokens: u64 = 0;
    let mut spec_drafts: u64 = 0;
    let mut spec_draft_tokens: u64 = 0;
    let mut spec_accepted_tokens: u64 = 0;
    let mut n_decode_total: Option<u64> = None;
    let mut active: u64 = 0;
    let mut pending: u64 = 0;
    let mut kv_ratio: Option<f64> = None;

    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        // Split metric name from optional `{labels}` and sample value.
        let (name, rest) = if let Some(brace_pos) = trimmed.find('{') {
            let Some(end_brace) = trimmed[brace_pos..].find('}') else {
                continue;
            };
            let after = trimmed[brace_pos + end_brace + 1..].trim();
            (&trimmed[..brace_pos], after)
        } else {
            let mut parts = trimmed.split_whitespace();
            let Some(n) = parts.next() else {
                continue;
            };
            let Some(v) = parts.next() else {
                continue;
            };
            (n, v)
        };
        let val_token = rest.split_whitespace().next().unwrap_or("");
        let Ok(val) = val_token.parse::<f64>() else {
            continue;
        };
        if !val.is_finite() {
            continue;
        }
        let val_u64 = val.max(0.0).round() as u64;

        match name {
            "llamacpp:prompt_tokens_total" => {
                prefill_tokens = val_u64;
                found_any = true;
            }
            "llamacpp:prompt_tokens_cached_total" => {
                reused_tokens = val_u64;
                found_any = true;
            }
            "llamacpp:tokens_predicted_total" => {
                generated_tokens = val_u64;
                found_any = true;
            }
            "llamacpp:spec_decode_num_drafts_total" => {
                spec_drafts = val_u64;
                found_any = true;
            }
            "llamacpp:spec_decode_num_draft_tokens_total" => {
                spec_draft_tokens = val_u64;
                found_any = true;
            }
            "llamacpp:spec_decode_num_accepted_tokens_total" => {
                spec_accepted_tokens = val_u64;
                found_any = true;
            }
            "llamacpp:n_decode_total" => {
                n_decode_total = Some(val_u64);
                found_any = true;
            }
            "llamacpp:requests_processing" => {
                active = val_u64;
                found_any = true;
            }
            "llamacpp:requests_deferred" => {
                pending = val_u64;
                found_any = true;
            }
            "llamacpp:kv_cache_usage_ratio" => {
                kv_ratio = Some(val.clamp(0.0, 1.0));
                found_any = true;
            }
            _ => {
                if name.starts_with("gufo_") {
                    found_any = true;
                }
            }
        }
    }

    if !found_any {
        bail!("no recognized llamacpp/gufo metrics found");
    }

    // In llama.cpp (`server-context.cpp`), `llamacpp:n_decode_total` counts server-wide
    // target-model `llama_decode()` calls (including target verification steps and prefill
    // chunks, excluding drafter calls), whereas `spec_decode_num_drafts_total` is per-slot and
    // flushed only when a request completes. Prefer `n_decode_total` when present so live
    // polling and batched `C>1` runs stay consistent, falling back to `spec_drafts` for Gufo.
    let verify_steps = match n_decode_total {
        Some(n) => n,
        None if spec_drafts > 0 => spec_drafts,
        None => 0,
    };

    Ok(HeliosMetrics {
        prefill_tokens,
        generated_tokens,
        draft_steps: spec_draft_tokens,
        verify_steps,
        verification_drafts: spec_draft_tokens,
        verification_rounds: spec_drafts,
        accepted_drafts: spec_accepted_tokens,
        draft_rounds: spec_drafts,
        active,
        pending,
        reused_tokens,
        kv_usage_ratio: kv_ratio,
        learned_drafter: spec_drafts > 0,
        ..Default::default()
    })
}

pub(crate) fn parse_models_response(
    raw: &Value,
    props: Option<&PropsInfo>,
    has_gufo_metrics: bool,
) -> Vec<ModelInfo> {
    let mut models = Vec::new();
    for card in raw["data"].as_array().into_iter().flatten() {
        if card["flare"].is_object() {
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
                engine: EngineKind::Flare,
            });
            continue;
        }

        let is_gufo = card["gufo"].is_object()
            || card["owned_by"].as_str() == Some("gufo")
            || has_gufo_metrics
            || props.is_some_and(|p| p.is_gufo_hint);
        let is_llamacpp = card["owned_by"].as_str() == Some("llamacpp")
            || card["meta"].is_object()
            || props.is_some();
        let engine = if is_gufo {
            EngineKind::Gufo
        } else if is_llamacpp {
            EngineKind::LlamaCpp
        } else {
            EngineKind::Unknown
        };

        let input_modalities = card["architecture"]["input_modalities"]
            .as_array()
            .or_else(|| card["input_modalities"].as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|v| v.as_str().map(str::to_owned))
                    .collect::<Vec<_>>()
            })
            .filter(|v| !v.is_empty())
            .unwrap_or_else(|| {
                if props.is_some_and(|p| p.vision) {
                    vec!["text".into(), "image".into()]
                } else {
                    vec!["text".into()]
                }
            });

        let max_model_len = props
            .and_then(|p| p.n_ctx)
            .or_else(|| card["max_model_len"].as_u64().map(|v| v as usize))
            .or_else(|| card["context_length"].as_u64().map(|v| v as usize))
            .or_else(|| card["meta"]["n_ctx_train"].as_u64().map(|v| v as usize));
        let max_concurrency = props.and_then(|p| p.total_slots);
        let default_temperature = props.and_then(|p| p.default_temperature);
        let allow_logprobs = matches!(engine, EngineKind::LlamaCpp | EngineKind::Gufo)
            || card["permission"]
                .as_array()
                .and_then(|arr| arr.first())
                .and_then(|p| p["allow_logprobs"].as_bool())
                .unwrap_or(false);

        models.push(ModelInfo {
            id: card["id"].as_str().unwrap_or_default().to_string(),
            root: card["root"].as_str().map(str::to_owned),
            max_model_len,
            allow_logprobs,
            max_top_logprobs: allow_logprobs.then_some(20),
            max_concurrency,
            prefill_chunk_size: None,
            default_max_tokens: None,
            thinking_token_budget: None,
            input_modalities,
            vocab_size: card["meta"]["n_vocab"].as_u64().map(|v| v as usize),
            default_temperature,
            temperature_range: None,
            has_sampling_ranges: false,
            engine,
        });
    }
    models
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::HeliosMetricsDelta;

    #[test]
    fn parses_llamacpp_prometheus_metrics_and_deltas() {
        let before = "\
# HELP llamacpp:prompt_tokens_total Total prompt tokens
# TYPE llamacpp:prompt_tokens_total counter
llamacpp:prompt_tokens_total 100
llamacpp:prompt_tokens_cached_total 20
llamacpp:tokens_predicted_total 50
llamacpp:n_decode_total 15
llamacpp:spec_decode_num_drafts_total 12
llamacpp:spec_decode_num_draft_tokens_total 36
llamacpp:spec_decode_num_accepted_tokens_total 24
llamacpp:requests_processing 1
llamacpp:requests_deferred 0
llamacpp:kv_cache_usage_ratio 0.25
";
        let after = "\
llamacpp:prompt_tokens_total 5100
llamacpp:prompt_tokens_cached_total 20
llamacpp:tokens_predicted_total 450
llamacpp:n_decode_total 115
llamacpp:spec_decode_num_drafts_total 112
llamacpp:spec_decode_num_draft_tokens_total 336
llamacpp:spec_decode_num_accepted_tokens_total 224
llamacpp:requests_processing 0
llamacpp:requests_deferred 0
llamacpp:kv_cache_usage_ratio 0.10
";
        let m0 = parse_metrics_prometheus(before).unwrap();
        let m1 = parse_metrics_prometheus(after).unwrap();
        assert_eq!(m0.total_pages, 0);
        assert_eq!(m0.free_pages, 0);
        assert_eq!(m0.kv_usage_ratio, Some(0.25));
        assert_eq!(m0.kv_used_ratio(), Some(0.25));
        assert!(m0.learned_drafter);

        let delta = HeliosMetricsDelta::between(&m0, &m1, 10.0);
        assert_eq!(delta.prefill_tokens, 5000);
        assert_eq!(delta.reused_tokens, 0);
        assert_eq!(delta.generated_tokens, 400);
        assert_eq!(delta.draft_steps, 300);
        assert_eq!(delta.verify_steps, 100);
        assert!((delta.mtp_acceptance_rate.unwrap() - (200.0 / 300.0)).abs() < 1e-6);
        assert!((delta.tokens_per_verify_step.unwrap() - 4.0).abs() < 1e-6);
    }

    #[test]
    fn parses_gufo_prometheus_metrics_and_mtp_deltas() {
        let before = "\
# HELP gufo_device_lost_total Confirmed GPU context losses
# TYPE gufo_device_lost_total counter
gufo_device_lost_total 0
llamacpp:prompt_tokens_total 0
llamacpp:prompt_tokens_cached_total 0
llamacpp:tokens_predicted_total 0
llamacpp:spec_decode_num_drafts_total 0
llamacpp:spec_decode_num_draft_tokens_total 0
llamacpp:spec_decode_num_accepted_tokens_total 0
llamacpp:requests_processing 0
llamacpp:requests_deferred 0
llamacpp:kv_cache_usage_ratio 0
gufo_request_queue_seconds_bucket{le=\"0.001\"} 0
gufo_request_queue_seconds_bucket{le=\"+Inf\"} 0
";
        let after = "\
gufo_device_lost_total 0
llamacpp:prompt_tokens_total 2048
llamacpp:prompt_tokens_cached_total 512
llamacpp:tokens_predicted_total 300
llamacpp:spec_decode_num_drafts_total 100
llamacpp:spec_decode_num_draft_tokens_total 300
llamacpp:spec_decode_num_accepted_tokens_total 200
llamacpp:requests_processing 0
llamacpp:requests_deferred 0
llamacpp:kv_cache_usage_ratio 0.5
";
        let m0 = parse_metrics_prometheus(before).unwrap();
        let m1 = parse_metrics_prometheus(after).unwrap();
        assert_eq!(m0.verify_steps, 0);
        assert_eq!(m1.verify_steps, 100);
        assert_eq!(m1.total_pages, 0);
        assert_eq!(m1.kv_usage_ratio, Some(0.5));
        assert_eq!(m1.kv_used_ratio(), Some(0.5));
        let delta = HeliosMetricsDelta::between(&m0, &m1, 5.0);
        assert_eq!(delta.prefill_tokens, 2048);
        assert_eq!(delta.reused_tokens, 512);
        assert!((delta.mtp_acceptance_rate.unwrap() - (200.0 / 300.0)).abs() < 1e-6);
        assert!((delta.tokens_per_verify_step.unwrap() - 3.0).abs() < 1e-6);
    }

    #[test]
    fn parses_llamacpp_and_gufo_models_and_props() {
        let props_val = json!({
            "total_slots": 3,
            "default_generation_settings": {
                "n_ctx": 262144,
                "params": { "temperature": 0.7 }
            },
            "modalities": { "vision": true }
        });
        let props = parse_props_json(&props_val).unwrap();
        assert_eq!(props.n_ctx, Some(262144));
        assert_eq!(props.total_slots, Some(3));
        assert!(props.vision);

        assert!(parse_props_json(&json!({})).is_none());
        assert!(parse_props_json(&json!({ "foo": "bar" })).is_none());

        let gufo_raw = json!({
            "object": "list",
            "data": [{
                "id": "example-gufo-model",
                "owned_by": "gufo",
                "context_length": 262144,
                "architecture": { "input_modalities": ["text", "image"] }
            }]
        });
        let gufo_models = parse_models_response(&gufo_raw, Some(&props), true);
        assert_eq!(gufo_models[0].engine, EngineKind::Gufo);
        assert_eq!(gufo_models[0].max_model_len, Some(262144));
        assert_eq!(gufo_models[0].max_concurrency, Some(3));
        assert_eq!(gufo_models[0].default_temperature, Some(0.7));
        assert!(gufo_models[0].supports_vision());
        assert!(gufo_models[0].allow_logprobs);

        let llama_raw = json!({
            "object": "list",
            "data": [{
                "id": "example-llamacpp-model",
                "owned_by": "llamacpp",
                "meta": { "n_ctx_train": 262144, "n_vocab": 262208 }
            }]
        });
        let llama_models = parse_models_response(&llama_raw, Some(&props), false);
        assert_eq!(llama_models[0].engine, EngineKind::LlamaCpp);
        assert_eq!(llama_models[0].max_model_len, Some(262144));
        assert_eq!(llama_models[0].max_concurrency, Some(3));
        assert_eq!(llama_models[0].vocab_size, Some(262208));
        assert!(llama_models[0].supports_vision());
    }

    #[test]
    fn applies_engine_specific_thinking_controls() {
        let mk = |engine: EngineKind| ModelInfo {
            id: "test".into(),
            engine,
            ..Default::default()
        };

        let mut e = serde_json::Map::new();
        mk(EngineKind::Flare).apply_thinking_controls(&mut e, true, None);
        assert_eq!(e["enable_thinking"], json!(false));
        assert_eq!(e["reasoning_effort"], json!("none"));

        let mut e = serde_json::Map::new();
        mk(EngineKind::Flare).apply_thinking_controls(&mut e, false, Some(64));
        assert_eq!(e["thinking_token_budget"], json!(64));

        let mut e = serde_json::Map::new();
        mk(EngineKind::LlamaCpp).apply_thinking_controls(&mut e, true, None);
        assert_eq!(e["chat_template_kwargs"]["enable_thinking"], json!(false));
        assert_eq!(e["reasoning_effort"], json!("none"));
        assert!(e.get("enable_thinking").is_none());

        let mut e = serde_json::Map::new();
        mk(EngineKind::Gufo).apply_thinking_controls(&mut e, false, Some(64));
        assert_eq!(e["reasoning_budget_tokens"], json!(64));
        assert!(e.get("thinking_token_budget").is_none());

        let mut e = serde_json::Map::new();
        mk(EngineKind::Unknown).apply_thinking_controls(&mut e, false, Some(64));
        assert!(e.is_empty());
    }

    #[test]
    fn masks_u64_seed_to_signed_64_bit_range() {
        assert_eq!(mask_openai_seed(42), 42);
        assert_eq!(mask_openai_seed(i64::MAX as u64), i64::MAX);
        assert_eq!(mask_openai_seed(u64::MAX), i64::MAX);
        assert_eq!(mask_openai_seed(0x8000_0000_0000_0005), 5);
    }

    async fn spawn_test_router(router: axum::Router) -> String {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(listener, router).await;
        });
        format!("http://{addr}")
    }

    #[tokio::test]
    async fn check_health_probes_health_first_with_auth_and_falls_back_to_ready() {
        use axum::http::{HeaderMap as AxHeaders, StatusCode};
        use axum::routing::get;
        use std::sync::atomic::AtomicUsize;

        let mode = Arc::new(AtomicUsize::new(200));
        let ready_hits = Arc::new(AtomicUsize::new(0));
        let saw_auth = Arc::new(std::sync::atomic::AtomicBool::new(false));

        let m_h = Arc::clone(&mode);
        let a_h = Arc::clone(&saw_auth);
        let r_hits = Arc::clone(&ready_hits);
        let app = axum::Router::new()
            .route(
                "/health",
                get(move |headers: AxHeaders| {
                    let m = Arc::clone(&m_h);
                    let a = Arc::clone(&a_h);
                    async move {
                        if headers
                            .get("authorization")
                            .and_then(|v| v.to_str().ok())
                            == Some("Bearer test-key")
                        {
                            a.store(true, Ordering::SeqCst);
                        }
                        StatusCode::from_u16(m.load(Ordering::SeqCst) as u16).unwrap()
                    }
                }),
            )
            .route(
                "/ready",
                get(move || {
                    let h = Arc::clone(&r_hits);
                    async move {
                        h.fetch_add(1, Ordering::SeqCst);
                        StatusCode::OK
                    }
                }),
            );

        let url = spawn_test_router(app).await;
        let client = FlareClient::new(&url, Some("test-key".into())).unwrap();

        // /health 200 -> healthy, no /ready call, sends Authorization header.
        mode.store(200, Ordering::SeqCst);
        assert!(client.check_health().await.unwrap());
        assert_eq!(ready_hits.load(Ordering::SeqCst), 0);
        assert!(saw_auth.load(Ordering::SeqCst));

        // /health 503 (e.g. Gufo loading) -> unhealthy, no /ready call.
        mode.store(503, Ordering::SeqCst);
        assert!(!client.check_health().await.unwrap());
        assert_eq!(ready_hits.load(Ordering::SeqCst), 0);

        // /health 404 -> falls back to /ready 200 -> healthy.
        mode.store(404, Ordering::SeqCst);
        assert!(client.check_health().await.unwrap());
        assert_eq!(ready_hits.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn count_tokens_anthropic_strict_vs_tokenize_fallback() {
        use axum::Json as AxJson;
        use axum::http::StatusCode;
        use axum::routing::post;
        use std::sync::atomic::AtomicBool;

        let allow_template = Arc::new(AtomicBool::new(true));
        let at = Arc::clone(&allow_template);
        let app = axum::Router::new()
            .route(
                "/v1/messages/count_tokens",
                post(|| async { (StatusCode::NOT_FOUND, "no count_tokens") }),
            )
            .route(
                "/apply-template",
                post(move |AxJson(body): AxJson<Value>| {
                    let allow = Arc::clone(&at);
                    async move {
                        if !allow.load(Ordering::SeqCst) {
                            return (StatusCode::NOT_FOUND, AxJson(json!({})));
                        }
                        let msg = body["messages"][0]["content"].as_str().unwrap_or("");
                        (
                            StatusCode::OK,
                            AxJson(json!({ "prompt": format!("<|user|>{msg}<|end|>") })),
                        )
                    }
                }),
            )
            .route(
                "/tokenize",
                post(|AxJson(body): AxJson<Value>| async move {
                    let content = body["content"].as_str().unwrap_or("");
                    let add_special = body["add_special"].as_bool().unwrap_or(false);
                    let mut n = content.split_whitespace().count();
                    if add_special {
                        n += 1;
                    }
                    if content.contains("<|user|>") {
                        n += 2;
                    }
                    AxJson(json!({ "tokens": vec![0; n] }))
                }),
            );

        let url = spawn_test_router(app).await;
        let client = FlareClient::new(&url, None).unwrap();
        let plain = [json!({"role": "user", "content": "hello world"})];

        // Strict Anthropic call must surface HTTP 404 instead of falling back.
        let strict_err = client
            .count_tokens_anthropic("m", &plain)
            .await
            .unwrap_err();
        assert!(matches!(
            strict_err,
            CountTokensError::HttpStatus { status: 404, .. }
        ));

        // Calibration helper prefers /apply-template + /tokenize (add_special: false).
        assert_eq!(client.count_tokens("m", &plain).await.unwrap(), 4);

        // When /apply-template is absent, plain-text fallback uses /tokenize (add_special: true).
        allow_template.store(false, Ordering::SeqCst);
        assert_eq!(client.count_tokens("m", &plain).await.unwrap(), 3);

        // Multimodal content must refuse silent lossy fallback when /apply-template is absent.
        let mm = [json!({
            "role": "user",
            "content": [
                { "type": "text", "text": "describe this" },
                { "type": "image_url", "image_url": { "url": "data:image/png;base64,AAAA" } }
            ]
        })];
        let mm_err = client.count_tokens("m", &mm).await.unwrap_err().to_string();
        assert!(mm_err.contains("multimodal"));
    }

    #[tokio::test]
    async fn smoke_and_mixed_handle_unsupported_anthropic_on_llamacpp() {
        use axum::Json as AxJson;
        use axum::http::StatusCode;
        use axum::response::IntoResponse;
        use axum::routing::{get, post};
        use std::sync::atomic::AtomicUsize;

        let chat_hits = Arc::new(AtomicUsize::new(0));
        let ch = Arc::clone(&chat_hits);
        let app = axum::Router::new()
            .route("/health", get(|| async { StatusCode::OK }))
            .route(
                "/metrics",
                get(|| async {
                    "\
llamacpp:prompt_tokens_total 100
llamacpp:tokens_predicted_total 50
llamacpp:n_decode_total 10
llamacpp:requests_processing 0
llamacpp:requests_deferred 0
llamacpp:kv_cache_usage_ratio 0.05
"
                }),
            )
            .route(
                "/v1/messages",
                post(|| async { (StatusCode::NOT_FOUND, "unsupported") }),
            )
            .route(
                "/v1/messages/count_tokens",
                post(|| async { (StatusCode::NOT_FOUND, "unsupported") }),
            )
            .route(
                "/v1/responses",
                post(|| async { (StatusCode::NOT_FOUND, "unsupported") }),
            )
            .route(
                "/tokenize",
                post(|| async { AxJson(json!({ "tokens": [1, 2, 3, 4, 5] })) }),
            )
            .route(
                "/v1/completions",
                post(|| async {
                    AxJson(json!({
                        "choices": [{ "text": "hello", "finish_reason": "stop" }],
                        "usage": { "prompt_tokens": 5, "completion_tokens": 1 }
                    }))
                }),
            )
            .route(
                "/v1/chat/completions",
                post(move |AxJson(body): AxJson<Value>| {
                    let hits = Arc::clone(&ch);
                    async move {
                        hits.fetch_add(1, Ordering::SeqCst);
                        let is_stream = body["stream"].as_bool().unwrap_or(false);
                        let text = if body.get("response_format").is_some() {
                            r#"{"star":"Sirius","spectral_class":"A1V","distance_ly":8.6}"#
                        } else {
                            "2 3 5 7 11 13"
                        };
                        if is_stream {
                            let chunk = json!({
                                "choices": [{ "index": 0, "delta": { "content": text }, "finish_reason": "stop" }],
                                "usage": { "prompt_tokens": 8, "completion_tokens": 4 }
                            });
                            let body_s = format!("data: {chunk}\n\ndata: [DONE]\n\n");
                            (
                                [(axum::http::header::CONTENT_TYPE, "text/event-stream")],
                                body_s,
                            )
                                .into_response()
                        } else {
                            AxJson(json!({
                                "choices": [{ "index": 0, "message": { "role": "assistant", "content": text }, "finish_reason": "stop" }],
                                "usage": { "prompt_tokens": 8, "completion_tokens": 4 }
                            }))
                            .into_response()
                        }
                    }
                }),
            );

        let url = spawn_test_router(app).await;
        let client = FlareClient::new(&url, None).unwrap();
        let model = ModelInfo {
            id: "mock-llama".into(),
            engine: EngineKind::LlamaCpp,
            max_model_len: Some(32768),
            allow_logprobs: false,
            ..Default::default()
        };
        let cancel = CancellationToken::new();

        // Smoke suite must mark Anthropic count_tokens as SKIPPED (not false-PASS via /tokenize).
        let smoke = crate::suites::smoke::run_smoke_suite(&client, &model, 42, &cancel, &|_| {})
            .await;
        let ct_check = smoke
            .checks
            .iter()
            .find(|c| c.name == "Anthropic count_tokens")
            .unwrap();
        assert!(
            ct_check.skipped,
            "count_tokens should be skipped, got: {ct_check:?}"
        );
        let kv_check = smoke
            .checks
            .iter()
            .find(|c| c.name == "Mid-Stream Cancel & KV Recovery")
            .unwrap();
        assert!(kv_check.passed, "kv check failed: {kv_check:?}");
        assert!(kv_check.detail.contains("kv_used:5.0%"));

        // Mixed suite must rewrite Anthropic events to ChatCompletions and record them cleanly.
        chat_hits.store(0, Ordering::SeqCst);
        let events = vec![crate::models::MixedTraceEvent {
            event_id: 1,
            session_id: "s1".into(),
            turn_index: 0,
            arrival_offset_ms: 0,
            kind: "warm_chat".into(),
            protocol: ApiProtocol::AnthropicMessages,
            max_tokens: 16,
            prompt_seed: 42,
            target_context_tokens: 32,
            messages: vec![crate::models::TraceMessage {
                role: "user".into(),
                content: "hi".into(),
            }],
            needle_expected: None,
        }];
        let tmp = tempfile::tempdir().unwrap();
        let trace_path = tmp.path().join("trace.jsonl");
        let line = serde_json::to_string(&events[0]).unwrap();
        std::fs::write(&trace_path, format!("{line}\n")).unwrap();
        let mixed_res = crate::suites::mixed::run_mixed_suite(
            &client,
            &model,
            42,
            7,
            crate::cli::Profile::Quick,
            1,
            None,
            Some(trace_path.as_path()),
            &cancel,
            &|_| {},
        )
        .await;
        assert_eq!(mixed_res.requests_ok, 1);
        assert_eq!(mixed_res.requests_failed, 0);
        assert_eq!(chat_hits.load(Ordering::SeqCst), 1);
        assert!(mixed_res.min_free_pages.is_none());
    }
}
