use std::collections::BTreeMap;

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};

use crate::cli::RunConfig;

pub const REPORT_SCHEMA_VERSION: u32 = 1;
pub const CORPUS_VERSION: &str = "astrolabe-corpus-v1";

/// Helios `GET /metrics?format=json` point-in-time snapshot.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct HeliosMetrics {
    pub prefill_tokens: u64,
    pub generated_tokens: u64,
    pub draft_steps: u64,
    pub verify_steps: u64,
    pub verification_drafts: u64,
    pub verification_rounds: u64,
    pub accepted_drafts: u64,
    pub draft_rounds: u64,
    pub active: u64,
    pub pending: u64,
    pub completed: u64,
    pub reasoning_budget_cuts: u64,
    pub failed: u64,
    pub replay_gpu_ns: u64,
    pub replay_readiness_wait_ns: u64,
    pub replay_readiness_samples: u64,
    pub reused_tokens: u64,
    pub cached_pages: u64,
    pub free_pages: u64,
    pub total_pages: u64,
    pub page_tokens: u64,
    /// Optional `[0.0, 1.0]` KV cache utilization ratio reported by Prometheus engines
    /// without discrete page-pool counts.
    #[serde(default)]
    pub kv_usage_ratio: Option<f64>,
    pub host_hits: u64,
    pub host_reused_tokens: u64,
    pub host_memory_records: u64,
    pub host_disk_records: u64,
    pub host_bytes_out: u64,
    pub host_bytes_in: u64,
    pub decode_weight_bytes: u64,
    pub learned_drafter: bool,
    pub input_decoded_images_total: u64,
    pub input_prepared_images_total: u64,
    pub input_cache_payload_hits_total: u64,
}

impl HeliosMetrics {
    /// Returns KV cache utilization ratio in `0.0..=1.0`, preferring real page counts
    /// when present and falling back to Prometheus `kv_usage_ratio`.
    pub fn kv_used_ratio(&self) -> Option<f64> {
        if self.total_pages > 0 {
            let used = self.total_pages.saturating_sub(self.free_pages);
            Some((used as f64 / self.total_pages as f64).clamp(0.0, 1.0))
        } else {
            self.kv_usage_ratio.map(|r| r.clamp(0.0, 1.0))
        }
    }
}

/// Delta computed between two Helios metric snapshots (after - before).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct HeliosMetricsDelta {
    pub wall_s: f64,
    pub prefill_tokens: u64,
    pub generated_tokens: u64,
    pub draft_steps: u64,
    pub verify_steps: u64,
    pub verification_drafts: u64,
    pub verification_rounds: u64,
    pub accepted_drafts: u64,
    pub draft_rounds: u64,
    pub completed: u64,
    pub reasoning_budget_cuts: u64,
    pub failed: u64,
    pub replay_gpu_ns: u64,
    pub reused_tokens: u64,
    pub host_hits: u64,
    pub host_reused_tokens: u64,
    pub decode_weight_bytes: u64,
    pub learned_drafter: bool,

    // Derived rates independent of MTP vs with MTP
    pub verify_steps_per_sec: Option<f64>,
    pub draft_steps_per_sec: Option<f64>,
    pub mtp_acceptance_rate: Option<f64>,
    pub tokens_per_verify_step: Option<f64>,
    pub effective_weight_bandwidth_gb_s: Option<f64>,
    pub gpu_utilization_ratio: Option<f64>,
}

impl HeliosMetricsDelta {
    pub fn between(before: &HeliosMetrics, after: &HeliosMetrics, wall_s: f64) -> Self {
        let verify_steps = after.verify_steps.saturating_sub(before.verify_steps);
        let draft_steps = after.draft_steps.saturating_sub(before.draft_steps);
        let generated_tokens = after
            .generated_tokens
            .saturating_sub(before.generated_tokens);
        let verification_drafts = after
            .verification_drafts
            .saturating_sub(before.verification_drafts);
        let accepted_drafts = after.accepted_drafts.saturating_sub(before.accepted_drafts);
        let replay_gpu_ns = after.replay_gpu_ns.saturating_sub(before.replay_gpu_ns);
        let decode_weight_bytes = after.decode_weight_bytes.max(before.decode_weight_bytes);

        let verify_steps_per_sec = (wall_s > 0.0 && verify_steps > 0)
            .then_some(verify_steps as f64 / wall_s);
        let draft_steps_per_sec = (wall_s > 0.0 && draft_steps > 0)
            .then_some(draft_steps as f64 / wall_s);
        let mtp_acceptance_rate = (verification_drafts > 0)
            .then_some(accepted_drafts as f64 / verification_drafts as f64);
        let tokens_per_verify_step = (verify_steps > 0)
            .then_some(generated_tokens as f64 / verify_steps as f64);
        let effective_weight_bandwidth_gb_s = match (verify_steps_per_sec, decode_weight_bytes) {
            (Some(sps), b) if b > 0 => Some((sps * b as f64) / 1e9),
            _ => None,
        };
        let gpu_utilization_ratio = (wall_s > 0.0 && replay_gpu_ns > 0)
            .then_some((replay_gpu_ns as f64 / 1e9) / wall_s);

        Self {
            wall_s,
            prefill_tokens: after.prefill_tokens.saturating_sub(before.prefill_tokens),
            generated_tokens,
            draft_steps,
            verify_steps,
            verification_drafts,
            verification_rounds: after
                .verification_rounds
                .saturating_sub(before.verification_rounds),
            accepted_drafts,
            draft_rounds: after.draft_rounds.saturating_sub(before.draft_rounds),
            completed: after.completed.saturating_sub(before.completed),
            reasoning_budget_cuts: after
                .reasoning_budget_cuts
                .saturating_sub(before.reasoning_budget_cuts),
            failed: after.failed.saturating_sub(before.failed),
            replay_gpu_ns,
            reused_tokens: after.reused_tokens.saturating_sub(before.reused_tokens),
            host_hits: after.host_hits.saturating_sub(before.host_hits),
            host_reused_tokens: after
                .host_reused_tokens
                .saturating_sub(before.host_reused_tokens),
            decode_weight_bytes,
            learned_drafter: after.learned_drafter || before.learned_drafter,
            verify_steps_per_sec,
            draft_steps_per_sec,
            mtp_acceptance_rate,
            tokens_per_verify_step,
            effective_weight_bandwidth_gb_s,
            gpu_utilization_ratio,
        }
    }
}

/// Serving engine family detected from `/v1/models`, `/props`, and `/metrics`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EngineKind {
    #[default]
    Flare,
    LlamaCpp,
    Gufo,
    Unknown,
}

impl EngineKind {
    pub fn label(self) -> &'static str {
        match self {
            Self::Flare => "flare",
            Self::LlamaCpp => "llama.cpp",
            Self::Gufo => "gufo",
            Self::Unknown => "unknown",
        }
    }
}

/// Server model metadata from `/v1/models` (and optional `/props` / `/metrics` probes).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ModelInfo {
    pub id: String,
    pub root: Option<String>,
    pub max_model_len: Option<usize>,
    pub allow_logprobs: bool,
    pub max_top_logprobs: Option<usize>,
    pub max_concurrency: Option<usize>,
    pub prefill_chunk_size: Option<usize>,
    pub default_max_tokens: Option<usize>,
    pub thinking_token_budget: Option<u32>,
    pub input_modalities: Vec<String>,
    pub vocab_size: Option<usize>,
    #[serde(default)]
    pub default_temperature: Option<f64>,
    #[serde(default)]
    pub temperature_range: Option<(f64, f64)>,
    #[serde(default)]
    pub has_sampling_ranges: bool,
    #[serde(default)]
    pub engine: EngineKind,
}

/// Resolved effective sampling temperature after accounting for Helios `sampling_defaults`
/// and `sampling_ranges` (where a `null` range entry means fixed to the core default).
#[derive(Clone, Debug, PartialEq)]
pub struct EffectiveTemperature {
    pub requested: Option<f64>,
    pub effective: Option<f64>,
    pub fixed_default: bool,
    pub clamped: bool,
    pub allowed_range: Option<(f64, f64)>,
}

fn fmt_temp(v: f64) -> String {
    let s = format!("{v:.2}");
    let trimmed = s.trim_end_matches('0');
    if trimmed.ends_with('.') {
        format!("{trimmed}0")
    } else {
        trimmed.to_string()
    }
}

impl EffectiveTemperature {
    pub fn header_label(&self) -> String {
        match (self.requested, self.effective) {
            (Some(req), Some(eff)) if self.clamped && self.fixed_default => {
                format!(
                    "T={} (clamped to core default; requested {})",
                    fmt_temp(eff),
                    fmt_temp(req)
                )
            }
            (Some(req), Some(eff)) if self.clamped => {
                if let Some((lo, hi)) = self.allowed_range {
                    format!(
                        "T={} (clamped to {}..{}; requested {})",
                        fmt_temp(eff),
                        fmt_temp(lo),
                        fmt_temp(hi),
                        fmt_temp(req)
                    )
                } else {
                    format!("T={} (clamped; requested {})", fmt_temp(eff), fmt_temp(req))
                }
            }
            (None, Some(eff)) if self.fixed_default => {
                format!("T={} (core default, fixed)", fmt_temp(eff))
            }
            (None, Some(eff)) => format!("T={} (core default)", fmt_temp(eff)),
            (None, None) => "T=core default".into(),
            (Some(req), _) => format!("T={}", fmt_temp(req)),
        }
    }

    pub fn discord_label(&self) -> Option<String> {
        match (self.requested, self.effective) {
            (_, Some(eff)) if self.clamped => Some(format!("T `{}` *(clamped)*", fmt_temp(eff))),
            (None, Some(eff)) if self.fixed_default => {
                Some(format!("T `{}` *(fixed)*", fmt_temp(eff)))
            }
            (None, Some(eff)) => Some(format!("T `{}`", fmt_temp(eff))),
            (Some(req), _) => Some(format!("T `{}`", fmt_temp(req))),
            (None, None) => None,
        }
    }

    pub fn discover_label(&self) -> Option<String> {
        match self.effective {
            Some(eff) if self.fixed_default => Some(format!("{}(fixed)", fmt_temp(eff))),
            Some(eff) => {
                if let Some((lo, hi)) = self.allowed_range {
                    Some(format!("{}({}..{})", fmt_temp(eff), fmt_temp(lo), fmt_temp(hi)))
                } else {
                    Some(fmt_temp(eff))
                }
            }
            None => None,
        }
    }
}

impl ModelInfo {
    pub fn supports_vision(&self) -> bool {
        self.input_modalities.iter().any(|m| m == "image")
    }

    /// Injects engine-appropriate thinking/reasoning disable or token-budget fields into an
    /// OpenAI `/v1/chat/completions` request `extra` map.
    pub fn apply_thinking_controls(
        &self,
        extra: &mut serde_json::Map<String, serde_json::Value>,
        no_thinking: bool,
        thinking_budget: Option<u32>,
    ) {
        if no_thinking {
            match self.engine {
                EngineKind::Flare => {
                    extra.insert("enable_thinking".into(), serde_json::json!(false));
                    extra.insert("reasoning_effort".into(), serde_json::json!("none"));
                }
                EngineKind::LlamaCpp | EngineKind::Gufo | EngineKind::Unknown => {
                    extra.insert("reasoning_effort".into(), serde_json::json!("none"));
                    let kwargs = extra
                        .entry("chat_template_kwargs")
                        .or_insert_with(|| serde_json::json!({}));
                    if let Some(obj) = kwargs.as_object_mut() {
                        obj.insert("enable_thinking".into(), serde_json::json!(false));
                    } else {
                        *kwargs = serde_json::json!({ "enable_thinking": false });
                    }
                }
            }
        } else if let Some(budget) = thinking_budget
            && budget > 0
        {
            match self.engine {
                EngineKind::Flare => {
                    extra.insert("thinking_token_budget".into(), serde_json::json!(budget));
                }
                EngineKind::LlamaCpp | EngineKind::Gufo => {
                    extra.insert("reasoning_budget_tokens".into(), serde_json::json!(budget));
                }
                EngineKind::Unknown => {}
            }
        }
    }

    /// Resolves what temperature Helios will actually run with given an optional client override.
    /// In Helios (`helios/src/server/request.rs`), an explicit `sampling_ranges` object with
    /// `"temperature": null` fixes temperature to `sampling_defaults.temperature`.
    pub fn resolve_temperature(&self, requested: Option<f64>) -> EffectiveTemperature {
        let (allowed_range, fixed_default) = if let Some((lo, hi)) = self.temperature_range {
            (Some((lo, hi)), (hi - lo).abs() < 1e-6)
        } else if self.has_sampling_ranges {
            match self.default_temperature {
                Some(d) => (Some((d, d)), true),
                None => (None, false),
            }
        } else {
            (None, false)
        };

        match requested {
            None => EffectiveTemperature {
                requested: None,
                effective: self.default_temperature,
                fixed_default,
                clamped: false,
                allowed_range,
            },
            Some(req) => {
                if let Some((lo, hi)) = allowed_range {
                    let eff = req.clamp(lo, hi);
                    EffectiveTemperature {
                        requested: Some(req),
                        effective: Some(eff),
                        fixed_default,
                        clamped: (eff - req).abs() > 1e-6,
                        allowed_range,
                    }
                } else {
                    EffectiveTemperature {
                        requested: Some(req),
                        effective: Some(req),
                        fixed_default: false,
                        clamped: false,
                        allowed_range: None,
                    }
                }
            }
        }
    }
}

/// How an endpoint was discovered.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DiscoverySource {
    Mdns,
    LocalProc,
    Orbit,
    Manual,
    PortProbe,
}

/// mDNS `_ai-gateway._tcp.local.` advertisement record (PR #657).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct MdnsAdvertisement {
    pub instance_name: String,
    pub srv_target: String,
    pub addresses: Vec<String>,
    pub port: u16,
    pub product: Option<String>,
    pub path: String,
    pub tls: bool,
    pub auth_required: bool,
    pub protocols: Vec<String>,
    pub run_id: Option<String>,
}

/// One GPU reported by either local NVML or an Orbit node agent.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct GpuTelemetry {
    pub host: String,
    pub index: u32,
    pub uuid: String,
    pub name: String,
    pub revision: String,
    pub memory_total_bytes: u64,
    pub memory_free_bytes: u64,
    pub utilization_pct: Option<u32>,
    pub memory_utilization_pct: Option<u32>,
    pub temperature_c: Option<u32>,
    pub clock_mhz: Option<u32>,
    pub max_clock_mhz: Option<u32>,
    pub power_watts: Option<f64>,
    pub throttle_reasons: Vec<String>,
    /// Whether this GPU is actively owned by the target Flare instance / Orbit group.
    pub used_by_flare: bool,
    pub orbit_group: Option<String>,
    pub orbit_rank: Option<usize>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct HostTopology {
    pub host: String,
    pub address: Option<String>,
    pub source: String,
    pub reachable: bool,
    pub error: Option<String>,
    pub gpus: Vec<GpuTelemetry>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ClusterTopology {
    /// "orbit", "local-nvml", "local-amd", "local-hybrid", "ssh-nvml", "ssh-amd", "ssh-hybrid", "remote-http-only"
    pub mode: String,
    pub cluster_name: Option<String>,
    pub group_name: Option<String>,
    pub group_id: Option<String>,
    pub hosts: Vec<HostTopology>,
}

impl ClusterTopology {
    pub fn active_flare_gpus(&self) -> Vec<&GpuTelemetry> {
        self.hosts
            .iter()
            .flat_map(|h| h.gpus.iter())
            .filter(|g| g.used_by_flare)
            .collect()
    }

    #[allow(dead_code)]
    pub fn any_throttled(&self) -> bool {
        self.active_flare_gpus()
            .iter()
            .any(|g| !g.throttle_reasons.is_empty())
    }
}

/// Telemetry summary aggregated over the duration of a test run.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct TelemetrySummary {
    pub samples: usize,
    pub any_throttled: bool,
    pub throttle_events: Vec<String>,
    pub per_gpu: Vec<GpuRunAggregate>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct GpuRunAggregate {
    pub host: String,
    pub index: u32,
    pub uuid: String,
    pub name: String,
    pub revision: String,
    pub used_by_flare: bool,
    pub avg_util_pct: Option<f64>,
    pub peak_temp_c: Option<u32>,
    pub min_clock_mhz: Option<u32>,
    pub avg_clock_mhz: Option<f64>,
    pub avg_power_w: Option<f64>,
    pub peak_power_w: Option<f64>,
    pub throttle_reasons_seen: Vec<String>,
}

/// Discovered Flare server endpoint.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DiscoveredInstance {
    pub base_url: String,
    pub sources: Vec<DiscoverySource>,
    pub healthy: bool,
    pub auth_required: bool,
    pub local_pid: Option<u32>,
    pub local_cmdline: Option<String>,
    pub local_cuda_visible_devices: Option<String>,
    #[serde(default)]
    pub ssh_target: Option<String>,
    pub mdns: Option<MdnsAdvertisement>,
    pub model: Option<ModelInfo>,
    pub initial_metrics: Option<HeliosMetrics>,
    pub topology: ClusterTopology,
}

impl DiscoveredInstance {
    pub fn display_label(&self) -> String {
        let model_name = self
            .model
            .as_ref()
            .map(|m| m.id.as_str())
            .unwrap_or("<unknown model>");
        let tag = self
            .mdns
            .as_ref()
            .and_then(|m| m.run_id.as_deref())
            .map(|id| format!(" id:{}", &id[..id.len().min(8)]))
            .unwrap_or_default();
        format!("{} — {}{}", self.base_url, model_name, tag)
    }
}

/// Distribution summary with both classic summary stats and tail percentiles.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct SummaryStats {
    pub count: usize,
    pub min: f64,
    pub mean: f64,
    pub stddev: f64,
    pub p50: f64,
    pub p75: f64,
    pub p95: f64,
    pub p99: f64,
    pub max: f64,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct HygieneReport {
    pub replacement_char_count: usize,
    pub degenerate_repetition: bool,
    pub leaked_special_tokens: Vec<String>,
    pub empty_output: bool,
    pub notes: Vec<String>,
}

impl HygieneReport {
    pub fn is_clean(&self) -> bool {
        self.replacement_char_count == 0
            && !self.degenerate_repetition
            && self.leaked_special_tokens.is_empty()
            && !self.empty_output
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ApiProtocol {
    Completions,
    ChatCompletions,
    AnthropicMessages,
    Responses,
}

impl ApiProtocol {
    pub fn label(&self) -> &'static str {
        match self {
            Self::Completions => "/v1/completions",
            Self::ChatCompletions => "/v1/chat/completions",
            Self::AnthropicMessages => "/v1/messages",
            Self::Responses => "/v1/responses",
        }
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ObservedToolCall {
    pub name: String,
    pub arguments: String,
}

/// Per-request timing, token accounting, and hygiene output.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct RequestObservation {
    pub protocol: Option<ApiProtocol>,
    pub streamed: bool,
    pub http_status: u16,
    pub ok: bool,
    pub error: Option<String>,
    pub prompt_tokens: Option<u64>,
    pub completion_tokens: Option<u64>,
    pub reasoning_tokens_est: usize,
    pub answer_tokens_est: usize,
    pub ttft_ms: Option<f64>,
    pub ttfa_ms: Option<f64>,
    pub total_ms: f64,
    pub decode_tok_s: Option<f64>,
    #[serde(default)]
    pub answer_decode_tok_s: Option<f64>,
    #[serde(default)]
    pub peak_1s_tok_s: Option<f64>,
    #[serde(default)]
    pub answer_peak_1s_tok_s: Option<f64>,
    #[serde(default)]
    pub peak_3s_tok_s: Option<f64>,
    #[serde(skip)]
    pub token_instants: Vec<std::time::Instant>,
    #[serde(skip)]
    pub reasoning_instants: Vec<std::time::Instant>,
    #[serde(skip)]
    pub answer_instants: Vec<std::time::Instant>,
    pub itl_ms: Vec<f64>,
    pub itl_stats: Option<SummaryStats>,
    pub finish_reason: Option<String>,
    pub response_id: Option<String>,
    pub malformed_sse_chunks: usize,
    pub hygiene: HygieneReport,
    pub text_preview: String,
    pub full_text: String,
    pub reasoning_text: String,
    pub tool_calls_seen: usize,
    #[serde(default)]
    pub tool_calls: Vec<ObservedToolCall>,
    pub top_logprobs_sample: Vec<(String, f64)>,
}

/// One smoke check result.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SmokeCheckResult {
    pub name: String,
    pub protocol: Option<ApiProtocol>,
    pub passed: bool,
    pub skipped: bool,
    pub soft_warning: bool,
    pub latency_ms: f64,
    pub detail: String,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct SmokeSuiteResult {
    pub checks: Vec<SmokeCheckResult>,
    pub metrics_delta: Option<HeliosMetricsDelta>,
}

/// One cold-prefill test point.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PrefillPointResult {
    pub label: String,
    pub category: String, // "power_of_2", "boundary", "random"
    pub target_tokens: usize,
    pub actual_prompt_tokens: Option<u64>,
    #[serde(default)]
    pub actual_prefilled_tokens: Option<u64>,
    pub completion_tokens: Option<u64>,
    pub ttft_ms: Option<f64>,
    pub prefill_tok_s: Option<f64>,
    pub decode_tok_s: Option<f64>,
    pub decode_steps_per_sec: Option<f64>,
    pub reused_tokens_delta: u64,
    pub host_reused_tokens_delta: u64,
    pub verified_cold: bool,
    pub needle_expected: String,
    pub needle_matched: bool,
    pub hygiene_clean: bool,
    pub ok: bool,
    pub error: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PrefixCacheCheckResult {
    pub label: String,
    pub cold_ttft_ms: Option<f64>,
    pub warm_ttft_ms: Option<f64>,
    pub speedup_x: Option<f64>,
    pub warm_reused_tokens: u64,
    pub branch_turn_ok: bool,
    pub ok: bool,
    pub detail: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DeepContextDecodePoint {
    pub context_tokens_target: usize,
    pub actual_prompt_tokens: Option<u64>,
    pub completion_tokens: Option<u64>,
    pub ttft_ms: Option<f64>,
    pub decode_tok_s: Option<f64>,
    pub verify_steps_per_sec: Option<f64>,
    pub mtp_acceptance_rate: Option<f64>,
    pub tokens_per_verify_step: Option<f64>,
    pub itl_stats: Option<SummaryStats>,
    pub ok: bool,
    pub error: Option<String>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct PrefillSuiteResult {
    pub points: Vec<PrefillPointResult>,
    pub prefix_cache_check: Option<PrefixCacheCheckResult>,
    pub deep_context_decode: Vec<DeepContextDecodePoint>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DecodeDomain {
    Prose,
    Stem,
    Business,
    Coding,
}

impl DecodeDomain {
    pub const ALL: [DecodeDomain; 4] = [
        DecodeDomain::Prose,
        DecodeDomain::Stem,
        DecodeDomain::Business,
        DecodeDomain::Coding,
    ];

    pub fn label(&self) -> &'static str {
        match self {
            Self::Prose => "Prose",
            Self::Stem => "STEM",
            Self::Business => "Business",
            Self::Coding => "Coding",
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DecodeCellResult {
    pub domain: DecodeDomain,
    pub concurrency: usize,
    pub target_decode_tokens: usize,
    pub wall_s: f64,
    #[serde(default)]
    pub decode_window_s: f64,
    #[serde(default)]
    pub overlap_window_s: Option<f64>,
    pub requests_ok: usize,
    pub requests_failed: usize,
    pub early_stops: usize,
    pub total_completion_tokens: u64,
    #[serde(default)]
    pub total_reasoning_chunks: usize,
    #[serde(default)]
    pub total_answer_chunks: usize,
    #[serde(default)]
    pub answer_share_pct: Option<f64>,
    pub aggregate_tok_s: f64,
    #[serde(default)]
    pub overlap_agg_tok_s: Option<f64>,
    #[serde(default)]
    pub sustained_agg_tok_s: Option<f64>,
    #[serde(default)]
    pub peak_1s_agg_tok_s: Option<f64>,
    #[serde(default)]
    pub peak_3s_agg_tok_s: Option<f64>,
    #[serde(default)]
    pub answer_agg_tok_s: Option<f64>,
    #[serde(default)]
    pub answer_overlap_agg_tok_s: Option<f64>,
    #[serde(default)]
    pub answer_peak_1s_agg_tok_s: Option<f64>,
    #[serde(default)]
    pub peak_1s_req_tok_s: SummaryStats,
    pub ttft_ms: SummaryStats,
    pub ttfa_ms: SummaryStats,
    pub itl_ms: SummaryStats,
    pub request_decode_tok_s: SummaryStats,
    pub verify_steps_per_sec: Option<f64>,
    #[serde(default)]
    pub peak_1s_verify_steps_per_sec: Option<f64>,
    pub draft_steps_per_sec: Option<f64>,
    pub mtp_acceptance_rate: Option<f64>,
    pub tokens_per_verify_step: Option<f64>,
    pub effective_weight_bandwidth_gb_s: Option<f64>,
    pub hygiene_issues: usize,
    #[serde(default)]
    pub error_samples: Vec<String>,
    pub metrics_delta: Option<HeliosMetricsDelta>,
}

impl DecodeCellResult {
    /// Returns aggregate decode tok/s for the requested windowing mode, falling back cleanly
    /// for older JSON reports or non-overlapping/serialized batches.
    pub fn agg_for_mode(&self, mode: crate::cli::AggMode) -> f64 {
        match mode {
            crate::cli::AggMode::Overlap => self
                .overlap_agg_tok_s
                .or(self.sustained_agg_tok_s)
                .unwrap_or(self.aggregate_tok_s),
            crate::cli::AggMode::Sustained => {
                self.sustained_agg_tok_s.unwrap_or(self.aggregate_tok_s)
            }
        }
    }

    /// Returns content-only (answer) aggregate decode tok/s for the requested windowing mode.
    pub fn answer_agg_for_mode(&self, mode: crate::cli::AggMode) -> Option<f64> {
        match mode {
            crate::cli::AggMode::Overlap => self.answer_overlap_agg_tok_s.or(self.answer_agg_tok_s),
            crate::cli::AggMode::Sustained => self.answer_agg_tok_s,
        }
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct DecodeSuiteResult {
    pub cells: Vec<DecodeCellResult>,
}

/// One deterministic event in a replayable mixed-traffic JSONL trace.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MixedTraceEvent {
    pub event_id: u64,
    pub session_id: String,
    pub turn_index: usize,
    pub arrival_offset_ms: u64,
    pub kind: String, // "cold_prefill", "warm_chat", "coding_decode", "prose_decode", "tool_turn"
    pub protocol: ApiProtocol,
    pub max_tokens: usize,
    pub prompt_seed: u64,
    pub target_context_tokens: usize,
    pub messages: Vec<TraceMessage>,
    pub needle_expected: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TraceMessage {
    pub role: String,
    pub content: String,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct MixedSuiteResult {
    pub concurrency: usize,
    pub trace_events_total: usize,
    pub trace_sha256: String,
    pub trace_path_used: Option<String>,
    pub wall_s: f64,
    pub requests_ok: usize,
    pub requests_failed: usize,
    pub http_429_5xx: usize,
    pub malformed_sse_chunks: usize,
    pub hygiene_issues: usize,
    pub needle_checks_total: usize,
    pub needle_checks_passed: usize,
    pub aggregate_tok_s: f64,
    #[serde(default)]
    pub peak_1s_agg_tok_s: Option<f64>,
    pub ttft_ms: SummaryStats,
    pub itl_ms: SummaryStats,
    pub decode_tok_s: SummaryStats,
    pub verify_steps_per_sec: Option<f64>,
    #[serde(default)]
    pub peak_1s_verify_steps_per_sec: Option<f64>,
    pub mtp_acceptance_rate: Option<f64>,
    pub peak_active: u64,
    pub peak_pending: u64,
    pub min_free_pages: Option<u64>,
    pub per_kind_itl_max_ms: BTreeMap<String, f64>,
    #[serde(default)]
    pub error_samples: Vec<String>,
    pub metrics_delta: Option<HeliosMetricsDelta>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Provenance {
    pub schema_version: u32,
    pub astrolabe_version: String,
    pub corpus_version: String,
    #[serde(default)]
    pub run_nonce: u64,
    pub started_at: DateTime<Utc>,
    pub finished_at: Option<DateTime<Utc>>,
    pub client_hostname: String,
    pub target_url: String,
    pub discovery_sources: Vec<DiscoverySource>,
    pub mdns_run_id: Option<String>,
    pub model: Option<ModelInfo>,
    pub topology: ClusterTopology,
    pub config: RunConfig,
    pub cancelled_early: bool,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct LiveSnapshot {
    pub live_tok_s: f64,
    pub live_answer_tok_s: f64,
    pub live_prefill_tok_s: f64,
    pub live_steps_s: f64,
    pub live_mtp_pct: Option<f64>,
    pub live_tok_per_step: Option<f64>,
    pub active_requests: u64,
    pub server_active: u64,
    pub server_pending: u64,
    pub kv_used_pct: Option<f64>,
    pub cell_reasoning_tokens: u64,
    pub cell_answer_tokens: u64,
    pub cell_target_tokens: u64,
}

/// Unbounded real-world one-shot coding benchmark: recreate Tetris with visuals & Web Audio music.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct TetrisSuiteResult {
    pub ok: bool,
    pub error: Option<String>,
    pub finish_reason: Option<String>,
    pub wall_s: f64,
    pub prompt_tokens: Option<u64>,
    pub completion_tokens: u64,
    pub reasoning_chunks: usize,
    pub answer_chunks: usize,
    pub answer_share_pct: Option<f64>,
    pub ttft_ms: Option<f64>,
    pub ttfa_ms: Option<f64>,
    pub decode_tok_s: Option<f64>,
    pub peak_1s_tok_s: Option<f64>,
    pub peak_3s_tok_s: Option<f64>,
    pub answer_decode_tok_s: Option<f64>,
    pub answer_peak_1s_tok_s: Option<f64>,
    pub itl_ms: SummaryStats,
    pub verify_steps_per_sec: Option<f64>,
    pub peak_1s_verify_steps_per_sec: Option<f64>,
    pub draft_steps_per_sec: Option<f64>,
    pub mtp_acceptance_rate: Option<f64>,
    pub tokens_per_verify_step: Option<f64>,
    pub effective_weight_bandwidth_gb_s: Option<f64>,
    pub has_html_doc: bool,
    pub has_canvas_or_svg: bool,
    pub has_web_audio: bool,
    pub has_game_loop: bool,
    pub html_bytes: usize,
    pub saved_html_path: Option<String>,
    pub hygiene_clean: bool,
    pub preview_lines: Vec<String>,
    pub metrics_delta: Option<HeliosMetricsDelta>,
}

/// Per-run outcome stored as a sample inside an `EvalProfileResult`.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct EvalSampleOutcome {
    pub run_index: usize,
    pub correct: bool,
    pub score_label: String,
    pub parsed_answer: String,
    pub detail: String,
    pub completion_tokens: u64,
    pub ttft_ms: Option<f64>,
    pub decode_tok_s: Option<f64>,
    pub finish_reason: Option<String>,
}

/// Aggregate result for one opt-in consistency/reasoning eval profile
/// (`hotel`, `estonia`, `estonia-long`, `lavd`, `needle-checksum`).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct EvalProfileResult {
    pub profile_id: String,
    pub label: String,
    pub prompt_sha256: String,
    pub prompt_chars: usize,
    pub prompt_tokens: Option<u64>,
    pub concurrency: usize,
    pub requested_runs: usize,
    pub completed_runs: usize,
    pub ok_runs: usize,
    pub failed_runs: usize,
    pub scout_ttft_ms: Option<f64>,
    pub scout_prefill_tok_s: Option<f64>,
    pub correct_count: usize,
    pub finished_count: usize,
    pub pass_rate_pct: f64,
    pub finished_pass_rate_pct: Option<f64>,
    pub wilson_ci_95: Option<(f64, f64)>,
    pub label_counts: BTreeMap<String, usize>,
    pub completion_tokens: SummaryStats,
    pub ttft_ms: SummaryStats,
    pub decode_tok_s: SummaryStats,
    pub wall_s: f64,
    pub aggregate_tok_s: f64,
    pub verify_steps_per_sec: Option<f64>,
    pub mtp_acceptance_rate: Option<f64>,
    pub expected_summary: String,
    pub sample_runs: Vec<EvalSampleOutcome>,
    pub error_samples: Vec<String>,
    pub metrics_delta: Option<HeliosMetricsDelta>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ToolEvalCategoryScore {
    pub category: String,
    pub label: String,
    pub earned: u64,
    pub max: u64,
    pub percent: f64,
    pub pass_count: usize,
    pub partial_count: usize,
    pub fail_count: usize,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ToolEvalCapabilityScore {
    pub capability: String,
    pub label: String,
    pub earned: u64,
    pub max: u64,
    pub percent: f64,
    pub scenarios: usize,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ToolEvalNotPassed {
    pub scenario_id: String,
    pub status: String,
    pub points: u64,
    pub summary: String,
    pub failure_kind: Option<String>,
    pub safety_violation: bool,
}

/// Structured result from running `SeraphimSerapis/tool-eval-bench`.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ToolEvalResult {
    pub ok: bool,
    pub status: String,
    pub error: Option<String>,
    pub final_score: Option<f64>,
    pub rating: Option<String>,
    pub total_points: Option<u64>,
    pub max_points: Option<u64>,
    pub scenarios_total: usize,
    pub pass_count: usize,
    pub partial_count: usize,
    pub fail_count: usize,
    pub graded_count: usize,
    pub pass_rate_pct: Option<f64>,
    pub completion_rate_pct: Option<f64>,
    pub deployability: Option<f64>,
    pub responsiveness: Option<f64>,
    pub median_turn_ms: Option<f64>,
    pub total_tokens: Option<u64>,
    pub wall_s: f64,
    pub tool_eval_version: Option<String>,
    pub config_fingerprint: Option<String>,
    pub leaderboard_settings: bool,
    pub hardmode: bool,
    pub parallel: usize,
    pub artifacts_dir: Option<String>,
    pub report_path: Option<String>,
    pub safety_warnings: Vec<String>,
    pub categories: Vec<ToolEvalCategoryScore>,
    pub capabilities: Vec<ToolEvalCapabilityScore>,
    pub not_passed: Vec<ToolEvalNotPassed>,
}

/// One domain cell in the NVIDIA SPEED-Bench Qualitative track (11 semantic domains).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct SpeedBenchCategoryCell {
    pub category: String,
    pub prompts_total: usize,
    pub prompts_ok: usize,
    pub prompts_failed: usize,
    pub turns_completed: usize,
    pub concurrency: usize,
    pub wall_s: f64,
    pub total_prompt_tokens: u64,
    pub total_completion_tokens: u64,
    pub aggregate_tok_s: f64,
    pub request_decode_tok_s: SummaryStats,
    pub ttft_ms: SummaryStats,
    pub itl_ms: SummaryStats,
    /// Mean acceptance length τ = Δgenerated_tokens / Δverify_steps (1.0 without speculation).
    pub mean_acceptance_len: Option<f64>,
    pub mtp_acceptance_rate: Option<f64>,
    pub verify_steps_per_sec: Option<f64>,
    pub effective_weight_bandwidth_gb_s: Option<f64>,
    pub metrics_delta: Option<HeliosMetricsDelta>,
    pub error_samples: Vec<String>,
}

/// One (ISL, entropy_tier, concurrency) cell in the NVIDIA SPEED-Bench Throughput track.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct SpeedBenchThroughputCell {
    pub isl_label: String,
    pub isl_target_tokens: usize,
    pub entropy_tier: String,
    pub concurrency: usize,
    pub prompts_total: usize,
    pub prompts_ok: usize,
    pub prompts_failed: usize,
    pub wall_s: f64,
    pub total_prompt_tokens: u64,
    pub total_completion_tokens: u64,
    /// Strict full-C overlap decode aggregate tok/s.
    pub aggregate_tok_s: f64,
    /// Sustained batch decode aggregate tok/s.
    pub sustained_agg_tok_s: f64,
    pub request_decode_tok_s: SummaryStats,
    pub ttft_ms: SummaryStats,
    pub itl_ms: SummaryStats,
    pub mean_acceptance_len: Option<f64>,
    pub mtp_acceptance_rate: Option<f64>,
    pub verify_steps_per_sec: Option<f64>,
    pub effective_weight_bandwidth_gb_s: Option<f64>,
    pub metrics_delta: Option<HeliosMetricsDelta>,
    pub error_samples: Vec<String>,
}

impl SpeedBenchThroughputCell {
    pub fn agg_for_mode(&self, mode: crate::cli::AggMode) -> f64 {
        match mode {
            crate::cli::AggMode::Overlap => self.aggregate_tok_s,
            crate::cli::AggMode::Sustained => {
                if self.sustained_agg_tok_s > 0.0 {
                    self.sustained_agg_tok_s
                } else {
                    self.aggregate_tok_s
                }
            }
        }
    }
}

/// Aggregate result for NVIDIA SPEED-Bench (Qualitative and/or Throughput tracks).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct SpeedBenchResult {
    pub ok: bool,
    pub error: Option<String>,
    pub dataset_source: String,
    pub learned_drafter: bool,
    pub max_tokens_per_turn: usize,
    pub per_category_cap: Option<usize>,
    pub skipped_placeholder_count: usize,
    pub skipped_isls: Vec<String>,
    pub wall_s: f64,
    /// Macro-averaged mean acceptance length τ across all Qualitative domains.
    pub macro_acceptance_len: Option<f64>,
    /// Macro-averaged MTP acceptance rate across all Qualitative domains.
    pub macro_mtp_acceptance_rate: Option<f64>,
    /// Macro-averaged per-request decode tok/s across all Qualitative domains.
    pub macro_decode_tok_s: Option<f64>,
    pub qualitative: Vec<SpeedBenchCategoryCell>,
    pub throughput: Vec<SpeedBenchThroughputCell>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AstrolabeReport {
    pub provenance: Provenance,
    pub warmup_ms: Option<f64>,
    pub smoke: Option<SmokeSuiteResult>,
    pub prefill: Option<PrefillSuiteResult>,
    pub decode: Option<DecodeSuiteResult>,
    pub mixed: Option<MixedSuiteResult>,
    #[serde(default)]
    pub tetris: Option<TetrisSuiteResult>,
    #[serde(default)]
    pub evals: Vec<EvalProfileResult>,
    #[serde(default)]
    pub tool_eval: Option<ToolEvalResult>,
    #[serde(default)]
    pub speed_bench: Option<SpeedBenchResult>,
    pub telemetry: TelemetrySummary,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolves_fixed_helios_sampling_temperature_and_clamping() {
        // Matches Amazon-Ergo on Helios: sampling_defaults.temperature=1.0, sampling_ranges.temperature=null
        let ergo = ModelInfo {
            id: "Amazon-Ergo".into(),
            default_temperature: Some(1.0),
            temperature_range: None,
            has_sampling_ranges: true,
            ..Default::default()
        };

        let def = ergo.resolve_temperature(None);
        assert_eq!(def.effective, Some(1.0));
        assert!(def.fixed_default);
        assert!(!def.clamped);
        assert_eq!(def.header_label(), "T=1.0 (core default, fixed)");
        assert_eq!(def.discord_label().as_deref(), Some("T `1.0` *(fixed)*"));
        assert_eq!(def.discover_label().as_deref(), Some("1.0(fixed)"));

        let clamped = ergo.resolve_temperature(Some(0.0));
        assert_eq!(clamped.effective, Some(1.0));
        assert!(clamped.fixed_default);
        assert!(clamped.clamped);
        assert_eq!(
            clamped.header_label(),
            "T=1.0 (clamped to core default; requested 0.0)"
        );
        assert_eq!(
            clamped.discord_label().as_deref(),
            Some("T `1.0` *(clamped)*")
        );

        let bounded = ModelInfo {
            id: "Bounded".into(),
            default_temperature: Some(0.8),
            temperature_range: Some((0.5, 1.5)),
            has_sampling_ranges: true,
            ..Default::default()
        };
        let b_clamped = bounded.resolve_temperature(Some(0.0));
        assert_eq!(b_clamped.effective, Some(0.5));
        assert!(!b_clamped.fixed_default);
        assert!(b_clamped.clamped);
        assert_eq!(
            b_clamped.header_label(),
            "T=0.5 (clamped to 0.5..1.5; requested 0.0)"
        );
        let b_ok = bounded.resolve_temperature(Some(0.7));
        assert_eq!(b_ok.effective, Some(0.7));
        assert!(!b_ok.clamped);
    }
}
