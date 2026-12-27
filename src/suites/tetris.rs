use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use chrono::Utc;
use tokio_util::sync::CancellationToken;

use crate::client::{ChatRequest, FlareClient};
use crate::models::{HeliosMetricsDelta, ModelInfo, SummaryStats, TetrisSuiteResult};
use crate::prompts;
use crate::stats;
use crate::suites::SuiteEvent;

#[derive(Clone, Copy, Debug)]
pub struct TetrisOptions {
    pub temperature: Option<f64>,
    pub no_thinking: bool,
    /// Only applied when explicitly set by the user (> 0); Tetris defaults to completely unbounded
    /// generation (no max_tokens and no automatic thinking cap) so the model runs to natural EOS.
    pub explicit_thinking_budget: Option<u32>,
}

/// Runs the unbounded one-shot Tetris benchmark:
/// "recreate Tetris with stunning visuals and Web Audio music, no boundary on token length."
///
/// Omits `max_tokens` completely so Helios generates until natural EOS, records full streaming
/// decode telemetry & raw `verify_steps/sec`, validates the generated HTML5/Canvas/WebAudio
/// game structure, and saves the playable `.html` file to disk.
#[allow(clippy::too_many_arguments)]
pub async fn run_tetris_suite(
    client: &FlareClient,
    model: &ModelInfo,
    seed: u64,
    run_nonce: u64,
    opts: TetrisOptions,
    cancel: &CancellationToken,
    emit: &(dyn Fn(SuiteEvent) + Send + Sync),
) -> TetrisSuiteResult {
    emit(SuiteEvent::Status(
        "Tetris (unbounded): generating complete HTML5 game with visuals & Web Audio music..."
            .into(),
    ));

    let before = client.fetch_metrics().await.ok();
    if let Some(lc) = client.live_counters() {
        // 0 target = unbounded token counter in the live cockpit gauge
        lc.reset_cell(0);
    }

    let wall_start = Instant::now();
    let step_samples: Arc<Mutex<Vec<(f64, u64)>>> = Arc::new(Mutex::new(Vec::new()));
    if let Some(ref b) = before {
        step_samples.lock().unwrap().push((0.0, b.verify_steps));
    }

    let poll_cancel = CancellationToken::new();
    let poll_handle = {
        let c = client.clone();
        let ss = Arc::clone(&step_samples);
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
                        }
                    }
                }
            }
        })
    };

    let (system_prompt, user_prompt) = prompts::tetris_prompts(run_nonce);
    let mut req = ChatRequest::unbounded(&model.id, system_prompt, user_prompt);
    req.temperature = opts.temperature;
    req.seed = Some(seed.wrapping_add(0x7E72_1500));
    req.stream = true;

    let mut extra = serde_json::Map::new();
    model.apply_thinking_controls(&mut extra, opts.no_thinking, opts.explicit_thinking_budget);
    if !extra.is_empty() {
        req.extra = Some(extra);
    }

    let obs = client.chat_completions(&req, Some(cancel)).await;
    let wall_s = wall_start.elapsed().as_secs_f64().max(0.0001);

    poll_cancel.cancel();
    let _ = poll_handle.await;
    let after = client.fetch_metrics().await.ok();
    if let Some(ref a) = after {
        step_samples.lock().unwrap().push((wall_s, a.verify_steps));
    }

    if !obs.ok {
        let reason = obs
            .error
            .clone()
            .unwrap_or_else(|| format!("HTTP {}", obs.http_status));
        emit(SuiteEvent::Error(format!("Tetris benchmark failed: {reason}")));
    }

    let total_chunks = obs.token_instants.len();
    let reasoning_chunks = obs.reasoning_instants.len();
    let answer_chunks = obs.answer_instants.len();
    let answer_share_pct = (total_chunks > 0)
        .then(|| (answer_chunks as f64 / total_chunks as f64) * 100.0);

    let decode_window_s = obs
        .ttft_ms
        .map(|ttft| (wall_s - ttft / 1000.0).max(wall_s * 0.25))
        .unwrap_or(wall_s)
        .max(0.001);
    let metrics_delta = match (before, after) {
        (Some(b), Some(a)) => Some(HeliosMetricsDelta::between(&b, &a, decode_window_s)),
        _ => None,
    };
    let peak_1s_verify_steps_per_sec =
        stats::peak_counter_window_rate(&step_samples.lock().unwrap(), 1.0);

    let extracted_html = extract_html_document(&obs.full_text);
    let inspect_src = extracted_html.as_deref().unwrap_or(&obs.full_text);
    let (has_html_doc, has_canvas_or_svg, has_web_audio, has_game_loop) =
        inspect_tetris_html(inspect_src);
    let html_bytes = extracted_html
        .as_ref()
        .map(|h| h.len())
        .unwrap_or(obs.full_text.len());

    let saved_html_path = if obs.ok && has_html_doc {
        let html_content = extracted_html.as_deref().unwrap_or(&obs.full_text);
        save_tetris_html(&model.id, html_content).ok()
    } else {
        None
    };

    let preview_lines: Vec<String> = inspect_src
        .lines()
        .filter(|l| !l.trim().is_empty())
        .take(10)
        .map(|l| l.chars().take(92).collect())
        .collect();

    let res = TetrisSuiteResult {
        ok: obs.ok,
        error: obs.error.clone(),
        finish_reason: obs.finish_reason.clone(),
        wall_s,
        prompt_tokens: obs.prompt_tokens,
        completion_tokens: obs.completion_tokens.unwrap_or(0),
        reasoning_chunks,
        answer_chunks,
        answer_share_pct,
        ttft_ms: obs.ttft_ms,
        ttfa_ms: obs.ttfa_ms,
        decode_tok_s: obs.decode_tok_s,
        peak_1s_tok_s: obs.peak_1s_tok_s,
        peak_3s_tok_s: obs.peak_3s_tok_s,
        answer_decode_tok_s: obs.answer_decode_tok_s,
        answer_peak_1s_tok_s: obs.answer_peak_1s_tok_s,
        itl_ms: obs.itl_stats.unwrap_or_else(SummaryStats::default),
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
        has_html_doc,
        has_canvas_or_svg,
        has_web_audio,
        has_game_loop,
        html_bytes,
        saved_html_path,
        hygiene_clean: obs.hygiene.is_clean(),
        preview_lines,
        metrics_delta,
    };

    emit(SuiteEvent::TetrisFinished(Box::new(res.clone())));
    res
}

/// Extracts a clean HTML document from raw model output (handling ```html fences or raw HTML).
pub(crate) fn extract_html_document(text: &str) -> Option<String> {
    let lower = text.to_ascii_lowercase();
    let start = lower
        .find("<!doctype html")
        .or_else(|| lower.find("<html"))?;
    let tail = &text[start..];
    let tail_lower = tail.to_ascii_lowercase();
    if let Some(end_idx) = tail_lower.rfind("</html>") {
        Some(tail[..end_idx + "</html>".len()].trim().to_string())
    } else {
        // Strip trailing markdown fence if model was truncated before </html>
        let cleaned = tail
            .trim_end()
            .strip_suffix("```")
            .unwrap_or(tail)
            .trim();
        Some(cleaned.to_string())
    }
}

pub(crate) fn inspect_tetris_html(src: &str) -> (bool, bool, bool, bool) {
    let lower = src.to_ascii_lowercase();
    let has_html_doc =
        (lower.contains("<!doctype html") || lower.contains("<html")) && lower.contains("</html>");
    let has_canvas_or_svg = lower.contains("<canvas") || lower.contains("<svg");
    let has_web_audio = lower.contains("audiocontext")
        || lower.contains("webkitaudiocontext")
        || lower.contains("createoscillator");
    let has_game_loop =
        lower.contains("requestanimationframe") || lower.contains("setinterval");
    (has_html_doc, has_canvas_or_svg, has_web_audio, has_game_loop)
}

fn save_tetris_html(model_id: &str, html: &str) -> anyhow::Result<String> {
    let slug: String = model_id
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '-'
            }
        })
        .collect();
    let filename = format!(
        "astrolabe-tetris-{slug}-{}.html",
        Utc::now().format("%Y%m%d-%H%M%S")
    );
    let path = std::env::current_dir()
        .unwrap_or_else(|_| PathBuf::from("."))
        .join(filename);
    std::fs::write(&path, html)?;
    Ok(path.display().to_string())
}

/// Opens a saved Tetris HTML file in the user's default browser cleanly in the background
/// without blocking or touching TUI stdio.
pub fn open_in_browser(path: &str) -> anyhow::Result<&'static str> {
    use std::process::{Command, Stdio};
    let abs_path = std::fs::canonicalize(path)
        .map(|p| p.display().to_string())
        .unwrap_or_else(|_| path.to_string());
    let file_url = if abs_path.starts_with("file://") {
        abs_path
    } else {
        format!("file://{abs_path}")
    };

    #[cfg(target_os = "macos")]
    let candidates: &[&str] = &["open"];
    #[cfg(not(target_os = "macos"))]
    let candidates: &[&str] = &["xdg-open", "gio", "chromium", "google-chrome", "firefox"];

    for &bin in candidates {
        let mut cmd = Command::new(bin);
        if bin == "gio" {
            cmd.arg("open");
        }
        if cmd
            .arg(&file_url)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .is_ok()
        {
            return Ok(bin);
        }
    }
    anyhow::bail!("no browser opener found (tried xdg-open, chromium, firefox)")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_and_validates_fenced_tetris_html() {
        let raw = "Here is your game:\n```html\n<!DOCTYPE html><html><body><canvas id='g'></canvas><script>const ac = new AudioContext(); function loop(){ requestAnimationFrame(loop); }</script></body></html>\n```\nEnjoy!";
        let html = extract_html_document(raw).unwrap();
        assert!(html.starts_with("<!DOCTYPE html>"));
        assert!(html.ends_with("</html>"));
        assert_eq!(inspect_tetris_html(&html), (true, true, true, true));
    }
}
