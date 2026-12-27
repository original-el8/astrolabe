pub mod ui;

use std::collections::HashMap;
use std::io;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::Result;
use chrono::Utc;
use crossterm::event::{self, Event, KeyCode, KeyEventKind, KeyModifiers};
use crossterm::execute;
use crossterm::terminal::{
    EnterAlternateScreen, LeaveAlternateScreen, disable_raw_mode, enable_raw_mode,
};
use ratatui::Terminal;
use ratatui::backend::CrosstermBackend;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use crate::cli::{Cli, Profile, RunConfig, SuiteKind};
use crate::client::FlareClient;
use crate::compare;
use crate::discovery::{DiscoveryOptions, discover_instances};
use crate::models::{
    AstrolabeReport, ClusterTopology, DecodeCellResult, DeepContextDecodePoint, DiscoveredInstance,
    EvalProfileResult, HeliosMetrics, LiveSnapshot, MixedSuiteResult, PrefillPointResult,
    PrefixCacheCheckResult, SmokeCheckResult, SpeedBenchCategoryCell, SpeedBenchResult,
    SpeedBenchThroughputCell, TetrisSuiteResult, ToolEvalResult,
};
use crate::suites::{SuiteEvent, run_all_suites};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tab {
    Overview,
    Smoke,
    Prefill,
    Decode,
    Mixed,
    Topology,
    Compare,
    Tetris,
    Evals,
}

impl Tab {
    pub const ALL: [Tab; 9] = [
        Tab::Overview,
        Tab::Smoke,
        Tab::Prefill,
        Tab::Decode,
        Tab::Mixed,
        Tab::Topology,
        Tab::Compare,
        Tab::Tetris,
        Tab::Evals,
    ];

    pub fn index(self) -> usize {
        Self::ALL.iter().position(|&t| t == self).unwrap_or(0)
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Overview => "Overview",
            Self::Smoke => "Smoke",
            Self::Prefill => "Prefill",
            Self::Decode => "Decode",
            Self::Mixed => "Mixed",
            Self::Topology => "Topology",
            Self::Compare => "Compare",
            Self::Tetris => "Tetris",
            Self::Evals => "Evals",
        }
    }

    pub fn next(self) -> Self {
        Self::ALL[(self.index() + 1) % Self::ALL.len()]
    }

    pub fn prev(self) -> Self {
        Self::ALL[(self.index() + Self::ALL.len() - 1) % Self::ALL.len()]
    }
}

/// Independent benchmark results, live counters, waveforms, and telemetry for one Flare server.
#[derive(Default)]
pub struct InstanceViewState {
    pub status_message: String,
    pub smoke_checks: Vec<SmokeCheckResult>,
    pub prefill_points: Vec<PrefillPointResult>,
    pub prefix_cache_check: Option<PrefixCacheCheckResult>,
    pub deep_context_points: Vec<DeepContextDecodePoint>,
    pub decode_cells: Vec<DecodeCellResult>,
    pub decode_tps_history: Vec<u64>,
    pub mixed_result: Option<MixedSuiteResult>,
    pub tetris_result: Option<TetrisSuiteResult>,
    pub eval_results: Vec<EvalProfileResult>,
    pub tool_eval_result: Option<ToolEvalResult>,
    pub speed_bench_qual: Vec<SpeedBenchCategoryCell>,
    pub speed_bench_tp: Vec<SpeedBenchThroughputCell>,
    pub speed_bench_result: Option<SpeedBenchResult>,
    pub live_topology: Option<ClusterTopology>,
    pub live_metrics: Option<HeliosMetrics>,
    pub last_report: Option<AstrolabeReport>,
    pub last_saved_path: Option<String>,
    pub logs: Vec<String>,
    pub errors: Vec<String>,
    pub live: Option<LiveSnapshot>,
    pub live_tok_history: Vec<u64>,
    pub live_steps_history: Vec<u64>,
    pub live_peak_tok_s: f64,
    pub live_peak_steps_s: f64,
    pub run_started_at: Option<Instant>,
    pub last_run_duration_s: Option<f64>,
}

impl InstanceViewState {
    pub fn for_instance(inst: &DiscoveredInstance) -> Self {
        let model = inst
            .model
            .as_ref()
            .map(|m| m.id.as_str())
            .unwrap_or("<unknown model>");
        let mut s = Self {
            status_message: format!("Ready on {} ({model}). Press 'r' to run all suites.", inst.base_url),
            live_topology: Some(inst.topology.clone()),
            live_metrics: inst.initial_metrics.clone(),
            ..Default::default()
        };
        s.push_log(format!("Discovered {} serving {model}.", inst.base_url));
        s
    }

    pub fn push_log(&mut self, msg: impl Into<String>) {
        let ts = Utc::now().format("%H:%M:%S");
        self.logs.push(format!("[{ts}] {}", msg.into()));
        if self.logs.len() > 200 {
            self.logs.drain(0..50);
        }
    }
}

pub struct AppState {
    pub active_tab: Tab,
    pub instances: Vec<DiscoveredInstance>,
    pub selected_idx: usize,
    pub run_config: RunConfig,
    /// URL of the server currently executing a benchmark run (if any).
    pub running_url: Option<String>,
    /// Global status fallback shown when no server is selected yet.
    pub global_status: String,
    pub global_logs: Vec<String>,
    /// Per-server isolated results, live meters, metrics, and topology keyed by `base_url`.
    pub per_instance: HashMap<String, InstanceViewState>,
    pub empty_view: InstanceViewState,
    pub baseline_report: Option<AstrolabeReport>,
    pub prefill_scroll: Option<usize>,
    pub decode_scroll: Option<usize>,
    pub smoke_scroll: Option<usize>,
    pub discord_modal: Option<(String, String, u16)>,
    pub add_server_input: Option<String>,
    pub eval_launcher_idx: Option<usize>,
    pub update_available: Option<String>,
    pub updating: bool,
    pub tick_count: u64,
}

impl AppState {
    pub fn selected_instance(&self) -> Option<&DiscoveredInstance> {
        self.instances.get(self.selected_idx)
    }

    pub fn selected_url(&self) -> Option<&str> {
        self.selected_instance().map(|i| i.base_url.as_str())
    }

    pub fn any_running(&self) -> bool {
        self.running_url.is_some()
    }

    pub fn is_selected_running(&self) -> bool {
        match (&self.running_url, self.selected_url()) {
            (Some(r), Some(s)) => r == s,
            _ => false,
        }
    }

    pub fn current_view(&self) -> &InstanceViewState {
        self.selected_url()
            .and_then(|u| self.per_instance.get(u))
            .unwrap_or(&self.empty_view)
    }

    pub fn view_for_url_mut(&mut self, url: &str) -> &mut InstanceViewState {
        self.per_instance
            .entry(url.to_string())
            .or_insert_with(|| InstanceViewState {
                status_message: format!("Ready on {url}"),
                ..Default::default()
            })
    }

    pub fn current_status(&self) -> &str {
        if let Some(url) = self.selected_url()
            && let Some(v) = self.per_instance.get(url)
            && !v.status_message.is_empty()
        {
            return &v.status_message;
        }
        &self.global_status
    }

    pub fn current_logs(&self) -> &[String] {
        if let Some(url) = self.selected_url()
            && let Some(v) = self.per_instance.get(url)
            && !v.logs.is_empty()
        {
            return &v.logs;
        }
        &self.global_logs
    }

    pub fn push_global_log(&mut self, msg: impl Into<String>) {
        let ts = Utc::now().format("%H:%M:%S");
        self.global_logs.push(format!("[{ts}] {}", msg.into()));
        if self.global_logs.len() > 200 {
            self.global_logs.drain(0..50);
        }
    }

    pub fn push_selected_log(&mut self, msg: impl Into<String>) {
        let s = msg.into();
        if let Some(url) = self.selected_url().map(str::to_owned) {
            self.view_for_url_mut(&url).push_log(s);
        } else {
            self.push_global_log(s);
        }
    }
}

enum BgMessage {
    Discovered(Vec<DiscoveredInstance>),
    Suite(String, SuiteEvent),
    MetricsPoll(String, HeliosMetrics),
    IdleTopologyPoll(String, ClusterTopology),
    UpdateAvailable(String),
    UpdateFinished(Result<crate::update::UpdateOutcome, String>),
}

pub async fn run_tui(cli: Cli, baseline_path: Option<PathBuf>) -> Result<()> {
    let baseline_report = baseline_path
        .as_deref()
        .and_then(|p| compare::load_report(p).ok());

    let run_config = RunConfig::from_cli(&cli, vec![SuiteKind::All]);
    let mut app = AppState {
        active_tab: Tab::Overview,
        instances: Vec::new(),
        selected_idx: 0,
        run_config,
        running_url: None,
        global_status: "Discovering Flare instances (mDNS + local + Orbit)...".into(),
        global_logs: Vec::new(),
        per_instance: HashMap::new(),
        empty_view: InstanceViewState::default(),
        baseline_report,
        prefill_scroll: None,
        decode_scroll: None,
        smoke_scroll: None,
        discord_modal: None,
        add_server_input: None,
        eval_launcher_idx: None,
        update_available: None,
        updating: false,
        tick_count: 0,
    };
    app.push_global_log("Astrolabe observatory initialized. Scanning for Hyperflare endpoints...");

    let (tx, mut rx) = mpsc::unbounded_channel::<BgMessage>();
    spawn_discovery(&cli, tx.clone());
    // Silent background check for newer GitHub releases (non-fatal if offline).
    {
        let tx_u = tx.clone();
        tokio::spawn(async move {
            if let Ok(rel) = crate::update::check_latest_release().await
                && crate::update::is_newer(&rel.version, crate::update::current_version())
            {
                let _ = tx_u.send(BgMessage::UpdateAvailable(rel.tag));
            }
        });
    }

    enable_raw_mode()?;
    let mut stdout = io::stdout();
    execute!(stdout, EnterAlternateScreen)?;
    let backend = CrosstermBackend::new(stdout);
    let mut terminal = Terminal::new(backend)?;

    let mut active_cancel: Option<CancellationToken> = None;
    let mut last_metrics_poll = Instant::now();
    let mut restart_exe: Option<PathBuf> = None;

    let result = loop {
        app.tick_count = app.tick_count.wrapping_add(1);
        terminal.draw(|f| ui::draw(f, &app))?;

        // Drain background updates routed strictly to each server's own InstanceViewState
        while let Ok(msg) = rx.try_recv() {
            match msg {
                BgMessage::Discovered(list) => {
                    let prev_url = app.selected_url().map(str::to_owned);
                    let count = list.len();
                    for inst in &list {
                        app.per_instance
                            .entry(inst.base_url.clone())
                            .and_modify(|v| {
                                if v.live_topology.is_none() {
                                    v.live_topology = Some(inst.topology.clone());
                                }
                                if v.live_metrics.is_none() {
                                    v.live_metrics = inst.initial_metrics.clone();
                                }
                            })
                            .or_insert_with(|| InstanceViewState::for_instance(inst));
                    }
                    app.instances = list;
                    app.selected_idx = prev_url
                        .as_deref()
                        .and_then(|u| app.instances.iter().position(|i| i.base_url == u))
                        .unwrap_or(0);
                    app.global_status = if count == 0 {
                        "No Flare instance found — start Flare or pass --url, press 'd' to retry"
                            .into()
                    } else {
                        format!("Discovered {count} endpoint(s). Press 'r' to run all suites.")
                    };
                    app.push_global_log(app.global_status.clone());
                }
                BgMessage::MetricsPoll(url, m) => {
                    app.view_for_url_mut(&url).live_metrics = Some(m);
                }
                BgMessage::IdleTopologyPoll(url, t) => {
                    if app.running_url.as_deref() != Some(url.as_str()) {
                        app.view_for_url_mut(&url).live_topology = Some(t);
                    }
                }
                BgMessage::UpdateAvailable(tag) => {
                    app.update_available = Some(tag.clone());
                    app.push_selected_log(format!(
                        "Update available: {tag} — press 'u' to update & hot-reload."
                    ));
                }
                BgMessage::UpdateFinished(outcome) => {
                    app.updating = false;
                    match outcome {
                        Ok(crate::update::UpdateOutcome::AlreadyUpToDate { current, latest }) => {
                            let msg = format!(
                                "✓ Astrolabe v{current} is already up to date (latest: v{latest})."
                            );
                            if let Some(url) = app.selected_url().map(str::to_owned) {
                                let v = app.view_for_url_mut(&url);
                                v.status_message = msg.clone();
                                v.push_log(msg);
                            } else {
                                app.global_status = msg.clone();
                                app.push_global_log(msg);
                            }
                            app.update_available = None;
                        }
                        Ok(crate::update::UpdateOutcome::Updated { from, to, exe_path }) => {
                            app.push_selected_log(format!(
                                "✓ Updated Astrolabe v{from} -> v{to}; hot-reloading..."
                            ));
                            restart_exe = Some(exe_path);
                            break;
                        }
                        Err(e) => {
                            let msg = format!("Update failed: {e}");
                            if let Some(url) = app.selected_url().map(str::to_owned) {
                                let v = app.view_for_url_mut(&url);
                                v.status_message = msg.clone();
                                v.push_log(format!("ERR {msg}"));
                            } else {
                                app.global_status = msg.clone();
                                app.push_global_log(format!("ERR {msg}"));
                            }
                        }
                    }
                }
                BgMessage::Suite(url, ev) => {
                    let agg_mode = app.run_config.agg_mode;
                    let view = app.view_for_url_mut(&url);
                    match ev {
                        SuiteEvent::Status(s) => {
                            view.status_message = s.clone();
                            if s.starts_with("Decode [")
                                || s.starts_with("Cold prefill [")
                                || s.starts_with("Deep-context")
                            {
                                view.live_peak_tok_s = 0.0;
                                view.live_peak_steps_s = 0.0;
                            }
                            view.push_log(s);
                        }
                        SuiteEvent::Error(e) => {
                            let ts = Utc::now().format("%H:%M:%S");
                            view.errors.push(format!("[{ts}] {e}"));
                            if view.errors.len() > 100 {
                                view.errors.drain(0..20);
                            }
                            view.push_log(format!("ERR {e}"));
                        }
                        SuiteEvent::LiveTick(snap) => {
                            if snap.live_tok_s > view.live_peak_tok_s {
                                view.live_peak_tok_s = snap.live_tok_s;
                            }
                            if snap.live_steps_s > view.live_peak_steps_s {
                                view.live_peak_steps_s = snap.live_steps_s;
                            }
                            view.live_tok_history.push(snap.live_tok_s.round() as u64);
                            if view.live_tok_history.len() > 300 {
                                view.live_tok_history.remove(0);
                            }
                            view.live_steps_history
                                .push((snap.live_steps_s * 10.0).round() as u64);
                            if view.live_steps_history.len() > 300 {
                                view.live_steps_history.remove(0);
                            }
                            view.live = Some(snap);
                        }
                        SuiteEvent::WarmupDone(ms) => {
                            view.push_log(format!("Warm-up complete in {ms:.1} ms"));
                        }
                        SuiteEvent::SmokeCheck(c) => {
                            let tag = if c.skipped {
                                "SKIP"
                            } else if c.passed {
                                "PASS"
                            } else {
                                "FAIL"
                            };
                            view.push_log(format!(
                                "Smoke [{tag}] {} ({:.0}ms)",
                                c.name, c.latency_ms
                            ));
                            view.smoke_checks.push(c);
                        }
                        SuiteEvent::PrefillPoint(p) => {
                            view.push_log(format!(
                                "Prefill {} -> {} tok/s (cold={})",
                                p.label,
                                p.prefill_tok_s
                                    .map(|v| format!("{v:.0}"))
                                    .unwrap_or_else(|| "--".into()),
                                p.verified_cold
                            ));
                            view.prefill_points.push(p);
                        }
                        SuiteEvent::PrefixCache(pc) => {
                            view.push_log(format!("Prefix cache: {}", pc.detail));
                            view.prefix_cache_check = Some(pc);
                        }
                        SuiteEvent::DeepContextPoint(d) => {
                            view.push_log(format!(
                                "Deep @{} tok -> {} tok/s | {} steps/s",
                                d.actual_prompt_tokens
                                    .unwrap_or(d.context_tokens_target as u64),
                                d.decode_tok_s
                                    .map(|v| format!("{v:.1}"))
                                    .unwrap_or_else(|| "--".into()),
                                d.verify_steps_per_sec
                                    .map(|v| format!("{v:.1}"))
                                    .unwrap_or_else(|| "--".into()),
                            ));
                            view.deep_context_points.push(d);
                        }
                        SuiteEvent::DecodeCell(c) => {
                            let disp_agg = c.agg_for_mode(agg_mode);
                            view.decode_tps_history.push(disp_agg.round() as u64);
                            view.push_log(format!(
                                "Decode {} C{}: agg={:.1} ({}) req={:.1} 3s-pk={} | ans={} (1s-pk={}, {}%) | raw={} steps/s",
                                c.domain.label(),
                                c.concurrency,
                                disp_agg,
                                agg_mode.short_label(),
                                c.request_decode_tok_s.mean,
                                c.peak_3s_agg_tok_s
                                    .map(|v| format!("{v:.1}"))
                                    .unwrap_or_else(|| "--".into()),
                                c.answer_agg_for_mode(agg_mode)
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
                            ));
                            for err in &c.error_samples {
                                view.push_log(format!(
                                    "ERR {} C{}: {err}",
                                    c.domain.label(),
                                    c.concurrency
                                ));
                            }
                            view.decode_cells.push(c);
                        }
                        SuiteEvent::MixedFinished(m) => {
                            view.push_log(format!(
                                "Mixed C{}: {:.1} tok/s | ITL p95={:.1}ms max={:.1}ms",
                                m.concurrency, m.aggregate_tok_s, m.itl_ms.p95, m.itl_ms.max
                            ));
                            view.mixed_result = Some(m);
                        }
                        SuiteEvent::TetrisFinished(t) => {
                            view.push_log(format!(
                                "Tetris: {} tok in {:.1}s ({} tok/s, finish={}, HTML={}, Audio={})",
                                t.completion_tokens,
                                t.wall_s,
                                t.decode_tok_s
                                    .map(|v| format!("{v:.1}"))
                                    .unwrap_or_else(|| "--".into()),
                                t.finish_reason.as_deref().unwrap_or("--"),
                                if t.has_html_doc { "OK" } else { "NO" },
                                if t.has_web_audio { "OK" } else { "NO" },
                            ));
                            if let Some(ref p) = t.saved_html_path {
                                view.push_log(format!("Saved playable Tetris -> {p} (press 'o' to open)"));
                            }
                            view.tetris_result = Some(*t);
                        }
                        SuiteEvent::EvalFinished(e) => {
                            view.push_log(format!(
                                "Eval {}: {}/{} ({:.1}%) · p50={:.0} tok · {:.1} agg tok/s",
                                e.profile_id,
                                e.correct_count,
                                e.completed_runs,
                                e.pass_rate_pct,
                                e.completion_tokens.p50,
                                e.aggregate_tok_s
                            ));
                            if let Some(existing) = view
                                .eval_results
                                .iter_mut()
                                .find(|x| x.profile_id == e.profile_id)
                            {
                                *existing = *e;
                            } else {
                                view.eval_results.push(*e);
                            }
                        }
                        SuiteEvent::ToolEvalFinished(te) => {
                            if te.ok {
                                view.push_log(format!(
                                    "Tool-Eval-Bench: {}/100 {} ({}/{} pass, {} warn, {:.0}s)",
                                    te.final_score
                                        .map(|v| format!("{v:.0}"))
                                        .unwrap_or_else(|| "--".into()),
                                    te.rating.as_deref().unwrap_or(""),
                                    te.pass_count,
                                    te.graded_count,
                                    te.safety_warnings.len(),
                                    te.wall_s
                                ));
                            } else {
                                view.push_log(format!(
                                    "ERR Tool-Eval-Bench: {}",
                                    te.error.as_deref().unwrap_or("failed")
                                ));
                            }
                            view.tool_eval_result = Some(*te);
                        }
                        SuiteEvent::SpeedBenchQualitativeCell(c) => {
                            view.push_log(format!(
                                "SPEED-Qual {}: τ={} · MTP={} · dec={:.1} t/s",
                                c.category,
                                c.mean_acceptance_len
                                    .map(|v| format!("{v:.2}"))
                                    .unwrap_or_else(|| "--".into()),
                                c.mtp_acceptance_rate
                                    .map(|v| format!("{:.0}%", v * 100.0))
                                    .unwrap_or_else(|| "--".into()),
                                c.request_decode_tok_s.mean,
                            ));
                            view.speed_bench_qual.push(c);
                        }
                        SuiteEvent::SpeedBenchThroughputCell(c) => {
                            view.push_log(format!(
                                "SPEED-TP {} {} C{}: agg={:.1} t/s · τ={}",
                                c.isl_label,
                                c.entropy_tier,
                                c.concurrency,
                                c.aggregate_tok_s,
                                c.mean_acceptance_len
                                    .map(|v| format!("{v:.2}"))
                                    .unwrap_or_else(|| "--".into()),
                            ));
                            view.speed_bench_tp.push(c);
                        }
                        SuiteEvent::SpeedBenchFinished(sb) => {
                            if sb.ok {
                                view.push_log(format!(
                                    "SPEED-Bench done ({:.1}s): {} qual domains (macro τ={}), {} tp cells",
                                    sb.wall_s,
                                    sb.qualitative.len(),
                                    sb.macro_acceptance_len
                                        .map(|v| format!("{v:.2}"))
                                        .unwrap_or_else(|| "--".into()),
                                    sb.throughput.len(),
                                ));
                            } else {
                                view.push_log(format!(
                                    "ERR SPEED-Bench: {}",
                                    sb.error.as_deref().unwrap_or("failed")
                                ));
                            }
                            view.speed_bench_result = Some(*sb);
                        }
                        SuiteEvent::TopologySample(t) => {
                            view.live_topology = Some(t);
                        }
                        SuiteEvent::Finished(rep) => {
                            view.status_message = if rep.provenance.cancelled_early {
                                "Run cancelled (partial results preserved).".into()
                            } else {
                                "Benchmark run complete! Press 'w' to export JSON.".into()
                            };
                            view.push_log(view.status_message.clone());
                            view.last_run_duration_s =
                                view.run_started_at.take().map(|t| t.elapsed().as_secs_f64());
                            view.last_report = Some(*rep);
                            app.running_url = None;
                            active_cancel = None;
                        }
                    }
                }
            }
        }
        if restart_exe.is_some() {
            break Ok(());
        }

        // Periodic lightweight Helios `/metrics` + idle GPU topology refresh every 2s for selected server
        if last_metrics_poll.elapsed() >= Duration::from_secs(2) {
            last_metrics_poll = Instant::now();
            poll_selected_idle(&cli, &app, &tx);
        }

        if event::poll(Duration::from_millis(80))?
            && let Event::Key(key) = event::read()?
            && key.kind == KeyEventKind::Press
        {
            if key.modifiers.contains(KeyModifiers::CONTROL) && key.code == KeyCode::Char('c') {
                if let Some(ref c) = active_cancel {
                    c.cancel();
                }
                break Ok(());
            }

            // If the Add Server input modal is open, capture text entry.
            if let Some(ref mut input) = app.add_server_input {
                match key.code {
                    KeyCode::Esc => {
                        app.add_server_input = None;
                    }
                    KeyCode::Backspace => {
                        input.pop();
                    }
                    KeyCode::Enter => {
                        let raw = input.trim().to_string();
                        app.add_server_input = None;
                        if !raw.is_empty() {
                            match crate::discovery::save_server_url(&raw) {
                                Ok(norm) => {
                                    app.global_status = format!("Added {norm} — scanning...");
                                    app.push_selected_log(format!(
                                        "Saved server {norm} to ~/.config/astrolabe/servers.txt; rescanning..."
                                    ));
                                    spawn_discovery(&cli, tx.clone());
                                }
                                Err(e) => {
                                    app.push_selected_log(format!("Failed to save server: {e}"));
                                }
                            }
                        }
                    }
                    KeyCode::Char(ch) => {
                        if !ch.is_control() && input.len() < 120 {
                            input.push(ch);
                        }
                    }
                    _ => {}
                }
                continue;
            }

            // If the Discord summary modal is open, handle scrolling & dismissal first.
            if let Some((_, _, ref mut scroll)) = app.discord_modal {
                match key.code {
                    KeyCode::Esc | KeyCode::Enter | KeyCode::Char('y') | KeyCode::Char('q') => {
                        app.discord_modal = None;
                    }
                    KeyCode::Up | KeyCode::Char('k') => {
                        *scroll = scroll.saturating_sub(1);
                    }
                    KeyCode::Down | KeyCode::Char('j') => {
                        *scroll = scroll.saturating_add(1);
                    }
                    _ => {}
                }
                continue;
            }

            // If the Opt-In Eval Launcher modal is open, pick and launch an eval suite.
            if let Some(idx) = app.eval_launcher_idx {
                const CHOICES: [SuiteKind; 8] = [
                    SuiteKind::Hotel,
                    SuiteKind::Estonia,
                    SuiteKind::EstoniaLong,
                    SuiteKind::Lavd,
                    SuiteKind::NeedleChecksum,
                    SuiteKind::ToolEval,
                    SuiteKind::SpeedBench,
                    SuiteKind::SpeedBenchThroughput,
                ];
                let launch = |choice: SuiteKind,
                              app: &mut AppState,
                              active_cancel: &mut Option<CancellationToken>| {
                    app.eval_launcher_idx = None;
                    app.active_tab = Tab::Evals;
                    if !app.any_running() {
                        start_suite_run(&cli, app, vec![choice], &tx, active_cancel);
                    }
                };
                match key.code {
                    KeyCode::Esc | KeyCode::Char('v') | KeyCode::Char('q') => {
                        app.eval_launcher_idx = None;
                    }
                    KeyCode::Up | KeyCode::Char('k') => {
                        app.eval_launcher_idx =
                            Some(if idx == 0 { CHOICES.len() - 1 } else { idx - 1 });
                    }
                    KeyCode::Down | KeyCode::Char('j') => {
                        app.eval_launcher_idx = Some((idx + 1) % CHOICES.len());
                    }
                    KeyCode::Enter => {
                        launch(CHOICES[idx.min(CHOICES.len() - 1)], &mut app, &mut active_cancel);
                    }
                    KeyCode::Char(c @ '1'..='8') => {
                        let pick = (c as usize) - ('1' as usize);
                        launch(CHOICES[pick], &mut app, &mut active_cancel);
                    }
                    _ => {}
                }
                continue;
            }

            match key.code {
                KeyCode::Char('q') => {
                    if let Some(ref c) = active_cancel {
                        c.cancel();
                    }
                    break Ok(());
                }
                KeyCode::Tab | KeyCode::Right => app.active_tab = app.active_tab.next(),
                KeyCode::BackTab | KeyCode::Left => app.active_tab = app.active_tab.prev(),
                KeyCode::Char('1') => app.active_tab = Tab::Overview,
                KeyCode::Char('2') => app.active_tab = Tab::Smoke,
                KeyCode::Char('3') => app.active_tab = Tab::Prefill,
                KeyCode::Char('4') => app.active_tab = Tab::Decode,
                KeyCode::Char('5') => app.active_tab = Tab::Mixed,
                KeyCode::Char('6') => app.active_tab = Tab::Topology,
                KeyCode::Char('7') => app.active_tab = Tab::Compare,
                KeyCode::Char('8') => app.active_tab = Tab::Tetris,
                KeyCode::Char('9') => app.active_tab = Tab::Evals,
                // `[` / `]` switch servers from ANY tab!
                KeyCode::Char('[') => {
                    if !app.instances.is_empty() && app.selected_idx > 0 {
                        app.selected_idx -= 1;
                        reset_scrolls(&mut app);
                        poll_selected_idle(&cli, &app, &tx);
                    }
                }
                KeyCode::Char(']') => {
                    if app.selected_idx + 1 < app.instances.len() {
                        app.selected_idx += 1;
                        reset_scrolls(&mut app);
                        poll_selected_idle(&cli, &app, &tx);
                    }
                }
                KeyCode::Up => match app.active_tab {
                    Tab::Overview => {
                        if !app.instances.is_empty() && app.selected_idx > 0 {
                            app.selected_idx -= 1;
                            reset_scrolls(&mut app);
                            poll_selected_idle(&cli, &app, &tx);
                        }
                    }
                    Tab::Prefill => {
                        let len = app.current_view().prefill_points.len();
                        let cur = app.prefill_scroll.unwrap_or_else(|| len.saturating_sub(1));
                        app.prefill_scroll = Some(cur.saturating_sub(1));
                    }
                    Tab::Decode => {
                        let len = app.current_view().decode_cells.len();
                        let cur = app.decode_scroll.unwrap_or_else(|| len.saturating_sub(1));
                        app.decode_scroll = Some(cur.saturating_sub(1));
                    }
                    Tab::Smoke => {
                        let len = app.current_view().smoke_checks.len();
                        let cur = app.smoke_scroll.unwrap_or_else(|| len.saturating_sub(1));
                        app.smoke_scroll = Some(cur.saturating_sub(1));
                    }
                    _ => {}
                },
                KeyCode::Down => match app.active_tab {
                    Tab::Overview => {
                        if app.selected_idx + 1 < app.instances.len() {
                            app.selected_idx += 1;
                            reset_scrolls(&mut app);
                            poll_selected_idle(&cli, &app, &tx);
                        }
                    }
                    Tab::Prefill => {
                        let len = app.current_view().prefill_points.len();
                        if let Some(cur) = app.prefill_scroll {
                            let next = cur + 1;
                            if next + 1 >= len {
                                app.prefill_scroll = None;
                            } else {
                                app.prefill_scroll = Some(next);
                            }
                        }
                    }
                    Tab::Decode => {
                        let len = app.current_view().decode_cells.len();
                        if let Some(cur) = app.decode_scroll {
                            let next = cur + 1;
                            if next + 1 >= len {
                                app.decode_scroll = None;
                            } else {
                                app.decode_scroll = Some(next);
                            }
                        }
                    }
                    Tab::Smoke => {
                        let len = app.current_view().smoke_checks.len();
                        if let Some(cur) = app.smoke_scroll {
                            let next = cur + 1;
                            if next + 1 >= len {
                                app.smoke_scroll = None;
                            } else {
                                app.smoke_scroll = Some(next);
                            }
                        }
                    }
                    _ => {}
                },
                KeyCode::Char('u') if !app.any_running() && !app.updating => {
                    app.updating = true;
                    let msg = "Checking GitHub Releases for Astrolabe update...".to_string();
                    if let Some(url) = app.selected_url().map(str::to_owned) {
                        let v = app.view_for_url_mut(&url);
                        v.status_message = msg.clone();
                        v.push_log(msg);
                    } else {
                        app.global_status = msg.clone();
                        app.push_global_log(msg);
                    }
                    let tx_u = tx.clone();
                    tokio::spawn(async move {
                        let res = crate::update::perform_self_update(false)
                            .await
                            .map_err(|e| format!("{e:#}"));
                        let _ = tx_u.send(BgMessage::UpdateFinished(res));
                    });
                }
                KeyCode::Char('+') if !app.any_running() => {
                    app.add_server_input = Some(String::new());
                }
                KeyCode::Char('d') if !app.any_running() => {
                    app.global_status = "Rescanning endpoints...".into();
                    app.push_selected_log("Rescanning endpoints (mDNS + local + Orbit)...");
                    spawn_discovery(&cli, tx.clone());
                }
                KeyCode::Char('k') if !app.any_running() => {
                    let next_profile = match app.run_config.profile {
                        Profile::Quick => Profile::C1,
                        Profile::C1 => Profile::Standard,
                        Profile::Standard => Profile::Full,
                        Profile::Full => Profile::Quick,
                    };
                    let mut tmp_cli = cli.clone();
                    tmp_cli.profile = next_profile;
                    let prev_agg_mode = app.run_config.agg_mode;
                    app.run_config = RunConfig::from_cli(&tmp_cli, vec![SuiteKind::All]);
                    app.run_config.agg_mode = prev_agg_mode;
                    app.push_selected_log(format!(
                        "Switched profile to {:?} (max_prefill={}, C1={} tok, batched={} tok, C={:?})",
                        app.run_config.profile,
                        app.run_config.max_prefill_tokens,
                        app.run_config.decode_tokens_for(1),
                        app.run_config.decode_tokens,
                        app.run_config.concurrency_levels
                    ));
                }
                KeyCode::Char('t') if !app.any_running() => {
                    if app.run_config.no_thinking {
                        app.run_config.no_thinking = false;
                        app.run_config.thinking_budget = None;
                        app.push_selected_log(
                            "Thinking mode -> auto (auto-cap at 64 tok for thinking models)",
                        );
                    } else if app.run_config.thinking_budget == Some(0) {
                        app.run_config.no_thinking = true;
                        app.run_config.thinking_budget = None;
                        app.push_selected_log("Thinking mode -> no-think (enable_thinking=false)");
                    } else {
                        app.run_config.no_thinking = false;
                        app.run_config.thinking_budget = Some(0);
                        app.push_selected_log("Thinking mode -> uncapped (full reasoning allowed)");
                    }
                }
                KeyCode::Char('a') => {
                    app.run_config.agg_mode = app.run_config.agg_mode.toggle();
                    let desc = match app.run_config.agg_mode {
                        crate::cli::AggMode::Overlap => {
                            "Agg decode mode -> overlap [max TTFT..earliest finish] (pure full-C steady state)"
                        }
                        crate::cli::AggMode::Sustained => {
                            "Agg decode mode -> sustained [median TTFT..last token] (includes straggler tail)"
                        }
                    };
                    app.push_selected_log(desc);
                }
                KeyCode::Char('c') if app.any_running() => {
                    if let Some(ref cancel) = active_cancel {
                        cancel.cancel();
                        if let Some(ref url) = app.running_url.clone() {
                            let v = app.view_for_url_mut(url);
                            v.status_message = "Cancelling run gracefully...".into();
                            v.push_log("Cancellation requested by user.");
                        }
                    }
                }
                KeyCode::Char('y') => {
                    let summary = crate::discord::format_from_live(
                        app.selected_instance(),
                        &app.run_config,
                        app.current_view(),
                    );
                    let chars = summary.chars().count();
                    let banner = match crate::discord::copy_to_clipboard(&summary) {
                        Ok(backend) => {
                            let msg = format!(
                                "✓ Copied Discord summary ({chars} chars) via {backend}  [Esc/Enter/y close · ↑/↓ scroll]"
                            );
                            if let Some(url) = app.selected_url().map(str::to_owned) {
                                let v = app.view_for_url_mut(&url);
                                v.status_message = msg.clone();
                                v.push_log(msg.clone());
                            } else {
                                app.global_status = msg.clone();
                                app.push_global_log(msg.clone());
                            }
                            msg
                        }
                        Err(e) => {
                            let msg = format!(
                                "! Clipboard unavailable ({e}) — copy from window below  [Esc/y close · ↑/↓ scroll]"
                            );
                            app.push_selected_log(msg.clone());
                            msg
                        }
                    };
                    app.discord_modal = Some((banner, summary, 0));
                }
                KeyCode::Char('w') => {
                    let model_slug = app
                        .selected_instance()
                        .and_then(|i| i.model.as_ref())
                        .map(|m| sanitize_slug(&m.id))
                        .unwrap_or_else(|| "flare".into());
                    let report_opt = app.current_view().last_report.clone();
                    if let Some(report) = report_opt {
                        let out_path = cli.json_out.clone().unwrap_or_else(|| {
                            PathBuf::from(format!(
                                "astrolabe-{model_slug}-{}.json",
                                Utc::now().format("%Y%m%d-%H%M%S")
                            ))
                        });
                        match serde_json::to_string_pretty(&report)
                            .and_then(|s| Ok(std::fs::write(&out_path, s)))
                        {
                            Ok(Ok(())) => {
                                let p = out_path.display().to_string();
                                if let Some(url) = app.selected_url().map(str::to_owned) {
                                    let v = app.view_for_url_mut(&url);
                                    v.last_saved_path = Some(p.clone());
                                    v.push_log(format!("Saved JSON report to {p}"));
                                }
                            }
                            _ => app.push_selected_log("Failed to write JSON report!"),
                        }
                    } else {
                        app.push_selected_log("No completed report for this server to save yet.");
                    }
                }
                KeyCode::Char('r') if !app.any_running() => {
                    start_suite_run(&cli, &mut app, vec![SuiteKind::All], &tx, &mut active_cancel);
                }
                KeyCode::Char('s') if !app.any_running() => {
                    app.active_tab = Tab::Smoke;
                    start_suite_run(&cli, &mut app, vec![SuiteKind::Smoke], &tx, &mut active_cancel);
                }
                KeyCode::Char('p') if !app.any_running() => {
                    app.active_tab = Tab::Prefill;
                    start_suite_run(
                        &cli,
                        &mut app,
                        vec![SuiteKind::Prefill],
                        &tx,
                        &mut active_cancel,
                    );
                }
                KeyCode::Char('e') if !app.any_running() => {
                    app.active_tab = Tab::Decode;
                    start_suite_run(
                        &cli,
                        &mut app,
                        vec![SuiteKind::Decode],
                        &tx,
                        &mut active_cancel,
                    );
                }
                KeyCode::Char('m') if !app.any_running() => {
                    app.active_tab = Tab::Mixed;
                    start_suite_run(&cli, &mut app, vec![SuiteKind::Mixed], &tx, &mut active_cancel);
                }
                KeyCode::Char('g') if !app.any_running() => {
                    app.active_tab = Tab::Tetris;
                    start_suite_run(&cli, &mut app, vec![SuiteKind::Tetris], &tx, &mut active_cancel);
                }
                KeyCode::Char('v') if !app.any_running() => {
                    app.eval_launcher_idx = Some(0);
                }
                KeyCode::Char('o') => {
                    let html_path = app
                        .current_view()
                        .tetris_result
                        .as_ref()
                        .and_then(|t| t.saved_html_path.clone());
                    if let Some(path) = html_path {
                        match crate::suites::tetris::open_in_browser(&path) {
                            Ok(opener) => {
                                let msg = format!("Opened Tetris in browser via {opener}: {path}");
                                if let Some(url) = app.selected_url().map(str::to_owned) {
                                    let v = app.view_for_url_mut(&url);
                                    v.status_message = msg.clone();
                                    v.push_log(msg);
                                } else {
                                    app.push_global_log(msg);
                                }
                            }
                            Err(e) => {
                                app.push_selected_log(format!("ERR Failed to open Tetris: {e}"));
                            }
                        }
                    } else {
                        app.push_selected_log(
                            "No saved Tetris HTML yet — press 'g' to run the Tetris benchmark first.",
                        );
                    }
                }
                _ => {}
            }
        }
    };

    disable_raw_mode()?;
    execute!(terminal.backend_mut(), LeaveAlternateScreen)?;
    terminal.show_cursor()?;
    if let Some(exe) = restart_exe {
        crate::update::exec_restart(&exe)?;
    }
    result
}

fn reset_scrolls(app: &mut AppState) {
    app.prefill_scroll = None;
    app.decode_scroll = None;
    app.smoke_scroll = None;
}

fn sanitize_slug(s: &str) -> String {
    s.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '-'
            }
        })
        .collect()
}

fn poll_selected_idle(cli: &Cli, app: &AppState, tx: &mpsc::UnboundedSender<BgMessage>) {
    let Some(inst) = app.selected_instance().cloned() else {
        return;
    };
    let url = inst.base_url.clone();
    let key = cli.api_key.clone();
    let tx_m = tx.clone();
    tokio::spawn(async move {
        if let Ok(c) = FlareClient::new(&url, key)
            && let Ok(m) = c.fetch_metrics().await
        {
            let _ = tx_m.send(BgMessage::MetricsPoll(url, m));
        }
    });

    if app.running_url.as_deref() != Some(inst.base_url.as_str()) {
        if inst.topology.mode.starts_with("local-") && inst.topology.mode != "local-no-nvml" {
            let tx_t = tx.clone();
            let url_t = inst.base_url.clone();
            let pid = inst.local_pid;
            let cv = inst.local_cuda_visible_devices.clone();
            tokio::spawn(async move {
                let h = crate::discovery::read_hostname();
                let res = tokio::task::spawn_blocking(move || {
                    let topo = crate::discovery::sample_local_topology(&h, pid, cv.as_deref(), None);
                    (topo.mode != "local-no-nvml").then_some(topo)
                })
                .await
                .ok()
                .flatten();
                if let Some(t) = res {
                    let _ = tx_t.send(BgMessage::IdleTopologyPoll(url_t, t));
                }
            });
        } else if inst.topology.mode.starts_with("ssh-")
            && let Some(target) = inst.ssh_target.clone()
        {
            let tx_t = tx.clone();
            let url_t = inst.base_url.clone();
            tokio::spawn(async move {
                let res = tokio::task::spawn_blocking(move || {
                    crate::discovery::ssh::sample_remote_topology(&target).ok()
                })
                .await
                .ok()
                .flatten();
                if let Some(t) = res {
                    let _ = tx_t.send(BgMessage::IdleTopologyPoll(url_t, t));
                }
            });
        }
    }
}

fn spawn_discovery(cli: &Cli, tx: mpsc::UnboundedSender<BgMessage>) {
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
    tokio::spawn(async move {
        let list = discover_instances(&opts).await;
        let _ = tx.send(BgMessage::Discovered(list));
    });
}

fn start_suite_run(
    cli: &Cli,
    app: &mut AppState,
    suites: Vec<SuiteKind>,
    tx: &mpsc::UnboundedSender<BgMessage>,
    active_cancel: &mut Option<CancellationToken>,
) {
    let Some(inst) = app.selected_instance().cloned() else {
        app.push_global_log("Cannot run: no Flare instance selected.");
        return;
    };

    let mut cfg = app.run_config.clone();
    cfg.suites = RunConfig::expand_suites(cfg.profile, suites);

    let url = inst.base_url.clone();
    reset_scrolls(app);
    {
        let view = app.view_for_url_mut(&url);
        if cfg.suites.contains(&SuiteKind::Smoke) {
            view.smoke_checks.clear();
        }
        if cfg.suites.contains(&SuiteKind::Prefill) {
            view.prefill_points.clear();
            view.prefix_cache_check = None;
            view.deep_context_points.clear();
        }
        if cfg.suites.contains(&SuiteKind::Decode) {
            view.decode_cells.clear();
            view.decode_tps_history.clear();
        }
        if cfg.suites.contains(&SuiteKind::Mixed) {
            view.mixed_result = None;
        }
        if cfg.suites.contains(&SuiteKind::Tetris) {
            view.tetris_result = None;
        }
        if cfg.suites.contains(&SuiteKind::ToolEval) {
            view.tool_eval_result = None;
        }
        if cfg.suites.contains(&SuiteKind::SpeedBench) {
            view.speed_bench_qual.clear();
            view.speed_bench_result = None;
        }
        if cfg.suites.contains(&SuiteKind::SpeedBenchThroughput) {
            view.speed_bench_tp.clear();
            view.speed_bench_result = None;
        }
        view.errors.clear();
        view.live = None;
        view.live_tok_history.clear();
        view.live_steps_history.clear();
        view.live_peak_tok_s = 0.0;
        view.live_peak_steps_s = 0.0;
        view.run_started_at = Some(Instant::now());
        view.last_run_duration_s = None;
        view.status_message = format!("Starting suites {:?} on {}...", cfg.suites, inst.base_url);
        view.push_log(view.status_message.clone());
    }

    let cancel = CancellationToken::new();
    *active_cancel = Some(cancel.clone());
    app.running_url = Some(url.clone());

    let tx_bg = tx.clone();
    let api_key = cli.api_key.clone();
    let orbit_cfg = cli.orbit_config.clone();
    let cluster = cli.cluster.clone();
    let group = cli.group.clone();

    tokio::spawn(async move {
        let url_emit = url.clone();
        let emit: Arc<dyn Fn(SuiteEvent) + Send + Sync> = Arc::new(move |ev| {
            let _ = tx_bg.send(BgMessage::Suite(url_emit.clone(), ev));
        });
        run_all_suites(
            &inst,
            api_key,
            &cfg,
            orbit_cfg.as_deref(),
            cluster,
            group,
            cancel,
            emit,
        )
        .await;
    });
}
