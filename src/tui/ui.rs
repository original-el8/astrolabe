use ratatui::Frame;
use ratatui::layout::{Alignment, Constraint, Direction, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{
    Bar, BarChart, BarGroup, Block, BorderType, Borders, Cell, Clear, Gauge, List, ListItem,
    Paragraph, Row, Sparkline, Table, TableState, Tabs, Wrap,
};

use crate::compare::{ComparisonReport, compare_reports};
use crate::models::{DiscoverySource, HeliosMetrics};
use crate::tui::{AppState, Tab};

// Celestial / solar observatory palette
const BG: Color = Color::Rgb(10, 14, 22);
const PANEL_BG: Color = Color::Rgb(17, 23, 35);
const ROW_ALT: Color = Color::Rgb(22, 29, 44);
const CARD_BG: Color = Color::Rgb(24, 33, 50);
const BORDER: Color = Color::Rgb(56, 70, 96);
const ACTIVE_BORDER: Color = Color::Rgb(245, 194, 66);
const GOLD: Color = Color::Rgb(245, 194, 66);
const AMBER: Color = Color::Rgb(251, 146, 60);
const CYAN: Color = Color::Rgb(56, 189, 248);
const GREEN: Color = Color::Rgb(52, 211, 153);
const RED: Color = Color::Rgb(248, 113, 113);
const PURPLE: Color = Color::Rgb(192, 132, 252);
const TEXT: Color = Color::Rgb(232, 238, 248);
const MUTED: Color = Color::Rgb(148, 163, 184);

const SPINNER: &[&str] = &["✦", "✧", "✶", "✷", "✸", "✹", "✸", "✷", "✶", "✧"];

fn pulse_border_color(tick: u64) -> Color {
    // Smooth solar-gold <-> amber breathing pulse while actively streaming
    let phase = ((tick / 3) % 12) as i32;
    let dist = (phase - 6).abs(); // 0..6
    let r = (245 + (6 * (6 - dist)) / 6) as u8;
    let g = (154 + (42 * dist) / 6) as u8;
    let b = (58 + (16 * dist) / 6) as u8;
    Color::Rgb(r, g, b)
}

fn inline_meter(ratio: f64, width: usize) -> String {
    let clamped = ratio.clamp(0.0, 1.0);
    let filled = (clamped * width as f64).round() as usize;
    let mut s = String::with_capacity(width * 3);
    for i in 0..width {
        s.push(if i < filled { '▰' } else { '▱' });
    }
    s
}

fn fmt_elapsed_mmss(secs: u64) -> String {
    let m = secs / 60;
    let s = secs % 60;
    format!("{m:02}:{s:02}")
}

pub fn draw(frame: &mut Frame, app: &AppState) {
    let area = frame.area();
    frame.render_widget(Block::default().style(Style::default().bg(BG)), area);

    let root = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(3), // Header
            Constraint::Length(2), // Tabs
            Constraint::Min(12),   // Main body
            Constraint::Length(2), // Footer / keybinds
        ])
        .split(area);

    draw_header(frame, root[0], app);
    draw_tabs(frame, root[1], app);

    match app.active_tab {
        Tab::Overview => draw_overview(frame, root[2], app),
        Tab::Smoke => draw_smoke(frame, root[2], app),
        Tab::Prefill => draw_prefill(frame, root[2], app),
        Tab::Decode => draw_decode(frame, root[2], app),
        Tab::Mixed => draw_mixed(frame, root[2], app),
        Tab::Topology => draw_topology(frame, root[2], app),
        Tab::Compare => draw_compare(frame, root[2], app),
        Tab::Tetris => draw_tetris(frame, root[2], app),
        Tab::Evals => draw_evals(frame, root[2], app),
    }

    draw_footer(frame, root[3], app);

    if let Some((ref banner, ref text, scroll)) = app.discord_modal {
        draw_discord_modal(frame, area, banner, text, scroll);
    }
    if let Some(ref input) = app.add_server_input {
        draw_add_server_modal(frame, area, input);
    }
    if let Some(idx) = app.eval_launcher_idx {
        draw_eval_launcher_modal(frame, area, idx);
    }
}

fn draw_eval_launcher_modal(frame: &mut Frame, area: Rect, selected: usize) {
    let w = 78u16.min(area.width.saturating_sub(4));
    let h = 15u16.min(area.height.saturating_sub(2));
    let popup = Rect {
        x: area.x + (area.width.saturating_sub(w)) / 2,
        y: area.y + (area.height.saturating_sub(h)) / 2,
        width: w,
        height: h,
    };
    frame.render_widget(Clear, popup);
    let block = Block::default()
        .title(Span::styled(
            " 🧪 Opt-In Evaluation & SpecDec Profiles ",
            Style::default().fg(GOLD).add_modifier(Modifier::BOLD),
        ))
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(ACTIVE_BORDER))
        .style(Style::default().bg(PANEL_BG));

    let items = [
        ("1", "Hotel Lights", "100-room RGB cycling lights puzzle (30 runs · expected 48)"),
        ("2", "Estonia", "700K-char long-context vendor chain v2 (30 runs · Estonia vs Latvia)"),
        ("3", "Estonia Long", "Estonia packet with high-reasoning-effort wrapper (30 runs)"),
        ("4", "LAVD", "167-row CSV ticket ledger consistency (10 runs · expected 72, 46.0)"),
        ("5", "Needle Checksum", "8K REC dataset + submit_context_check tool (500 runs · 3332 vs 3330)"),
        ("6", "Tool-Eval-Bench", "92 multi-turn Hard Mode tool-calling scenarios (leaderboard)"),
        ("7", "SPEED-Bench Qual", "NVIDIA 11-domain SpecDec acceptance length τ (auto-cached HF)"),
        ("8", "SPEED-Bench TP", "NVIDIA ISL 1K–100K × entropy × C SpecDec throughput sweep"),
    ];
    let mut lines = vec![Line::from(Span::styled(
        "Choose an opt-in eval suite to run on the selected server:",
        Style::default().fg(MUTED),
    ))];
    lines.push(Line::from(""));
    for (i, (key, name, desc)) in items.iter().enumerate() {
        let active = i == selected;
        let prefix = if active { "▶ " } else { "  " };
        let bg = if active { CARD_BG } else { PANEL_BG };
        lines.push(
            Line::from(vec![
                Span::styled(prefix, Style::default().fg(GOLD).add_modifier(Modifier::BOLD)),
                Span::styled(
                    format!("[{key}] "),
                    Style::default().fg(CYAN).add_modifier(Modifier::BOLD),
                ),
                Span::styled(
                    format!("{name:<17}"),
                    Style::default()
                        .fg(if active { GOLD } else { TEXT })
                        .add_modifier(if active {
                            Modifier::BOLD
                        } else {
                            Modifier::empty()
                        }),
                ),
                Span::styled(*desc, Style::default().fg(MUTED)),
            ])
            .style(Style::default().bg(bg)),
        );
    }
    lines.push(Line::from(""));
    lines.push(Line::from(Span::styled(
        "  [1-8 / Enter] Launch   [↑/↓] Select   [Esc] Close",
        Style::default().fg(CYAN),
    )));
    frame.render_widget(Paragraph::new(lines).block(block), popup);
}

fn draw_add_server_modal(frame: &mut Frame, area: Rect, input: &str) {
    let w = 64u16.min(area.width.saturating_sub(4));
    let h = 7u16.min(area.height.saturating_sub(2));
    let popup = Rect {
        x: area.x + (area.width.saturating_sub(w)) / 2,
        y: area.y + (area.height.saturating_sub(h)) / 2,
        width: w,
        height: h,
    };
    frame.render_widget(Clear, popup);
    let block = Block::default()
        .title(Span::styled(
            " 🧭 Add Flare Server ",
            Style::default().fg(GOLD).add_modifier(Modifier::BOLD),
        ))
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(ACTIVE_BORDER))
        .style(Style::default().bg(PANEL_BG));
    let lines = vec![
        Line::from(Span::styled(
            "Enter hostname or URL (e.g. gracie or http://192.168.1.99:8000):",
            Style::default().fg(MUTED),
        )),
        Line::from(""),
        Line::from(vec![
            Span::styled("▶ ", Style::default().fg(GOLD).add_modifier(Modifier::BOLD)),
            Span::styled(
                format!("{input}▏"),
                Style::default().fg(TEXT).add_modifier(Modifier::BOLD),
            ),
        ]),
        Line::from(""),
        Line::from(Span::styled(
            "Saved to ~/.config/astrolabe/servers.txt  [Enter] Add  [Esc] Cancel",
            Style::default().fg(CYAN),
        )),
    ];
    frame.render_widget(Paragraph::new(lines).block(block), popup);
}

fn draw_discord_modal(frame: &mut Frame, area: Rect, banner: &str, text: &str, scroll: u16) {
    let w = ((area.width as f32 * 0.86) as u16).clamp(40, area.width.saturating_sub(2));
    let h = ((area.height as f32 * 0.82) as u16).clamp(12, area.height.saturating_sub(2));
    let popup = Rect {
        x: area.x + (area.width.saturating_sub(w)) / 2,
        y: area.y + (area.height.saturating_sub(h)) / 2,
        width: w,
        height: h,
    };

    frame.render_widget(Clear, popup);

    let outer = Block::default()
        .title(Span::styled(
            " ✦ Discord Summary ",
            Style::default().fg(GOLD).add_modifier(Modifier::BOLD),
        ))
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(ACTIVE_BORDER))
        .style(Style::default().bg(PANEL_BG));
    let inner = outer.inner(popup);
    frame.render_widget(outer, popup);

    let split = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Length(2), Constraint::Min(4)])
        .split(inner);

    let banner_col = if banner.starts_with('✓') { GREEN } else { AMBER };
    frame.render_widget(
        Paragraph::new(Line::from(Span::styled(
            banner.to_string(),
            Style::default().fg(banner_col).add_modifier(Modifier::BOLD),
        )))
        .style(Style::default().bg(PANEL_BG)),
        split[0],
    );

    frame.render_widget(
        Paragraph::new(text.to_string())
            .style(Style::default().fg(TEXT).bg(BG))
            .scroll((scroll, 0))
            .wrap(Wrap { trim: false }),
        split[1],
    );
}

fn spinner_glyph(app: &AppState) -> &'static str {
    if app.any_running() {
        SPINNER[((app.tick_count / 2) as usize) % SPINNER.len()]
    } else {
        "✦"
    }
}

fn throttle_badge(app: &AppState) -> Option<(&'static str, Color)> {
    // Reflect strictly LIVE active limiters for the currently selected server.
    let live_reasons: Vec<&str> = app
        .current_view()
        .live_topology
        .as_ref()
        .map(|t| {
            t.active_flare_gpus()
                .into_iter()
                .flat_map(|g| g.throttle_reasons.iter().map(|s| s.as_str()))
                .collect()
        })
        .unwrap_or_default();

    if live_reasons.is_empty() {
        return None;
    }
    let has_thermal_or_hw = live_reasons.iter().any(|r| {
        r.contains("thermal") || r.contains("hw-slowdown") || r.contains("power-brake")
    });
    if has_thermal_or_hw {
        Some((" THERMAL ", RED))
    } else {
        Some((" PWR-CAP ", AMBER))
    }
}

fn draw_header(frame: &mut Frame, area: Rect, app: &AppState) {
    let inst = app.selected_instance();
    let view = app.current_view();
    let running = app.is_selected_running();
    let target_str = inst
        .map(|i| i.display_label())
        .unwrap_or_else(|| "No Flare instance detected (press 'd' to scan)".into());
    let mode_badge = inst.map(|i| i.topology.mode.as_str()).unwrap_or("offline");

    let (status_label, status_color) = if running {
        (" LIVE ", GOLD)
    } else if app.any_running() {
        (" BG RUN ", PURPLE)
    } else if view.last_report.is_some() {
        (" COMPLETE ", GREEN)
    } else {
        (" READY ", CYAN)
    };

    let mut spans = vec![
        Span::styled(
            format!(
                " 🧭 ASTROLABE {} ",
                if running { spinner_glyph(app) } else { "✦" }
            ),
            Style::default()
                .fg(BG)
                .bg(if running { pulse_border_color(app.tick_count) } else { GOLD })
                .add_modifier(Modifier::BOLD),
        ),
        Span::raw(" "),
        Span::styled(
            target_str,
            Style::default().fg(TEXT).add_modifier(Modifier::BOLD),
        ),
        Span::raw(" "),
        Span::styled(
            format!("[{mode_badge}]"),
            Style::default().fg(PURPLE).add_modifier(Modifier::BOLD),
        ),
        Span::raw(" "),
        Span::styled(
            format!(
                "{:?}·s:{}·C≤{}·c1:{}·{}·{}",
                app.run_config.profile,
                app.run_config.seed,
                app.run_config.max_concurrency,
                app.run_config.decode_tokens_for(1),
                if app.run_config.no_thinking {
                    "nothink".to_string()
                } else {
                    match app.run_config.thinking_budget {
                        None => "auto64".into(),
                        Some(0) => "uncap".into(),
                        Some(n) => format!("t≤{n}"),
                    }
                },
                app.run_config.agg_mode.short_label(),
            ),
            Style::default().fg(MUTED),
        ),
        Span::raw(" "),
        Span::styled(
            status_label,
            Style::default()
                .fg(BG)
                .bg(status_color)
                .add_modifier(Modifier::BOLD),
        ),
    ];

    if let Some(started) = view.run_started_at {
        spans.push(Span::raw(" "));
        spans.push(Span::styled(
            format!(" ⏱ {} ", fmt_elapsed_mmss(started.elapsed().as_secs())),
            Style::default().fg(GOLD).bg(CARD_BG).add_modifier(Modifier::BOLD),
        ));
    } else if let Some(dur) = view.last_run_duration_s {
        spans.push(Span::raw(" "));
        spans.push(Span::styled(
            format!(" ⏱ {} ", fmt_elapsed_mmss(dur.round() as u64)),
            Style::default().fg(MUTED).bg(CARD_BG),
        ));
    }

    if let Some((tlabel, tcol)) = throttle_badge(app) {
        spans.push(Span::raw(" "));
        spans.push(Span::styled(
            tlabel,
            Style::default().fg(BG).bg(tcol).add_modifier(Modifier::BOLD),
        ));
    }
    if !view.errors.is_empty() {
        spans.push(Span::raw(" "));
        spans.push(Span::styled(
            format!(" ERR({}) ", view.errors.len()),
            Style::default().fg(BG).bg(RED).add_modifier(Modifier::BOLD),
        ));
    }
    if app.updating {
        spans.push(Span::raw(" "));
        spans.push(Span::styled(
            " UPDATING ",
            Style::default().fg(BG).bg(PURPLE).add_modifier(Modifier::BOLD),
        ));
    } else if let Some(ref tag) = app.update_available {
        spans.push(Span::raw(" "));
        spans.push(Span::styled(
            format!(" ↑{tag}[u] "),
            Style::default().fg(BG).bg(CYAN).add_modifier(Modifier::BOLD),
        ));
    }

    let block = Block::default()
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(if running {
            pulse_border_color(app.tick_count)
        } else {
            BORDER
        }))
        .style(Style::default().bg(PANEL_BG));
    frame.render_widget(Paragraph::new(Line::from(spans)).block(block), area);
}

fn draw_tabs(frame: &mut Frame, area: Rect, app: &AppState) {
    let view = app.current_view();
    let smoke_total = view.smoke_checks.iter().filter(|c| !c.skipped).count();
    let smoke_pass = view
        .smoke_checks
        .iter()
        .filter(|c| c.passed && !c.skipped)
        .count();
    let gpu_count = view
        .live_topology
        .as_ref()
        .or_else(|| app.selected_instance().map(|i| &i.topology))
        .map(|t| t.active_flare_gpus().len())
        .unwrap_or(0);

    let titles: Vec<Line> = Tab::ALL
        .iter()
        .enumerate()
        .map(|(i, t)| {
            let mut spans = vec![
                Span::styled(format!(" {}:", i + 1), Style::default().fg(GOLD)),
                Span::raw(t.label().to_string()),
            ];
            match t {
                Tab::Smoke if smoke_total > 0 => {
                    let ok = smoke_pass == smoke_total;
                    spans.push(Span::styled(
                        if ok {
                            format!(" ✓{smoke_pass}")
                        } else {
                            format!(" ✗{smoke_pass}/{smoke_total}")
                        },
                        Style::default().fg(if ok { GREEN } else { RED }),
                    ));
                }
                Tab::Prefill if !view.prefill_points.is_empty() => {
                    spans.push(Span::styled(
                        format!(" ({})", view.prefill_points.len()),
                        Style::default().fg(CYAN),
                    ));
                }
                Tab::Decode if !view.decode_cells.is_empty() => {
                    spans.push(Span::styled(
                        format!(" ({})", view.decode_cells.len()),
                        Style::default().fg(GREEN),
                    ));
                }
                Tab::Mixed if view.mixed_result.is_some() => {
                    spans.push(Span::styled(" ✓", Style::default().fg(GREEN)));
                }
                Tab::Topology if gpu_count > 0 => {
                    spans.push(Span::styled(
                        format!(" ({gpu_count}G)"),
                        Style::default().fg(PURPLE),
                    ));
                }
                Tab::Tetris if view.tetris_result.is_some() => {
                    let ok = view.tetris_result.as_ref().is_some_and(|t| t.ok && t.has_html_doc);
                    spans.push(Span::styled(
                        if ok { " ✓" } else { " !" },
                        Style::default().fg(if ok { GREEN } else { AMBER }),
                    ));
                }
                Tab::Evals
                    if !view.eval_results.is_empty()
                        || view.tool_eval_result.is_some()
                        || view.speed_bench_result.is_some()
                        || !view.speed_bench_qual.is_empty()
                        || !view.speed_bench_tp.is_empty() =>
                {
                    let n = view.eval_results.len()
                        + usize::from(view.tool_eval_result.is_some())
                        + usize::from(
                            view.speed_bench_result.is_some()
                                || !view.speed_bench_qual.is_empty()
                                || !view.speed_bench_tp.is_empty(),
                        );
                    spans.push(Span::styled(
                        format!(" ({n})"),
                        Style::default().fg(GREEN),
                    ));
                }
                _ => {}
            }
            spans.push(Span::raw(" "));
            Line::from(spans)
        })
        .collect();

    let tabs = Tabs::new(titles)
        .select(app.active_tab.index())
        .style(Style::default().fg(MUTED).bg(BG))
        .highlight_style(
            Style::default()
                .fg(GOLD)
                .bg(CARD_BG)
                .add_modifier(Modifier::BOLD),
        )
        .divider(Span::styled("│", Style::default().fg(BORDER)));
    frame.render_widget(tabs, area);
}

/// Renders the real-time 4-card Live Solar Telemetry Deck + animated Progress & Oscilloscope!
fn draw_live_cockpit(frame: &mut Frame, area: Rect, app: &AppState, show_waveforms: bool) {
    let rows = if show_waveforms {
        Layout::default()
            .direction(Direction::Vertical)
            .constraints([
                Constraint::Length(5), // 4 live KPI cards
                Constraint::Length(3), // live phase / token progress gauge
                Constraint::Length(5), // live tok/s + steps/s dual oscilloscope
            ])
            .split(area)
    } else {
        Layout::default()
            .direction(Direction::Vertical)
            .constraints([
                Constraint::Length(5), // 4 live KPI cards
                Constraint::Length(3), // live phase / token progress gauge
            ])
            .split(area)
    };

    let cards = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([
            Constraint::Percentage(26),
            Constraint::Percentage(24),
            Constraint::Percentage(25),
            Constraint::Percentage(25),
        ])
        .split(rows[0]);

    let view = app.current_view();
    let running = app.is_selected_running();
    let snap = view.live.as_ref();
    let live_tok = snap.map(|s| s.live_tok_s).unwrap_or(0.0);
    let live_ans_tok = snap.map(|s| s.live_answer_tok_s).unwrap_or(0.0);
    let live_pre = snap.map(|s| s.live_prefill_tok_s).unwrap_or(0.0);
    let live_steps = snap.map(|s| s.live_steps_s).unwrap_or(0.0);
    let live_mtp = snap.and_then(|s| s.live_mtp_pct);
    let live_tps_step = snap.and_then(|s| s.live_tok_per_step);

    // Card 1: LIVE DECODE / PREFILL SPEED + velocity bar
    let tok_col = if !running {
        MUTED
    } else if live_tok >= 150.0 {
        GOLD
    } else if live_tok >= 60.0 {
        GREEN
    } else {
        CYAN
    };
    let vel_ratio = if view.live_peak_tok_s > 1.0 {
        (live_tok / view.live_peak_tok_s).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let card1 = Paragraph::new(vec![
        Line::from(vec![
            Span::styled(
                format!("{live_tok:>6.1} "),
                Style::default().fg(tok_col).add_modifier(Modifier::BOLD),
            ),
            Span::styled("t/s ", Style::default().fg(MUTED)),
            Span::styled(
                format!("▲{:.1} ", view.live_peak_tok_s),
                Style::default().fg(GOLD),
            ),
            Span::styled(inline_meter(vel_ratio, 5), Style::default().fg(tok_col)),
        ]),
        Line::from(vec![
            Span::styled("ans ", Style::default().fg(MUTED)),
            Span::styled(format!("{live_ans_tok:.1}"), Style::default().fg(CYAN)),
            Span::styled("  pre ", Style::default().fg(MUTED)),
            Span::styled(
                if live_pre >= 1.0 {
                    format!("{live_pre:.0}")
                } else {
                    "--".into()
                },
                Style::default().fg(PURPLE),
            ),
        ]),
    ])
    .alignment(Alignment::Left)
    .block(kpi_block(
        &format!(
            "{} LIVE THROUGHPUT",
            if running { spinner_glyph(app) } else { "⚡" }
        ),
        running,
    ));
    frame.render_widget(card1, cards[0]);

    // Card 2: RAW FORWARD CADENCE + LIVE EFFECTIVE WEIGHT BANDWIDTH
    let weight_bytes = view
        .live_metrics
        .as_ref()
        .or_else(|| app.selected_instance().and_then(|i| i.initial_metrics.as_ref()))
        .map(|m| m.decode_weight_bytes)
        .unwrap_or(0);
    let live_bw_gb_s = (weight_bytes > 0 && live_steps > 0.0)
        .then(|| (live_steps * weight_bytes as f64) / 1e9);
    let card2 = Paragraph::new(vec![
        Line::from(vec![
            Span::styled(
                format!("{live_steps:>5.1} "),
                Style::default()
                    .fg(if running { CYAN } else { MUTED })
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled("stp/s ", Style::default().fg(MUTED)),
            Span::styled(
                format!("▲{:.1}", view.live_peak_steps_s),
                Style::default().fg(AMBER),
            ),
        ]),
        Line::from(vec![
            Span::styled(
                live_tps_step
                    .map(|v| format!("{v:.2} t/stp"))
                    .unwrap_or_else(|| "-- t/stp".into()),
                Style::default().fg(TEXT),
            ),
            Span::styled(
                live_bw_gb_s
                    .map(|bw| format!("  {bw:.0} GB/s"))
                    .unwrap_or_default(),
                Style::default().fg(PURPLE).add_modifier(Modifier::BOLD),
            ),
        ]),
    ])
    .block(kpi_block("⚙ RAW CADENCE", running));
    frame.render_widget(card2, cards[1]);

    // Card 3: MTP ACCEPTANCE & ACTIVE PHASE (THINK vs CONTENT)
    let (phase_label, phase_col) = if !running {
        ("○ IDLE", MUTED)
    } else if let Some(s) = snap {
        if s.live_prefill_tok_s > 50.0 && s.live_tok_s < 5.0 {
            ("⚡ PREFILLING", CYAN)
        } else if s.cell_answer_tokens > 0 && live_ans_tok > 0.5 {
            ("● STREAMING CONTENT", GREEN)
        } else if s.cell_reasoning_tokens > 0 {
            ("◆ THINKING (<think>)", PURPLE)
        } else if s.active_requests > 0 {
            ("◉ IN-FLIGHT", GOLD)
        } else {
            ("◌ COORDINATING", AMBER)
        }
    } else {
        ("◉ STARTING", GOLD)
    };
    let mtp_col = match live_mtp {
        Some(m) if m >= 55.0 => GREEN,
        Some(m) if m >= 35.0 => GOLD,
        Some(_) => AMBER,
        None => MUTED,
    };
    let pending_cnt = snap.map(|s| s.server_pending).unwrap_or(0);
    let mut c3_row1 = vec![
        Span::styled("MTP ", Style::default().fg(MUTED)),
        Span::styled(
            live_mtp
                .map(|m| format!("{m:>4.1}%"))
                .unwrap_or_else(|| "  --%".into()),
            Style::default().fg(mtp_col).add_modifier(Modifier::BOLD),
        ),
        Span::styled(
            format!(
                "  act:{}",
                snap.map(|s| s.server_active.max(s.active_requests)).unwrap_or(0)
            ),
            Style::default().fg(CYAN),
        ),
    ];
    if pending_cnt > 0 {
        c3_row1.push(Span::styled(
            format!(" q:{pending_cnt}"),
            Style::default().fg(AMBER).add_modifier(Modifier::BOLD),
        ));
    }
    let card3 = Paragraph::new(vec![
        Line::from(c3_row1),
        Line::from(vec![Span::styled(
            phase_label,
            Style::default().fg(phase_col).add_modifier(Modifier::BOLD),
        )]),
    ])
    .block(kpi_block("✦ MTP & PHASE", running));
    frame.render_widget(card3, cards[2]);

    // Card 4: LIVE GPU & KV POOL + mini util meter
    let gpu_line = view
        .live_topology
        .as_ref()
        .or_else(|| app.selected_instance().map(|i| &i.topology))
        .and_then(|t| t.active_flare_gpus().into_iter().next().cloned());
    let kv_pct = snap.and_then(|s| s.kv_used_pct);
    let kv_col = match kv_pct {
        Some(k) if k >= 90.0 => RED,
        Some(k) if k >= 75.0 => AMBER,
        _ => PURPLE,
    };
    let (g1, g2) = if let Some(g) = gpu_line {
        let u_ratio = g.utilization_pct.unwrap_or(0) as f64 / 100.0;
        (
            Line::from(vec![
                Span::styled(
                    g.utilization_pct
                        .map(|u| format!("{u:>3}% "))
                        .unwrap_or_else(|| " --% ".into()),
                    Style::default().fg(GREEN).add_modifier(Modifier::BOLD),
                ),
                Span::styled(inline_meter(u_ratio, 4), Style::default().fg(GREEN)),
                Span::raw(" "),
                Span::styled(
                    g.temperature_c
                        .map(|t| format!("{t}°C "))
                        .unwrap_or_else(|| "--°C ".into()),
                    Style::default().fg(if g.temperature_c.unwrap_or(0) >= 82 {
                        RED
                    } else {
                        AMBER
                    }),
                ),
                Span::styled(
                    g.power_watts
                        .map(|w| format!("{w:.0}W"))
                        .unwrap_or_else(|| "--W".into()),
                    Style::default().fg(GOLD),
                ),
            ]),
            Line::from(vec![
                Span::styled(
                    g.clock_mhz
                        .map(|c| format!("{c}MHz "))
                        .unwrap_or_else(|| "--MHz ".into()),
                    Style::default().fg(CYAN),
                ),
                Span::styled(
                    kv_pct
                        .map(|kv| format!("KV:{kv:.0}%"))
                        .unwrap_or_else(|| "KV:--".into()),
                    Style::default().fg(kv_col).add_modifier(Modifier::BOLD),
                ),
            ]),
        )
    } else {
        (
            Line::from(Span::styled("remote / no NVML", Style::default().fg(MUTED))),
            Line::from(Span::styled(
                kv_pct
                    .map(|kv| format!("KV Pool: {kv:.0}%"))
                    .unwrap_or_else(|| "KV Pool: --".into()),
                Style::default().fg(kv_col),
            )),
        )
    };
    frame.render_widget(
        Paragraph::new(vec![g1, g2]).block(kpi_block("◈ GPU & KV POOL", false)),
        cards[3],
    );

    // Row 2: Live Cell Progress Gauge (fixed target OR unbounded streaming token counter for Tetris!)
    let (ratio, gauge_label, gauge_col) = if let Some(s) = snap
        && s.cell_target_tokens > 0
        && running
    {
        let done = s.cell_reasoning_tokens + s.cell_answer_tokens;
        let r = (done as f64 / s.cell_target_tokens as f64).clamp(0.0, 1.0);
        let pct = (r * 100.0).round() as u64;
        let lbl = format!(
            "{}  │  think: {} tok  ·  content: {} tok  │  {}/{} ({pct}%)",
            app.current_status(),
            s.cell_reasoning_tokens,
            s.cell_answer_tokens,
            done,
            s.cell_target_tokens
        );
        let col = if s.cell_answer_tokens > 0 {
            GREEN
        } else {
            PURPLE
        };
        (r, lbl, col)
    } else if let Some(s) = snap
        && s.cell_target_tokens == 0
        && running
        && (s.cell_reasoning_tokens + s.cell_answer_tokens > 0)
    {
        let done = s.cell_reasoning_tokens + s.cell_answer_tokens;
        let pulse = (((app.tick_count % 40) as f64) / 40.0).clamp(0.08, 0.96);
        let lbl = format!(
            "{}  │  think: {} tok  ·  code: {} tok  │  {} tok (unbounded)",
            app.current_status(),
            s.cell_reasoning_tokens,
            s.cell_answer_tokens,
            done
        );
        let col = if s.cell_answer_tokens > 0 {
            GREEN
        } else {
            PURPLE
        };
        (pulse, lbl, col)
    } else {
        (
            if view.last_report.is_some() && !running { 1.0 } else { 0.0 },
            app.current_status().to_string(),
            if running { GOLD } else { CYAN },
        )
    };
    let gauge = Gauge::default()
        .block(
            Block::default()
                .borders(Borders::ALL)
                .border_type(BorderType::Rounded)
                .border_style(Style::default().fg(if running { ACTIVE_BORDER } else { BORDER }))
                .style(Style::default().bg(PANEL_BG)),
        )
        .gauge_style(Style::default().fg(gauge_col).bg(BG))
        .ratio(ratio)
        .label(Span::styled(
            gauge_label,
            Style::default().fg(TEXT).add_modifier(Modifier::BOLD),
        ));
    frame.render_widget(gauge, rows[1]);

    // Row 3 (optional): Dual Real-Time Oscilloscopes (tok/s + raw steps/s)
    if show_waveforms {
        let wave_cols = Layout::default()
            .direction(Direction::Horizontal)
            .constraints([Constraint::Percentage(55), Constraint::Percentage(45)])
            .split(rows[2]);

        let tok_cols = wave_cols[0].width.saturating_sub(2).max(1) as usize;
        let tok_data: Vec<u64> = if view.live_tok_history.is_empty() {
            vec![0]
        } else {
            let start = view.live_tok_history.len().saturating_sub(tok_cols);
            view.live_tok_history[start..].to_vec()
        };
        let tok_spark = Sparkline::default()
            .block(panel_block(&format!(
                "Live Decode Waveform (tok/s · now {:.1} · pk {:.1})",
                live_tok, view.live_peak_tok_s
            )))
            .data(&tok_data)
            .style(Style::default().fg(GOLD));
        frame.render_widget(tok_spark, wave_cols[0]);

        let step_cols = wave_cols[1].width.saturating_sub(2).max(1) as usize;
        let step_data: Vec<u64> = if view.live_steps_history.is_empty() {
            vec![0]
        } else {
            let start = view.live_steps_history.len().saturating_sub(step_cols);
            view.live_steps_history[start..].to_vec()
        };
        let step_spark = Sparkline::default()
            .block(panel_block(&format!(
                "Live Raw Cadence (steps/s · now {:.1} · pk {:.1})",
                live_steps, view.live_peak_steps_s
            )))
            .data(&step_data)
            .style(Style::default().fg(CYAN));
        frame.render_widget(step_spark, wave_cols[1]);
    }
}

fn draw_overview(frame: &mut Frame, area: Rect, app: &AppState) {
    let vert = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Length(13), Constraint::Min(10)])
        .split(area);

    // Top: Full Live Observatory Cockpit with Dual Oscilloscopes
    draw_live_cockpit(frame, vert[0], app, true);

    // Bottom split: Instances + Capabilities on left, Scorecards + Live Log on right
    let cols = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Percentage(42), Constraint::Percentage(58)])
        .split(vert[1]);

    let left = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Percentage(45), Constraint::Percentage(55)])
        .split(cols[0]);

    let right = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Length(9), Constraint::Min(6)])
        .split(cols[1]);

    // Discovered instances
    let items: Vec<ListItem> = if app.instances.is_empty() {
        vec![ListItem::new(Span::styled(
            "No instances found. Start Flare or pass --url, then press 'd' to scan.",
            Style::default().fg(MUTED),
        ))]
    } else {
        app.instances
            .iter()
            .enumerate()
            .map(|(i, inst)| {
                let marker = if i == app.selected_idx { "▶ " } else { "  " };
                let health_dot = if inst.healthy { "●" } else { "○" };
                let health_col = if inst.healthy { GREEN } else { RED };
                let srcs: Vec<&str> = inst
                    .sources
                    .iter()
                    .map(|s| match s {
                        DiscoverySource::Mdns => "mDNS",
                        DiscoverySource::LocalProc => "local",
                        DiscoverySource::Orbit => "orbit",
                        DiscoverySource::Manual => "manual",
                        DiscoverySource::PortProbe => "probe",
                    })
                    .collect();
                let model_name = inst
                    .model
                    .as_ref()
                    .map(|m| m.id.as_str())
                    .unwrap_or("<no model>");
                let is_inst_running = app.running_url.as_deref() == Some(inst.base_url.as_str());
                let has_data = app.per_instance.get(&inst.base_url).is_some_and(|v| {
                    !v.smoke_checks.is_empty()
                        || !v.prefill_points.is_empty()
                        || !v.decode_cells.is_empty()
                        || v.mixed_result.is_some()
                        || v.tetris_result.is_some()
                });
                let state_tag = if is_inst_running {
                    Span::styled(
                        format!(" {}", spinner_glyph(app)),
                        Style::default().fg(GOLD).add_modifier(Modifier::BOLD),
                    )
                } else if has_data {
                    Span::styled(" ✓", Style::default().fg(GREEN))
                } else {
                    Span::raw("")
                };
                let mode_icon = match inst.topology.mode.as_str() {
                    "local-nvml" | "local-amd" | "local-hybrid" => "🖥 ",
                    "ssh-nvml" | "ssh-amd" | "ssh-hybrid" => "🌐 ",
                    "orbit" => "🛰 ",
                    _ => "☁ ",
                };
                ListItem::new(Line::from(vec![
                    Span::styled(marker, Style::default().fg(GOLD)),
                    Span::styled(health_dot, Style::default().fg(health_col)),
                    Span::raw(" "),
                    Span::raw(mode_icon),
                    Span::styled(
                        inst.base_url.clone(),
                        Style::default().fg(TEXT).add_modifier(if i == app.selected_idx {
                            Modifier::BOLD
                        } else {
                            Modifier::empty()
                        }),
                    ),
                    Span::styled(format!(" · {model_name}"), Style::default().fg(GOLD)),
                    Span::styled(format!(" [{}]", srcs.join("+")), Style::default().fg(CYAN)),
                    state_tag,
                ]))
            })
            .collect()
    };
    frame.render_widget(
        List::new(items).block(panel_block("Discovered Flare Instances (↑/↓)")),
        left[0],
    );

    // Selected Target Capabilities
    let mut meta_lines = Vec::new();
    if let Some(inst) = app.selected_instance() {
        if let Some(ref m) = inst.model {
            meta_lines.push(kv_line("Model", &m.id, GOLD));
            meta_lines.push(kv_line("Engine", m.engine.label(), CYAN));
            if let Some(ml) = m.max_model_len {
                meta_lines.push(kv_line("Max Context", &format!("{ml} tok"), TEXT));
            }
            if let Some(cs) = m.prefill_chunk_size {
                meta_lines.push(kv_line("Prefill Chunk", &format!("{cs} tok"), CYAN));
            }
            if let Some(mc) = m.max_concurrency {
                meta_lines.push(kv_line("Max Concurrency", &format!("C{mc}"), CYAN));
            }
            let eff_temp = m.resolve_temperature(app.run_config.decode_temperature);
            meta_lines.push(kv_line(
                "Sampling Temp",
                &eff_temp.header_label(),
                if eff_temp.clamped { AMBER } else { CYAN },
            ));
            meta_lines.push(kv_line(
                "Modalities / Logprobs",
                &format!("{} | logprobs={}", m.input_modalities.join(","), m.allow_logprobs),
                TEXT,
            ));
        }
        if let Some(ref mdns) = inst.mdns {
            meta_lines.push(kv_line(
                "mDNS _ai-gateway",
                &format!(
                    "product={} auth={} id={}",
                    mdns.product.as_deref().unwrap_or("?"),
                    mdns.auth_required,
                    mdns.run_id.as_deref().unwrap_or("--")
                ),
                GREEN,
            ));
        }
        let active_gpus = inst.topology.active_flare_gpus();
        meta_lines.push(kv_line(
            "Active Flare GPUs",
            &if active_gpus.is_empty() {
                format!("mode: {}", inst.topology.mode)
            } else {
                active_gpus
                    .iter()
                    .map(|g| format!("{}:gpu{}({})", g.host, g.index, g.revision))
                    .collect::<Vec<_>>()
                    .join(", ")
            },
            PURPLE,
        ));
    } else {
        meta_lines.push(Line::from(Span::styled(
            "Select an instance to inspect its Helios capabilities.",
            Style::default().fg(MUTED),
        )));
    }
    frame.render_widget(
        Paragraph::new(meta_lines)
            .wrap(Wrap { trim: true })
            .block(panel_block("Selected Target Capabilities")),
        left[1],
    );

    // Completed Suite Scorecards (scoped to currently selected server!)
    let view = app.current_view();
    let smoke_pass = view.smoke_checks.iter().filter(|c| c.passed && !c.skipped).count();
    let smoke_total = view.smoke_checks.iter().filter(|c| !c.skipped).count();
    let peak_prefill = view
        .prefill_points
        .iter()
        .filter(|p| p.ok && p.verified_cold)
        .filter_map(|p| p.prefill_tok_s)
        .reduce(f64::max);
    let agg_mode = app.run_config.agg_mode;
    let best_c1 = view
        .decode_cells
        .iter()
        .filter(|c| c.concurrency == 1)
        .max_by(|a, b| a.agg_for_mode(agg_mode).total_cmp(&b.agg_for_mode(agg_mode)));
    let best_c1_1s = view
        .decode_cells
        .iter()
        .filter(|c| c.concurrency == 1)
        .filter_map(|c| c.answer_peak_1s_agg_tok_s.or(c.peak_1s_agg_tok_s))
        .reduce(f64::max);
    let best_c1_steps = view
        .decode_cells
        .iter()
        .filter(|c| c.concurrency == 1)
        .filter_map(|c| c.verify_steps_per_sec)
        .reduce(f64::max);

    let best_agg = view
        .decode_cells
        .iter()
        .max_by(|a, b| a.agg_for_mode(agg_mode).total_cmp(&b.agg_for_mode(agg_mode)));
    let best_agg_1s = view
        .decode_cells
        .iter()
        .filter_map(|c| {
            c.answer_peak_1s_agg_tok_s
                .or(c.peak_1s_agg_tok_s)
                .map(|v| (v, c.concurrency))
        })
        .max_by(|a, b| a.0.total_cmp(&b.0));

    let mixed_max_itl = view.mixed_result.as_ref().map(|m| m.itl_ms.max);

    let c1_line_val = match best_c1 {
        Some(c) => format!(
            "{:.1} tok/s ({} 1s-pk, {})  |  {} steps/s",
            c.agg_for_mode(agg_mode),
            best_c1_1s
                .map(|v| format!("{v:.1}"))
                .unwrap_or_else(|| "--".into()),
            c.domain.label(),
            best_c1_steps
                .map(|v| format!("{v:.1}"))
                .unwrap_or_else(|| "--".into()),
        ),
        None => "--".into(),
    };
    let agg_line_val = match best_agg {
        Some(c) => {
            let pk_str = match best_agg_1s {
                Some((v, pk_c)) if pk_c != c.concurrency => format!("{v:.1} @ C{pk_c}"),
                Some((v, _)) => format!("{v:.1}"),
                None => "--".into(),
            };
            let per_req = if c.concurrency > 1 && c.request_decode_tok_s.count > 0 {
                format!("{:.1}/req, ", c.request_decode_tok_s.mean)
            } else {
                String::new()
            };
            format!(
                "{:.1} tok/s @ C{} ({per_req}{}, {})  |  1s-pk {}  |  {} steps/s",
                c.agg_for_mode(agg_mode),
                c.concurrency,
                c.domain.label(),
                agg_mode.short_label(),
                pk_str,
                c.verify_steps_per_sec
                    .map(|v| format!("{v:.1}"))
                    .unwrap_or_else(|| "--".into()),
            )
        }
        None => "--".into(),
    };

    let summary_lines = vec![
        kv_line(
            "✅ Smoke Checks",
            &format!("{smoke_pass}/{smoke_total} passed"),
            if smoke_total > 0 && smoke_pass == smoke_total { GREEN } else { GOLD },
        ),
        kv_line(
            "⚡ Peak Cold Prefill",
            &peak_prefill
                .map(|v| format!("{v:.0} tok/s (verified cold)"))
                .unwrap_or_else(|| "--".into()),
            CYAN,
        ),
        kv_line("🚀 Peak C1 Decode", &c1_line_val, GREEN),
        kv_line("🔥 Peak Agg Decode", &agg_line_val, GOLD),
        kv_line(
            "⏱  Mixed Max ITL",
            &mixed_max_itl.map(|v| format!("{v:.1} ms")).unwrap_or_else(|| "--".into()),
            AMBER,
        ),
        kv_line(
            "💾 Last Export",
            view.last_saved_path.as_deref().unwrap_or("(press 'w' to save JSON, 'y' Discord)"),
            MUTED,
        ),
    ];
    frame.render_widget(
        Paragraph::new(summary_lines).block(panel_block("Completed Suite Scorecard")),
        right[0],
    );

    // Live Activity Log (per-server)
    let logs: Vec<ListItem> = app
        .current_logs()
        .iter()
        .rev()
        .take(20)
        .map(|l| {
            let col = if l.contains("ERR ") || l.contains("[FAIL]") {
                RED
            } else if l.contains("[PASS]") || l.contains("complete") {
                GREEN
            } else {
                TEXT
            };
            ListItem::new(Line::from(Span::styled(l.clone(), Style::default().fg(col))))
        })
        .collect();
    frame.render_widget(List::new(logs).block(panel_block("Live Telemetry Log")), right[1]);
}

fn draw_smoke(frame: &mut Frame, area: Rect, app: &AppState) {
    let view = app.current_view();
    let header = Row::new(["CHECK", "API", "STATUS", "LATENCY", "DETAIL"])
        .style(Style::default().fg(GOLD).add_modifier(Modifier::BOLD));

    let rows: Vec<Row> = view
        .smoke_checks
        .iter()
        .enumerate()
        .map(|(i, c)| {
            let (st, col) = if c.skipped {
                ("SKIP", MUTED)
            } else if !c.passed {
                ("FAIL", RED)
            } else if c.soft_warning {
                ("WARN", AMBER)
            } else {
                ("PASS", GREEN)
            };
            Row::new(vec![
                Cell::from(c.name.clone()).style(Style::default().fg(TEXT)),
                Cell::from(c.protocol.map(|p| p.label()).unwrap_or("--"))
                    .style(Style::default().fg(CYAN)),
                Cell::from(st).style(Style::default().fg(col).add_modifier(Modifier::BOLD)),
                Cell::from(format!("{:.1} ms", c.latency_ms)).style(Style::default().fg(TEXT)),
                Cell::from(c.detail.clone()).style(Style::default().fg(MUTED)),
            ])
            .style(Style::default().bg(if i % 2 == 1 { ROW_ALT } else { PANEL_BG }))
        })
        .collect();

    let title = if app.is_selected_running() {
        format!("API & Runtime Smoke Checks — {}", app.current_status())
    } else {
        "API & Runtime Smoke Checks (press 's' to run Smoke, ↑/↓ scroll)".into()
    };
    let mut state = table_scroll_state(view.smoke_checks.len(), app.smoke_scroll);
    let table = Table::new(
        rows,
        [
            Constraint::Length(30),
            Constraint::Length(22),
            Constraint::Length(7),
            Constraint::Length(11),
            Constraint::Min(20),
        ],
    )
    .header(header)
    .row_highlight_style(Style::default().bg(CARD_BG))
    .block(panel_block(&title));
    frame.render_stateful_widget(table, area, &mut state);
}

fn draw_prefill(frame: &mut Frame, area: Rect, app: &AppState) {
    let view = app.current_view();
    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(8), // Live cockpit header (KPI cards + progress bar)
            Constraint::Percentage(42),
            Constraint::Length(9),
            Constraint::Min(6),
        ])
        .split(area);

    draw_live_cockpit(frame, chunks[0], app, false);

    let header = Row::new([
        "POINT", "KIND", "ACTUAL", "TTFT", "PREFILL", "COLD?", "NEEDLE (soft)", "HYGIENE",
    ])
    .style(Style::default().fg(GOLD).add_modifier(Modifier::BOLD));

    let rows: Vec<Row> = view
        .prefill_points
        .iter()
        .enumerate()
        .map(|(i, p)| {
            let cold_cell = if !p.ok {
                Cell::from("ERR").style(Style::default().fg(RED))
            } else if p.verified_cold {
                Cell::from("COLD ✓").style(Style::default().fg(GREEN))
            } else {
                Cell::from(format!("HIT({})", p.reused_tokens_delta + p.host_reused_tokens_delta))
                    .style(Style::default().fg(AMBER))
            };
            let needle_cell = if p.needle_matched {
                Cell::from("MATCH").style(Style::default().fg(GREEN))
            } else {
                Cell::from("MISS").style(Style::default().fg(AMBER))
            };
            Row::new(vec![
                Cell::from(p.label.clone()).style(Style::default().fg(TEXT)),
                Cell::from(p.category.clone()).style(Style::default().fg(MUTED)),
                Cell::from(
                    p.actual_prompt_tokens
                        .map(|n| n.to_string())
                        .unwrap_or_else(|| format!("~{}", p.target_tokens)),
                ),
                Cell::from(
                    p.ttft_ms
                        .map(|v| format!("{v:.1} ms"))
                        .unwrap_or_else(|| "--".into()),
                ),
                Cell::from(
                    p.prefill_tok_s
                        .map(|v| format!("{v:.0} tok/s"))
                        .unwrap_or_else(|| "--".into()),
                )
                .style(Style::default().fg(if p.verified_cold { CYAN } else { AMBER })),
                cold_cell,
                needle_cell,
                Cell::from(if p.hygiene_clean { "clean" } else { "FLAG" })
                    .style(Style::default().fg(if p.hygiene_clean { GREEN } else { RED })),
            ])
            .style(Style::default().bg(if i % 2 == 1 { ROW_ALT } else { PANEL_BG }))
        })
        .collect();

    let table_title = format!(
        "Cold-Prefill Sweep ({} pts | 'p' to run | ↑/↓ scroll)",
        view.prefill_points.len()
    );
    let mut state = table_scroll_state(view.prefill_points.len(), app.prefill_scroll);
    let table = Table::new(
        rows,
        [
            Constraint::Length(18),
            Constraint::Length(11),
            Constraint::Length(9),
            Constraint::Length(11),
            Constraint::Length(13),
            Constraint::Length(10),
            Constraint::Length(14),
            Constraint::Length(8),
        ],
    )
    .header(header)
    .row_highlight_style(Style::default().bg(CARD_BG))
    .block(panel_block(&table_title));
    frame.render_stateful_widget(table, chunks[1], &mut state);

    let max_bars = ((chunks[2].width.saturating_sub(4)) / 9).max(1) as usize;
    let cold_pts: Vec<_> = view
        .prefill_points
        .iter()
        .filter(|p| p.ok && p.verified_cold)
        .collect();
    let plot_slice: Vec<_> = if !cold_pts.is_empty() {
        let start = cold_pts.len().saturating_sub(max_bars);
        cold_pts[start..].to_vec()
    } else {
        let start = view.prefill_points.len().saturating_sub(max_bars);
        view.prefill_points[start..].iter().collect()
    };
    let bars: Vec<Bar> = plot_slice
        .iter()
        .map(|p| {
            Bar::default()
                .label(Line::from(p.label.chars().take(8).collect::<String>()))
                .value(p.prefill_tok_s.unwrap_or(0.0).round() as u64)
                .style(Style::default().fg(if p.verified_cold { CYAN } else { AMBER }))
        })
        .collect();
    let chart = BarChart::default()
        .block(panel_block("Verified Cold-Prefill Throughput (tok/s)"))
        .data(BarGroup::default().bars(&bars))
        .bar_width(8)
        .bar_gap(1)
        .value_style(Style::default().fg(GOLD));
    frame.render_widget(chart, chunks[2]);

    let mut deep_lines = Vec::new();
    let pc_opt = view.prefix_cache_check.as_ref().or_else(|| {
        view.last_report
            .as_ref()
            .and_then(|r| r.prefill.as_ref())
            .and_then(|p| p.prefix_cache_check.as_ref())
    });
    if let Some(pc) = pc_opt {
        deep_lines.push(kv_line(
            "Warm Prefix + Branch",
            &pc.detail,
            if pc.ok { GREEN } else { RED },
        ));
    }
    let deep_slice = if !view.deep_context_points.is_empty() {
        view.deep_context_points.as_slice()
    } else {
        view.last_report
            .as_ref()
            .and_then(|r| r.prefill.as_ref())
            .map(|p| p.deep_context_decode.as_slice())
            .unwrap_or(&[])
    };
    for d in deep_slice {
        deep_lines.push(Line::from(vec![
            Span::styled(
                format!(
                    "Deep @ {:>6} tok: ",
                    d.actual_prompt_tokens.unwrap_or(d.context_tokens_target as u64)
                ),
                Style::default().fg(GOLD),
            ),
            Span::styled(
                format!(
                    "decode {}  |  raw {} steps/s  |  MTP {}  |  ITL p95/max {}",
                    d.decode_tok_s.map(|v| format!("{v:.1} tok/s")).unwrap_or_else(|| "--".into()),
                    d.verify_steps_per_sec.map(|v| format!("{v:.1}")).unwrap_or_else(|| "--".into()),
                    d.mtp_acceptance_rate.map(|v| format!("{:.1}%", v * 100.0)).unwrap_or_else(|| "--".into()),
                    d.itl_stats.as_ref().map(|s| format!("{:.1}/{:.1}ms", s.p95, s.max)).unwrap_or_else(|| "--".into()),
                ),
                Style::default().fg(TEXT),
            ),
        ]));
    }
    if deep_lines.is_empty() {
        deep_lines.push(Line::from(Span::styled(
            "Warm-prefix cache & deep-context decode results stream here live during Prefill.",
            Style::default().fg(MUTED),
        )));
    }
    for e in view.errors.iter().rev().take(3) {
        deep_lines.push(Line::from(Span::styled(
            format!("ERROR: {e}"),
            Style::default().fg(RED),
        )));
    }
    frame.render_widget(
        Paragraph::new(deep_lines).block(panel_block("Warm Prefix Cache & Deep-Context Decode (Live)")),
        chunks[3],
    );
}

fn draw_decode(frame: &mut Frame, area: Rect, app: &AppState) {
    let view = app.current_view();
    let mut err_lines: Vec<Line> = view
        .errors
        .iter()
        .rev()
        .take(6)
        .map(|e| Line::from(Span::styled(e.clone(), Style::default().fg(RED))))
        .collect();
    if err_lines.is_empty() {
        err_lines = view
            .decode_cells
            .iter()
            .filter(|c| !c.error_samples.is_empty())
            .flat_map(|c| {
                c.error_samples.iter().map(move |e| {
                    Line::from(vec![
                        Span::styled(
                            format!("{} C{}: ", c.domain.label(), c.concurrency),
                            Style::default().fg(RED).add_modifier(Modifier::BOLD),
                        ),
                        Span::styled(e.clone(), Style::default().fg(TEXT)),
                    ])
                })
            })
            .collect();
    }

    let show_chart = !view.decode_cells.is_empty() && area.height >= 29;
    let (cockpit_area, table_area, chart_area, err_area) = match (show_chart, !err_lines.is_empty())
    {
        (false, false) => {
            let split = Layout::default()
                .direction(Direction::Vertical)
                .constraints([Constraint::Length(13), Constraint::Min(8)])
                .split(area);
            (split[0], split[1], None, None)
        }
        (true, false) => {
            let split = Layout::default()
                .direction(Direction::Vertical)
                .constraints([Constraint::Length(13), Constraint::Min(8), Constraint::Length(8)])
                .split(area);
            (split[0], split[1], Some(split[2]), None)
        }
        (false, true) => {
            let split = Layout::default()
                .direction(Direction::Vertical)
                .constraints([
                    Constraint::Length(13),
                    Constraint::Min(7),
                    Constraint::Length((err_lines.len() as u16 + 2).clamp(3, 7)),
                ])
                .split(area);
            (split[0], split[1], None, Some(split[2]))
        }
        (true, true) => {
            let split = Layout::default()
                .direction(Direction::Vertical)
                .constraints([
                    Constraint::Length(13),
                    Constraint::Min(6),
                    Constraint::Length(7),
                    Constraint::Length((err_lines.len() as u16 + 2).clamp(3, 6)),
                ])
                .split(area);
            (split[0], split[1], Some(split[2]), Some(split[3]))
        }
    };

    // Real-time Decode Cockpit (KPI cards + live think/content gauge + dual oscilloscope waveforms!)
    draw_live_cockpit(frame, cockpit_area, app, true);

    let agg_mode = app.run_config.agg_mode;
    let best_c1_idx = view
        .decode_cells
        .iter()
        .enumerate()
        .filter(|(_, c)| c.concurrency == 1)
        .max_by(|(_, a), (_, b)| a.agg_for_mode(agg_mode).total_cmp(&b.agg_for_mode(agg_mode)))
        .map(|(i, _)| i);
    let best_agg_idx = view
        .decode_cells
        .iter()
        .enumerate()
        .filter(|(_, c)| c.concurrency > 1)
        .max_by(|(_, a), (_, b)| a.agg_for_mode(agg_mode).total_cmp(&b.agg_for_mode(agg_mode)))
        .map(|(i, _)| i);

    let agg_col_hdr = match agg_mode {
        crate::cli::AggMode::Overlap => "AGG:OVL",
        crate::cli::AggMode::Sustained => "AGG:SUS",
    };
    let header = Row::new([
        "DOMAIN",
        "C",
        agg_col_hdr,
        "PER-REQ",
        "3s-PK",
        "ANS",
        "ANS 1s",
        "ANS%",
        "STEPS/s",
        "MTP%",
        "ITL p95/max",
        "TTFA",
        "OK",
    ])
    .style(Style::default().fg(GOLD).add_modifier(Modifier::BOLD));

    let rows: Vec<Row> = view
        .decode_cells
        .iter()
        .enumerate()
        .map(|(i, c)| {
            let is_crown = Some(i) == best_c1_idx || Some(i) == best_agg_idx;
            let domain_str = if is_crown {
                format!("★ {}", c.domain.label())
            } else {
                format!("  {}", c.domain.label())
            };
            let ans_pct_str = c
                .answer_share_pct
                .map(|p| format!("{p:.0}%"))
                .unwrap_or_else(|| "--".into());
            let ans_pct_col = match c.answer_share_pct {
                Some(p) if p < 5.0 => RED,
                Some(p) if p < 40.0 => AMBER,
                _ => GREEN,
            };
            let mtp_col = match c.mtp_acceptance_rate {
                Some(v) if v >= 0.55 => GREEN,
                Some(v) if v >= 0.35 => GOLD,
                Some(_) => AMBER,
                None => MUTED,
            };
            let itl_col = if c.itl_ms.max >= 400.0 {
                RED
            } else if c.itl_ms.max >= 150.0 {
                AMBER
            } else if c.itl_ms.p95 < 50.0 {
                GREEN
            } else {
                TEXT
            };
            Row::new(vec![
                Cell::from(domain_str).style(if is_crown {
                    Style::default().fg(GOLD).add_modifier(Modifier::BOLD)
                } else {
                    Style::default().fg(TEXT)
                }),
                Cell::from(format!("C{}", c.concurrency)).style(Style::default().fg(PURPLE)),
                Cell::from(format!("{:.1}", c.agg_for_mode(agg_mode)))
                    .style(Style::default().fg(GREEN).add_modifier(Modifier::BOLD)),
                Cell::from(if c.request_decode_tok_s.count > 0 {
                    format!("{:.1}", c.request_decode_tok_s.mean)
                } else {
                    "--".into()
                })
                .style(Style::default().fg(TEXT)),
                Cell::from(
                    c.peak_3s_agg_tok_s
                        .map(|v| format!("{v:.1}"))
                        .unwrap_or_else(|| "--".into()),
                )
                .style(Style::default().fg(GOLD)),
                Cell::from(
                    c.answer_agg_for_mode(agg_mode)
                        .map(|v| format!("{v:.1}"))
                        .unwrap_or_else(|| "--".into()),
                )
                .style(Style::default().fg(CYAN).add_modifier(Modifier::BOLD)),
                Cell::from(
                    c.answer_peak_1s_agg_tok_s
                        .map(|v| format!("{v:.1}"))
                        .unwrap_or_else(|| "--".into()),
                )
                .style(Style::default().fg(GOLD).add_modifier(Modifier::BOLD)),
                Cell::from(ans_pct_str).style(Style::default().fg(ans_pct_col)),
                Cell::from(
                    c.verify_steps_per_sec
                        .map(|v| format!("{v:.1}"))
                        .unwrap_or_else(|| "--".into()),
                )
                .style(Style::default().fg(AMBER)),
                Cell::from(
                    c.mtp_acceptance_rate
                        .map(|v| format!("{:.0}%", v * 100.0))
                        .unwrap_or_else(|| "--".into()),
                )
                .style(Style::default().fg(mtp_col)),
                Cell::from(format!("{:.1}/{:.1}ms", c.itl_ms.p95, c.itl_ms.max))
                    .style(Style::default().fg(itl_col)),
                Cell::from(if c.ttfa_ms.count > 0 {
                    format!("{:.0}ms", c.ttfa_ms.p50)
                } else {
                    "none".into()
                })
                .style(Style::default().fg(if c.ttfa_ms.count > 0 { TEXT } else { RED })),
                Cell::from(format!("{}/{}", c.requests_ok, c.requests_ok + c.requests_failed))
                    .style(Style::default().fg(if c.requests_failed == 0 { GREEN } else { RED })),
            ])
            .style(Style::default().bg(if i % 2 == 1 { ROW_ALT } else { PANEL_BG }))
        })
        .collect();

    let title = format!(
        "Completed 4-Domain Decode Cells ({} cells | agg:{} ['a' toggle] | 'e' run | ↑/↓ scroll)",
        view.decode_cells.len(),
        agg_mode.short_label()
    );
    let mut state = table_scroll_state(view.decode_cells.len(), app.decode_scroll);
    let table = Table::new(
        rows,
        [
            Constraint::Length(11),
            Constraint::Length(4),
            Constraint::Length(7),
            Constraint::Length(7),
            Constraint::Length(7),
            Constraint::Length(7),
            Constraint::Length(7),
            Constraint::Length(5),
            Constraint::Length(7),
            Constraint::Length(5),
            Constraint::Length(13),
            Constraint::Length(7),
            Constraint::Length(5),
        ],
    )
    .header(header)
    .row_highlight_style(Style::default().bg(CARD_BG))
    .block(panel_block(&title));
    frame.render_stateful_widget(table, table_area, &mut state);

    if let Some(ca) = chart_area {
        let mut by_c: std::collections::BTreeMap<usize, (f64, &'static str)> =
            std::collections::BTreeMap::new();
        for c in &view.decode_cells {
            let val = c.agg_for_mode(agg_mode);
            by_c.entry(c.concurrency)
                .and_modify(|best| {
                    if val > best.0 {
                        *best = (val, c.domain.label());
                    }
                })
                .or_insert((val, c.domain.label()));
        }
        let peak_val = by_c.values().map(|(v, _)| *v).reduce(f64::max).unwrap_or(0.0);
        let bars: Vec<Bar> = by_c
            .iter()
            .map(|(conc, (val, dom))| {
                let is_pk = peak_val > 0.0 && (*val - peak_val).abs() < 0.05;
                let short_dom = match *dom {
                    "Business" => "Biz",
                    "Coding" => "Code",
                    other => other,
                };
                Bar::default()
                    .label(Line::from(format!("C{conc}·{short_dom}")))
                    .value(val.round() as u64)
                    .style(Style::default().fg(if is_pk { GOLD } else { GREEN }))
            })
            .collect();
        let chart = BarChart::default()
            .block(panel_block(&format!(
                "Decode Scaling Curve — Peak AGG:{} tok/s by Concurrency",
                agg_mode.short_label().to_uppercase()
            )))
            .data(BarGroup::default().bars(&bars))
            .bar_width(9)
            .bar_gap(2)
            .value_style(Style::default().fg(TEXT).add_modifier(Modifier::BOLD));
        frame.render_widget(chart, ca);
    }

    if let Some(ea) = err_area {
        frame.render_widget(
            Paragraph::new(err_lines)
                .wrap(Wrap { trim: true })
                .block(panel_block("Decode Error Details")),
            ea,
        );
    }
}

fn draw_mixed(frame: &mut Frame, area: Rect, app: &AppState) {
    let vert = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Length(13), Constraint::Min(8)])
        .split(area);

    draw_live_cockpit(frame, vert[0], app, true);

    let Some(ref m) = app.current_view().mixed_result else {
        let p = Paragraph::new(Span::styled(
            "No completed mixed multi-user run yet. Press 'm' to run Mixed Traffic or 'r' for all suites.",
            Style::default().fg(MUTED),
        ))
        .block(panel_block("Mixed Multi-User Traffic & Trace Replay"));
        frame.render_widget(p, vert[1]);
        return;
    };

    let cols = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Percentage(52), Constraint::Percentage(48)])
        .split(vert[1]);

    let mut summary = vec![
        kv_line(
            "Concurrency / Events",
            &format!("C{} | {} events ({:.1}s)", m.concurrency, m.trace_events_total, m.wall_s),
            GOLD,
        ),
        kv_line("Trace SHA-256", &m.trace_sha256[..m.trace_sha256.len().min(24)], CYAN),
        kv_line("Trace File", m.trace_path_used.as_deref().unwrap_or("(in-memory seeded)"), MUTED),
        kv_line(
            "Requests / Errors",
            &format!(
                "{} ok | {} fail | {} HTTP 429/5xx | {} bad SSE",
                m.requests_ok, m.requests_failed, m.http_429_5xx, m.malformed_sse_chunks
            ),
            if m.requests_failed == 0 { GREEN } else { RED },
        ),
        kv_line(
            "Throughput / Steps",
            &format!(
                "{:.1} agg ({} 1s-pk) tok/s | {} ({} pk) steps/s | MTP {}",
                m.aggregate_tok_s,
                m.peak_1s_agg_tok_s.map(|v| format!("{v:.1}")).unwrap_or_else(|| "--".into()),
                m.verify_steps_per_sec.map(|v| format!("{v:.1}")).unwrap_or_else(|| "--".into()),
                m.peak_1s_verify_steps_per_sec.map(|v| format!("{v:.1}")).unwrap_or_else(|| "--".into()),
                m.mtp_acceptance_rate.map(|v| format!("{:.1}%", v * 100.0)).unwrap_or_else(|| "--".into()),
            ),
            GREEN,
        ),
        kv_line(
            "Backpressure / KV",
            &format!(
                "peak active={} | peak pending={} | min free_pages={}",
                m.peak_active,
                m.peak_pending,
                m.min_free_pages.map(|v| v.to_string()).unwrap_or_else(|| "--".into())
            ),
            PURPLE,
        ),
        kv_line(
            "Soft Needles & Hygiene",
            &format!("needles {}/{} | hygiene flags: {}", m.needle_checks_passed, m.needle_checks_total, m.hygiene_issues),
            if m.hygiene_issues == 0 { GREEN } else { AMBER },
        ),
    ];
    for e in &m.error_samples {
        summary.push(kv_line("Error", e, RED));
    }
    frame.render_widget(
        Paragraph::new(summary).block(panel_block("Mixed Multi-User Run Summary")),
        cols[0],
    );

    let mut right_lines = vec![
        Line::from(Span::styled(
            "ITL Distribution (ms):",
            Style::default().fg(GOLD).add_modifier(Modifier::BOLD),
        )),
        Line::from(format!(
            "  min={:.1}  mean={:.1}  p50={:.1}  p75={:.1}  p95={:.1}  p99={:.1}  max={:.1}",
            m.itl_ms.min, m.itl_ms.mean, m.itl_ms.p50, m.itl_ms.p75, m.itl_ms.p95, m.itl_ms.p99, m.itl_ms.max
        )),
        Line::from(""),
        Line::from(Span::styled(
            "TTFT Distribution (ms):",
            Style::default().fg(GOLD).add_modifier(Modifier::BOLD),
        )),
        Line::from(format!(
            "  min={:.1}  mean={:.1}  p50={:.1}  p75={:.1}  p95={:.1}  p99={:.1}  max={:.1}",
            m.ttft_ms.min, m.ttft_ms.mean, m.ttft_ms.p50, m.ttft_ms.p75, m.ttft_ms.p95, m.ttft_ms.p99, m.ttft_ms.max
        )),
        Line::from(""),
        Line::from(Span::styled(
            "Max ITL Stall by Workload Kind:",
            Style::default().fg(AMBER).add_modifier(Modifier::BOLD),
        )),
    ];
    for (k, v) in &m.per_kind_itl_max_ms {
        right_lines.push(Line::from(format!("  {k:<16} max ITL = {v:.1} ms")));
    }

    frame.render_widget(
        Paragraph::new(right_lines)
            .style(Style::default().fg(TEXT))
            .block(panel_block("Inter-Token Latency & Stall Breakdown")),
        cols[1],
    );
}

fn draw_topology(frame: &mut Frame, area: Rect, app: &AppState) {
    let view = app.current_view();
    let topo = view
        .live_topology
        .as_ref()
        .or_else(|| app.selected_instance().map(|i| &i.topology));
    let active_gpus: Vec<_> = topo
        .map(|t| t.active_flare_gpus())
        .unwrap_or_default();

    let (table_area, meters_area, kv_area) = if !active_gpus.is_empty() && area.height >= 18 {
        let chunks = Layout::default()
            .direction(Direction::Vertical)
            .constraints([Constraint::Min(8), Constraint::Length(5), Constraint::Length(4)])
            .split(area);
        (chunks[0], Some(chunks[1]), chunks[2])
    } else {
        let chunks = Layout::default()
            .direction(Direction::Vertical)
            .constraints([Constraint::Min(10), Constraint::Length(5)])
            .split(area);
        (chunks[0], None, chunks[1])
    };

    let header = Row::new([
        "HOST", "GPU", "OWNER", "DEVICE", "REV", "UTIL", "MEM FREE/TOT", "TEMP", "SM CLK", "PWR", "LIMITER",
    ])
    .style(Style::default().fg(GOLD).add_modifier(Modifier::BOLD));

    let mut rows = Vec::new();
    let mut row_idx = 0usize;
    if let Some(t) = topo {
        for host in &t.hosts {
            if host.gpus.is_empty() {
                rows.push(
                    Row::new(vec![
                        Cell::from(host.host.clone()),
                        Cell::from("--"),
                        Cell::from(if host.reachable { "no GPUs" } else { "UNREACHABLE" })
                            .style(Style::default().fg(RED)),
                        Cell::from(host.error.clone().unwrap_or_default()),
                        Cell::from(""),
                        Cell::from(""),
                        Cell::from(""),
                        Cell::from(""),
                        Cell::from(""),
                        Cell::from(""),
                        Cell::from(""),
                    ])
                    .style(Style::default().bg(if row_idx % 2 == 1 { ROW_ALT } else { PANEL_BG })),
                );
                row_idx += 1;
                continue;
            }
            for g in &host.gpus {
                let owner = if g.used_by_flare {
                    match g.orbit_rank {
                        Some(r) => format!("FLARE r{r}"),
                        None => "FLARE".into(),
                    }
                } else {
                    "idle".into()
                };
                let mem_str = if g.memory_total_bytes > 0 {
                    format!(
                        "{:.1}/{:.1}G",
                        g.memory_free_bytes as f64 / 1073741824.0,
                        g.memory_total_bytes as f64 / 1073741824.0
                    )
                } else {
                    "--".into()
                };
                let thr = if g.throttle_reasons.is_empty() {
                    "none".into()
                } else {
                    g.throttle_reasons.join(",")
                };
                let thr_col = if g.throttle_reasons.is_empty() {
                    GREEN
                } else if g
                    .throttle_reasons
                    .iter()
                    .any(|r| r.contains("thermal") || r.contains("hw-"))
                {
                    RED
                } else {
                    AMBER
                };
                rows.push(
                    Row::new(vec![
                        Cell::from(g.host.clone()).style(Style::default().fg(TEXT)),
                        Cell::from(format!("gpu{}", g.index)),
                        Cell::from(owner).style(Style::default().fg(if g.used_by_flare {
                            GREEN
                        } else {
                            MUTED
                        })),
                        Cell::from(g.name.clone()).style(Style::default().fg(CYAN)),
                        Cell::from(g.revision.clone()).style(Style::default().fg(PURPLE)),
                        Cell::from(
                            g.utilization_pct
                                .map(|u| format!("{u}%"))
                                .unwrap_or_else(|| "--".into()),
                        ),
                        Cell::from(mem_str),
                        Cell::from(
                            g.temperature_c
                                .map(|t| format!("{t}C"))
                                .unwrap_or_else(|| "--".into()),
                        ),
                        Cell::from(
                            g.clock_mhz
                                .map(|c| format!("{c}MHz"))
                                .unwrap_or_else(|| "--".into()),
                        ),
                        Cell::from(
                            g.power_watts
                                .map(|w| format!("{w:.0}W"))
                                .unwrap_or_else(|| "--".into()),
                        ),
                        Cell::from(thr).style(Style::default().fg(thr_col)),
                    ])
                    .style(Style::default().bg(if row_idx % 2 == 1 { ROW_ALT } else { PANEL_BG })),
                );
                row_idx += 1;
            }
        }
    }

    let title = format!(
        "Multi-Host / Multi-GPU Hardware Observatory [mode: {}]",
        topo.map(|t| t.mode.as_str()).unwrap_or("none")
    );
    let table = Table::new(
        rows,
        [
            Constraint::Length(14),
            Constraint::Length(5),
            Constraint::Length(10),
            Constraint::Min(18),
            Constraint::Length(7),
            Constraint::Length(5),
            Constraint::Length(13),
            Constraint::Length(5),
            Constraint::Length(8),
            Constraint::Length(6),
            Constraint::Length(14),
        ],
    )
    .header(header)
    .block(panel_block(&title));
    frame.render_widget(table, table_area);

    if let Some(ma) = meters_area {
        let show_n = active_gpus.len().min(4);
        let pct_each = (100 / show_n.max(1)) as u16;
        let constraints: Vec<Constraint> = (0..show_n)
            .map(|_| Constraint::Percentage(pct_each))
            .collect();
        let cols = Layout::default()
            .direction(Direction::Horizontal)
            .constraints(constraints)
            .split(ma);
        for (i, g) in active_gpus.iter().take(show_n).enumerate() {
            let u = g.utilization_pct.unwrap_or(0);
            let mem_used_ratio = if g.memory_total_bytes > 0 {
                let used = g.memory_total_bytes.saturating_sub(g.memory_free_bytes);
                (used as f64 / g.memory_total_bytes as f64).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let mem_pct = (mem_used_ratio * 100.0).round() as u32;
            let pwr_str = g
                .power_watts
                .map(|w| format!("{w:.0}W"))
                .unwrap_or_else(|| "--W".into());
            let tmp_str = g
                .temperature_c
                .map(|t| format!("{t}°C"))
                .unwrap_or_else(|| "--°C".into());
            let clk_str = g
                .clock_mhz
                .map(|c| format!("{c}MHz"))
                .unwrap_or_else(|| "--MHz".into());
            let card = Paragraph::new(vec![
                Line::from(vec![
                    Span::styled("GPU ", Style::default().fg(MUTED)),
                    Span::styled(inline_meter(u as f64 / 100.0, 8), Style::default().fg(GREEN)),
                    Span::styled(
                        format!(" {u:>3}%  {tmp_str}  {pwr_str}"),
                        Style::default().fg(TEXT).add_modifier(Modifier::BOLD),
                    ),
                ]),
                Line::from(vec![
                    Span::styled("MEM ", Style::default().fg(MUTED)),
                    Span::styled(inline_meter(mem_used_ratio, 8), Style::default().fg(CYAN)),
                    Span::styled(format!(" {mem_pct:>3}%  {clk_str}"), Style::default().fg(CYAN)),
                ]),
            ])
            .block(kpi_block(
                &format!("◈ {}:gpu{} ({})", g.host, g.index, g.revision),
                u > 5,
            ));
            frame.render_widget(card, cols[i]);
        }
    }

    let metrics: Option<&HeliosMetrics> = view
        .live_metrics
        .as_ref()
        .or_else(|| app.selected_instance().and_then(|i| i.initial_metrics.as_ref()));
    let (ratio, label) = if let Some(m) = metrics
        && m.total_pages > 0
        && m.page_tokens == 0
    {
        let used = m.total_pages.saturating_sub(m.free_pages);
        let pct = (used as f64 / m.total_pages as f64).clamp(0.0, 1.0);
        (
            pct,
            format!(
                "KV Usage: {:.1}% | active={} pending={}",
                pct * 100.0,
                m.active,
                m.pending
            ),
        )
    } else if let Some(m) = metrics
        && m.total_pages > 0
    {
        let used = m.total_pages.saturating_sub(m.free_pages);
        let pct = (used as f64 / m.total_pages as f64).clamp(0.0, 1.0);
        (
            pct,
            format!(
                "KV Pool: {used}/{} pages used ({} cached, {} free, {} tok/page) | active={} pending={}",
                m.total_pages, m.cached_pages, m.free_pages, m.page_tokens, m.active, m.pending
            ),
        )
    } else {
        (0.0, "KV Pool telemetry unavailable".into())
    };
    let gauge = Gauge::default()
        .block(panel_block("Engine KV Cache & Scheduler"))
        .gauge_style(Style::default().fg(CYAN).bg(BG))
        .ratio(ratio)
        .label(label);
    frame.render_widget(gauge, kv_area);
}

fn draw_compare(frame: &mut Frame, area: Rect, app: &AppState) {
    let (Some(base), Some(cand)) = (&app.baseline_report, &app.current_view().last_report) else {
        let msg = if app.baseline_report.is_none() {
            "Launch with `astrolabe tui --baseline old.json` (or run `astrolabe compare a.json b.json`) to view live A/B deltas."
        } else {
            "Baseline loaded. Run tests ('r') to compare live candidate results against baseline."
        };
        frame.render_widget(
            Paragraph::new(Span::styled(msg, Style::default().fg(MUTED)))
                .block(panel_block("A/B Comparison")),
            area,
        );
        return;
    };

    let comp: ComparisonReport = compare_reports(base, cand);
    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length((comp.warnings.len() as u16 + 2).clamp(3, 7)),
            Constraint::Min(8),
        ])
        .split(area);

    let warn_lines: Vec<Line> = if comp.warnings.is_empty() {
        vec![Line::from(Span::styled(
            "✓ Parity verified: same seed, profile, model, and zero throttling.",
            Style::default().fg(GREEN),
        ))]
    } else {
        comp.warnings
            .iter()
            .map(|w| Line::from(Span::styled(format!("! {w}"), Style::default().fg(AMBER))))
            .collect()
    };
    frame.render_widget(
        Paragraph::new(warn_lines).block(panel_block("Methodology Parity Checks")),
        chunks[0],
    );

    let header = Row::new(["SUITE", "METRIC", "BASELINE", "CANDIDATE", "DELTA"])
        .style(Style::default().fg(GOLD).add_modifier(Modifier::BOLD));
    let rows: Vec<Row> = comp
        .diffs
        .iter()
        .map(|d| {
            let col = if (d.higher_is_better && d.delta_pct > 2.0)
                || (!d.higher_is_better && d.delta_pct < -2.0)
            {
                GREEN
            } else if (d.higher_is_better && d.delta_pct < -2.0)
                || (!d.higher_is_better && d.delta_pct > 2.0)
            {
                RED
            } else {
                MUTED
            };
            Row::new(vec![
                Cell::from(d.group.clone()),
                Cell::from(d.label.clone()).style(Style::default().fg(TEXT)),
                Cell::from(format!("{:.2} {}", d.baseline, d.unit)),
                Cell::from(format!("{:.2} {}", d.candidate, d.unit)),
                Cell::from(format!("{:+.1}%", d.delta_pct))
                    .style(Style::default().fg(col).add_modifier(Modifier::BOLD)),
            ])
        })
        .collect();
    let table = Table::new(
        rows,
        [
            Constraint::Length(10),
            Constraint::Length(26),
            Constraint::Length(16),
            Constraint::Length(16),
            Constraint::Length(12),
        ],
    )
    .header(header)
    .block(panel_block("Baseline vs Candidate Deltas"));
    frame.render_widget(table, chunks[1]);
}

fn draw_tetris(frame: &mut Frame, area: Rect, app: &AppState) {
    let vert = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Length(13), Constraint::Min(10)])
        .split(area);

    draw_live_cockpit(frame, vert[0], app, true);

    let Some(ref t) = app.current_view().tetris_result else {
        let p = Paragraph::new(vec![
            Line::from(""),
            Line::from(Span::styled(
                "  Unbounded One-Shot Coding Challenge: Recreate Tetris with stunning visuals & Web Audio music.",
                Style::default().fg(GOLD).add_modifier(Modifier::BOLD),
            )),
            Line::from(""),
            Line::from(Span::styled(
                "  • No max_tokens ceiling & no automatic thinking cap — lets the model run to natural EOS.",
                Style::default().fg(TEXT),
            )),
            Line::from(Span::styled(
                "  • Auto-extracts and saves the playable HTML5 game so you can press 'o' to launch it in your browser!",
                Style::default().fg(CYAN),
            )),
            Line::from(""),
            Line::from(Span::styled(
                "  Press 'g' to start the Tetris benchmark on the currently selected Flare server.",
                Style::default().fg(GREEN).add_modifier(Modifier::BOLD),
            )),
        ])
        .block(panel_block("Tetris — Unbounded Visuals & Web Audio Benchmark"));
        frame.render_widget(p, vert[1]);
        return;
    };

    let cols = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Percentage(50), Constraint::Percentage(50)])
        .split(vert[1]);

    let finish_str = t.finish_reason.as_deref().unwrap_or("--");
    let finish_col = if finish_str == "stop" { GREEN } else { AMBER };
    let left_lines = vec![
        kv_line(
            "Status / Finish",
            &format!(
                "{} | finish={finish_str} | {:.1}s wall",
                if t.ok { "OK" } else { "FAIL" },
                t.wall_s
            ),
            if t.ok { finish_col } else { RED },
        ),
        kv_line(
            "Tokens Generated",
            &format!(
                "{} tok (think: {} · code: {}, {})",
                t.completion_tokens,
                t.reasoning_chunks,
                t.answer_chunks,
                t.answer_share_pct
                    .map(|p| format!("{p:.0}% code"))
                    .unwrap_or_else(|| "--".into()),
            ),
            GOLD,
        ),
        kv_line(
            "Decode Throughput",
            &format!(
                "{} tok/s | 1s-pk {} | 3s-pk {}",
                t.decode_tok_s
                    .map(|v| format!("{v:.1}"))
                    .unwrap_or_else(|| "--".into()),
                t.peak_1s_tok_s
                    .map(|v| format!("{v:.1}"))
                    .unwrap_or_else(|| "--".into()),
                t.peak_3s_tok_s
                    .map(|v| format!("{v:.1}"))
                    .unwrap_or_else(|| "--".into()),
            ),
            GREEN,
        ),
        kv_line(
            "Content-Only Rate",
            &format!(
                "{} tok/s (1s-pk {})",
                t.answer_decode_tok_s
                    .map(|v| format!("{v:.1}"))
                    .unwrap_or_else(|| "--".into()),
                t.answer_peak_1s_tok_s
                    .map(|v| format!("{v:.1}"))
                    .unwrap_or_else(|| "--".into()),
            ),
            CYAN,
        ),
        kv_line(
            "Raw Forward Cadence",
            &format!(
                "{} steps/s (pk {}) | MTP {} | {} tok/stp",
                t.verify_steps_per_sec
                    .map(|v| format!("{v:.1}"))
                    .unwrap_or_else(|| "--".into()),
                t.peak_1s_verify_steps_per_sec
                    .map(|v| format!("{v:.1}"))
                    .unwrap_or_else(|| "--".into()),
                t.mtp_acceptance_rate
                    .map(|v| format!("{:.1}%", v * 100.0))
                    .unwrap_or_else(|| "--".into()),
                t.tokens_per_verify_step
                    .map(|v| format!("{v:.2}"))
                    .unwrap_or_else(|| "--".into()),
            ),
            AMBER,
        ),
        kv_line(
            "Weight Bandwidth",
            &t.effective_weight_bandwidth_gb_s
                .map(|bw| format!("{bw:.1} GB/s"))
                .unwrap_or_else(|| "--".into()),
            PURPLE,
        ),
        kv_line(
            "TTFT / TTFA",
            &format!(
                "{} / {}",
                t.ttft_ms
                    .map(|v| format!("{v:.0} ms"))
                    .unwrap_or_else(|| "--".into()),
                t.ttfa_ms
                    .map(|v| format!("{v:.0} ms"))
                    .unwrap_or_else(|| "--".into()),
            ),
            TEXT,
        ),
        kv_line(
            "ITL (p50/p95/p99/max)",
            &format!(
                "{:.1} / {:.1} / {:.1} / {:.1} ms",
                t.itl_ms.p50, t.itl_ms.p95, t.itl_ms.p99, t.itl_ms.max
            ),
            if t.itl_ms.max >= 400.0 { AMBER } else { TEXT },
        ),
    ];
    frame.render_widget(
        Paragraph::new(left_lines).block(panel_block("Tetris Generation Telemetry (Unbounded)")),
        cols[0],
    );

    let check_badge = |ok: bool, label: &str| {
        Span::styled(
            format!(" {} {label}  ", if ok { "✓" } else { "✗" }),
            Style::default()
                .fg(if ok { GREEN } else { RED })
                .add_modifier(Modifier::BOLD),
        )
    };
    let mut right_lines = vec![
        Line::from(vec![
            check_badge(t.has_html_doc, "HTML5 Doc"),
            check_badge(t.has_canvas_or_svg, "Canvas/SVG"),
            check_badge(t.has_web_audio, "Web Audio"),
            check_badge(t.has_game_loop, "Game Loop"),
            check_badge(t.hygiene_clean, "Hygiene"),
        ]),
        Line::from(""),
        kv_line(
            "HTML Size",
            &format!("{:.1} KB ({} bytes)", t.html_bytes as f64 / 1024.0, t.html_bytes),
            CYAN,
        ),
        kv_line(
            "Saved Game File",
            t.saved_html_path
                .as_deref()
                .unwrap_or("(no complete HTML document extracted)"),
            if t.saved_html_path.is_some() { GREEN } else { AMBER },
        ),
    ];
    if t.saved_html_path.is_some() {
        right_lines.push(Line::from(Span::styled(
            "  ▶ Press 'o' to launch this Tetris game straight in your browser!",
            Style::default().fg(GOLD).add_modifier(Modifier::BOLD),
        )));
    }
    if let Some(ref err) = t.error {
        right_lines.push(kv_line("Error", err, RED));
    }
    if !t.preview_lines.is_empty() {
        right_lines.push(Line::from(""));
        right_lines.push(Line::from(Span::styled(
            "Extracted HTML Preview:",
            Style::default().fg(MUTED).add_modifier(Modifier::BOLD),
        )));
        for line in t.preview_lines.iter().take(6) {
            right_lines.push(Line::from(Span::styled(
                format!("  {line}"),
                Style::default().fg(MUTED),
            )));
        }
    }
    frame.render_widget(
        Paragraph::new(right_lines)
            .wrap(Wrap { trim: false })
            .block(panel_block("Playable Artifact & Quality Checks")),
        cols[1],
    );
}

fn draw_evals(frame: &mut Frame, area: Rect, app: &AppState) {
    let view = app.current_view();
    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(8), // Live cockpit
            Constraint::Min(10),   // Main eval results + tool-eval
        ])
        .split(area);

    draw_live_cockpit(frame, chunks[0], app, false);

    let has_speed_bench = view.speed_bench_result.is_some()
        || !view.speed_bench_qual.is_empty()
        || !view.speed_bench_tp.is_empty();

    if view.eval_results.is_empty() && view.tool_eval_result.is_none() && !has_speed_bench {
        let lines = vec![
            Line::from(""),
            Line::from(Span::styled(
                "No opt-in eval or SPEED-Bench profiles run on this server yet.",
                Style::default().fg(GOLD).add_modifier(Modifier::BOLD),
            )),
            Line::from(""),
            Line::from(vec![
                Span::styled("Press ", Style::default().fg(MUTED)),
                Span::styled("v", Style::default().fg(CYAN).add_modifier(Modifier::BOLD)),
                Span::styled(
                    " to open the Eval Launcher (Hotel · Estonia · LAVD · Needle · Tool-Eval · NVIDIA SPEED-Bench).",
                    Style::default().fg(TEXT),
                ),
            ]),
            Line::from(""),
            Line::from(Span::styled(
                "CLI examples:",
                Style::default().fg(MUTED).add_modifier(Modifier::BOLD),
            )),
            Line::from(Span::styled(
                "  astrolabe run --suites hotel,lavd --eval-runs 10",
                Style::default().fg(CYAN),
            )),
            Line::from(Span::styled(
                "  astrolabe run --suites estonia,needle-checksum",
                Style::default().fg(CYAN),
            )),
            Line::from(Span::styled(
                "  astrolabe run --suites tool-eval --tool-eval-parallel 4",
                Style::default().fg(CYAN),
            )),
            Line::from(Span::styled(
                "  astrolabe run --suites speed-bench --speed-bench-per-category 5",
                Style::default().fg(CYAN),
            )),
            Line::from(Span::styled(
                "  astrolabe run --suites speed-bench-throughput --speed-bench-isls 1k,8k,32k",
                Style::default().fg(CYAN),
            )),
        ];
        frame.render_widget(
            Paragraph::new(lines)
                .wrap(Wrap { trim: false })
                .block(panel_block("Opt-In Evals & NVIDIA SPEED-Bench")),
            chunks[1],
        );
        return;
    }

    let section_count = usize::from(!view.eval_results.is_empty())
        + usize::from(view.tool_eval_result.is_some())
        + usize::from(has_speed_bench);
    let constraints: Vec<Constraint> = match section_count {
        1 => vec![Constraint::Percentage(100)],
        2 => vec![Constraint::Percentage(50), Constraint::Percentage(50)],
        _ => vec![
            Constraint::Percentage(34),
            Constraint::Percentage(33),
            Constraint::Percentage(33),
        ],
    };
    let body = Layout::default()
        .direction(Direction::Vertical)
        .constraints(constraints)
        .split(chunks[1]);

    let mut next_slot = 0usize;

    if !view.eval_results.is_empty() {
        let slot = body[next_slot];
        next_slot += 1;
        let eval_cols = Layout::default()
            .direction(Direction::Horizontal)
            .constraints([Constraint::Percentage(62), Constraint::Percentage(38)])
            .split(slot);

        let header = Row::new([
            "Profile", "Pass", "95% CI", "C", "Tok p50/p95", "Agg t/s", "Breakdown",
        ])
        .style(Style::default().fg(GOLD).add_modifier(Modifier::BOLD));

        let rows: Vec<Row> = view
            .eval_results
            .iter()
            .enumerate()
            .map(|(i, e)| {
                let ci = e
                    .wilson_ci_95
                    .map(|(lo, hi)| format!("{lo:.0}–{hi:.0}%"))
                    .unwrap_or_else(|| "--".into());
                let breakdown = e
                    .label_counts
                    .iter()
                    .map(|(k, v)| format!("{k}:{v}"))
                    .collect::<Vec<_>>()
                    .join(" ");
                let pass_col = if e.pass_rate_pct >= 90.0 {
                    GREEN
                } else if e.pass_rate_pct >= 60.0 {
                    AMBER
                } else {
                    RED
                };
                Row::new(vec![
                    Cell::from(e.profile_id.clone()).style(Style::default().fg(CYAN)),
                    Cell::from(format!(
                        "{}/{} ({:.1}%)",
                        e.correct_count, e.completed_runs, e.pass_rate_pct
                    ))
                    .style(Style::default().fg(pass_col).add_modifier(Modifier::BOLD)),
                    Cell::from(ci).style(Style::default().fg(MUTED)),
                    Cell::from(format!("C{}", e.concurrency)),
                    Cell::from(format!(
                        "{:.0}/{:.0}",
                        e.completion_tokens.p50, e.completion_tokens.p95
                    )),
                    Cell::from(format!("{:.1}", e.aggregate_tok_s)).style(Style::default().fg(GOLD)),
                    Cell::from(breakdown).style(Style::default().fg(TEXT)),
                ])
                .style(Style::default().bg(if i % 2 == 1 { ROW_ALT } else { PANEL_BG }))
            })
            .collect();

        let tbl = Table::new(
            rows,
            [
                Constraint::Length(16),
                Constraint::Length(15),
                Constraint::Length(10),
                Constraint::Length(4),
                Constraint::Length(12),
                Constraint::Length(8),
                Constraint::Min(14),
            ],
        )
        .header(header)
        .block(panel_block("Consistency & Reasoning Profiles [v:Launch]"));
        frame.render_widget(tbl, eval_cols[0]);

        // Right pane: sample outcomes from most recent eval profile
        let mut sample_lines = Vec::new();
        if let Some(last) = view.eval_results.last() {
            sample_lines.push(Line::from(vec![
                Span::styled(
                    format!("{} ", last.label),
                    Style::default().fg(GOLD).add_modifier(Modifier::BOLD),
                ),
                Span::styled(
                    format!("(expected: {})", last.expected_summary),
                    Style::default().fg(MUTED),
                ),
            ]));
            for s in last.sample_runs.iter().take(12) {
                let col = if s.correct { GREEN } else { AMBER };
                sample_lines.push(Line::from(vec![
                    Span::styled(format!("#{:<3} ", s.run_index), Style::default().fg(MUTED)),
                    Span::styled(
                        format!("{:<10} ", s.score_label.to_uppercase()),
                        Style::default().fg(col).add_modifier(Modifier::BOLD),
                    ),
                    Span::styled(
                        format!("{} ", truncate_str(&s.parsed_answer, 20)),
                        Style::default().fg(TEXT),
                    ),
                    Span::styled(
                        format!("({}t)", s.completion_tokens),
                        Style::default().fg(MUTED),
                    ),
                ]));
            }
        }
        frame.render_widget(
            Paragraph::new(sample_lines)
                .wrap(Wrap { trim: true })
                .block(panel_block("Recent Eval Samples")),
            eval_cols[1],
        );
    }

    if let Some(ref te) = view.tool_eval_result {
        let slot = body[next_slot.min(body.len() - 1)];
        let te_cols = Layout::default()
            .direction(Direction::Horizontal)
            .constraints([Constraint::Percentage(42), Constraint::Percentage(58)])
            .split(slot);

        let mut summary_lines = Vec::new();
        if te.ok {
            let sc = te
                .final_score
                .map(|v| format!("{v:.0}/100"))
                .unwrap_or_else(|| "--".into());
            summary_lines.push(kv_line(
                "Final Score",
                &format!("{sc} {}", te.rating.as_deref().unwrap_or("")),
                GOLD,
            ));
            summary_lines.push(kv_line(
                "Scenarios",
                &format!(
                    "{}/{} pass · {} partial · {} fail",
                    te.pass_count, te.graded_count, te.partial_count, te.fail_count
                ),
                GREEN,
            ));
            summary_lines.push(kv_line(
                "Deploy / Resp",
                &format!(
                    "{} / {}  (safety warnings: {})",
                    te.deployability
                        .map(|v| format!("{v:.0}"))
                        .unwrap_or_else(|| "--".into()),
                    te.responsiveness
                        .map(|v| format!("{v:.0}"))
                        .unwrap_or_else(|| "--".into()),
                    te.safety_warnings.len()
                ),
                if te.safety_warnings.is_empty() {
                    CYAN
                } else {
                    AMBER
                },
            ));
            summary_lines.push(kv_line(
                "Duration / Parallel",
                &format!(
                    "{:.1}s · parallel={} · hardmode={}",
                    te.wall_s, te.parallel, te.hardmode
                ),
                TEXT,
            ));
            if let Some(ref dir) = te.artifacts_dir {
                summary_lines.push(kv_line("Artifacts", dir, MUTED));
            }
            for w in te.safety_warnings.iter().take(4) {
                summary_lines.push(Line::from(Span::styled(
                    format!("⚠ {}", truncate_str(w, 60)),
                    Style::default().fg(AMBER),
                )));
            }
        } else {
            summary_lines.push(kv_line("Status", &te.status, RED));
            summary_lines.push(Line::from(Span::styled(
                te.error.as_deref().unwrap_or("tool-eval-bench failed"),
                Style::default().fg(RED),
            )));
        }
        frame.render_widget(
            Paragraph::new(summary_lines)
                .wrap(Wrap { trim: true })
                .block(panel_block("Tool-Eval-Bench Scorecard")),
            te_cols[0],
        );

        let cat_header = Row::new(["Cat", "Category", "Pts", "Score", "P/Pt/F"])
            .style(Style::default().fg(GOLD).add_modifier(Modifier::BOLD));
        let cat_rows: Vec<Row> = te
            .categories
            .iter()
            .enumerate()
            .map(|(i, c)| {
                let col = if c.percent >= 90.0 {
                    GREEN
                } else if c.percent >= 70.0 {
                    AMBER
                } else {
                    RED
                };
                Row::new(vec![
                    Cell::from(c.category.clone()).style(Style::default().fg(CYAN)),
                    Cell::from(c.label.clone()).style(Style::default().fg(TEXT)),
                    Cell::from(format!("{}/{}", c.earned, c.max)),
                    Cell::from(format!("{:.0}%", c.percent)).style(Style::default().fg(col)),
                    Cell::from(format!("{}/{}/{}", c.pass_count, c.partial_count, c.fail_count))
                        .style(Style::default().fg(MUTED)),
                ])
                .style(Style::default().bg(if i % 2 == 1 { ROW_ALT } else { PANEL_BG }))
            })
            .collect();
        let cat_tbl = Table::new(
            cat_rows,
            [
                Constraint::Length(4),
                Constraint::Min(18),
                Constraint::Length(7),
                Constraint::Length(6),
                Constraint::Length(8),
            ],
        )
        .header(cat_header)
        .block(panel_block("Tool-Eval Categories"));
        frame.render_widget(cat_tbl, te_cols[1]);
        next_slot += 1;
    }

    if has_speed_bench {
        let slot = body[next_slot.min(body.len() - 1)];
        let qual: &[crate::models::SpeedBenchCategoryCell] = view
            .speed_bench_result
            .as_ref()
            .map(|r| r.qualitative.as_slice())
            .filter(|s| !s.is_empty())
            .unwrap_or(&view.speed_bench_qual);
        let tp: &[crate::models::SpeedBenchThroughputCell] = view
            .speed_bench_result
            .as_ref()
            .map(|r| r.throughput.as_slice())
            .filter(|s| !s.is_empty())
            .unwrap_or(&view.speed_bench_tp);

        let sb_cols = if !qual.is_empty() && !tp.is_empty() {
            Layout::default()
                .direction(Direction::Horizontal)
                .constraints([Constraint::Percentage(50), Constraint::Percentage(50)])
                .split(slot)
        } else {
            Layout::default()
                .direction(Direction::Horizontal)
                .constraints([Constraint::Percentage(100)])
                .split(slot)
        };

        let mut sb_col_idx = 0usize;
        if !qual.is_empty() {
            let macro_hdr = view
                .speed_bench_result
                .as_ref()
                .and_then(|r| r.macro_acceptance_len)
                .map(|t| format!(" [macro τ={t:.2}]"))
                .unwrap_or_default();
            let header = Row::new(["Domain", "Ok", "τ", "MTP", "Dec/req", "Steps/s", "ITL p95"])
                .style(Style::default().fg(GOLD).add_modifier(Modifier::BOLD));
            let rows: Vec<Row> = qual
                .iter()
                .enumerate()
                .map(|(i, c)| {
                    Row::new(vec![
                        Cell::from(c.category.clone()).style(Style::default().fg(CYAN)),
                        Cell::from(format!("{}/{}", c.prompts_ok, c.prompts_total)),
                        Cell::from(
                            c.mean_acceptance_len
                                .map(|v| format!("{v:.2}"))
                                .unwrap_or_else(|| "--".into()),
                        )
                        .style(Style::default().fg(GOLD).add_modifier(Modifier::BOLD)),
                        Cell::from(
                            c.mtp_acceptance_rate
                                .map(|v| format!("{:.0}%", v * 100.0))
                                .unwrap_or_else(|| "--".into()),
                        )
                        .style(Style::default().fg(GREEN)),
                        Cell::from(format!("{:.1}", c.request_decode_tok_s.mean)),
                        Cell::from(
                            c.verify_steps_per_sec
                                .map(|v| format!("{v:.1}"))
                                .unwrap_or_else(|| "--".into()),
                        ),
                        Cell::from(format!("{:.1}ms", c.itl_ms.p95))
                            .style(Style::default().fg(MUTED)),
                    ])
                    .style(Style::default().bg(if i % 2 == 1 { ROW_ALT } else { PANEL_BG }))
                })
                .collect();
            let tbl = Table::new(
                rows,
                [
                    Constraint::Min(13),
                    Constraint::Length(7),
                    Constraint::Length(6),
                    Constraint::Length(6),
                    Constraint::Length(8),
                    Constraint::Length(8),
                    Constraint::Length(9),
                ],
            )
            .header(header)
            .block(panel_block(&format!(
                "NVIDIA SPEED-Bench Qualitative{macro_hdr}"
            )));
            frame.render_widget(tbl, sb_cols[sb_col_idx]);
            sb_col_idx += 1;
        }

        if !tp.is_empty() {
            let agg_mode = app.run_config.agg_mode;
            let header = Row::new([
                "ISL", "Entropy", "C", "Agg", "/Req", "τ", "MTP", "Steps/s", "ITL p95",
            ])
            .style(Style::default().fg(GOLD).add_modifier(Modifier::BOLD));
            let rows: Vec<Row> = tp
                .iter()
                .enumerate()
                .map(|(i, c)| {
                    Row::new(vec![
                        Cell::from(c.isl_label.to_uppercase()).style(Style::default().fg(CYAN)),
                        Cell::from(c.entropy_tier.clone()).style(Style::default().fg(TEXT)),
                        Cell::from(format!("C{}", c.concurrency)),
                        Cell::from(format!("{:.1}", c.agg_for_mode(agg_mode)))
                            .style(Style::default().fg(GOLD).add_modifier(Modifier::BOLD)),
                        Cell::from(format!("{:.1}", c.request_decode_tok_s.mean)),
                        Cell::from(
                            c.mean_acceptance_len
                                .map(|v| format!("{v:.2}"))
                                .unwrap_or_else(|| "--".into()),
                        )
                        .style(Style::default().fg(GREEN)),
                        Cell::from(
                            c.mtp_acceptance_rate
                                .map(|v| format!("{:.0}%", v * 100.0))
                                .unwrap_or_else(|| "--".into()),
                        ),
                        Cell::from(
                            c.verify_steps_per_sec
                                .map(|v| format!("{v:.1}"))
                                .unwrap_or_else(|| "--".into()),
                        ),
                        Cell::from(format!("{:.1}ms", c.itl_ms.p95))
                            .style(Style::default().fg(MUTED)),
                    ])
                    .style(Style::default().bg(if i % 2 == 1 { ROW_ALT } else { PANEL_BG }))
                })
                .collect();
            let tbl = Table::new(
                rows,
                [
                    Constraint::Length(5),
                    Constraint::Min(11),
                    Constraint::Length(4),
                    Constraint::Length(7),
                    Constraint::Length(7),
                    Constraint::Length(6),
                    Constraint::Length(6),
                    Constraint::Length(8),
                    Constraint::Length(9),
                ],
            )
            .header(header)
            .block(panel_block("NVIDIA SPEED-Bench Throughput"));
            frame.render_widget(tbl, sb_cols[sb_col_idx.min(sb_cols.len() - 1)]);
        } else if qual.is_empty()
            && let Some(ref sb) = view.speed_bench_result
        {
            let msg = sb
                .error
                .as_deref()
                .unwrap_or("SPEED-Bench completed with no cells.");
            frame.render_widget(
                Paragraph::new(Line::from(Span::styled(msg, Style::default().fg(RED))))
                    .wrap(Wrap { trim: true })
                    .block(panel_block("NVIDIA SPEED-Bench")),
                sb_cols[0],
            );
        }
    }
}

fn draw_footer(frame: &mut Frame, area: Rect, app: &AppState) {
    let has_tetris_html = app
        .current_view()
        .tetris_result
        .as_ref()
        .is_some_and(|t| t.saved_html_path.is_some());
    let mut spans = vec![
        key_hint("1-9/←→", "Tab"),
        key_hint("[/]", "Srv"),
        key_hint("+", "Add"),
        key_hint("r", "Run"),
        key_hint("s/p/e/m/g", "Suite"),
        key_hint("v", "Evals"),
        key_hint("k", "Prof"),
        key_hint("t", "Think"),
        key_hint("a", match app.run_config.agg_mode {
            crate::cli::AggMode::Overlap => "Agg:ovl",
            crate::cli::AggMode::Sustained => "Agg:sus",
        }),
        key_hint("d", "Scan"),
        key_hint("u", "Upd"),
        key_hint("y", "Discord"),
        key_hint("w", "Save"),
    ];
    if has_tetris_html {
        spans.push(key_hint("o", "Play"));
    }
    spans.push(key_hint("c", if app.any_running() { "Stop" } else { "Idle" }));
    spans.push(key_hint("q", "Quit"));
    let keys = Line::from(spans);
    let block = Block::default()
        .borders(Borders::TOP)
        .border_style(Style::default().fg(BORDER))
        .style(Style::default().bg(PANEL_BG));
    frame.render_widget(Paragraph::new(keys).block(block), area);
}

fn table_scroll_state(len: usize, manual: Option<usize>) -> TableState {
    let mut st = TableState::default();
    if len > 0 {
        let idx = manual.map(|m| m.min(len - 1)).unwrap_or(len - 1);
        st.select(Some(idx));
    }
    st
}

fn truncate_str(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        s.to_string()
    } else if max_chars > 1 {
        let mut out: String = s.chars().take(max_chars - 1).collect();
        out.push('…');
        out
    } else {
        s.chars().take(max_chars).collect()
    }
}

fn panel_block(title: &str) -> Block<'static> {
    Block::default()
        .title(Span::styled(
            format!(" {title} "),
            Style::default().fg(GOLD).add_modifier(Modifier::BOLD),
        ))
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(BORDER))
        .style(Style::default().bg(PANEL_BG))
}

fn kpi_block(title: &str, active: bool) -> Block<'static> {
    Block::default()
        .title(Span::styled(
            format!(" {title} "),
            Style::default()
                .fg(if active { GOLD } else { MUTED })
                .add_modifier(Modifier::BOLD),
        ))
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(if active { ACTIVE_BORDER } else { BORDER }))
        .style(Style::default().bg(CARD_BG))
}

fn kv_line(k: &str, v: &str, color: Color) -> Line<'static> {
    Line::from(vec![
        Span::styled(format!("{k:<22} "), Style::default().fg(MUTED)),
        Span::styled(v.to_string(), Style::default().fg(color)),
    ])
}

fn key_hint<'a>(key: &'a str, desc: &'a str) -> Span<'a> {
    Span::styled(format!(" [{key}]{desc}"), Style::default().fg(TEXT))
}

#[cfg(test)]
mod screenshot_gen {
    use super::*;
    use crate::cli::{AggMode, Profile, RunConfig, SuiteKind};
    use crate::models::{
        ApiProtocol, ClusterTopology, DecodeCellResult, DecodeDomain, DeepContextDecodePoint,
        DiscoveredInstance, GpuTelemetry, HeliosMetrics, HostTopology, LiveSnapshot,
        MdnsAdvertisement, ModelInfo, PrefillPointResult, PrefixCacheCheckResult,
        SmokeCheckResult, SummaryStats,
    };
    use crate::tui::InstanceViewState;
    use ratatui::Terminal;
    use ratatui::backend::TestBackend;
    use ratatui::buffer::Buffer;
    use std::collections::HashMap;
    use std::fmt::Write as _;

    fn rgb_hex(c: Color, default_hex: &str) -> String {
        match c {
            Color::Rgb(r, g, b) => format!("#{r:02x}{g:02x}{b:02x}"),
            Color::Reset => default_hex.to_string(),
            Color::Black => "#0a0e16".into(),
            Color::White => "#e8eef8".into(),
            _ => default_hex.to_string(),
        }
    }

    fn xml_escape(s: &str) -> String {
        let mut out = String::with_capacity(s.len());
        for ch in s.chars() {
            match ch {
                '&' => out.push_str("&amp;"),
                '<' => out.push_str("&lt;"),
                '>' => out.push_str("&gt;"),
                '"' => out.push_str("&quot;"),
                '\'' => out.push_str("&apos;"),
                _ => out.push(ch),
            }
        }
        out
    }

    fn buffer_to_svg(buf: &Buffer, title: &str) -> String {
        let cols = buf.area.width as usize;
        let rows = buf.area.height as usize;
        let cw = 8.4_f64;
        let ch = 17.0_f64;
        let pad_x = 16.0_f64;
        let pad_top = 42.0_f64;
        let pad_bot = 14.0_f64;
        let width = (cols as f64 * cw + pad_x * 2.0).ceil();
        let height = (rows as f64 * ch + pad_top + pad_bot).ceil();

        let mut svg = String::with_capacity(128 * 1024);
        let _ = writeln!(
            svg,
            r##"<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">"##
        );
        let _ = writeln!(
            svg,
            r##"<defs><style>text {{ font-family: 'JetBrainsMono Nerd Font', 'Noto Color Emoji', monospace; font-size: 13.5px; xml:space: preserve; }}</style></defs>"##
        );
        // Outer rounded window frame
        let _ = writeln!(
            svg,
            r##"<rect x="0" y="0" width="{width}" height="{height}" rx="12" fill="#0a0e16" stroke="#2d3b54" stroke-width="1.5"/>"##
        );
        // Titlebar
        let _ = writeln!(
            svg,
            r##"<path d="M 0 12 Q 0 0 12 0 L {w2} 0 Q {width} 0 {width} 12 L {width} 34 L 0 34 Z" fill="#131a28"/>"##,
            w2 = width - 12.0
        );
        let _ = writeln!(
            svg,
            r##"<line x1="0" y1="34" x2="{width}" y2="34" stroke="#253147" stroke-width="1"/>"##
        );
        // Traffic light dots + title
        let _ = writeln!(svg, r##"<circle cx="20" cy="17" r="5.5" fill="#f87171"/>"##);
        let _ = writeln!(svg, r##"<circle cx="38" cy="17" r="5.5" fill="#f5c242"/>"##);
        let _ = writeln!(svg, r##"<circle cx="56" cy="17" r="5.5" fill="#34d399"/>"##);
        let _ = writeln!(
            svg,
            r##"<text x="{cx}" y="21.5" text-anchor="middle" fill="#94a3b8" font-weight="bold">{t}</text>"##,
            cx = width / 2.0,
            t = xml_escape(title)
        );

        // Background rects merged per row
        for y in 0..rows {
            let py = pad_top + y as f64 * ch;
            let mut x = 0usize;
            while x < cols {
                let cell = &buf[(x as u16, y as u16)];
                let bg = rgb_hex(cell.bg, "#0a0e16");
                let mut run = 1usize;
                while x + run < cols && rgb_hex(buf[((x + run) as u16, y as u16)].bg, "#0a0e16") == bg {
                    run += 1;
                }
                if bg != "#0a0e16" {
                    let px = pad_x + x as f64 * cw;
                    let rw = run as f64 * cw + 0.4;
                    let _ = writeln!(
                        svg,
                        r##"<rect x="{px:.1}" y="{py:.1}" width="{rw:.1}" height="{h:.1}" fill="{bg}"/>"##,
                        h = ch + 0.5
                    );
                }
                x += run;
            }
        }

        // Foreground glyphs
        for y in 0..rows {
            let py = pad_top + y as f64 * ch + 13.0;
            for x in 0..cols {
                let cell = &buf[(x as u16, y as u16)];
                let sym = cell.symbol();
                if sym.is_empty() || sym == " " {
                    continue;
                }
                let fg = rgb_hex(cell.fg, "#e8eef8");
                let bold = cell.modifier.contains(Modifier::BOLD);
                let px = pad_x + x as f64 * cw;
                if bold {
                    let _ = writeln!(
                        svg,
                        r##"<text x="{px:.1}" y="{py:.1}" fill="{fg}" font-weight="bold">{s}</text>"##,
                        s = xml_escape(sym)
                    );
                } else {
                    let _ = writeln!(
                        svg,
                        r##"<text x="{px:.1}" y="{py:.1}" fill="{fg}">{s}</text>"##,
                        s = xml_escape(sym)
                    );
                }
            }
        }

        svg.push_str("</svg>\n");
        svg
    }

    fn sample_app() -> AppState {
        let local_topo = ClusterTopology {
            mode: "local-nvml".into(),
            hosts: vec![HostTopology {
                host: "volta".into(),
                address: Some("127.0.0.1".into()),
                source: "local-nvml".into(),
                reachable: true,
                error: None,
                gpus: vec![GpuTelemetry {
                    host: "volta".into(),
                    index: 0,
                    uuid: "GPU-e45aa375-2474-564a-b692-53bbf326ee08".into(),
                    name: "NVIDIA RTX Spark N1X".into(),
                    revision: "gb10".into(),
                    memory_total_bytes: 128 * 1024 * 1024 * 1024,
                    memory_free_bytes: 46 * 1024 * 1024 * 1024,
                    utilization_pct: Some(97),
                    memory_utilization_pct: Some(64),
                    temperature_c: Some(69),
                    clock_mhz: Some(2340),
                    max_clock_mhz: Some(3003),
                    power_watts: Some(58.4),
                    throttle_reasons: vec![],
                    used_by_flare: true,
                    orbit_group: None,
                    orbit_rank: None,
                }],
            }],
            ..Default::default()
        };
        let remote_topo = ClusterTopology {
            mode: "ssh-nvml".into(),
            hosts: vec![HostTopology {
                host: "titan".into(),
                address: Some("titan".into()),
                source: "ssh-nvml".into(),
                reachable: true,
                error: None,
                gpus: vec![
                    GpuTelemetry {
                        host: "titan".into(),
                        index: 0,
                        uuid: "GPU-aaa1".into(),
                        name: "NVIDIA GeForce RTX 5090".into(),
                        revision: "gb202".into(),
                        memory_total_bytes: 32 * 1024 * 1024 * 1024,
                        memory_free_bytes: 4 * 1024 * 1024 * 1024,
                        utilization_pct: Some(98),
                        memory_utilization_pct: Some(89),
                        temperature_c: Some(67),
                        clock_mhz: Some(2745),
                        max_clock_mhz: Some(3090),
                        power_watts: Some(468.0),
                        throttle_reasons: vec![],
                        used_by_flare: true,
                        orbit_group: None,
                        orbit_rank: Some(0),
                    },
                    GpuTelemetry {
                        host: "titan".into(),
                        index: 1,
                        uuid: "GPU-bbb2".into(),
                        name: "NVIDIA GeForce RTX 5090".into(),
                        revision: "gb202".into(),
                        memory_total_bytes: 32 * 1024 * 1024 * 1024,
                        memory_free_bytes: 4 * 1024 * 1024 * 1024,
                        utilization_pct: Some(96),
                        memory_utilization_pct: Some(88),
                        temperature_c: Some(65),
                        clock_mhz: Some(2730),
                        max_clock_mhz: Some(3090),
                        power_watts: Some(452.0),
                        throttle_reasons: vec![],
                        used_by_flare: true,
                        orbit_group: None,
                        orbit_rank: Some(1),
                    },
                ],
            }],
            ..Default::default()
        };

        let inst0 = DiscoveredInstance {
            base_url: "http://127.0.0.1:8000".into(),
            sources: vec![DiscoverySource::LocalProc],
            healthy: true,
            auth_required: false,
            local_pid: Some(4210),
            local_cmdline: Some("flare serve Inkling-2-Mini --port 8000".into()),
            local_cuda_visible_devices: None,
            ssh_target: None,
            mdns: Some(MdnsAdvertisement {
                instance_name: "flare-volta".into(),
                srv_target: "volta.local.".into(),
                addresses: vec!["127.0.0.1".into()],
                port: 8000,
                product: Some("flare".into()),
                path: "/".into(),
                tls: false,
                auth_required: false,
                protocols: vec!["openai".into(), "anthropic".into()],
                run_id: Some("9a4f8c21".into()),
            }),
            model: Some(ModelInfo {
                id: "Inkling-2-Mini".into(),
                root: Some("Inkling-2-Mini".into()),
                max_model_len: Some(1_048_576),
                allow_logprobs: true,
                max_top_logprobs: Some(20),
                max_concurrency: Some(32),
                prefill_chunk_size: Some(8192),
                default_max_tokens: Some(1_048_576),
                thinking_token_budget: None,
                input_modalities: vec!["text".into(), "image".into()],
                vocab_size: Some(200_058),
                default_temperature: Some(1.0),
                temperature_range: None,
                has_sampling_ranges: true,
                engine: crate::models::EngineKind::Flare,
            }),
            initial_metrics: Some(HeliosMetrics {
                total_pages: 1024,
                free_pages: 618,
                cached_pages: 292,
                page_tokens: 1024,
                active: 8,
                pending: 0,
                decode_weight_bytes: 18_500_000_000,
                learned_drafter: true,
                ..Default::default()
            }),
            topology: local_topo.clone(),
        };
        let inst1 = DiscoveredInstance {
            base_url: "http://192.168.1.42:8000".into(),
            sources: vec![DiscoverySource::Mdns],
            healthy: true,
            auth_required: false,
            local_pid: None,
            local_cmdline: None,
            local_cuda_visible_devices: None,
            ssh_target: Some("titan".into()),
            mdns: Some(MdnsAdvertisement {
                instance_name: "flare-titan".into(),
                srv_target: "titan.local.".into(),
                addresses: vec!["192.168.1.42".into()],
                port: 8000,
                product: Some("flare".into()),
                path: "/".into(),
                tls: false,
                auth_required: false,
                protocols: vec!["openai".into(), "anthropic".into()],
                run_id: Some("f31b7d09".into()),
            }),
            model: Some(ModelInfo {
                id: "Qwen3-235B-NVFP4".into(),
                root: Some("Qwen3-235B-NVFP4".into()),
                max_model_len: Some(262_144),
                allow_logprobs: true,
                max_top_logprobs: Some(20),
                max_concurrency: Some(32),
                prefill_chunk_size: Some(8192),
                default_max_tokens: Some(32_768),
                thinking_token_budget: None,
                input_modalities: vec!["text".into()],
                vocab_size: Some(151_936),
                default_temperature: Some(0.6),
                temperature_range: Some((0.0, 2.0)),
                has_sampling_ranges: true,
                engine: crate::models::EngineKind::Flare,
            }),
            initial_metrics: Some(HeliosMetrics {
                total_pages: 4096,
                free_pages: 2496,
                cached_pages: 1184,
                page_tokens: 1024,
                active: 12,
                pending: 0,
                decode_weight_bytes: 118_000_000_000,
                learned_drafter: true,
                ..Default::default()
            }),
            topology: remote_topo.clone(),
        };

        let smoke_checks: Vec<SmokeCheckResult> = [
            ("GET /health", None, 1.2),
            ("GET /v1/models", None, 2.1),
            ("GET /metrics?format=json", None, 1.8),
            ("Chat non-streaming", Some(ApiProtocol::ChatCompletions), 118.4),
            ("Chat streaming SSE", Some(ApiProtocol::ChatCompletions), 132.0),
            ("Completions streaming", Some(ApiProtocol::Completions), 96.5),
            ("Anthropic /v1/messages", Some(ApiProtocol::AnthropicMessages), 141.2),
            ("Anthropic count_tokens", Some(ApiProtocol::AnthropicMessages), 4.8),
            ("Responses /v1/responses", Some(ApiProtocol::Responses), 128.9),
            ("Tool call roundtrip", Some(ApiProtocol::ChatCompletions), 214.0),
            ("Structured JSON Schema", Some(ApiProtocol::ChatCompletions), 298.3),
            ("Stop sequences", Some(ApiProtocol::ChatCompletions), 104.2),
            ("Greedy C1 vs batched", Some(ApiProtocol::ChatCompletions), 312.5),
            ("Mid-stream cancel + KV", Some(ApiProtocol::ChatCompletions), 89.1),
            ("Vision image input", Some(ApiProtocol::ChatCompletions), 192.7),
        ]
        .into_iter()
        .map(|(name, protocol, latency_ms)| SmokeCheckResult {
            name: name.into(),
            protocol,
            passed: true,
            skipped: false,
            soft_warning: false,
            latency_ms,
            detail: "OK".into(),
        })
        .collect();

        let prefill_points: Vec<PrefillPointResult> = [
            ("512", "power_of_2", 512, 540, 128.0, 4218.0),
            ("1K", "power_of_2", 1024, 1052, 234.0, 4496.0),
            ("2K", "power_of_2", 2048, 2076, 448.0, 4634.0),
            ("4K", "power_of_2", 4096, 4120, 882.0, 4671.0),
            ("chunk-1 (8191)", "boundary", 8191, 8210, 1790.0, 4586.0),
            ("8K", "power_of_2", 8192, 8214, 1785.0, 4602.0),
            ("chunk+1 (8193)", "boundary", 8193, 8224, 1812.0, 4539.0),
            ("16K", "power_of_2", 16384, 16412, 3780.0, 4342.0),
            ("32K", "power_of_2", 32768, 32802, 8120.0, 4040.0),
            ("64K", "power_of_2", 65536, 65590, 18420.0, 3561.0),
            ("128K", "power_of_2", 131072, 131120, 44810.0, 2926.0),
        ]
        .into_iter()
        .map(|(lbl, cat, tgt, act, ttft, rate)| PrefillPointResult {
            label: lbl.into(),
            category: cat.into(),
            target_tokens: tgt,
            actual_prompt_tokens: Some(act),
            actual_prefilled_tokens: Some(act),
            completion_tokens: Some(24),
            ttft_ms: Some(ttft),
            prefill_tok_s: Some(rate),
            decode_tok_s: Some(48.2),
            decode_steps_per_sec: Some(18.4),
            reused_tokens_delta: 0,
            host_reused_tokens_delta: 0,
            verified_cold: true,
            needle_expected: "ASTRO-719402".into(),
            needle_matched: true,
            hygiene_clean: true,
            ok: true,
            error: None,
        })
        .collect();

        let mk_cell = |domain: DecodeDomain,
                       c: usize,
                       ovl: f64,
                       sus: f64,
                       req: f64,
                       pk3: f64,
                       ans: f64,
                       ans1s: f64,
                       stp: f64,
                       mtp: f64,
                       p95: f64,
                       max_itl: f64,
                       ttfa: f64| DecodeCellResult {
            domain,
            concurrency: c,
            target_decode_tokens: if c == 1 { 2025 } else { 777 },
            wall_s: 14.2,
            decode_window_s: 13.0,
            overlap_window_s: Some(11.4),
            requests_ok: c,
            requests_failed: 0,
            early_stops: 0,
            total_completion_tokens: (c * 777) as u64,
            total_reasoning_chunks: c * 62,
            total_answer_chunks: c * 710,
            answer_share_pct: Some(92.0),
            aggregate_tok_s: ovl,
            overlap_agg_tok_s: Some(ovl),
            sustained_agg_tok_s: Some(sus),
            peak_1s_agg_tok_s: Some(ans1s * 1.15),
            peak_3s_agg_tok_s: Some(pk3),
            answer_agg_tok_s: Some(ans),
            answer_overlap_agg_tok_s: Some(ans * 1.03),
            answer_peak_1s_agg_tok_s: Some(ans1s),
            peak_1s_req_tok_s: SummaryStats { count: c, mean: req * 1.1, ..Default::default() },
            ttft_ms: SummaryStats { count: c, p50: 180.0 * c as f64, ..Default::default() },
            ttfa_ms: SummaryStats { count: c, p50: ttfa, ..Default::default() },
            itl_ms: SummaryStats { count: 200, p95, max: max_itl, ..Default::default() },
            request_decode_tok_s: SummaryStats { count: c, mean: req, ..Default::default() },
            verify_steps_per_sec: Some(stp),
            peak_1s_verify_steps_per_sec: Some(stp * 1.15),
            draft_steps_per_sec: Some(stp * 3.0),
            mtp_acceptance_rate: Some(mtp),
            tokens_per_verify_step: Some(ovl / stp),
            effective_weight_bandwidth_gb_s: Some(stp * 18.5),
            hygiene_issues: 0,
            error_samples: vec![],
            metrics_delta: None,
        };

        let decode_cells = vec![
            mk_cell(DecodeDomain::Prose, 1, 51.4, 51.4, 51.4, 56.2, 49.8, 59.1, 21.8, 0.48, 58.2, 134.0, 620.0),
            mk_cell(DecodeDomain::Prose, 2, 84.6, 80.2, 42.3, 94.0, 81.2, 102.4, 17.6, 0.44, 72.1, 241.0, 790.0),
            mk_cell(DecodeDomain::Prose, 4, 132.8, 124.5, 33.2, 148.2, 128.4, 164.0, 12.4, 0.41, 98.4, 412.0, 1020.0),
            mk_cell(DecodeDomain::Prose, 8, 188.4, 174.1, 23.6, 212.5, 181.2, 236.8, 8.9, 0.39, 138.2, 680.0, 1480.0),
            mk_cell(DecodeDomain::Stem, 1, 56.8, 56.8, 56.8, 63.4, 55.1, 68.4, 18.4, 0.62, 54.1, 121.0, 580.0),
            mk_cell(DecodeDomain::Stem, 2, 98.2, 94.1, 49.1, 108.5, 95.4, 118.6, 15.1, 0.60, 68.4, 215.0, 740.0),
            mk_cell(DecodeDomain::Stem, 4, 162.4, 154.0, 40.6, 179.2, 157.8, 198.4, 11.8, 0.58, 91.2, 368.0, 960.0),
            mk_cell(DecodeDomain::Stem, 8, 234.6, 219.8, 29.3, 258.0, 226.4, 289.2, 9.4, 0.56, 129.5, 594.0, 1390.0),
            mk_cell(DecodeDomain::Business, 1, 53.2, 53.2, 53.2, 58.9, 51.6, 63.0, 19.2, 0.55, 56.8, 129.0, 605.0),
            mk_cell(DecodeDomain::Business, 2, 91.4, 87.6, 45.7, 101.2, 88.9, 110.2, 16.0, 0.54, 70.3, 228.0, 765.0),
            mk_cell(DecodeDomain::Business, 4, 149.6, 141.2, 37.4, 164.8, 144.2, 182.5, 11.5, 0.52, 95.0, 392.0, 995.0),
            mk_cell(DecodeDomain::Coding, 1, 59.4, 59.4, 59.4, 67.8, 57.9, 74.2, 18.9, 0.68, 49.4, 112.0, 560.0),
            mk_cell(DecodeDomain::Coding, 2, 106.8, 102.4, 53.4, 118.4, 104.0, 132.8, 15.8, 0.66, 62.1, 198.0, 710.0),
            mk_cell(DecodeDomain::Coding, 4, 178.4, 169.2, 44.6, 196.2, 173.1, 219.6, 12.1, 0.64, 84.6, 342.0, 920.0),
            mk_cell(DecodeDomain::Coding, 8, 256.2, 241.0, 32.0, 284.6, 248.8, 318.4, 9.8, 0.61, 121.4, 540.0, 1310.0),
        ];

        let view0 = InstanceViewState {
            status_message: "Decode [16/16] Coding @ C8 (777 tok, think≤64)...".into(),
            smoke_checks,
            prefill_points,
            prefix_cache_check: Some(PrefixCacheCheckResult {
                label: "8K warm prefix".into(),
                cold_ttft_ms: Some(1785.0),
                warm_ttft_ms: Some(278.0),
                speedup_x: Some(6.42),
                warm_reused_tokens: 8192,
                branch_turn_ok: true,
                ok: true,
                detail: "cold 1785ms -> warm 278ms (6.42x speedup, 8192 reused, branch OK)".into(),
            }),
            deep_context_points: vec![
                DeepContextDecodePoint {
                    context_tokens_target: 16384,
                    actual_prompt_tokens: Some(16412),
                    completion_tokens: Some(128),
                    ttft_ms: Some(3780.0),
                    decode_tok_s: Some(54.2),
                    verify_steps_per_sec: Some(19.6),
                    mtp_acceptance_rate: Some(0.58),
                    tokens_per_verify_step: Some(2.77),
                    itl_stats: Some(SummaryStats { count: 128, p95: 56.2, max: 118.4, ..Default::default() }),
                    ok: true,
                    error: None,
                },
                DeepContextDecodePoint {
                    context_tokens_target: 65536,
                    actual_prompt_tokens: Some(65590),
                    completion_tokens: Some(128),
                    ttft_ms: Some(18420.0),
                    decode_tok_s: Some(46.8),
                    verify_steps_per_sec: Some(16.9),
                    mtp_acceptance_rate: Some(0.54),
                    tokens_per_verify_step: Some(2.77),
                    itl_stats: Some(SummaryStats { count: 128, p95: 68.5, max: 142.0, ..Default::default() }),
                    ok: true,
                    error: None,
                },
                DeepContextDecodePoint {
                    context_tokens_target: 131072,
                    actual_prompt_tokens: Some(131120),
                    completion_tokens: Some(128),
                    ttft_ms: Some(44810.0),
                    decode_tok_s: Some(39.4),
                    verify_steps_per_sec: Some(14.2),
                    mtp_acceptance_rate: Some(0.51),
                    tokens_per_verify_step: Some(2.77),
                    itl_stats: Some(SummaryStats { count: 128, p95: 82.1, max: 176.3, ..Default::default() }),
                    ok: true,
                    error: None,
                },
            ],
            decode_cells,
            decode_tps_history: vec![51, 85, 133, 188, 57, 98, 162, 235, 59, 107, 178, 256],
            mixed_result: None,
            tetris_result: None,
            eval_results: Vec::new(),
            tool_eval_result: None,
            speed_bench_qual: Vec::new(),
            speed_bench_tp: Vec::new(),
            speed_bench_result: None,
            live_topology: Some(local_topo),
            live_metrics: inst0.initial_metrics.clone(),
            last_report: None,
            last_saved_path: Some("astrolabe-Inkling-2-Mini-20261203.json".into()),
            logs: vec![
                "[15:21:04] Smoke [PASS] 15/15 checks passed across all 4 APIs".into(),
                "[15:22:18] Prefill 4K -> 4671 tok/s (cold=true, needle=MATCH)".into(),
                "[15:22:55] Prefix cache: 6.42x speedup (8192 reused, branch OK)".into(),
                "[15:23:41] Decode STEM C8: agg=234.6 (ovl) req=29.3 | 1s-pk=289.2".into(),
                "[15:24:12] Decode Coding C1: agg=59.4 (ovl) | 1s-pk=74.2 | 18.9 stp/s".into(),
                "[15:24:48] Decode Coding C8: agg=256.2 (ovl) req=32.0 | 1s-pk=318.4".into(),
            ],
            errors: vec![],
            live: Some(LiveSnapshot {
                live_tok_s: 268.4,
                live_answer_tok_s: 254.1,
                live_prefill_tok_s: 0.0,
                live_steps_s: 10.2,
                live_mtp_pct: Some(61.4),
                live_tok_per_step: Some(26.3),
                active_requests: 8,
                server_active: 8,
                server_pending: 0,
                kv_used_pct: Some(39.6),
                cell_reasoning_tokens: 496,
                cell_answer_tokens: 4812,
                cell_target_tokens: 6216,
            }),
            live_tok_history: (0..90)
                .map(|i| {
                    let wave = ((i as f64 * 0.27).sin() * 24.0 + (i as f64 * 0.11).cos() * 14.0)
                        + 195.0
                        + (i as f64 * 0.8);
                    wave.clamp(40.0, 320.0).round() as u64
                })
                .collect(),
            live_steps_history: (0..90)
                .map(|i| {
                    let wave = ((i as f64 * 0.22).cos() * 18.0 + 104.0).clamp(60.0, 145.0);
                    wave.round() as u64
                })
                .collect(),
            live_peak_tok_s: 318.4,
            live_peak_steps_s: 22.1,
            run_started_at: Some(std::time::Instant::now() - std::time::Duration::from_secs(142)),
            last_run_duration_s: None,
        };
        let mut view1 = InstanceViewState::for_instance(&inst1);
        view1.live_topology = Some(remote_topo);

        let mut per_instance = HashMap::new();
        per_instance.insert(inst0.base_url.clone(), view0);
        per_instance.insert(inst1.base_url.clone(), view1);

        AppState {
            active_tab: Tab::Overview,
            instances: vec![inst0, inst1],
            selected_idx: 0,
            run_config: RunConfig {
                seed: 42,
                profile: Profile::Standard,
                max_concurrency: 16,
                concurrency_levels: vec![1, 2, 4, 8, 16],
                max_prefill_tokens: 131_072,
                decode_tokens: 777,
                c1_decode_tokens: 2025,
                decode_temperature: None,
                no_thinking: false,
                thinking_budget: None,
                agg_mode: AggMode::Overlap,
                suites: vec![SuiteKind::All],
                save_trace: None,
                replay_trace: None,
                json_out: None,
                eval: Default::default(),
            },
            running_url: Some("http://127.0.0.1:8000".into()),
            global_status: "Ready".into(),
            global_logs: vec![],
            per_instance,
            empty_view: InstanceViewState::default(),
            baseline_report: None,
            prefill_scroll: None,
            decode_scroll: None,
            smoke_scroll: None,
            discord_modal: None,
            add_server_input: None,
            eval_launcher_idx: None,
            update_available: None,
            updating: false,
            tick_count: 14,
        }
    }

    #[test]
    #[ignore]
    fn generate_readme_screenshots() {
        let out_dir = std::path::PathBuf::from(
            std::env::var("ASTROLABE_SHOT_DIR").unwrap_or_else(|_| "target/screenshots".into()),
        );
        std::fs::create_dir_all(&out_dir).unwrap();

        let mut app = sample_app();

        let render_save = |app: &AppState, name: &str, title: &str, w: u16, h: u16| {
            let backend = TestBackend::new(w, h);
            let mut term = Terminal::new(backend).unwrap();
            term.draw(|f| draw(f, app)).unwrap();
            let svg = buffer_to_svg(term.backend().buffer(), title);
            std::fs::write(out_dir.join(format!("{name}.svg")), svg).unwrap();
        };

        app.active_tab = Tab::Overview;
        render_save(&app, "overview", "astrolabe — Overview Observatory", 146, 37);

        app.active_tab = Tab::Decode;
        render_save(&app, "decode", "astrolabe — 4-Domain Decode & Scaling Curve", 146, 39);

        app.active_tab = Tab::Prefill;
        render_save(&app, "prefill", "astrolabe — Cold-Prefill Sweep & Deep-Context", 146, 37);

        // Topology tab on the remote 2x RTX 5090 SSH host to showcase multi-GPU meters!
        app.selected_idx = 1;
        app.active_tab = Tab::Topology;
        render_save(&app, "topology", "astrolabe — Multi-GPU / SSH Hardware Observatory", 146, 26);

        // Discord modal preview over the Overview tab
        app.selected_idx = 0;
        app.active_tab = Tab::Overview;
        let summary = crate::discord::format_from_live(
            app.selected_instance(),
            &app.run_config,
            app.current_view(),
        );
        app.discord_modal = Some((
            format!(
                "✓ Copied Discord summary ({} chars) via wl-copy  [Esc/Enter/y close · ↑/↓ scroll]",
                summary.chars().count()
            ),
            summary,
            0,
        ));
        render_save(&app, "discord-modal", "astrolabe — Discord Summary Export [y]", 146, 37);
    }
}
