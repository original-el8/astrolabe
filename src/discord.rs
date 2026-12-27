use std::io::Write;
use std::process::{Command, Stdio};

use anyhow::{Result, bail};
use base64::Engine;

use crate::cli::RunConfig;
use crate::models::{
    AstrolabeReport, ClusterTopology, DecodeCellResult, DeepContextDecodePoint, DiscoveredInstance,
    EffectiveTemperature, EvalProfileResult, MixedSuiteResult, PrefillPointResult,
    PrefixCacheCheckResult, SmokeCheckResult, SpeedBenchResult, TelemetrySummary,
    TetrisSuiteResult, ToolEvalResult,
};

const DISCORD_MAX_CHARS: usize = 1980;

pub struct DiscordSummaryInput<'a> {
    pub model_id: &'a str,
    pub max_model_len: Option<usize>,
    pub prefill_chunk_size: Option<usize>,
    pub effective_temp: Option<EffectiveTemperature>,
    pub config: &'a RunConfig,
    pub topology: &'a ClusterTopology,
    pub telemetry: Option<&'a TelemetrySummary>,
    pub smoke_checks: &'a [SmokeCheckResult],
    pub prefill_points: &'a [PrefillPointResult],
    pub prefix_cache: Option<&'a PrefixCacheCheckResult>,
    pub deep_context: &'a [DeepContextDecodePoint],
    pub decode_cells: &'a [DecodeCellResult],
    pub mixed: Option<&'a MixedSuiteResult>,
    pub tetris: Option<&'a TetrisSuiteResult>,
    pub evals: &'a [EvalProfileResult],
    pub tool_eval: Option<&'a ToolEvalResult>,
    pub speed_bench: Option<&'a SpeedBenchResult>,
}

pub fn format_from_report(report: &AstrolabeReport) -> String {
    let model = report.provenance.model.as_ref();
    let smoke = report
        .smoke
        .as_ref()
        .map(|s| s.checks.as_slice())
        .unwrap_or(&[]);
    let prefill_pts = report
        .prefill
        .as_ref()
        .map(|p| p.points.as_slice())
        .unwrap_or(&[]);
    let prefix_cache = report
        .prefill
        .as_ref()
        .and_then(|p| p.prefix_cache_check.as_ref());
    let deep = report
        .prefill
        .as_ref()
        .map(|p| p.deep_context_decode.as_slice())
        .unwrap_or(&[]);
    let decode = report
        .decode
        .as_ref()
        .map(|d| d.cells.as_slice())
        .unwrap_or(&[]);

    let effective_temp = model.map(|m| m.resolve_temperature(report.provenance.config.decode_temperature));

    format_discord_summary(&DiscordSummaryInput {
        model_id: model.map(|m| m.id.as_str()).unwrap_or("<unknown model>"),
        max_model_len: model.and_then(|m| m.max_model_len),
        prefill_chunk_size: model.and_then(|m| m.prefill_chunk_size),
        effective_temp,
        config: &report.provenance.config,
        topology: &report.provenance.topology,
        telemetry: Some(&report.telemetry),
        smoke_checks: smoke,
        prefill_points: prefill_pts,
        prefix_cache,
        deep_context: deep,
        decode_cells: decode,
        mixed: report.mixed.as_ref(),
        tetris: report.tetris.as_ref(),
        evals: &report.evals,
        tool_eval: report.tool_eval.as_ref(),
        speed_bench: report.speed_bench.as_ref(),
    })
}

pub fn format_from_live(
    inst: Option<&DiscoveredInstance>,
    config: &RunConfig,
    view: &crate::tui::InstanceViewState,
) -> String {
    let model = inst.and_then(|i| i.model.as_ref());
    let default_topo = ClusterTopology::default();
    let topo = view
        .live_topology
        .as_ref()
        .or_else(|| inst.map(|i| &i.topology))
        .unwrap_or(&default_topo);
    let telemetry = view.last_report.as_ref().map(|r| &r.telemetry);
    let pc = view.prefix_cache_check.as_ref().or_else(|| {
        view.last_report
            .as_ref()
            .and_then(|r| r.prefill.as_ref())
            .and_then(|p| p.prefix_cache_check.as_ref())
    });
    let deep: &[DeepContextDecodePoint] = if !view.deep_context_points.is_empty() {
        &view.deep_context_points
    } else {
        view.last_report
            .as_ref()
            .and_then(|r| r.prefill.as_ref())
            .map(|p| p.deep_context_decode.as_slice())
            .unwrap_or(&[])
    };

    let effective_temp = model.map(|m| m.resolve_temperature(config.decode_temperature));

    format_discord_summary(&DiscordSummaryInput {
        model_id: model.map(|m| m.id.as_str()).unwrap_or("<unknown model>"),
        max_model_len: model.and_then(|m| m.max_model_len),
        prefill_chunk_size: model.and_then(|m| m.prefill_chunk_size),
        effective_temp,
        config,
        topology: topo,
        telemetry,
        smoke_checks: &view.smoke_checks,
        prefill_points: &view.prefill_points,
        prefix_cache: pc,
        deep_context: deep,
        decode_cells: &view.decode_cells,
        mixed: view.mixed_result.as_ref(),
        tetris: view.tetris_result.as_ref(),
        evals: &view.eval_results,
        tool_eval: view.tool_eval_result.as_ref(),
        speed_bench: view.speed_bench_result.as_ref(),
    })
}

pub fn format_discord_summary(inp: &DiscordSummaryInput<'_>) -> String {
    let full = render_summary(inp, false);
    if full.chars().count() <= DISCORD_MAX_CHARS {
        return full;
    }
    let compact = render_summary(inp, true);
    if compact.chars().count() <= DISCORD_MAX_CHARS {
        return compact;
    }
    // Final safety cap so Discord never converts the post into a .txt attachment
    let mut clipped: String = compact.chars().take(DISCORD_MAX_CHARS - 16).collect();
    if clipped.matches("```").count() % 2 == 1 {
        clipped.push_str("\n```");
    }
    clipped
}

const SECTION_RULE: &str = "────────────────────────────────────────────";

fn render_summary(inp: &DiscordSummaryInput<'_>, compact: bool) -> String {
    let mut out = String::new();

    // Editorial header: one signature compass emoji, refined hardware callout, clean metadata subtext
    let hw_tag = summarize_hardware(inp.topology, inp.telemetry);
    out.push_str(&format!("## 🧭 Astrolabe  ·  `{}`\n", inp.model_id));
    out.push_str(&format!("> {hw_tag}\n"));

    let think_label = if inp.config.no_thinking {
        "off".into()
    } else {
        match inp.config.thinking_budget {
            None => "auto64".into(),
            Some(0) => "uncap".into(),
            Some(n) => format!("≤{n}"),
        }
    };
    let mut cfg_line = format!(
        "-# `{:?}` · seed `{}` · think `{think_label}` · agg `{}`",
        inp.config.profile,
        inp.config.seed,
        inp.config.agg_mode.short_label()
    );
    if let Some(ref et) = inp.effective_temp
        && let Some(t_lbl) = et.discord_label()
    {
        cfg_line.push_str(&format!(" · {t_lbl}"));
    } else if let Some(t) = inp.config.decode_temperature {
        cfg_line.push_str(&format!(" · T `{t:.1}`"));
    }
    if let Some(cs) = inp.prefill_chunk_size {
        cfg_line.push_str(&format!(" · chunk `{cs}`"));
    }
    if let Some(ml) = inp.max_model_len {
        cfg_line.push_str(&format!(" · ctx `{}`", fmt_tok_k(ml)));
    }
    out.push_str(&cfg_line);
    out.push('\n');

    // Refined headline KPI strip
    let mut pills = Vec::new();
    if !inp.smoke_checks.is_empty() {
        let pass = inp
            .smoke_checks
            .iter()
            .filter(|c| c.passed && !c.skipped)
            .count();
        let total = inp.smoke_checks.iter().filter(|c| !c.skipped).count();
        let mark = if pass == total { "✓" } else { "!" };
        pills.push(format!("**Smoke** `{pass}/{total} {mark}`"));
    }
    let peak_cold_pt = inp
        .prefill_points
        .iter()
        .filter(|p| p.ok && p.verified_cold && p.prefill_tok_s.is_some())
        .max_by(|a, b| {
            a.prefill_tok_s
                .unwrap_or(0.0)
                .total_cmp(&b.prefill_tok_s.unwrap_or(0.0))
        });
    if let Some(pk_pre) = peak_cold_pt.and_then(|p| p.prefill_tok_s) {
        pills.push(format!(
            "**Prefill** `{} t/s`",
            fmt_int_commas(pk_pre.round() as u64)
        ));
    }
    let agg_mode = inp.config.agg_mode;
    if let Some(best_c1) = inp
        .decode_cells
        .iter()
        .filter(|c| c.concurrency == 1)
        .max_by(|a, b| cell_peak_1s(a).total_cmp(&cell_peak_1s(b)))
    {
        let pk1 = best_c1
            .answer_peak_1s_agg_tok_s
            .or(best_c1.peak_1s_agg_tok_s);
        pills.push(format!(
            "**C1** `{:.1}` *({} pk)*",
            best_c1.agg_for_mode(agg_mode),
            pk1.map(|v| format!("{v:.1}")).unwrap_or_else(|| "--".into()),
        ));
    }
    if let Some(best_agg) = inp
        .decode_cells
        .iter()
        .filter(|c| c.concurrency > 1)
        .max_by(|a, b| cell_peak_1s(a).total_cmp(&cell_peak_1s(b)))
    {
        let pk1 = best_agg
            .answer_peak_1s_agg_tok_s
            .or(best_agg.peak_1s_agg_tok_s);
        pills.push(format!(
            "**C{}** `{:.1}` *({} pk)*",
            best_agg.concurrency,
            best_agg.agg_for_mode(agg_mode),
            pk1.map(|v| format!("{v:.1}")).unwrap_or_else(|| "--".into()),
        ));
    }
    if let Some(t) = inp.tetris
        && t.ok
    {
        pills.push(format!(
            "**Tetris** `{} tok` *({} t/s)*",
            fmt_int_commas(t.completion_tokens),
            t.decode_tok_s
                .map(|v| format!("{v:.1}"))
                .unwrap_or_else(|| "--".into()),
        ));
    }
    for e in inp.evals {
        pills.push(format!(
            "**{}** `{}/{} ({:.0}%)`",
            short_eval_name(&e.profile_id),
            e.correct_count,
            e.completed_runs,
            e.pass_rate_pct
        ));
    }
    if let Some(te) = inp.tool_eval
        && te.ok
        && let Some(sc) = te.final_score
    {
        pills.push(format!("**ToolEval** `{sc:.0}/100`"));
    }
    if let Some(sb) = inp.speed_bench {
        if let Some(tau) = sb.macro_acceptance_len {
            let mtp = sb
                .macro_mtp_acceptance_rate
                .map(|v| format!(" *({:.0}% MTP)*", v * 100.0))
                .unwrap_or_default();
            pills.push(format!("**SPEED-Qual** `τ={tau:.2}`{mtp}"));
        }
        if let Some(best_tp) = sb.throughput.iter().max_by(|a, b| {
            a.agg_for_mode(agg_mode)
                .total_cmp(&b.agg_for_mode(agg_mode))
        }) {
            pills.push(format!(
                "**SPEED-TP** `{:.1} t/s` *({}·C{})*",
                best_tp.agg_for_mode(agg_mode),
                best_tp.isl_label.to_uppercase(),
                best_tp.concurrency
            ));
        }
    }
    if !pills.is_empty() {
        out.push('\n');
        out.push_str(&pills.join("  ·  "));
        out.push('\n');
    }

    let failed_smokes: Vec<&SmokeCheckResult> = inp
        .smoke_checks
        .iter()
        .filter(|c| !c.skipped && !c.passed)
        .collect();
    if !failed_smokes.is_empty() {
        out.push_str("**Smoke Fail:** ");
        let names: Vec<String> = failed_smokes
            .iter()
            .map(|c| format!("`{}`", c.name))
            .collect();
        out.push_str(&names.join(", "));
        out.push('\n');
    }

    // Tight ~44-column monospace block so it renders razor-sharp on desktop & mobile Discord
    let mut table = String::new();

    // 1. Powers-of-2 Cold Prefill (+ overall peak cold point if it wasn't a 2^n point)
    if !inp.prefill_points.is_empty() {
        let pow2: Vec<&PrefillPointResult> = inp
            .prefill_points
            .iter()
            .filter(|p| p.category == "power_of_2")
            .collect();
        let mut added_peak_extra = false;
        let mut pts = if pow2.is_empty() {
            inp.prefill_points.iter().collect()
        } else {
            pow2
        };
        if let Some(pk_pt) = peak_cold_pt {
            let already_listed = pts.iter().any(|&p| std::ptr::eq(p, pk_pt));
            if !already_listed {
                pts.push(pk_pt);
                pts.sort_by_key(|p| p.target_tokens);
                added_peak_extra = true;
            }
        }
        let extra_err = inp.prefill_points.iter().filter(|p| !p.ok).count();
        let any_hit = pts.iter().any(|p| p.ok && !p.verified_cold);
        let peak_rate = peak_cold_pt
            .and_then(|p| p.prefill_tok_s)
            .or_else(|| {
                pts.iter()
                    .filter(|p| p.ok)
                    .filter_map(|p| p.prefill_tok_s)
                    .reduce(f64::max)
            })
            .unwrap_or(0.0);

        let prefill_hdr = match (any_hit, added_peak_extra) {
            (false, false) => "PREFILL · 2^n cold\n",
            (false, true) => "PREFILL · 2^n cold + peak\n",
            (true, false) => "PREFILL · 2^n\n",
            (true, true) => "PREFILL · 2^n + peak\n",
        };
        table.push_str(prefill_hdr);
        table.push_str(SECTION_RULE);
        table.push('\n');
        if compact {
            table.push_str("Len      TTFT       t/s  Ndl\n");
        } else {
            table.push_str("Len      TTFT       t/s   Rel     Ndl\n");
        }
        for p in pts {
            let ttft = p
                .ttft_ms
                .map(fmt_ms_compact)
                .unwrap_or_else(|| "--".into());
            let rate_val = p.prefill_tok_s.unwrap_or(0.0);
            let is_peak = match peak_cold_pt {
                Some(pk_pt) => std::ptr::eq(p, pk_pt),
                None => p.ok && peak_rate > 0.0 && (rate_val - peak_rate).abs() < 0.5,
            };
            let star = if is_peak { "★" } else { " " };
            let rate = if !p.ok {
                "ERR".into()
            } else if !p.verified_cold {
                p.prefill_tok_s
                    .map(|r| format!("{}*", fmt_int_commas(r.round() as u64)))
                    .unwrap_or_else(|| "HIT".into())
            } else {
                p.prefill_tok_s
                    .map(|r| fmt_int_commas(r.round() as u64))
                    .unwrap_or_else(|| "--".into())
            };
            let ndl = if !p.ok {
                "✗"
            } else if p.needle_matched {
                "✓"
            } else {
                "✗"
            };
            let lbl = short_prefill_label(p);
            if compact {
                table.push_str(&format!(
                    "{:<6} {:>6} {:>8}{star} {:>2}\n",
                    lbl,
                    ttft,
                    rate,
                    ndl
                ));
            } else {
                let bar = if p.ok && peak_rate > 0.0 {
                    hairline_bar(rate_val, peak_rate, 6)
                } else {
                    "──────".into()
                };
                table.push_str(&format!(
                    "{:<6} {:>6} {:>8}{star}  {bar}   {ndl}\n",
                    lbl,
                    ttft,
                    rate,
                ));
            }
        }
        if any_hit {
            table.push_str("*prefix cache hit\n");
        }
        if extra_err > 0 {
            table.push_str(&format!("(!) {extra_err} prefill error(s)\n"));
        }
        if let Some(pc) = inp.prefix_cache {
            let sp = pc
                .speedup_x
                .map(|x| format!("{x:.2}×"))
                .unwrap_or_else(|| "--".into());
            table.push_str(&format!(
                "Warm prefix: {sp} ({} tok · branch {})\n",
                fmt_int_commas(pc.warm_reused_tokens),
                if pc.branch_turn_ok { "✓" } else { "✗" }
            ));
        }
        if !inp.deep_context.is_empty() && !compact {
            let parts: Vec<String> = inp
                .deep_context
                .iter()
                .map(|d| {
                    format!(
                        "{} {}t/s",
                        fmt_tok_k(d.context_tokens_target),
                        d.decode_tok_s
                            .map(|v| format!("{v:.0}"))
                            .unwrap_or_else(|| "--".into()),
                    )
                })
                .collect();
            table.push_str(&format!("Deep ctx: {}\n", parts.join(" · ")));
        }
    }

    // 2. Decode: ALL domains for C1, and highest 1s-peak cell for each C > 1
    if !inp.decode_cells.is_empty() {
        let c1_cells: Vec<&DecodeCellResult> = inp
            .decode_cells
            .iter()
            .filter(|c| c.concurrency == 1)
            .collect();
        if !c1_cells.is_empty() {
            if !table.is_empty() {
                table.push('\n');
            }
            let best_c1_pk = c1_cells
                .iter()
                .map(|c| cell_peak_1s(c))
                .reduce(f64::max)
                .unwrap_or(0.0);
            table.push_str("DECODE · C1 (all domains)\n");
            table.push_str(SECTION_RULE);
            table.push('\n');
            table.push_str("Domain     Tok/s  1s-Pk  Stp/s   MTP    ITL\n");
            for c in c1_cells {
                let pk = c.answer_peak_1s_agg_tok_s.or(c.peak_1s_agg_tok_s);
                let is_best = best_c1_pk > 0.0 && (cell_peak_1s(c) - best_c1_pk).abs() < 0.05;
                let star = if is_best { "★" } else { " " };
                table.push_str(&format!(
                    "{:<8} {star} {:>5.1} {:>6} {:>6} {:>5} {:>6}\n",
                    c.domain.label(),
                    c.agg_for_mode(agg_mode),
                    pk.map(|v| format!("{v:.1}")).unwrap_or_else(|| "--".into()),
                    c.verify_steps_per_sec
                        .map(|v| format!("{v:.1}"))
                        .unwrap_or_else(|| "--".into()),
                    c.mtp_acceptance_rate
                        .map(|v| format!("{:.0}%", v * 100.0))
                        .unwrap_or_else(|| "--".into()),
                    fmt_ms_compact(c.itl_ms.max)
                ));
            }
        }

        // Group C > 1 by concurrency level, picking the highest 1s-peak cell per concurrency
        let mut by_c: std::collections::BTreeMap<usize, &DecodeCellResult> =
            std::collections::BTreeMap::new();
        for c in inp.decode_cells.iter().filter(|c| c.concurrency > 1) {
            by_c.entry(c.concurrency)
                .and_modify(|best| {
                    if cell_peak_1s(c) > cell_peak_1s(best) {
                        *best = c;
                    }
                })
                .or_insert(c);
        }
        if !by_c.is_empty() {
            if !table.is_empty() {
                table.push('\n');
            }
            let max_agg_pk = by_c
                .values()
                .map(|c| cell_peak_1s(c))
                .reduce(f64::max)
                .unwrap_or(0.0);
            table.push_str("DECODE · Scaling (best 1s-pk per C)\n");
            table.push_str(SECTION_RULE);
            table.push('\n');
            if compact {
                table.push_str("C    Best    Agg /Req 1s-Pk  Stp    ITL\n");
            } else {
                table.push_str("C    Best    Agg /Req 1s-Pk  Stp   ITL  Rel\n");
            }
            for (conc, c) in by_c {
                let pk = c.answer_peak_1s_agg_tok_s.or(c.peak_1s_agg_tok_s);
                let per_req = if c.request_decode_tok_s.count > 0 {
                    format!("{:.1}", c.request_decode_tok_s.mean)
                } else {
                    "--".into()
                };
                let is_best = max_agg_pk > 0.0 && (cell_peak_1s(c) - max_agg_pk).abs() < 0.05;
                let star = if is_best { "★" } else { " " };
                let c_tag = format!("C{conc}{star}");
                if compact {
                    table.push_str(&format!(
                        "{:<4} {:<4} {:>5.1} {:>4} {:>5} {:>4} {:>6}\n",
                        c_tag,
                        short_domain(c.domain),
                        c.agg_for_mode(agg_mode),
                        per_req,
                        pk.map(|v| format!("{v:.1}")).unwrap_or_else(|| "--".into()),
                        c.verify_steps_per_sec
                            .map(|v| format!("{v:.1}"))
                            .unwrap_or_else(|| "--".into()),
                        fmt_ms_compact(c.itl_ms.max)
                    ));
                } else {
                    let bar = hairline_bar(cell_peak_1s(c), max_agg_pk, 5);
                    table.push_str(&format!(
                        "{:<4} {:<5} {:>5.1} {:>4} {:>5} {:>4} {:>5} {bar}\n",
                        c_tag,
                        short_domain(c.domain),
                        c.agg_for_mode(agg_mode),
                        per_req,
                        pk.map(|v| format!("{v:.1}")).unwrap_or_else(|| "--".into()),
                        c.verify_steps_per_sec
                            .map(|v| format!("{v:.1}"))
                            .unwrap_or_else(|| "--".into()),
                        fmt_ms_compact(c.itl_ms.max),
                    ));
                }
            }
        }
    }

    // 3. Mixed traffic
    if let Some(m) = inp.mixed {
        if !table.is_empty() {
            table.push('\n');
        }
        table.push_str(&format!("MIXED · C{}\n", m.concurrency));
        table.push_str(SECTION_RULE);
        table.push('\n');
        let pk_str = m
            .peak_1s_agg_tok_s
            .map(|v| format!("{v:.1}"))
            .unwrap_or_else(|| "--".into());
        let stp_str = m
            .verify_steps_per_sec
            .map(|v| format!("{v:.1}"))
            .unwrap_or_else(|| "--".into());
        if m.decode_tok_s.count > 0 {
            table.push_str(&format!(
                "{:.1} agg ({:.1}/req · {pk_str} pk) · {stp_str} stp/s\n",
                m.aggregate_tok_s, m.decode_tok_s.mean,
            ));
        } else {
            table.push_str(&format!(
                "{:.1} t/s ({pk_str} pk) · {stp_str} stp/s\n",
                m.aggregate_tok_s,
            ));
        }
        let itl_str = if m.itl_ms.count > 0 {
            format!(
                "{} / {}",
                fmt_ms_compact(m.itl_ms.p95),
                fmt_ms_compact(m.itl_ms.max)
            )
        } else {
            "-- / --".into()
        };
        table.push_str(&format!(
            "{}/{} ok · ITL p95/max {itl_str} · #{}\n",
            m.requests_ok,
            m.requests_ok + m.requests_failed,
            &m.trace_sha256[..m.trace_sha256.len().min(8)],
        ));
    }

    // 4. Unbounded Tetris one-shot coding benchmark
    if let Some(t) = inp.tetris {
        if !table.is_empty() {
            table.push('\n');
        }
        table.push_str("TETRIS · unbounded\n");
        table.push_str(SECTION_RULE);
        table.push('\n');
        table.push_str(&format!(
            "{} tok in {:.1}s · {} t/s ({} pk) · {} stp/s\nMTP {} · finish {} · HTML {} · Canvas {} · Audio {}\n",
            fmt_int_commas(t.completion_tokens),
            t.wall_s,
            t.decode_tok_s
                .map(|v| format!("{v:.1}"))
                .unwrap_or_else(|| "--".into()),
            t.answer_peak_1s_tok_s
                .or(t.peak_1s_tok_s)
                .map(|v| format!("{v:.1}"))
                .unwrap_or_else(|| "--".into()),
            t.verify_steps_per_sec
                .map(|v| format!("{v:.1}"))
                .unwrap_or_else(|| "--".into()),
            t.mtp_acceptance_rate
                .map(|v| format!("{:.0}%", v * 100.0))
                .unwrap_or_else(|| "--".into()),
            t.finish_reason.as_deref().unwrap_or("--"),
            if t.has_html_doc { "✓" } else { "✗" },
            if t.has_canvas_or_svg { "✓" } else { "✗" },
            if t.has_web_audio { "✓" } else { "✗" },
        ));
    }

    // 5. Opt-in consistency & reasoning evals (Hotel, Estonia, LAVD, Needle)
    if !inp.evals.is_empty() {
        if !table.is_empty() {
            table.push('\n');
        }
        table.push_str("EVALS · consistency & reasoning\n");
        table.push_str(SECTION_RULE);
        table.push('\n');
        table.push_str("Profile    Pass        p50t   Agg  Detail\n");
        for e in inp.evals {
            let pass_col = format!(
                "{}/{} ({:.0}%)",
                e.correct_count, e.completed_runs, e.pass_rate_pct
            );
            let detail = e
                .label_counts
                .iter()
                .filter(|(k, _)| *k != "pass" && *k != "exact")
                .map(|(k, v)| format!("{}:{v}", short_eval_label(k)))
                .collect::<Vec<_>>()
                .join(" ");
            let detail_str = if detail.is_empty() {
                "clean".into()
            } else {
                truncate_chars(&detail, 12)
            };
            table.push_str(&format!(
                "{:<9} {:<11} {:>5.0} {:>5.1}  {detail_str}\n",
                short_eval_name(&e.profile_id),
                pass_col,
                e.completion_tokens.p50,
                e.aggregate_tok_s
            ));
        }
    }

    // 6. tool-eval-bench
    if let Some(te) = inp.tool_eval
        && te.ok
    {
        if !table.is_empty() {
            table.push('\n');
        }
        table.push_str(&format!(
            "TOOL-EVAL-BENCH{}\n",
            if te.hardmode { " · HardMode" } else { "" }
        ));
        table.push_str(SECTION_RULE);
        table.push('\n');
        table.push_str(&format!(
            "Score {}/100 {} · {}/{} pass · {} part · {} fail\n",
            te.final_score
                .map(|v| format!("{v:.0}"))
                .unwrap_or_else(|| "--".into()),
            te.rating.as_deref().unwrap_or(""),
            te.pass_count,
            te.graded_count,
            te.partial_count,
            te.fail_count,
        ));
        table.push_str(&format!(
            "Deploy {} · Resp {} · Warn {} · {:.0}s\n",
            te.deployability
                .map(|v| format!("{v:.0}"))
                .unwrap_or_else(|| "--".into()),
            te.responsiveness
                .map(|v| format!("{v:.0}"))
                .unwrap_or_else(|| "--".into()),
            te.safety_warnings.len(),
            te.wall_s
        ));
    }

    // 7. NVIDIA SPEED-Bench (Qualitative & Throughput)
    if let Some(sb) = inp.speed_bench {
        if !sb.qualitative.is_empty() {
            if !table.is_empty() {
                table.push('\n');
            }
            let partial_tag = if sb.skipped_placeholder_count > 0 {
                format!(" (-{} gated)", sb.skipped_placeholder_count)
            } else {
                String::new()
            };
            table.push_str(&format!(
                "SPEED-BENCH · Qualitative ({} dom{partial_tag})\n",
                sb.qualitative.len()
            ));
            table.push_str(SECTION_RULE);
            table.push('\n');
            table.push_str("Domain         τ    MTP  Dec/r   Stp  Rel\n");
            let max_tau = sb
                .qualitative
                .iter()
                .filter_map(|c| c.mean_acceptance_len)
                .reduce(f64::max)
                .unwrap_or(1.0);
            let rows_to_show: Vec<&crate::models::SpeedBenchCategoryCell> = if compact
                && sb.qualitative.len() > 6
            {
                let mut sorted: Vec<_> = sb.qualitative.iter().collect();
                sorted.sort_by(|a, b| {
                    b.mean_acceptance_len
                        .unwrap_or(0.0)
                        .total_cmp(&a.mean_acceptance_len.unwrap_or(0.0))
                });
                let mut picked = sorted[..3].to_vec();
                picked.extend_from_slice(&sorted[sorted.len() - 3..]);
                picked
            } else {
                sb.qualitative.iter().collect()
            };
            for c in rows_to_show {
                let tau_val = c.mean_acceptance_len.unwrap_or(0.0);
                let bar = hairline_bar(tau_val, max_tau, 5);
                table.push_str(&format!(
                    "{:<12} {:>4} {:>5} {:>6.1} {:>5} {bar}\n",
                    truncate_chars(&c.category, 12),
                    c.mean_acceptance_len
                        .map(|v| format!("{v:.2}"))
                        .unwrap_or_else(|| "--".into()),
                    c.mtp_acceptance_rate
                        .map(|v| format!("{:.0}%", v * 100.0))
                        .unwrap_or_else(|| "--".into()),
                    c.request_decode_tok_s.mean,
                    c.verify_steps_per_sec
                        .map(|v| format!("{v:.1}"))
                        .unwrap_or_else(|| "--".into()),
                ));
            }
            if let Some(tau) = sb.macro_acceptance_len {
                table.push_str(&format!(
                    "Macro avg: τ={tau:.2} · MTP {} · Dec {}\n",
                    sb.macro_mtp_acceptance_rate
                        .map(|v| format!("{:.0}%", v * 100.0))
                        .unwrap_or_else(|| "--".into()),
                    sb.macro_decode_tok_s
                        .map(|v| format!("{v:.1} t/s"))
                        .unwrap_or_else(|| "--".into()),
                ));
            }
        }
        if !sb.throughput.is_empty() {
            if !table.is_empty() {
                table.push('\n');
            }
            table.push_str("SPEED-BENCH · Throughput\n");
            table.push_str(SECTION_RULE);
            table.push('\n');
            table.push_str("ISL  Ent   C    Agg  /Req    τ   MTP   ITL\n");
            let max_rows = if compact { 6 } else { 12 };
            for c in sb.throughput.iter().take(max_rows) {
                let ent = match c.entropy_tier.as_str() {
                    "low_entropy" => "low",
                    "high_entropy" => "high",
                    other => other,
                };
                table.push_str(&format!(
                    "{:<4} {:<5} C{:<2} {:>5.1} {:>5.1} {:>4} {:>5} {:>5}\n",
                    c.isl_label.to_uppercase(),
                    truncate_chars(ent, 5),
                    c.concurrency,
                    c.agg_for_mode(agg_mode),
                    c.request_decode_tok_s.mean,
                    c.mean_acceptance_len
                        .map(|v| format!("{v:.2}"))
                        .unwrap_or_else(|| "--".into()),
                    c.mtp_acceptance_rate
                        .map(|v| format!("{:.0}%", v * 100.0))
                        .unwrap_or_else(|| "--".into()),
                    fmt_ms_compact(c.itl_ms.p95),
                ));
            }
        }
    }

    if !table.is_empty() {
        out.push_str("```text\n");
        out.push_str(table.trim_end());
        out.push_str("\n```");
    } else {
        out.push_str("*(No benchmark results recorded yet.)*");
    }

    out
}

fn hairline_bar(value: f64, peak: f64, width: usize) -> String {
    if width == 0 {
        return String::new();
    }
    let ratio = if peak > 0.0 {
        (value / peak).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let filled =
        ((ratio * width as f64).round() as usize).clamp(if value > 0.0 { 1 } else { 0 }, width);
    let mut s = String::with_capacity(width * 3);
    for i in 0..width {
        s.push(if i < filled { '━' } else { '─' });
    }
    s
}

fn fmt_ms_compact(ms: f64) -> String {
    if ms >= 10_000.0 {
        format!("{:.1}s", ms / 1000.0)
    } else if ms >= 1000.0 {
        format!("{:.2}s", ms / 1000.0)
    } else {
        format!("{ms:.0}ms")
    }
}

fn fmt_int_commas(n: u64) -> String {
    let s = n.to_string();
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    for (i, ch) in s.chars().enumerate() {
        if i > 0 && (s.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(ch);
    }
    out
}

fn cell_peak_1s(c: &DecodeCellResult) -> f64 {
    c.answer_peak_1s_agg_tok_s
        .or(c.peak_1s_agg_tok_s)
        .unwrap_or(c.aggregate_tok_s)
}

fn short_eval_name(id: &str) -> &str {
    match id {
        "hotel-lights" => "Hotel",
        "estonia" => "Estonia",
        "estonia-long" => "Estonia+",
        "lavd-test" => "LAVD",
        "needle-checksum" => "Needle",
        other => other,
    }
}

fn short_eval_label(k: &str) -> &str {
    match k {
        "decoy" => "dcy",
        "not_stated" => "n/s",
        "truncated" => "trn",
        "near_miss" => "3330",
        "wrong_checksum" => "sum",
        "wrong_facts" => "fct",
        "ambiguous" => "amb",
        "near" => "near",
        "fail" => "fail",
        other => other,
    }
}

fn short_domain(d: crate::models::DecodeDomain) -> &'static str {
    match d {
        crate::models::DecodeDomain::Prose => "Prose",
        crate::models::DecodeDomain::Stem => "STEM",
        crate::models::DecodeDomain::Business => "Biz",
        crate::models::DecodeDomain::Coding => "Code",
    }
}

fn summarize_hardware(topo: &ClusterTopology, telemetry: Option<&TelemetrySummary>) -> String {
    let active = topo.active_flare_gpus();
    let gpu_desc = if !active.is_empty() {
        let first = active[0];
        let count_prefix = if active.len() > 1 {
            format!("{}× ", active.len())
        } else {
            String::new()
        };
        let host_count = {
            let mut hs: Vec<&str> = active.iter().map(|g| g.host.as_str()).collect();
            hs.sort_unstable();
            hs.dedup();
            hs.len()
        };
        let host_suffix = if host_count > 1 {
            if topo.mode == "orbit" {
                format!(" across {host_count} hosts (Orbit)")
            } else {
                format!(" across {host_count} hosts")
            }
        } else {
            String::new()
        };
        format!(
            "**{count_prefix}{}** `{}`{host_suffix}",
            short_gpu_name(&first.name),
            first.revision
        )
    } else if let Some(first) = topo.hosts.iter().flat_map(|h| h.gpus.iter()).next() {
        format!("**{}** `{}`", short_gpu_name(&first.name), first.revision)
    } else if let Some(g) = telemetry.and_then(|t| {
        t.per_gpu
            .iter()
            .find(|g| g.used_by_flare)
            .or(t.per_gpu.first())
    }) {
        format!("**{}** `{}`", short_gpu_name(&g.name), g.revision)
    } else {
        format!("**{}**", topo.mode)
    };

    if let Some(tel) = telemetry
        && let Some(g) = tel.per_gpu.iter().find(|g| g.used_by_flare).or(tel.per_gpu.first())
    {
        let mut extras = Vec::new();
        if let (Some(avg_w), Some(pk_w)) = (g.avg_power_w, g.peak_power_w) {
            extras.push(format!("`{avg_w:.0}W` avg / `{pk_w:.0}W` pk"));
        }
        if let Some(t) = g.peak_temp_c {
            extras.push(format!("`{t}°C`"));
        }
        if let Some(clk) = g.avg_clock_mhz {
            extras.push(format!("`{clk:.0} MHz`"));
        }
        if !tel.throttle_events.is_empty() {
            let has_thermal = tel
                .throttle_events
                .iter()
                .any(|e| e.contains("thermal") || e.contains("hw-"));
            extras.push(if has_thermal {
                "⚠ **THERMAL**".into()
            } else {
                "⚠ `pwr-cap`".into()
            });
        }
        if !extras.is_empty() {
            return format!("{gpu_desc} — {}", extras.join(" · "));
        }
    }

    gpu_desc
}

fn short_gpu_name(name: &str) -> &str {
    name.split(" (").next().unwrap_or(name)
}

fn fmt_tok_k(n: usize) -> String {
    if n >= 1024 && n % 1024 == 0 {
        format!("{}K", n / 1024)
    } else {
        format!("{n}")
    }
}

fn short_prefill_label(p: &PrefillPointResult) -> String {
    if p.category == "power_of_2" {
        return truncate_chars(&p.label, 6);
    }
    let n = p.target_tokens;
    if n <= 99_999 {
        n.to_string()
    } else {
        format!("{}K", n / 1024)
    }
}

fn truncate_chars(s: &str, max: usize) -> String {
    s.chars().take(max).collect()
}

/// Copies `text` to the system clipboard using `wl-copy`, `xclip`, `xsel`, `pbcopy`,
/// or OSC 52 terminal escape sequence (for SSH/tmux). Returns the backend name used.
pub fn copy_to_clipboard(text: &str) -> Result<&'static str> {
    let candidates: &[(&str, &[&str])] = &[
        ("wl-copy", &[]),
        ("xclip", &["-selection", "clipboard"]),
        ("xsel", &["--clipboard", "--input"]),
        ("pbcopy", &[]),
    ];

    for &(bin, args) in candidates {
        if let Ok(mut child) = Command::new(bin)
            .args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
        {
            if let Some(mut stdin) = child.stdin.take()
                && stdin.write_all(text.as_bytes()).is_ok()
            {
                drop(stdin);
                // Note: wl-copy forks a daemon immediately after stdin closes; wait() returns fast.
                if let Ok(status) = child.wait()
                    && status.success()
                {
                    return Ok(bin);
                }
            } else {
                let _ = child.kill();
                let _ = child.wait();
            }
        }
    }

    // Fallback: OSC 52 clipboard escape sequence (works in modern terminals & over SSH)
    let b64 = base64::engine::general_purpose::STANDARD.encode(text.as_bytes());
    let seq = if std::env::var_os("TMUX").is_some() {
        format!("\x1bPtmux;\x1b\x1b]52;c;{b64}\x07\x1b\\")
    } else {
        format!("\x1b]52;c;{b64}\x07")
    };
    let mut stdout = std::io::stdout();
    if stdout.write_all(seq.as_bytes()).is_ok() && stdout.flush().is_ok() {
        return Ok("OSC-52");
    }

    bail!("no clipboard tool available (tried wl-copy, xclip, xsel, pbcopy, OSC-52)")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cli::{Profile, SuiteKind};

    #[test]
    fn discord_summary_fits_under_discord_limit() {
        let cfg = RunConfig {
            seed: 42,
            profile: Profile::Full,
            max_concurrency: 16,
            concurrency_levels: vec![1, 2, 4, 8, 16],
            max_prefill_tokens: 131_072,
            decode_tokens: 777,
            c1_decode_tokens: 2025,
            decode_temperature: None,
            no_thinking: false,
            thinking_budget: None,
            agg_mode: crate::cli::AggMode::Overlap,
            suites: vec![SuiteKind::All],
            save_trace: None,
            replay_trace: None,
            json_out: None,
            eval: Default::default(),
        };
        let topo = ClusterTopology {
            mode: "local-nvml".into(),
            ..Default::default()
        };
        let out = format_discord_summary(&DiscordSummaryInput {
            model_id: "Inkling-2-Mini",
            max_model_len: Some(1_048_576),
            prefill_chunk_size: Some(8192),
            effective_temp: None,
            config: &cfg,
            topology: &topo,
            telemetry: None,
            smoke_checks: &[],
            prefill_points: &[],
            prefix_cache: None,
            deep_context: &[],
            decode_cells: &[],
            mixed: None,
            tetris: None,
            evals: &[],
            tool_eval: None,
            speed_bench: None,
        });
        assert!(out.contains("Astrolabe"));
        assert!(out.contains("Inkling-2-Mini"));
        assert!(out.chars().count() <= DISCORD_MAX_CHARS);
    }

    #[test]
    fn includes_non_pow2_peak_prefill_point_in_table() {
        let cfg = RunConfig {
            seed: 42,
            profile: Profile::Full,
            max_concurrency: 16,
            concurrency_levels: vec![1, 2, 4],
            max_prefill_tokens: 32_768,
            decode_tokens: 777,
            c1_decode_tokens: 2025,
            decode_temperature: None,
            no_thinking: false,
            thinking_budget: None,
            agg_mode: crate::cli::AggMode::Overlap,
            suites: vec![SuiteKind::Prefill],
            save_trace: None,
            replay_trace: None,
            json_out: None,
            eval: Default::default(),
        };
        let topo = ClusterTopology::default();
        let pts = vec![
            PrefillPointResult {
                label: "16K".into(),
                category: "power_of_2".into(),
                target_tokens: 16384,
                actual_prompt_tokens: Some(16384),
                actual_prefilled_tokens: Some(16384),
                completion_tokens: Some(16),
                ttft_ms: Some(5200.0),
                prefill_tok_s: Some(3150.0),
                decode_tok_s: None,
                decode_steps_per_sec: None,
                reused_tokens_delta: 0,
                host_reused_tokens_delta: 0,
                verified_cold: true,
                needle_expected: "A".into(),
                needle_matched: true,
                hygiene_clean: true,
                ok: true,
                error: None,
            },
            PrefillPointResult {
                label: "2xchunk+1 (16385)".into(),
                category: "boundary".into(),
                target_tokens: 16385,
                actual_prompt_tokens: Some(16385),
                actual_prefilled_tokens: Some(16385),
                completion_tokens: Some(16),
                ttft_ms: Some(5040.0),
                prefill_tok_s: Some(3251.0),
                decode_tok_s: None,
                decode_steps_per_sec: None,
                reused_tokens_delta: 0,
                host_reused_tokens_delta: 0,
                verified_cold: true,
                needle_expected: "B".into(),
                needle_matched: true,
                hygiene_clean: true,
                ok: true,
                error: None,
            },
        ];
        let out = format_discord_summary(&DiscordSummaryInput {
            model_id: "Inkling-2-Mini",
            max_model_len: None,
            prefill_chunk_size: None,
            effective_temp: None,
            config: &cfg,
            topology: &topo,
            telemetry: None,
            smoke_checks: &[],
            prefill_points: &pts,
            prefix_cache: None,
            deep_context: &[],
            decode_cells: &[],
            mixed: None,
            tetris: None,
            evals: &[],
            tool_eval: None,
            speed_bench: None,
        });
        assert!(out.contains("**Prefill** `3,251 t/s`"));
        assert!(out.contains("16385"));
        assert!(out.contains("3,251★"));
    }

    #[test]
    fn discord_shows_fixed_temp_and_clean_mixed_without_zero_itl() {
        let cfg = RunConfig {
            seed: 42,
            profile: Profile::Standard,
            max_concurrency: 1,
            concurrency_levels: vec![1],
            max_prefill_tokens: 32_768,
            decode_tokens: 777,
            c1_decode_tokens: 2025,
            decode_temperature: Some(0.0),
            no_thinking: false,
            thinking_budget: None,
            agg_mode: crate::cli::AggMode::Overlap,
            suites: vec![SuiteKind::Mixed],
            save_trace: None,
            replay_trace: None,
            json_out: None,
            eval: Default::default(),
        };
        let model = crate::models::ModelInfo {
            id: "Amazon-Ergo".into(),
            default_temperature: Some(1.0),
            temperature_range: None,
            has_sampling_ranges: true,
            ..Default::default()
        };
        let topo = ClusterTopology {
            mode: "local-nvml".into(),
            hosts: vec![crate::models::HostTopology {
                host: "gracie".into(),
                address: Some("127.0.0.1".into()),
                source: "local-nvml".into(),
                reachable: true,
                error: None,
                gpus: vec![crate::models::GpuTelemetry {
                    host: "gracie".into(),
                    index: 1,
                    uuid: "GPU-1".into(),
                    name: "NVIDIA GB300".into(),
                    revision: "gb300".into(),
                    used_by_flare: false,
                    ..Default::default()
                }],
            }],
            ..Default::default()
        };
        let mixed = MixedSuiteResult {
            concurrency: 1,
            trace_events_total: 2,
            trace_sha256: "abcdef1234567890".into(),
            trace_path_used: None,
            wall_s: 6.0,
            requests_ok: 2,
            requests_failed: 0,
            http_429_5xx: 0,
            malformed_sse_chunks: 0,
            hygiene_issues: 0,
            needle_checks_total: 0,
            needle_checks_passed: 0,
            aggregate_tok_s: 13.3,
            peak_1s_agg_tok_s: Some(54.0),
            ttft_ms: Default::default(),
            itl_ms: Default::default(),
            decode_tok_s: crate::models::SummaryStats {
                count: 2,
                mean: 58.2,
                ..Default::default()
            },
            verify_steps_per_sec: Some(4.2),
            peak_1s_verify_steps_per_sec: None,
            mtp_acceptance_rate: None,
            peak_active: 1,
            peak_pending: 0,
            min_free_pages: None,
            per_kind_itl_max_ms: Default::default(),
            error_samples: vec![],
            metrics_delta: None,
        };
        let out = format_discord_summary(&DiscordSummaryInput {
            model_id: &model.id,
            max_model_len: Some(147_456),
            prefill_chunk_size: Some(4096),
            effective_temp: Some(model.resolve_temperature(cfg.decode_temperature)),
            config: &cfg,
            topology: &topo,
            telemetry: None,
            smoke_checks: &[],
            prefill_points: &[],
            prefix_cache: None,
            deep_context: &[],
            decode_cells: &[],
            mixed: Some(&mixed),
            tetris: None,
            evals: &[],
            tool_eval: None,
            speed_bench: None,
        });
        assert!(out.contains("**NVIDIA GB300** `gb300`"));
        assert!(out.contains("T `1.0` *(clamped)*"));
        assert!(out.contains("13.3 agg (58.2/req"));
        assert!(out.contains("ITL p95/max -- / --"));
        assert!(!out.contains("0ms / 0ms"));
    }

    #[test]
    fn discord_renders_speed_bench_pills_and_tables() {
        let cfg = RunConfig {
            seed: 42,
            profile: Profile::Standard,
            max_concurrency: 8,
            concurrency_levels: vec![1, 8],
            max_prefill_tokens: 32_768,
            decode_tokens: 777,
            c1_decode_tokens: 2025,
            decode_temperature: None,
            no_thinking: false,
            thinking_budget: None,
            agg_mode: crate::cli::AggMode::Overlap,
            suites: vec![SuiteKind::SpeedBench, SuiteKind::SpeedBenchThroughput],
            save_trace: None,
            replay_trace: None,
            json_out: None,
            eval: Default::default(),
        };
        let sb = SpeedBenchResult {
            ok: true,
            macro_acceptance_len: Some(3.14),
            macro_mtp_acceptance_rate: Some(0.68),
            macro_decode_tok_s: Some(74.2),
            qualitative: vec![crate::models::SpeedBenchCategoryCell {
                category: "coding".into(),
                prompts_total: 5,
                prompts_ok: 5,
                mean_acceptance_len: Some(3.85),
                mtp_acceptance_rate: Some(0.76),
                verify_steps_per_sec: Some(22.1),
                request_decode_tok_s: crate::models::SummaryStats {
                    count: 5,
                    mean: 85.1,
                    ..Default::default()
                },
                ..Default::default()
            }],
            throughput: vec![crate::models::SpeedBenchThroughputCell {
                isl_label: "16k".into(),
                isl_target_tokens: 16384,
                entropy_tier: "low_entropy".into(),
                concurrency: 8,
                aggregate_tok_s: 412.5,
                mean_acceptance_len: Some(3.40),
                mtp_acceptance_rate: Some(0.71),
                request_decode_tok_s: crate::models::SummaryStats {
                    count: 8,
                    mean: 51.5,
                    ..Default::default()
                },
                itl_ms: crate::models::SummaryStats {
                    count: 100,
                    p95: 24.0,
                    ..Default::default()
                },
                ..Default::default()
            }],
            ..Default::default()
        };
        let topo = ClusterTopology::default();
        let out = format_discord_summary(&DiscordSummaryInput {
            model_id: "Amazon-Ergo",
            max_model_len: Some(147_456),
            prefill_chunk_size: Some(4096),
            effective_temp: None,
            config: &cfg,
            topology: &topo,
            telemetry: None,
            smoke_checks: &[],
            prefill_points: &[],
            prefix_cache: None,
            deep_context: &[],
            decode_cells: &[],
            mixed: None,
            tetris: None,
            evals: &[],
            tool_eval: None,
            speed_bench: Some(&sb),
        });
        assert!(out.contains("**SPEED-Qual** `τ=3.14` *(68% MTP)*"));
        assert!(out.contains("**SPEED-TP** `412.5 t/s` *(16K·C8)*"));
        assert!(out.contains("SPEED-BENCH · Qualitative"));
        assert!(out.contains("SPEED-BENCH · Throughput"));
        assert!(out.chars().count() <= DISCORD_MAX_CHARS);
    }
}
