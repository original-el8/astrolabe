//! Dataset loader and on-demand auto-preparer for NVIDIA SPEED-Bench (`nvidia/SPEED-Bench`).
//!
//! Respects the NVIDIA Evaluation Dataset License Agreement: no SPEED-Bench prompt data is
//! bundled in Astrolabe. Datasets are loaded from `--speed-bench-data` or cached locally under
//! `~/.cache/astrolabe/speed-bench/` using NVIDIA's Apache-2.0 `specdec_bench` preparation logic
//! pinned at a specific `NVIDIA/Model-Optimizer` commit.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::{Context, Result, anyhow, bail};
use serde::{Deserialize, Deserializer, Serialize};
use tokio::process::Command;

use crate::suites::SuiteEvent;

pub const TURNS_PLACEHOLDER: &str =
    "FULL BENCHMARK DATA SHOULD BE FETCHED FROM THE SOURCE USING SPECDEC_BENCH";

pub const MODEL_OPT_PINNED_REF: &str = "2b33d15b9c0fb8a8a954c389c6305084917fc46c";
const MODEL_OPT_RAW_BASE: &str = "https://raw.githubusercontent.com/NVIDIA/Model-Optimizer";
const VENV_DEPS_VERSION: &str = "v2";
const VENV_PIP_PACKAGES: &[&str] = &[
    "datasets>=3.1.0",
    "pandas",
    "tiktoken>=0.12.0",
    "pyarrow",
    "aiohttp",
    "requests",
];

pub const QUALITATIVE_CATEGORY_ORDER: &[&str] = &[
    "coding",
    "math",
    "stem",
    "reasoning",
    "rag",
    "qa",
    "summarization",
    "writing",
    "roleplay",
    "humanities",
    "multilingual",
];

pub const THROUGHPUT_ENTROPY_ORDER: &[&str] = &["low_entropy", "mixed", "high_entropy"];

pub const THROUGHPUT_ISLS: &[(&str, &str, usize)] = &[
    ("1k", "throughput_1k", 1_024),
    ("2k", "throughput_2k", 2_048),
    ("8k", "throughput_8k", 8_192),
    ("16k", "throughput_16k", 16_384),
    ("32k", "throughput_32k", 32_768),
    ("100k", "throughput_100k", 102_400),
];

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SpeedBenchRecord {
    #[serde(default, deserialize_with = "de_string_or_int")]
    pub question_id: String,
    #[serde(default)]
    pub category: String,
    #[serde(default)]
    pub sub_category: Option<String>,
    #[serde(default)]
    pub turns: Vec<String>,
    #[serde(default)]
    pub source: Option<String>,
}

fn de_string_or_int<'de, D>(deserializer: D) -> std::result::Result<String, D::Error>
where
    D: Deserializer<'de>,
{
    let val = serde_json::Value::deserialize(deserializer)?;
    match val {
        serde_json::Value::String(s) => Ok(s),
        serde_json::Value::Number(n) => Ok(n.to_string()),
        serde_json::Value::Null => Ok(String::new()),
        other => Ok(other.to_string()),
    }
}

#[derive(Clone, Debug)]
pub struct LoadedSpeedSplit {
    pub source_label: String,
    pub records: Vec<SpeedBenchRecord>,
    pub skipped_placeholder_count: usize,
}

pub fn normalize_isl_spec(raw: &str) -> Option<(&'static str, &'static str, usize)> {
    let clean = raw
        .trim()
        .to_ascii_lowercase()
        .trim_start_matches("throughput_")
        .to_string();
    THROUGHPUT_ISLS
        .iter()
        .copied()
        .find(|&(lbl, cfg, _)| clean == lbl || clean == cfg)
}

pub fn cache_root() -> Result<PathBuf> {
    if let Ok(override_dir) = std::env::var("ASTROLABE_CACHE_DIR")
        && !override_dir.trim().is_empty()
    {
        return Ok(PathBuf::from(override_dir).join("speed-bench"));
    }
    let home = std::env::var_os("HOME")
        .map(PathBuf::from)
        .context("HOME is not set; pass --speed-bench-data <PATH> explicitly")?;
    Ok(home.join(".cache/astrolabe/speed-bench"))
}

/// Resolves, optionally auto-prepares, and loads a SPEED-Bench split (`qualitative` or `throughput_*`).
pub async fn load_speed_bench_split(
    config_name: &str,
    explicit_path: Option<&Path>,
    skip_gated: bool,
    emit: &(dyn Fn(SuiteEvent) + Send + Sync),
) -> Result<LoadedSpeedSplit> {
    // 1. Explicit `--speed-bench-data` file or directory
    if let Some(p) = explicit_path {
        let resolved = find_explicit_split_file(p, config_name)?;
        emit(SuiteEvent::Status(format!(
            "SPEED-Bench ({config_name}): loading local data {}",
            resolved.display()
        )));
        let raw_records = load_records_from_file(&resolved).await?;
        return validate_and_filter_records(
            config_name,
            resolved.display().to_string(),
            raw_records,
            skip_gated,
        );
    }

    // 2. Local Astrolabe cache
    let root = cache_root()?;
    let split_dir = root.join(config_name);
    let jsonl_path = split_dir.join("test.jsonl");
    let skip_marker = split_dir.join(".skip_gated");

    if jsonl_path.is_file() {
        let cached_was_skip_gated = skip_marker.is_file();
        if skip_gated || !cached_was_skip_gated {
            emit(SuiteEvent::Status(format!(
                "SPEED-Bench ({config_name}): using cached dataset {}",
                jsonl_path.display()
            )));
            let raw_records = parse_jsonl_file(&jsonl_path)?;
            if let Ok(loaded) = validate_and_filter_records(
                config_name,
                jsonl_path.display().to_string(),
                raw_records,
                skip_gated,
            ) {
                return Ok(loaded);
            }
        }
    }

    // 3. Auto-prepare via pinned NVIDIA `specdec_bench` Python helper in isolated cached venv
    emit(SuiteEvent::Status(format!(
        "SPEED-Bench ({config_name}): preparing dataset into {} (first-time setup)...",
        split_dir.display()
    )));
    prepare_split_in_cache(&root, config_name, skip_gated, emit).await?;

    let raw_records = parse_jsonl_file(&jsonl_path)
        .with_context(|| format!("prepared file missing at {}", jsonl_path.display()))?;
    validate_and_filter_records(
        config_name,
        jsonl_path.display().to_string(),
        raw_records,
        skip_gated,
    )
}

fn find_explicit_split_file(path: &Path, config_name: &str) -> Result<PathBuf> {
    if path.is_file() {
        return Ok(path.to_path_buf());
    }
    if !path.is_dir() {
        bail!("--speed-bench-data path does not exist: {}", path.display());
    }
    let candidates = [
        path.join(config_name).join("test.jsonl"),
        path.join("speed").join(config_name).join("test.jsonl"),
        path.join(format!("{config_name}.jsonl")),
        path.join("test.jsonl"),
        path.join(config_name).join("test.parquet"),
        path.join("speed").join(config_name).join("test.parquet"),
        path.join(format!("{config_name}.parquet")),
        path.join("test.parquet"),
    ];
    for c in &candidates {
        if c.is_file() {
            return Ok(c.clone());
        }
    }
    bail!(
        "could not find `{config_name}` test.jsonl or test.parquet inside {}",
        path.display()
    )
}

async fn load_records_from_file(path: &Path) -> Result<Vec<SpeedBenchRecord>> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if ext == "parquet" {
        return parse_parquet_via_python(path).await;
    }
    parse_jsonl_file(path)
}

pub fn parse_jsonl_file(path: &Path) -> Result<Vec<SpeedBenchRecord>> {
    let text = fs::read_to_string(path)
        .with_context(|| format!("failed reading SPEED-Bench JSONL {}", path.display()))?;
    parse_jsonl_str(&text)
}

pub fn parse_jsonl_str(text: &str) -> Result<Vec<SpeedBenchRecord>> {
    let mut out = Vec::new();
    for (idx, line) in text.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let rec: SpeedBenchRecord = serde_json::from_str(trimmed)
            .with_context(|| format!("invalid JSONL on line {}", idx + 1))?;
        out.push(rec);
    }
    Ok(out)
}

pub fn is_placeholder_record(rec: &SpeedBenchRecord) -> bool {
    rec.turns.is_empty()
        || rec
            .turns
            .iter()
            .any(|t| t.trim().is_empty() || t.trim_start().starts_with(TURNS_PLACEHOLDER))
}

pub fn validate_and_filter_records(
    config_name: &str,
    source_label: String,
    raw: Vec<SpeedBenchRecord>,
    skip_gated: bool,
) -> Result<LoadedSpeedSplit> {
    let mut records = Vec::with_capacity(raw.len());
    let mut skipped_placeholder_count = 0usize;
    let mut sample_unresolved: Option<(String, String)> = None;

    for rec in raw {
        if is_placeholder_record(&rec) {
            skipped_placeholder_count += 1;
            if sample_unresolved.is_none() {
                sample_unresolved = Some((
                    rec.question_id.clone(),
                    rec.source.clone().unwrap_or_else(|| rec.category.clone()),
                ));
            }
        } else {
            records.push(rec);
        }
    }

    if skipped_placeholder_count > 0 && !skip_gated {
        let (qid, src) = sample_unresolved.unwrap_or_default();
        bail!(
            "SPEED-Bench `{config_name}` has {skipped_placeholder_count} unresolved placeholder row(s) \
             (e.g. question_id={qid}, source={src}). Authenticate with Hugging Face (`hf auth login` / `HF_TOKEN`) \
             and accept gated dataset terms (e.g. https://huggingface.co/datasets/cais/hle), \
             or re-run with `--speed-bench-skip-gated` to skip gated rows."
        );
    }

    if records.is_empty() {
        bail!("SPEED-Bench `{config_name}` loaded 0 usable prompts from {source_label}");
    }

    Ok(LoadedSpeedSplit {
        source_label,
        records,
        skipped_placeholder_count,
    })
}

/// Groups records into ordered category buckets with deterministic per-category sampling.
/// `per_category = None` or `Some(0)` keeps all records in each selected category.
pub fn group_and_select_by_category(
    records: &[SpeedBenchRecord],
    preferred_order: &[&str],
    category_filter: &[String],
    per_category: Option<usize>,
) -> Vec<(String, Vec<SpeedBenchRecord>)> {
    let filter_lower: Vec<String> = category_filter
        .iter()
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty())
        .collect();

    let mut by_cat: BTreeMap<String, Vec<SpeedBenchRecord>> = BTreeMap::new();
    for rec in records {
        let cat = rec.category.trim().to_ascii_lowercase();
        let cat_key = if cat.is_empty() {
            "uncategorized".to_string()
        } else {
            cat
        };
        if !filter_lower.is_empty() && !filter_lower.iter().any(|f| f == &cat_key) {
            continue;
        }
        by_cat.entry(cat_key).or_default().push(rec.clone());
    }

    let cap = per_category.filter(|&n| n > 0);
    let mut ordered_out = Vec::new();

    for &pref in preferred_order {
        if let Some(mut list) = by_cat.remove(pref) {
            if let Some(n) = cap {
                list.truncate(n);
            }
            if !list.is_empty() {
                ordered_out.push((pref.to_string(), list));
            }
        }
    }
    for (cat, mut list) in by_cat {
        if let Some(n) = cap {
            list.truncate(n);
        }
        if !list.is_empty() {
            ordered_out.push((cat, list));
        }
    }
    ordered_out
}

async fn parse_parquet_via_python(parquet_path: &Path) -> Result<Vec<SpeedBenchRecord>> {
    let root = cache_root().ok();
    let py = root
        .as_ref()
        .map(|r| r.join("venv/bin/python"))
        .filter(|p| p.is_file())
        .unwrap_or_else(|| PathBuf::from("python3"));

    let script = r#"
import json, sys, pandas as pd
df = pd.read_parquet(sys.argv[1])
for rec in df.to_dict(orient="records"):
    turns = rec.get("turns")
    if hasattr(turns, "tolist"):
        turns = turns.tolist()
    out = {
        "question_id": str(rec.get("question_id", "")),
        "category": str(rec.get("category", "")),
        "sub_category": None if pd.isna(rec.get("sub_category")) else str(rec.get("sub_category")),
        "turns": [str(t) for t in (turns or [])],
        "source": None if pd.isna(rec.get("source")) else str(rec.get("source")),
    }
    print(json.dumps(out, ensure_ascii=False))
"#;
    let out = Command::new(&py)
        .args(["-c", script])
        .arg(parquet_path)
        .output()
        .await
        .with_context(|| format!("failed running python parquet reader on {}", parquet_path.display()))?;
    if !out.status.success() {
        bail!(
            "cannot read parquet {} via {}: {}",
            parquet_path.display(),
            py.display(),
            String::from_utf8_lossy(&out.stderr).trim()
        );
    }
    parse_jsonl_str(&String::from_utf8_lossy(&out.stdout))
}

async fn prepare_split_in_cache(
    root: &Path,
    config_name: &str,
    skip_gated: bool,
    emit: &(dyn Fn(SuiteEvent) + Send + Sync),
) -> Result<()> {
    fs::create_dir_all(root)?;

    // 1. Fetch pinned `base.py` and `speed.py` (Apache-2.0) into cache/src/specdec_bench/datasets/
    let ds_dir = root.join("src/specdec_bench/datasets");
    let base_py = ds_dir.join("base.py");
    let speed_py = ds_dir.join("speed.py");
    let ref_marker = root.join("src/.pinned_ref");
    let ref_ok = fs::read_to_string(&ref_marker)
        .map(|s| s.trim() == MODEL_OPT_PINNED_REF)
        .unwrap_or(false);

    if !ref_ok || !base_py.is_file() || !speed_py.is_file() {
        fs::create_dir_all(&ds_dir)?;
        fs::write(root.join("src/specdec_bench/__init__.py"), "")?;
        fs::write(ds_dir.join("__init__.py"), "")?;

        let client = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(10))
            .timeout(Duration::from_secs(30))
            .user_agent(format!("astrolabe/{}", env!("CARGO_PKG_VERSION")))
            .build()?;

        emit(SuiteEvent::Status(format!(
            "SPEED-Bench: fetching NVIDIA specdec_bench loader ({:.10})...",
            MODEL_OPT_PINNED_REF
        )));

        for (file, dest) in [("base.py", &base_py), ("speed.py", &speed_py)] {
            let url = format!(
                "{MODEL_OPT_RAW_BASE}/{MODEL_OPT_PINNED_REF}/examples/specdec_bench/specdec_bench/datasets/{file}"
            );
            let body = client
                .get(&url)
                .send()
                .await
                .with_context(|| format!("failed downloading {url}"))?
                .error_for_status()
                .with_context(|| format!("HTTP error downloading {url}"))?
                .text()
                .await?;
            fs::write(dest, body)?;
        }
        fs::write(&ref_marker, format!("{MODEL_OPT_PINNED_REF}\n"))?;
    }

    // 2. Ensure isolated Python venv with `datasets`, `pandas`, `tiktoken`, `pyarrow`, `aiohttp`, `requests`
    // (`fsspec`'s HTTPFileSystem requires both `requests` and `aiohttp` when loading upstream
    // HTTPS JSONL/JSON files such as LiveCodeBench/RoleBench/CoSER; `datasets>=5` no longer
    // pulls in `aiohttp` automatically).
    let venv_dir = root.join("venv");
    let venv_py = venv_dir.join("bin/python");
    let venv_pip = venv_dir.join("bin/pip");
    let deps_marker = venv_dir.join(".deps_ready");
    let venv_missing = venv_needs_create(&venv_dir);
    if venv_missing {
        if venv_dir.exists() {
            let _ = fs::remove_dir_all(&venv_dir);
        }
        let host_py = find_python310_plus().await?;
        emit(SuiteEvent::Status(format!(
            "SPEED-Bench: creating isolated venv with {host_py} (one-time setup)..."
        )));
        let mk = Command::new(&host_py)
            .args(["-m", "venv"])
            .arg(&venv_dir)
            .output()
            .await
            .context("failed to run python -m venv")?;
        if !mk.status.success() {
            bail!(
                "python -m venv failed: {}",
                String::from_utf8_lossy(&mk.stderr).trim()
            );
        }
    }
    if venv_missing || !deps_marker_matches(&deps_marker) {
        emit(SuiteEvent::Status(
            "SPEED-Bench: installing datasets/pandas/tiktoken/pyarrow/aiohttp into cache venv..."
                .into(),
        ));
        let inst = Command::new(&venv_pip)
            .args(["install", "--disable-pip-version-check", "--no-input"])
            .args(VENV_PIP_PACKAGES)
            .output()
            .await
            .context("failed running pip install for SPEED-Bench")?;
        if !inst.status.success() {
            let stderr = String::from_utf8_lossy(&inst.stderr);
            let tail: Vec<&str> = stderr.lines().rev().take(8).collect();
            bail!(
                "pip install for SPEED-Bench failed: {}",
                tail.into_iter().rev().collect::<Vec<_>>().join(" | ")
            );
        }
        fs::write(&deps_marker, format!("{VENV_DEPS_VERSION}\n"))?;
    }

    // 3. Run NVIDIA's `SPEEDBench.prepare_data(...)` and emit `test.jsonl`
    let split_dir = root.join(config_name);
    fs::create_dir_all(&split_dir)?;
    let out_jsonl = split_dir.join("test.jsonl");
    let skip_marker = split_dir.join(".skip_gated");

    let driver = r#"
import json, sys
from pathlib import Path

src_root = sys.argv[1]
config_name = sys.argv[2]
out_dir = Path(sys.argv[3])
skip_gated = sys.argv[4] == "1"

sys.path.insert(0, src_root)
from specdec_bench.datasets.speed import SPEEDBench

if skip_gated:
    orig_fetch = SPEEDBench._fetch_all_turns_data
    def safe_fetch(self, example, speed_config):
        try:
            return orig_fetch(self, example, speed_config)
        except Exception as exc:
            msg = str(exc).lower()
            if any(k in msg for k in ("gated", "401", "403", "authenticated", "datasetnotfounderror", "cais/hle")):
                return example
            raise
    SPEEDBench._fetch_all_turns_data = safe_fetch

inst = SPEEDBench(config_name=config_name, _prepare_mode=True)
out_dir.mkdir(parents=True, exist_ok=True)
jsonl_path = out_dir / "test.jsonl"
with jsonl_path.open("w", encoding="utf-8") as f:
    for row in inst._resolved_dataset:
        rec = {
            "question_id": str(row.get("question_id", "")),
            "category": str(row.get("category", "")),
            "sub_category": row.get("sub_category"),
            "turns": list(row.get("turns") or []),
            "source": row.get("source"),
        }
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
print(f"Wrote {len(inst._resolved_dataset)} rows to {jsonl_path}")
"#;

    emit(SuiteEvent::Status(format!(
        "SPEED-Bench ({config_name}): downloading & resolving upstream prompts via Hugging Face..."
    )));
    let run = Command::new(&venv_py)
        .args(["-c", driver])
        .arg(root.join("src"))
        .arg(config_name)
        .arg(&split_dir)
        .arg(if skip_gated { "1" } else { "0" })
        .output()
        .await
        .context("failed executing SPEED-Bench prepare script")?;

    if !run.status.success() {
        let stderr = String::from_utf8_lossy(&run.stderr);
        let lower = stderr.to_ascii_lowercase();
        if lower.contains("gated")
            || lower.contains("cais/hle")
            || lower.contains("401")
            || lower.contains("403")
        {
            bail!(
                "SPEED-Bench `{config_name}` requires Hugging Face access to a gated upstream dataset \
                 (e.g. `cais/hle`). Run `hf auth login` (or set `HF_TOKEN`) after accepting its terms, \
                 or re-run with `--speed-bench-skip-gated` to skip gated rows."
            );
        }
        let tail: Vec<&str> = stderr.lines().rev().take(8).collect();
        return Err(anyhow!(
            "SPEED-Bench prepare failed for `{config_name}`: {}",
            tail.into_iter().rev().collect::<Vec<_>>().join(" | ")
        ));
    }

    if !out_jsonl.is_file() {
        bail!(
            "SPEED-Bench prepare finished without creating {}",
            out_jsonl.display()
        );
    }
    if skip_gated {
        let _ = fs::write(&skip_marker, "1\n");
    } else {
        let _ = fs::remove_file(&skip_marker);
    }
    Ok(())
}

fn venv_needs_create(venv_dir: &Path) -> bool {
    !venv_dir.join("bin/python").is_file() || !venv_dir.join("bin/pip").is_file()
}

fn deps_marker_matches(marker: &Path) -> bool {
    fs::read_to_string(marker)
        .map(|s| s.trim() == VENV_DEPS_VERSION)
        .unwrap_or(false)
}

async fn find_python310_plus() -> Result<String> {
    for cand in ["python3.13", "python3.12", "python3.11", "python3.10", "python3"] {
        if let Ok(out) = Command::new(cand)
            .args([
                "-c",
                "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)",
            ])
            .output()
            .await
            && out.status.success()
        {
            return Ok(cand.to_string());
        }
    }
    bail!("Python 3.10+ is required to auto-prepare SPEED-Bench (or pass --speed-bench-data <PATH>)")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_jsonl_and_enforces_placeholder_policy() {
        let sample = format!(
            concat!(
                r#"{{"question_id": 1, "category": "coding", "turns": ["Write quicksort in Rust."]}}"#,
                "\n",
                r#"{{"question_id": "2", "category": "reasoning", "source": "cais/hle", "turns": ["{ph}"]}}"#,
                "\n",
                r#"{{"question_id": "3", "category": "writing", "turns": ["Draft a short poem.", "Now translate to French."]}}"#,
                "\n"
            ),
            ph = TURNS_PLACEHOLDER
        );
        let parsed = parse_jsonl_str(&sample).unwrap();
        assert_eq!(parsed.len(), 3);
        assert_eq!(parsed[0].question_id, "1");
        assert_eq!(parsed[2].turns.len(), 2);

        // Strict mode must reject placeholder rows
        let strict = validate_and_filter_records("qualitative", "mem".into(), parsed.clone(), false);
        assert!(strict.is_err());

        // Skip-gated mode drops placeholder rows and records exact skipped count
        let skipped = validate_and_filter_records("qualitative", "mem".into(), parsed, true).unwrap();
        assert_eq!(skipped.records.len(), 2);
        assert_eq!(skipped.skipped_placeholder_count, 1);
    }

    #[test]
    fn groups_and_caps_categories_deterministically() {
        let recs = vec![
            SpeedBenchRecord {
                question_id: "w1".into(),
                category: "writing".into(),
                sub_category: None,
                turns: vec!["a".into()],
                source: None,
            },
            SpeedBenchRecord {
                question_id: "c1".into(),
                category: "coding".into(),
                sub_category: None,
                turns: vec!["b".into()],
                source: None,
            },
            SpeedBenchRecord {
                question_id: "c2".into(),
                category: "coding".into(),
                sub_category: None,
                turns: vec!["c".into()],
                source: None,
            },
            SpeedBenchRecord {
                question_id: "c3".into(),
                category: "coding".into(),
                sub_category: None,
                turns: vec!["d".into()],
                source: None,
            },
        ];

        let grouped = group_and_select_by_category(&recs, QUALITATIVE_CATEGORY_ORDER, &[], Some(2));
        assert_eq!(grouped.len(), 2);
        assert_eq!(grouped[0].0, "coding");
        assert_eq!(grouped[0].1.len(), 2);
        assert_eq!(grouped[1].0, "writing");
        assert_eq!(grouped[1].1.len(), 1);
    }

    #[test]
    fn normalizes_isl_names() {
        assert_eq!(normalize_isl_spec("1k"), Some(("1k", "throughput_1k", 1024)));
        assert_eq!(
            normalize_isl_spec("throughput_32k"),
            Some(("32k", "throughput_32k", 32768))
        );
        assert_eq!(normalize_isl_spec("999k"), None);
    }

    #[test]
    fn venv_deps_include_http_fsspec_packages_and_invalidate_v1_marker() {
        assert!(VENV_PIP_PACKAGES.contains(&"aiohttp"));
        assert!(VENV_PIP_PACKAGES.contains(&"requests"));

        let dir = tempfile::tempdir().unwrap();
        let marker = dir.path().join(".deps_ready");
        assert!(!deps_marker_matches(&marker));

        // Legacy v0.1.6 marker ("ok") must trigger a pip upgrade to install aiohttp
        fs::write(&marker, "ok\n").unwrap();
        assert!(!deps_marker_matches(&marker));

        fs::write(&marker, format!("{VENV_DEPS_VERSION}\n")).unwrap();
        assert!(deps_marker_matches(&marker));

        // Partial/interrupted venv (python present without pip) must trigger clean recreate
        let venv = dir.path().join("venv");
        assert!(venv_needs_create(&venv));
        fs::create_dir_all(venv.join("bin")).unwrap();
        fs::write(venv.join("bin/python"), "").unwrap();
        assert!(venv_needs_create(&venv));
        fs::write(venv.join("bin/pip"), "").unwrap();
        assert!(!venv_needs_create(&venv));
    }
}
