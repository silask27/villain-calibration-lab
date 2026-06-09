from __future__ import annotations

import argparse
import csv
import json
import shutil
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
import sys
from typing import Any
import zipfile

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    import pandas as pd
except ImportError as exc:
    raise ImportError("scripts/build_cycle_summary.py requires pandas.") from exc

DATA_DIR = PROJECT_ROOT / "data"
BENCHMARK_SETS_DIR = DATA_DIR / "benchmark_sets"
BENCHMARK_RUNS_DIR = DATA_DIR / "benchmark_runs"
BENCHMARK_ANALYSIS_DIR = DATA_DIR / "benchmark_analysis"
VERSION_COMPARISONS_DIR = DATA_DIR / "version_comparisons"
SIZE_MODEL_EVAL_DIR = DATA_DIR / "size_model_eval"
CYCLE_SUMMARIES_DIR = DATA_DIR / "cycle_summaries"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "NA"
    try:
        number = float(value)
    except Exception:
        return str(value)
    if pd.isna(number):
        return "NA"
    return f"{number:.{digits}f}"


def _count_jsonl_rows(path: Path | None) -> int | None:
    if path is None or not path.exists():
        return None
    with path.open("r", encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())


def _load_csv(path: Path | None) -> pd.DataFrame | None:
    if path is None or not path.exists():
        return None
    return pd.read_csv(path)


def _latest_matching(pattern: str, directory: Path) -> Path | None:
    matches = sorted(directory.glob(pattern))
    return matches[-1] if matches else None


def _copy_if_exists(src: Path | None, dest_dir: Path) -> Path | None:
    if src is None or not src.exists():
        return None
    dest = dest_dir / src.name
    shutil.copy2(src, dest)
    return dest


def _build_markdown(
    *,
    cycle_id: str,
    benchmark_set_path: Path | None,
    benchmark_set_count: int | None,
    oof_overall: pd.DataFrame | None,
    oof_by_node: pd.DataFrame | None,
    benchmark_overall: pd.DataFrame | None,
    benchmark_by_node: pd.DataFrame | None,
    benchmark_by_villain: pd.DataFrame | None,
    benchmark_by_source: pd.DataFrame | None,
    priority_slices: pd.DataFrame | None,
    priority_spots: pd.DataFrame | None,
    size_overall: pd.DataFrame | None,
    size_by_villain: pd.DataFrame | None,
    size_by_street: pd.DataFrame | None,
    included_files: list[str],
) -> str:
    lines: list[str] = []
    lines.append(f"# Cycle Summary — {cycle_id}")
    lines.append("")
    lines.append(f"Generated at: `{_utc_now()}`")
    lines.append("")
    lines.append("## Included artifacts")
    for name in included_files:
        lines.append(f"- `{name}`")
    lines.append("")

    lines.append("## Benchmark set")
    lines.append(f"- benchmark file: `{benchmark_set_path.name if benchmark_set_path else 'NA'}`")
    lines.append(f"- benchmark spots: `{benchmark_set_count if benchmark_set_count is not None else 'NA'}`")
    if benchmark_by_source is not None and not benchmark_by_source.empty:
        source_names = ", ".join(str(x) for x in benchmark_by_source["benchmark_source"].dropna().tolist())
        lines.append(f"- aggregated benchmark sources: `{source_names}`")
    lines.append("")

    if oof_overall is not None and not oof_overall.empty:
        lines.append("## Cross-version OOF comparison")
        for _, row in oof_overall.iterrows():
            lines.append(
                f"- **{row.get('version','?')}** — rows `{int(row.get('rows', 0)) if pd.notna(row.get('rows')) else 'NA'}`, "
                f"top_action_acc `{_fmt(row.get('top_action_acc'))}`, "
                f"soft_brier `{_fmt(row.get('soft_brier'))}`, "
                f"avg_prob_abs_error `{_fmt(row.get('avg_prob_abs_error'))}`"
            )
        lines.append("")

    if oof_by_node is not None and not oof_by_node.empty:
        lines.append("### OOF best version by node")
        for node, g in oof_by_node.groupby("node"):
            g = g.copy()
            if "avg_prob_abs_error" in g.columns:
                g["sort_err"] = pd.to_numeric(g["avg_prob_abs_error"], errors="coerce")
                best = g.sort_values(by=["sort_err", "version"], ascending=[True, True]).iloc[0]
            else:
                best = g.iloc[0]
            lines.append(
                f"- **{node}** → best by avg_prob_abs_error: `{best.get('version')}` "
                f"(mae `{_fmt(best.get('avg_prob_abs_error'))}`, top_acc `{_fmt(best.get('top_action_acc'))}`)"
            )
        lines.append("")

    if benchmark_overall is not None and not benchmark_overall.empty:
        lines.append("## Frozen benchmark comparison")
        for _, row in benchmark_overall.iterrows():
            lines.append(
                f"- **{row.get('version','?')}** — available `{int(row.get('available_rows', 0)) if pd.notna(row.get('available_rows')) else 'NA'}` / "
                f"rows `{int(row.get('rows', 0)) if pd.notna(row.get('rows')) else 'NA'}`, "
                f"avg_prob_abs_error `{_fmt(row.get('avg_prob_abs_error'))}`, "
                f"soft_brier `{_fmt(row.get('soft_brier'))}`, "
                f"top_action_acc `{_fmt(row.get('top_action_acc'))}`, "
                f"selected_action_acc `{_fmt(row.get('selected_action_acc'))}`"
            )
        lines.append("")

    if benchmark_by_node is not None and not benchmark_by_node.empty:
        lines.append("### Benchmark best version by node")
        for node, g in benchmark_by_node.groupby("node"):
            g = g.copy()
            g["sort_err"] = pd.to_numeric(g["avg_prob_abs_error"], errors="coerce")
            best = g.sort_values(by=["sort_err", "version"], ascending=[True, True]).iloc[0]
            lines.append(
                f"- **{node}** → best by avg_prob_abs_error: `{best.get('version')}` "
                f"(mae `{_fmt(best.get('avg_prob_abs_error'))}`, top_acc `{_fmt(best.get('top_action_acc'))}`, selected_acc `{_fmt(best.get('selected_action_acc'))}`)"
            )
        lines.append("")

    if benchmark_by_villain is not None and not benchmark_by_villain.empty:
        lines.append("### Benchmark best version by villain")
        for villain, g in benchmark_by_villain.groupby("villain_type"):
            g = g.copy()
            g["sort_err"] = pd.to_numeric(g["avg_prob_abs_error"], errors="coerce")
            best = g.sort_values(by=["sort_err", "version"], ascending=[True, True]).iloc[0]
            lines.append(
                f"- **{villain}** → best by avg_prob_abs_error: `{best.get('version')}` "
                f"(mae `{_fmt(best.get('avg_prob_abs_error'))}`, top_acc `{_fmt(best.get('top_action_acc'))}`)"
            )
        lines.append("")

    if benchmark_by_source is not None and not benchmark_by_source.empty:
        lines.append("### Benchmark coverage by frozen set")
        for source, g in benchmark_by_source.groupby("benchmark_source"):
            best = g.sort_values(by=["avg_prob_abs_error", "version"], ascending=[True, True]).iloc[0]
            lines.append(
                f"- **{source}** → best by avg_prob_abs_error: `{best.get('version')}` "
                f"(mae `{_fmt(best.get('avg_prob_abs_error'))}`, top_acc `{_fmt(best.get('top_action_acc'))}`)"
            )
        lines.append("")

    if priority_slices is not None and not priority_slices.empty:
        lines.append("## Next-cycle priority slices")
        top = priority_slices.head(10)
        for _, row in top.iterrows():
            lines.append(
                f"- **{row.get('node')} × {row.get('villain_type')}** — distribution_rows `{int(row.get('distribution_rows', 0)) if pd.notna(row.get('distribution_rows')) else 'NA'}`, "
                f"avg_prob_abs_error `{_fmt(row.get('mean_avg_prob_abs_error'))}`, "
                f"version_disagreement `{_fmt(row.get('mean_version_disagreement_l1'))}`"
            )
        lines.append("")

    if priority_spots is not None and not priority_spots.empty:
        lines.append("## Top individual benchmark spots to review")
        top = priority_spots.head(10)
        for _, row in top.iterrows():
            lines.append(
                f"- **spot `{row.get('spot_id')}`** — `{row.get('node')}` / `{row.get('villain_type')}` / `{row.get('street')}` / `{row.get('scenario_id')}` | "
                f"user_top_action `{row.get('user_top_action')}` | mean_avg_prob_abs_error `{_fmt(row.get('mean_avg_prob_abs_error'))}` | "
                f"version_disagreement `{_fmt(row.get('version_disagreement_l1'))}`"
            )
        lines.append("")

    if size_overall is not None and not size_overall.empty:
        lines.append("## Shared size model evaluation")
        for _, row in size_overall.iterrows():
            lines.append(
                f"- **{row.get('size_model','?')}** — rows `{int(row.get('rows', 0)) if pd.notna(row.get('rows')) else 'NA'}`, "
                f"mae `{_fmt(row.get('mae'))}`, median_ae `{_fmt(row.get('median_ae'))}`, rmse `{_fmt(row.get('rmse'))}`, p90_ae `{_fmt(row.get('p90_ae'))}`"
            )
        lines.append("")

    if size_by_villain is not None and not size_by_villain.empty:
        lines.append("### Size model best/worst villain slices")
        for size_model, g in size_by_villain.groupby('size_model'):
            worst = g.sort_values(by=['mae', 'rows'], ascending=[False, False]).iloc[0]
            best = g.sort_values(by=['mae', 'rows'], ascending=[True, False]).iloc[0]
            lines.append(
                f"- **{size_model}** — best villain `{best.get('villain_type')}` (mae `{_fmt(best.get('mae'))}`) | "
                f"worst villain `{worst.get('villain_type')}` (mae `{_fmt(worst.get('mae'))}`)"
            )
        lines.append("")

    lines.append("## Suggested next-cycle focus")
    lines.append("1. Label more spots from the priority node × villain slices above.")
    lines.append("2. Focus especially on slices with both high human-vs-model error and low distribution-label coverage.")
    lines.append("3. Review top individual benchmark spots where versions disagree most.")
    lines.append("4. Re-run the same cycle process after adding new training data.")
    lines.append("")

    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a single shareable cycle summary bundle from OOF + benchmark outputs.")
    parser.add_argument("--cycle-id", required=True, help="Cycle ID like cycle_1")
    parser.add_argument("--benchmark-run-long-csv", type=str, default=None, help="Optional explicit *_long.csv benchmark run path")
    args = parser.parse_args()

    cycle_id = args.cycle_id
    summary_dir = CYCLE_SUMMARIES_DIR / cycle_id
    summary_dir.mkdir(parents=True, exist_ok=True)

    benchmark_set_path = BENCHMARK_SETS_DIR / f"{cycle_id}.jsonl"
    if not benchmark_set_path.exists():
        benchmark_set_path = None
    benchmark_set_count = _count_jsonl_rows(benchmark_set_path)

    oof_overall_path = VERSION_COMPARISONS_DIR / f"{cycle_id}_overall.csv"
    oof_by_node_path = VERSION_COMPARISONS_DIR / f"{cycle_id}_by_node.csv"
    oof_combined_path = VERSION_COMPARISONS_DIR / f"{cycle_id}_combined.csv"

    benchmark_long_path = Path(args.benchmark_run_long_csv) if args.benchmark_run_long_csv else _latest_matching(f"{cycle_id}__manual_compare__*_long.csv", BENCHMARK_RUNS_DIR)
    benchmark_wide_path = None
    analysis_overall_path = None
    analysis_by_node_path = None
    analysis_by_villain_path = None
    analysis_by_source_path = None
    priority_slices_path = None
    priority_spots_path = None

    if benchmark_long_path is not None and benchmark_long_path.exists():
        stem = benchmark_long_path.stem
        if stem.endswith("_long"):
            benchmark_wide_path = benchmark_long_path.with_name(stem[:-5] + "_wide.csv")
        analysis_overall_path = BENCHMARK_ANALYSIS_DIR / f"{stem}_overall.csv"
        analysis_by_node_path = BENCHMARK_ANALYSIS_DIR / f"{stem}_by_node.csv"
        analysis_by_villain_path = BENCHMARK_ANALYSIS_DIR / f"{stem}_by_villain.csv"
        analysis_by_source_path = BENCHMARK_ANALYSIS_DIR / f"{stem}_by_benchmark_source.csv"
        priority_slices_path = BENCHMARK_ANALYSIS_DIR / f"{stem}_priority_slices.csv"
        priority_spots_path = BENCHMARK_ANALYSIS_DIR / f"{stem}_priority_spots.csv"


    size_predictions_path = SIZE_MODEL_EVAL_DIR / f"{cycle_id}_predictions.csv"
    size_overall_path = SIZE_MODEL_EVAL_DIR / f"{cycle_id}_overall.csv"
    size_by_villain_path = SIZE_MODEL_EVAL_DIR / f"{cycle_id}_by_villain.csv"
    size_by_street_path = SIZE_MODEL_EVAL_DIR / f"{cycle_id}_by_street.csv"

    v5_oof_raw_path = DATA_DIR / "model_eval_predictions_v5_oof.csv"
    v5_fit_raw_path = DATA_DIR / "model_eval_predictions_v5.csv"
    v5_training_summary_path = DATA_DIR / "trained_models_v5" / "training_summary_v5.json"

    copied_files: list[str] = []
    for src in [
        benchmark_set_path,
        oof_combined_path, oof_overall_path, oof_by_node_path,
        benchmark_long_path, benchmark_wide_path,
        analysis_overall_path, analysis_by_node_path, analysis_by_villain_path, analysis_by_source_path,
        priority_slices_path, priority_spots_path,
        size_predictions_path, size_overall_path, size_by_villain_path, size_by_street_path,
        v5_oof_raw_path, v5_fit_raw_path, v5_training_summary_path,
    ]:
        copied = _copy_if_exists(src, summary_dir)
        if copied is not None:
            copied_files.append(copied.name)

    oof_overall = _load_csv(oof_overall_path)
    oof_by_node = _load_csv(oof_by_node_path)
    benchmark_overall = _load_csv(analysis_overall_path)
    benchmark_by_node = _load_csv(analysis_by_node_path)
    benchmark_by_villain = _load_csv(analysis_by_villain_path)
    benchmark_by_source = _load_csv(analysis_by_source_path)
    priority_slices = _load_csv(priority_slices_path)
    priority_spots = _load_csv(priority_spots_path)
    size_overall = _load_csv(size_overall_path)
    size_by_villain = _load_csv(size_by_villain_path)
    size_by_street = _load_csv(size_by_street_path)

    summary_md = _build_markdown(
        cycle_id=cycle_id,
        benchmark_set_path=benchmark_set_path,
        benchmark_set_count=benchmark_set_count,
        oof_overall=oof_overall,
        oof_by_node=oof_by_node,
        benchmark_overall=benchmark_overall,
        benchmark_by_node=benchmark_by_node,
        benchmark_by_villain=benchmark_by_villain,
        benchmark_by_source=benchmark_by_source,
        priority_slices=priority_slices,
        priority_spots=priority_spots,
        size_overall=size_overall,
        size_by_villain=size_by_villain,
        size_by_street=size_by_street,
        included_files=copied_files,
    )

    summary_md_path = summary_dir / f"{cycle_id}_summary.md"
    summary_md_path.write_text(summary_md, encoding="utf-8")
    copied_files.append(summary_md_path.name)

    manifest = {
        "cycle_id": cycle_id,
        "generated_at": _utc_now(),
        "included_files": copied_files,
        "benchmark_set_path": benchmark_set_path.name if benchmark_set_path else None,
        "benchmark_run_long_csv": benchmark_long_path.name if benchmark_long_path and benchmark_long_path.exists() else None,
        "notes": [
            "This bundle is intended as the single shareable cycle summary.",
            "The markdown summary is the best first file to share for review.",
            "The copied CSVs provide the detailed backup tables behind the summary.",
        ],
    }
    manifest_path = summary_dir / f"{cycle_id}_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    zip_path = CYCLE_SUMMARIES_DIR / f"{cycle_id}_summary_bundle.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(summary_dir.iterdir()):
            zf.write(path, arcname=f"{cycle_id}/{path.name}")

    print("=" * 72)
    print("Cycle Summary Bundle Built")
    print("=" * 72)
    print(f"Cycle ID:              {cycle_id}")
    print(f"Summary dir:           {summary_dir}")
    print(f"Markdown summary:      {summary_md_path}")
    print(f"Manifest JSON:         {manifest_path}")
    print(f"Shareable zip bundle:  {zip_path}")
    print()
    if priority_slices is not None and not priority_slices.empty:
        print("Top next-cycle slices:")
        for _, row in priority_slices.head(5).iterrows():
            print(
                f"  {row.get('node')} x {row.get('villain_type')} | "
                f"distribution_rows={row.get('distribution_rows')} | "
                f"avg_prob_abs_error={_fmt(row.get('mean_avg_prob_abs_error'))} | "
                f"version_disagreement={_fmt(row.get('mean_version_disagreement_l1'))}"
            )


if __name__ == "__main__":
    main()
