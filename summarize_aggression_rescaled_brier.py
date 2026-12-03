"""Summarize Brier scores for the 3-point and 5-point aggression runs.

"Model" in the output means the embedding encoder.  ``loss_variant`` separates
Cum_CE_Hard from Cum_CE_Soft.  Only evaluation temperature T=1 is summarized.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT_DIR = (
    PROJECT_DIR / "disagreement_prediction" / "aggression_rescaled_cum_ce"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Average 3/5-point aggression Brier scores by loss and encoder."
    )
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Defaults to <input-dir>/brier_summary.",
    )
    return parser.parse_args()


def load_metrics(input_dir: Path) -> pd.DataFrame:
    paths = sorted(input_dir.glob("*_metrics.csv"))
    if not paths:
        raise FileNotFoundError(f"No *_metrics.csv files found in {input_dir}")

    frames = []
    required = {
        "model",
        "scale",
        "encoder",
        "split_seed",
        "run",
        "eval_temperature",
        "Brier",
    }
    for path in paths:
        frame = pd.read_csv(path)
        missing = required.difference(frame.columns)
        if missing:
            raise ValueError(f"{path.name} is missing columns: {sorted(missing)}")
        frame = frame.copy()
        frame["source_file"] = path.name
        frames.append(frame)

    metrics = pd.concat(frames, ignore_index=True)
    metrics = metrics[metrics["scale"].isin([3, 5])].copy()
    if metrics.empty:
        raise ValueError("No 3-point or 5-point metric rows were found")

    metrics["loss_variant"] = metrics["model"].replace(
        {"Cum_CE_Hard": "hard", "Cum_CE_Soft": "soft"}
    )
    metrics["Brier"] = pd.to_numeric(metrics["Brier"], errors="raise")
    return metrics


def aggregate_brier(metrics: pd.DataFrame, group_columns: list[str]) -> pd.DataFrame:
    return (
        metrics.groupby(group_columns, as_index=False, dropna=False)["Brier"]
        .agg(Brier_mean="mean", Brier_std="std", Brier_count="count")
        .sort_values(group_columns)
        .reset_index(drop=True)
    )


def main() -> None:
    args = parse_args()
    input_dir = args.input_dir.resolve()
    output_dir = (
        args.output_dir.resolve()
        if args.output_dir is not None
        else input_dir / "brier_summary"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    metrics = load_metrics(input_dir)
    metrics = metrics[metrics["eval_temperature"].sub(1.0).abs() < 1e-12].copy()
    if metrics.empty:
        raise ValueError("No metric rows with eval_temperature == 1.0 were found")

    # Mean over seeds/runs at evaluation temperature T=1.
    by_temperature = aggregate_brier(
        metrics,
        ["scale", "loss_variant", "encoder", "eval_temperature"],
    )
    by_temperature.to_csv(
        output_dir / "brier_average_by_scale_loss_model_temperature.csv", index=False
    )

    # T is constant here; this is the requested per-scale/loss/model mean.
    overall = aggregate_brier(metrics, ["scale", "loss_variant", "encoder"])
    overall.to_csv(
        output_dir / "brier_average_by_scale_loss_model.csv", index=False
    )

    # Compact comparison: one row per loss/model and one column per point scale.
    comparison = overall.pivot(
        index=["loss_variant", "encoder"],
        columns="scale",
        values="Brier_mean",
    ).reset_index()
    comparison.columns.name = None
    comparison = comparison.rename(columns={3: "Brier_3point", 5: "Brier_5point"})
    comparison.to_csv(
        output_dir / "brier_3point_5point_comparison.csv", index=False
    )

    print(f"Read {len(metrics)} metric rows from {metrics['source_file'].nunique()} files")
    print(f"Saved summaries to {output_dir}")
    print(comparison.to_string(index=False))


if __name__ == "__main__":
    main()
