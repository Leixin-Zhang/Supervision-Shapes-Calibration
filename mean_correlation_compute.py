from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_RESULT_DIR = SCRIPT_DIR / "disagreement_prediction" / "result_uncertainty_prediction"
DEFAULT_OUTPUT = Path("mean_correlation_results.csv")
DEFAULT_T1_OUTPUT = Path("mean_correlation_T1p0_by_dataset_encoder.csv")


FILENAME_RE = re.compile(
    r"Geometry_pred_results_(?P<dataset>.+?)_S(?P<seed>\d+)_(?P<encoder>[^.]+)\.csv$"
)


def parse_file_metadata(path: Path) -> dict[str, Any]:
    match = FILENAME_RE.search(path.name)
    if not match:
        return {"dataset": None, "seed": None, "encoder": None}
    return {
        "dataset": match.group("dataset"),
        "seed": int(match.group("seed")),
        "encoder": match.group("encoder"),
    }


def target_columns(columns: list[str]) -> list[str]:
    pairs = []
    for col in columns:
        match = re.fullmatch(r"Target_(\d+)", col)
        if match:
            pairs.append((int(match.group(1)), col))
    return [col for _, col in sorted(pairs)]


def likert_method_columns(columns: list[str], num_classes: int) -> dict[str, list[str]]:
    methods: dict[str, dict[int, str]] = {}
    for col in columns:
        match = re.fullmatch(r"(.+)_(\d+)", col)
        if not match:
            continue
        method, class_id = match.group(1), int(match.group(2))
        if method == "Target" or class_id >= num_classes:
            continue
        methods.setdefault(method, {})[class_id] = col

    complete = {}
    for method, class_cols in methods.items():
        if sorted(class_cols) == list(range(num_classes)):
            complete[method] = [class_cols[i] for i in range(num_classes)]
    return complete


def binary_method_columns(columns: list[str]) -> list[str]:
    return [col for col in columns if col.startswith("Binary_")]


def expected_value(df: pd.DataFrame, cols: list[str]) -> pd.Series:
    probs = df[cols].apply(pd.to_numeric, errors="coerce")
    classes = np.arange(len(cols))
    return probs.dot(classes)


def correlation_pair(y_true: pd.Series, y_pred: pd.Series) -> tuple[float, float, int]:
    data = pd.DataFrame({"true_mean": y_true, "pred_mean": y_pred}).dropna()
    n = len(data)
    if n < 2 or data["true_mean"].nunique() < 2 or data["pred_mean"].nunique() < 2:
        return np.nan, np.nan, n
    true_rank = data["true_mean"].rank(method="average")
    pred_rank = data["pred_mean"].rank(method="average")
    return (
        float(data["true_mean"].corr(data["pred_mean"], method="pearson")),
        float(true_rank.corr(pred_rank, method="pearson")),
        n,
    )


def compute_one_file(path: Path) -> list[dict[str, Any]]:
    df = pd.read_csv(path)
    cols = list(df.columns)
    target_cols = target_columns(cols)
    if not target_cols:
        raise ValueError("No Target_0, Target_1, ... columns found.")

    metadata = parse_file_metadata(path)
    true_mean = expected_value(df, target_cols)

    rows: list[dict[str, Any]] = []

    for method, method_cols in likert_method_columns(cols, len(target_cols)).items():
        pred_mean = expected_value(df, method_cols)
        pearson, spearman, n = correlation_pair(true_mean, pred_mean)
        rows.append(
            {
                **metadata,
                "file": path.name,
                "method": method,
                "prediction_type": "likert",
                "pearson": pearson,
                "spearman": spearman,
                "n": n,
            }
        )

    for method in binary_method_columns(cols):
        pred_mean = pd.to_numeric(df[method], errors="coerce")
        pearson, spearman, n = correlation_pair(true_mean, pred_mean)
        rows.append(
            {
                **metadata,
                "file": path.name,
                "method": method,
                "prediction_type": "binary",
                "pearson": pearson,
                "spearman": spearman,
                "n": n,
            }
        )

    return rows


def compute_all(result_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []

    for path in sorted(result_dir.glob("*.csv")):
        try:
            rows.extend(compute_one_file(path))
        except Exception as exc:
            errors.append({"file": str(path), "error": str(exc)})

    return pd.DataFrame(rows), pd.DataFrame(errors)


def summarize(detail: pd.DataFrame) -> pd.DataFrame:
    return (
        detail.groupby(["method", "prediction_type"], dropna=False)
        .agg(
            mean_pearson=("pearson", "mean"),
            mean_spearman=("spearman", "mean"),
            std_pearson=("pearson", "std"),
            std_spearman=("spearman", "std"),
            num_files=("file", "nunique"),
            total_n=("n", "sum"),
        )
        .reset_index()
        .sort_values(["prediction_type", "method"])
    )


def summarize_t1_by_dataset_encoder(detail: pd.DataFrame) -> pd.DataFrame:
    t1_detail = detail[detail["method"].str.endswith("T1p0", na=False)].copy()
    summary = (
        t1_detail.groupby(["dataset", "encoder", "method", "prediction_type"], dropna=False)
        .agg(
            mean_pearson=("pearson", "mean"),
            std_pearson=("pearson", "std"),
            mean_spearman=("spearman", "mean"),
            std_spearman=("spearman", "std"),
            num_files=("file", "nunique"),
            total_n=("n", "sum"),
        )
        .reset_index()
        .sort_values(["dataset", "encoder", "prediction_type", "method"])
    )
    summary["pearson_mean_std"] = summary.apply(
        lambda row: f"{row['mean_pearson']:.4f} +/- {row['std_pearson']:.4f}",
        axis=1,
    )
    summary["spearman_mean_std"] = summary.apply(
        lambda row: f"{row['mean_spearman']:.4f} +/- {row['std_spearman']:.4f}",
        axis=1,
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Compute mean Pearson and Spearman correlation between predicted mean "
            "and true target mean for uncertainty prediction CSV files."
        )
    )
    parser.add_argument("--result-dir", type=Path, default=DEFAULT_RESULT_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--detail-output",
        type=Path,
        default=Path("mean_correlation_details.csv"),
        help="Per-file correlation output.",
    )
    parser.add_argument(
        "--t1-output",
        type=Path,
        default=DEFAULT_T1_OUTPUT,
        help="T=1 summary grouped by dataset, encoder, and method.",
    )
    args = parser.parse_args()

    detail, errors = compute_all(args.result_dir)
    if detail.empty:
        print(f"No valid CSV files found in {args.result_dir}")
        if not errors.empty:
            print(errors.to_string(index=False))
        return

    summary = summarize(detail)
    t1_summary = summarize_t1_by_dataset_encoder(detail)
    summary.to_csv(args.output, index=False)
    detail.to_csv(args.detail_output, index=False)
    t1_summary.to_csv(args.t1_output, index=False)

    print(summary.to_string(index=False))
    print(f"\nSaved summary to {args.output}")
    print(f"Saved per-file details to {args.detail_output}")
    print(f"Saved T=1 grouped summary to {args.t1_output}")

    if not errors.empty:
        error_path = args.output.with_suffix(".errors.csv")
        errors.to_csv(error_path, index=False)
        print(f"Skipped {len(errors)} file(s). See {error_path}")


if __name__ == "__main__":
    main()
