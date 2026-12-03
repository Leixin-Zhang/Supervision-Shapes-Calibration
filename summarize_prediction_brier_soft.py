import re
from pathlib import Path

import numpy as np
import pandas as pd


PREDICTION_DIR = Path(
    "disagreement_prediction/result_uncertainty_prediction_mean_hard"
)
OUTPUT_DIR = Path("summary")
FILE_PATTERN = re.compile(
    r"^(?P<timestamp>\d{8}_\d{6})_pred_results_(?P<dataset>.+)_"
    r"S(?P<seed>\d+)_(?P<encoder>minilm|mpnet|bert|bert_large|"
    r"roberta|roberta_large|llama8b_mean|qwen8b_mean)_mlp_probing\.csv$"
)


def numbered_columns(frame, prefix):
    return sorted(
        (column for column in frame if column.startswith(prefix)),
        key=lambda column: int(column.rsplit("_", 1)[1]),
    )


def compute_file_brier(path, metadata):
    columns = pd.read_csv(path, nrows=0).columns
    target_columns = sorted(
        (column for column in columns if column.startswith("Target_")),
        key=lambda column: int(column.rsplit("_", 1)[1]),
    )
    ordinal_columns = sorted(
        (column for column in columns if column.startswith("Cum_CE_Hard_T1p0_")),
        key=lambda column: int(column.rsplit("_", 1)[1]),
    )
    usecols = target_columns + ordinal_columns + [
        "Binary_Hard_T1p0",
        "Binary_Soft_T1p0",
    ]
    frame = pd.read_csv(path, usecols=usecols)
    target = frame[target_columns].to_numpy(dtype=float)
    positive_start = target.shape[1] // 2
    soft_target = target[:, positive_start:].sum(axis=1)

    predictions = {
        "Binary_Hard": frame["Binary_Hard_T1p0"].to_numpy(dtype=float),
        "Binary_Soft": frame["Binary_Soft_T1p0"].to_numpy(dtype=float),
    }
    ordinal_prediction = frame[ordinal_columns].to_numpy(dtype=float)
    predictions["Cum_CE_Hard"] = ordinal_prediction[:, positive_start:].sum(axis=1)

    return [
        {
            **metadata,
            "file": path.name,
            "model": model,
            "Brier_soft": np.mean((prediction - soft_target) ** 2),
        }
        for model, prediction in predictions.items()
    ]


def main():
    rows = []
    failed = []
    for path in sorted(PREDICTION_DIR.glob("20260725_*_pred_results_*.csv")):
        match = FILE_PATTERN.match(path.name)
        if match is None:
            continue
        metadata = match.groupdict()
        metadata["seed"] = int(metadata["seed"])
        try:
            rows.extend(compute_file_brier(path, metadata))
        except (OSError, pd.errors.ParserError, ValueError, KeyError) as error:
            failed.append((path.name, str(error)))

    detail = pd.DataFrame(rows)
    summary = detail.groupby(
        ["dataset", "encoder", "model"], as_index=False
    ).agg(
        Brier_soft_mean=("Brier_soft", "mean"),
        Brier_soft_std=("Brier_soft", lambda values: values.std(ddof=0)),
        n_files=("Brier_soft", "size"),
    )
    overall = detail.groupby("model", as_index=False).agg(
        Brier_soft_mean=("Brier_soft", "mean"),
        Brier_soft_std=("Brier_soft", lambda values: values.std(ddof=0)),
        n_files=("Brier_soft", "size"),
    )

    OUTPUT_DIR.mkdir(exist_ok=True)
    detail.to_csv(
        OUTPUT_DIR / "prediction_mean_hard_T1_brier_soft_by_file.csv", index=False
    )
    summary.to_csv(
        OUTPUT_DIR / "prediction_mean_hard_T1_brier_soft_summary.csv", index=False
    )
    overall.to_csv(
        OUTPUT_DIR / "prediction_mean_hard_T1_brier_soft_overall.csv", index=False
    )
    print(overall.to_string(index=False))
    print(f"Files: {detail['file'].nunique()}; model-file rows: {len(detail)}")
    print(f"Failed files: {len(failed)}")
    for path, error in failed:
        print(f"FAILED {path}: {error}")


if __name__ == "__main__":
    main()
