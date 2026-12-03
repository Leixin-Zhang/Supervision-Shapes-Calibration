from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D


EXCLUDED_MODELS = {"CE_Soft", "KL_Soft"}
DEFAULT_DATASETS = ("offensive", "hatespeech", "toxic", "aggression")
DATASET_TITLES = {
    "offensive": "Offensive",
    "hatespeech": "Hate Speech",
    "toxic": "Toxic",
    "aggression": "Aggression",
}
MODEL_ORDER = (
    "Binary_Hard",
    "Binary_Soft",
    "EMD_L1",
    "EMD_L2",
    "Cum_CE_Soft",
    "Cum_KL_Soft",
    "Cum_CE_Hard",
    "Cum_KL_Hard",
)
MODEL_LABELS = {
    "Binary_Hard": "Binary(H)",
    "Binary_Soft": "Binary(S)",
    "EMD_L1": "EMD(S)",
    "EMD_L2": "Cramér(S)",
    "Cum_CE_Soft": "CumCE(S)",
    "Cum_KL_Soft": "CumKL(S)",
    "Cum_CE_Hard": "CumCE(H)",
    "Cum_KL_Hard": "CumKL(H)",
}


def get_default_result_dir():
    """Return result_uncertainty path from a script or a notebook."""
    if "__file__" in globals():
        return Path(__file__).resolve().parent / "result_uncertainty"

    cwd = Path.cwd()
    candidates = (
        cwd / "result_uncertainty",
        cwd / "disagreement_prediction" / "result_uncertainty",
    )
    for candidate in candidates:
        if candidate.exists():
            return candidate

    return cwd / "disagreement_prediction" / "result_uncertainty"


def find_result_file(dataset, encoder, result_dir=None):
    """Find the newest uncertainty result file for one dataset and encoder."""
    result_dir = get_default_result_dir() if result_dir is None else Path(result_dir)
    dataset = dataset.lower()
    encoder = encoder.lower()

    if not result_dir.exists():
        raise FileNotFoundError(f"Result folder does not exist: {result_dir}")

    pattern = f"*uncertainty_{dataset}_{encoder}_results.csv"
    matches = sorted(result_dir.glob(pattern))
    if not matches:
        raise FileNotFoundError(
            f"No result file found for dataset={dataset!r}, encoder={encoder!r} "
            f"in {result_dir}"
        )

    return matches[-1]


def make_result_table(
    dataset,
    encoder,
    temperature=1.0,
    result_dir=None,
    metrics=("Mean-MSE", "F1", "Brier", "Var-Spearman"),
    excluded_models=EXCLUDED_MODELS,
):
    """Return a model-level summary table for one dataset/encoder/temperature."""
    result_file = find_result_file(dataset, encoder, result_dir)
    df = pd.read_csv(result_file)

    required_columns = {"model", "eval_temperature", *metrics}
    missing_columns = required_columns - set(df.columns)
    if missing_columns:
        raise ValueError(f"Missing required columns in {result_file.name}: {missing_columns}")

    filtered = df[np.isclose(df["eval_temperature"], float(temperature))].copy()
    filtered = filtered[~filtered["model"].isin(excluded_models)].copy()
    if filtered.empty:
        raise ValueError(
            f"No rows left after filtering temperature={temperature} "
            f"and excluded_models={sorted(excluded_models)}"
        )

    agg_spec = {}
    for metric in metrics:
        agg_spec[f"{metric}_mean"] = (metric, "mean")
        agg_spec[f"{metric}_std"] = (metric, lambda values: values.std(ddof=0))

    table = filtered.groupby("model").agg(**agg_spec).reset_index()
    table["n"] = filtered.groupby("model").size().to_numpy()
    table["model_label"] = table["model"].map(MODEL_LABELS).fillna(table["model"])
    table["model_order"] = table["model"].map(
        {model: idx for idx, model in enumerate(MODEL_ORDER)}
    )
    table = table.sort_values(["model_order", "model"]).drop(columns="model_order")

    table.insert(0, "dataset", dataset.lower())
    table.insert(1, "encoder", encoder.lower())
    table.insert(2, "temperature", float(temperature))
    table.insert(3, "source_file", result_file.name)
    return table.reset_index(drop=True)


def make_result_tables(*args, **kwargs):
    """Backward-compatible alias for make_result_table."""
    return make_result_table(*args, **kwargs)


def make_all_dataset_tables(
    datasets=DEFAULT_DATASETS,
    encoder="roberta",
    temperature=1.0,
    result_dir=None,
    excluded_models=EXCLUDED_MODELS,
):
    """Return one concatenated result table for all requested datasets."""
    tables = [
        make_result_table(
            dataset=dataset,
            encoder=encoder,
            temperature=temperature,
            result_dir=result_dir,
            excluded_models=excluded_models,
        )
        for dataset in datasets
    ]
    return pd.concat(tables, ignore_index=True)


def tighten_ylim(ax, values, stds, line, padlo=4, padhi=4):
    """Tighten y-limits around values and error bars."""
    values = np.asarray(values, dtype=float)
    stds = np.asarray(stds, dtype=float)
    finite_values = values[np.isfinite(values)]
    finite_stds = stds[np.isfinite(stds)]
    if len(finite_values) == 0:
        return

    max_std = np.max(finite_stds) if len(finite_stds) else 0
    if line == "blue":
        lo = np.min(finite_values) - padlo * max_std
        hi = np.max(finite_values) + max_std
    else:
        lo = np.min(finite_values) - max_std
        hi = np.max(finite_values) + padhi * max_std
    if not np.isfinite(lo) or not np.isfinite(hi):
        return
    if lo == hi:
        pad = abs(lo) * 0.05 if lo != 0 else 0.05
        lo -= pad
        hi += pad
    ax.set_ylim(lo, hi)


def _plot_metric_pair(
    ax,
    table,
    left_metric,
    right_metric,
    left_label,
    right_label,
    dataset_title,
    low_color,
    high_color,
    base_offset,
):
    ax2 = ax.twinx()

    names = table["model_label"].tolist()
    x = np.arange(len(names))
    left_values = table[f"{left_metric}_mean"].to_numpy()
    right_values = table[f"{right_metric}_mean"].to_numpy()
    left_stds = table[f"{left_metric}_std"].to_numpy()
    right_stds = table[f"{right_metric}_std"].to_numpy()

    if left_metric == "Mean-MSE":
        binary_rows = table["model"].str.startswith("Binary_").to_numpy()
        left_values = left_values.astype(float)
        left_stds = left_stds.astype(float)
        left_values[binary_rows] = np.nan
        left_stds[binary_rows] = np.nan

    offset = base_offset * 1.4 if dataset_title == "Hate Speech" else base_offset
    ax.errorbar(
        x - offset,
        left_values,
        yerr=left_stds,
        fmt="o",
        color=low_color,
        markersize=8,
        capsize=4,
    )
    ax2.errorbar(
        x + offset,
        right_values,
        yerr=right_stds,
        fmt="s",
        color=high_color,
        markersize=8,
        capsize=4,
    )

    if dataset_title == "Hate Speech":
        tighten_ylim(ax, left_values, left_stds, line="orange")
        tighten_ylim(ax2, right_values, right_stds, line="blue")

    for axis in (ax, ax2):
        if "EMD(S)" in names and names.index("EMD(S)") > 0:
            axis.axvline(names.index("EMD(S)") - 0.5, ls="--", c="gray", alpha=0.6)
        if "CumKL(S)" in names:
            axis.axvline(names.index("CumKL(S)") + 0.5, ls="--", c="gray", alpha=0.6)

    ax.set_title(dataset_title)
    ax.set_ylabel(left_label)
    ax2.set_ylabel(right_label)
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    return ax, ax2


def plot_roberta_temperature_1_results(
    datasets=DEFAULT_DATASETS,
    result_dir=None,
    encoder="roberta",
    output_path="result_roberta_t1.pdf",
    include_binary=True,
    excluded_models=EXCLUDED_MODELS,
):
    """Generate the 4x2 uncertainty comparison plot from result files."""
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 15,
            "axes.labelsize": 13,
            "legend.fontsize": 13,
            "axes.spines.top": False,
        }
    )

    excluded_models = set(excluded_models)
    if not include_binary:
        excluded_models.update({"Binary_Hard", "Binary_Soft"})

    result_table = make_all_dataset_tables(
        datasets=datasets,
        encoder=encoder,
        temperature=1.0,
        result_dir=result_dir,
        excluded_models=excluded_models,
    )

    low_color = "#4C72B0"
    high_color = "#DD8452"
    base_offset = 0.18

    fig, axes = plt.subplots(len(datasets), 2, figsize=(16, 11))
    axes = axes.flatten()

    fig.legend(
        handles=[
            Line2D([0], [0], marker="o", color=low_color, linestyle="", label="Mean-MSE (↓)"),
            Line2D([0], [0], marker="s", color=high_color, linestyle="", label="F1 (↑)"),
        ],
        bbox_to_anchor=(0.42, 1.04),
        frameon=False,
    )
    fig.legend(
        handles=[
            Line2D([0], [0], marker="o", color=low_color, linestyle="", label="Brier (↓)"),
            Line2D(
                [0],
                [0],
                marker="s",
                color=high_color,
                linestyle="",
                label="Var-Spearman (↑)",
            ),
        ],
        bbox_to_anchor=(0.93, 1.04),
        frameon=False,
    )

    for i, dataset in enumerate(datasets):
        dataset = dataset.lower()
        dataset_table = result_table[result_table["dataset"] == dataset].copy()
        title = DATASET_TITLES.get(dataset, dataset.title())

        _plot_metric_pair(
            axes[i * 2],
            dataset_table,
            left_metric="Mean-MSE",
            right_metric="F1",
            left_label="MSE",
            right_label="F1",
            dataset_title=title,
            low_color=low_color,
            high_color=high_color,
            base_offset=base_offset,
        )
        _plot_metric_pair(
            axes[i * 2 + 1],
            dataset_table,
            left_metric="Brier",
            right_metric="Var-Spearman",
            left_label="Brier",
            right_label="Var-Spearman",
            dataset_title=title,
            low_color=low_color,
            high_color=high_color,
            base_offset=base_offset,
        )

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    return result_table, fig

    # return fig

if __name__ == "__main__":
    table, _ = plot_roberta_temperature_1_results(encoder="roberta", output_path="result_roberta_fig.pdf")
    print(table.to_string(index=False))
    table, _ = plot_roberta_temperature_1_results(encoder="sbert", output_path="result_sbert_fig.pdf")
    print(table.to_string(index=False))
