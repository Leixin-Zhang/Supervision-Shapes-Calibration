from pathlib import Path
from collections import Counter
import hashlib
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


os.environ.setdefault("HF_DATASETS_OFFLINE", "1")

PROJECT_DIR = Path(__file__).resolve().parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from data_processing.aggression_data import AggressionDataset
from data_processing.hatespeech_data import HateSpeech_Dataset
from data_processing.offensive_data import Offensive_Dataset
from data_processing.toxicity_data import Toxic_Dataset


DATASET_LOADERS = {
    "offensive": Offensive_Dataset,
    "hatespeech": HateSpeech_Dataset,
    "toxic": Toxic_Dataset,
    "aggression": AggressionDataset,
}

DATASET_TITLES = {
    "offensive": "Offensive",
    "hatespeech": "Hate Speech",
    "toxic": "Toxicity",
    "aggression": "Aggression",
}

DATASET_ORDER = ("offensive", "hatespeech", "toxic", "aggression")


def _hash_id(value):
    return hashlib.sha256(str(value).encode("utf-8")).hexdigest()


def _distribution(values, classes):
    counts = Counter(values)
    total = len(values)
    return [counts.get(label, 0) / total for label in classes]


def _count_vector(values, classes):
    counts = Counter(values)
    return [counts.get(label, 0) for label in classes]


def _majority_vote(values, classes):
    if not values:
        return [0 for _ in classes]
    majority = min(set(values), key=lambda label: (-values.count(label), label))
    return [1 if label == majority else 0 for label in classes]


def _find_hatespeech_arrow_cache():
    cache_root = (
        Path.home()
        / ".cache"
        / "huggingface"
        / "datasets"
        / "ucberkeley-dlab___measuring-hate-speech"
        / "default"
        / "0.0.0"
    )
    matches = sorted(cache_root.glob("*/measuring-hate-speech-train.arrow"))
    return matches[-1] if matches else None


def load_hatespeech_fast():
    """Load Hate Speech from the local HF arrow cache without network retries."""
    arrow_path = _find_hatespeech_arrow_cache()
    if arrow_path is None:
        return HateSpeech_Dataset().load_and_preprocess_data()

    from datasets import Dataset

    dataset = Dataset.from_file(str(arrow_path))
    df = dataset.select_columns(["comment_id", "text", "hatespeech"]).to_pandas()
    df["comment_id"] = df["comment_id"].astype(str).apply(_hash_id)
    df["hatespeech"] = df["hatespeech"].astype(int)
    df = df.groupby("comment_id").filter(lambda group: len(group) >= 4)

    comment_df = (
        df.groupby("comment_id")
        .agg(text=("text", "first"), annotation_list=("hatespeech", list))
        .reset_index()
    )

    classes = [0, 1, 2]
    comment_df["annotation_count"] = comment_df["annotation_list"].apply(len)
    comment_df["annotation_evidence"] = comment_df["annotation_list"].apply(
        lambda values: _count_vector(values, classes)
    )
    comment_df["annotation_distribution"] = comment_df["annotation_list"].apply(
        lambda values: _distribution(values, classes)
    )
    comment_df["annotation_hard"] = comment_df["annotation_list"].apply(
        lambda values: _majority_vote(values, classes)
    )
    comment_df["annotation_mean"] = comment_df["annotation_list"].apply(np.mean)
    comment_df["annotation_var"] = comment_df["annotation_list"].apply(np.var)
    comment_df["binary_soft"] = comment_df["annotation_distribution"].apply(
        lambda probs: sum(prob for label, prob in enumerate(probs) if label >= 1)
    )
    comment_df["binary_hard"] = comment_df["binary_soft"].apply(
        lambda prob: int(prob >= 0.5)
    )
    return comment_df


def load_dataset_frame(dataset):
    """Load one preprocessed dataset with the existing project loader."""
    dataset = dataset.lower()
    if dataset not in DATASET_LOADERS:
        raise ValueError(f"Unknown dataset: {dataset}")

    if dataset == "hatespeech":
        df = load_hatespeech_fast().copy()
    else:
        loader = DATASET_LOADERS[dataset]()
        df = loader.load_and_preprocess_data().copy()

    required_columns = {"annotation_mean", "annotation_var", "annotation_count"}
    missing = required_columns - set(df.columns)
    if missing:
        raise ValueError(f"{dataset} is missing required columns: {missing}")

    df["dataset"] = dataset
    df["dataset_title"] = DATASET_TITLES[dataset]
    return df


def compute_dataset_stats(datasets=DATASET_ORDER):
    """Summarize per-item annotation mean/variance for each dataset."""
    records = []
    frames = {}

    for dataset in datasets:
        df = load_dataset_frame(dataset)
        frames[dataset] = df

        n = len(df)
        mean_values = df["annotation_mean"].astype(float)
        var_values = df["annotation_var"].astype(float)
        count_values = df["annotation_count"].astype(float)

        records.append(
            {
                "dataset": dataset,
                "dataset_title": DATASET_TITLES[dataset],
                "n_items": n,
                "mean_of_annotation_mean": mean_values.mean(),
                "se_of_annotation_mean": mean_values.std(ddof=0) / np.sqrt(n),
                "mean_of_annotation_var": var_values.mean(),
                "se_of_annotation_var": var_values.std(ddof=0) / np.sqrt(n),
                "mean_annotators": count_values.mean(),
                "se_annotators": count_values.std(ddof=0) / np.sqrt(n),
            }
        )

    stats_df = pd.DataFrame(records)
    return stats_df, frames


def _style_acl_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color="#D9D9D9", linewidth=0.8, linestyle="--", alpha=0.45)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", length=0)


def plot_dataset_stats(
    datasets=DATASET_ORDER,
    output_path="dataset_stats_acl.pdf",
    save_png=True,
):
    """Plot ACL-style bar charts for four dataset statistics.

    The bars report the average per-item annotation mean and average per-item
    annotation variance. Error bars are standard errors across items.
    """
    stats_df, frames = compute_dataset_stats(datasets)

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "axes.titlesize": 13,
            "axes.labelsize": 12,
            "xtick.labelsize": 11,
            "ytick.labelsize": 11,
            "legend.fontsize": 11,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    labels = stats_df["dataset_title"].tolist()
    x = np.arange(len(labels))

    palette = ["#4C72B0", "#55A868", "#C44E52", "#8172B3"]
    edge = "#222222"

    fig, axes = plt.subplots(1, 3, figsize=(12.8, 3.7))

    plot_specs = [
        (
            "mean_of_annotation_mean",
            "se_of_annotation_mean",
            "Mean annotation score",
            "Average item mean",
        ),
        (
            "mean_of_annotation_var",
            "se_of_annotation_var",
            "Annotation disagreement",
            "Average item variance",
        ),
        (
            "mean_annotators",
            "se_annotators",
            "Annotation density",
            "Annotators per item",
        ),
    ]

    for ax, (value_col, error_col, title, ylabel) in zip(axes, plot_specs):
        values = stats_df[value_col].to_numpy()
        errors = stats_df[error_col].to_numpy()

        bars = ax.bar(
            x,
            values,
            yerr=errors,
            capsize=4,
            width=0.62,
            color=palette,
            edgecolor=edge,
            linewidth=0.8,
            error_kw={
                "elinewidth": 1.1,
                "capthick": 1.1,
                "ecolor": "#333333",
            },
        )

        ax.set_title(title, pad=8, weight="semibold")
        ax.set_ylabel(ylabel)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=22, ha="right")
        _style_acl_axes(ax)

        y_pad = max(values + errors) * 0.08 if max(values + errors) > 0 else 0.1
        ax.set_ylim(0, max(values + errors) + y_pad)

        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + y_pad * 0.18,
                f"{value:.2f}",
                ha="center",
                va="bottom",
                fontsize=9,
                color="#222222",
            )

    fig.suptitle(
        "Dataset-level Annotation Statistics",
        y=1.04,
        fontsize=15,
        weight="semibold",
    )
    fig.tight_layout()

    output_path = Path(output_path)
    fig.savefig(output_path, bbox_inches="tight")

    if save_png:
        png_path = output_path.with_suffix(".png")
        fig.savefig(png_path, dpi=300, bbox_inches="tight")

    return stats_df, frames, fig


def _weighted_hist_max(values, bins, value_range):
    weights = np.ones_like(values, dtype=float) / len(values)
    return np.histogram(values, bins=bins, range=value_range, weights=weights)[0].max()


def _plot_dataset_pair(
    mean_values,
    var_values,
    ax_mean,
    ax_var,
    mean_range,
    var_range,
    bins,
    colors,
    edge_colors,
    scale=1.05,
):
    mean_values = np.asarray(mean_values, dtype=float)
    var_values = np.asarray(var_values, dtype=float)
    mean_weights = np.ones_like(mean_values, dtype=float) / len(mean_values)
    var_weights = np.ones_like(var_values, dtype=float) / len(var_values)

    y_max = max(
        _weighted_hist_max(mean_values, bins, mean_range),
        _weighted_hist_max(var_values, bins, var_range),
    )

    ax_mean.hist(
        mean_values,
        bins=bins,
        range=mean_range,
        weights=mean_weights,
        color=colors[0],
        alpha=0.72,
        edgecolor=edge_colors[0],
        linewidth=0.45,
    )
    ax_var.hist(
        var_values,
        bins=bins,
        range=var_range,
        weights=var_weights,
        color=colors[1],
        alpha=0.72,
        edgecolor=edge_colors[1],
        linewidth=0.45,
    )

    ax_mean.set_ylim(0, y_max * scale)
    ax_var.set_ylim(0, y_max * scale)
    return y_max


def plot_dataset_distributions(
    output_path="data_distribution.pdf",
    bins=30,
    save_png=True,
):
    """Plot annotation mean/variance distributions for four datasets.

    Layout matches the original notebook figure:
    row 1: Offensive, Toxic
    row 2: Hate Speech, Aggression
    """
    plt.style.use("default")
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.18,
            "grid.linestyle": "--",
            "axes.labelsize": 12,
            "axes.titlesize": 13,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    _, frames = compute_dataset_stats(DATASET_ORDER)
    datasets = {
        "Offensive": (
            frames["offensive"]["annotation_mean"].to_numpy(),
            frames["offensive"]["annotation_var"].to_numpy(),
        ),
        "HateSpeech": (
            frames["hatespeech"]["annotation_mean"].to_numpy(),
            frames["hatespeech"]["annotation_var"].to_numpy(),
        ),
        "Toxic": (
            frames["toxic"]["annotation_mean"].to_numpy(),
            frames["toxic"]["annotation_var"].to_numpy(),
        ),
        "Aggression": (
            frames["aggression"]["annotation_mean"].to_numpy(),
            frames["aggression"]["annotation_var"].to_numpy(),
        ),
    }

    fig, axes = plt.subplots(nrows=2, ncols=4, figsize=(10.2, 4.1), sharey=False)

    colors = ["#4C72B0", "#EEB14F"]
    edge_colors = ["#2F5D9A", "#D49735"]

    mean_range_left = (
        min(datasets["Offensive"][0].min(), datasets["HateSpeech"][0].min()),
        max(datasets["Offensive"][0].max(), datasets["HateSpeech"][0].max()),
    )
    mean_range_right = (
        min(datasets["Toxic"][0].min(), datasets["Aggression"][0].min()),
        max(datasets["Toxic"][0].max(), datasets["Aggression"][0].max()),
    )
    var_range_left = (
        min(datasets["Offensive"][1].min(), datasets["HateSpeech"][1].min()),
        max(datasets["Offensive"][1].max(), datasets["HateSpeech"][1].max()),
    )
    var_range_right = (
        min(datasets["Toxic"][1].min(), datasets["Aggression"][1].min()),
        max(datasets["Toxic"][1].max(), datasets["Aggression"][1].max()),
    )

    _plot_dataset_pair(
        datasets["Offensive"][0],
        datasets["Offensive"][1],
        axes[0, 0],
        axes[0, 1],
        mean_range_left,
        var_range_left,
        bins,
        colors,
        edge_colors,
        scale=1.05,
    )
    _plot_dataset_pair(
        datasets["Toxic"][0],
        datasets["Toxic"][1],
        axes[0, 2],
        axes[0, 3],
        mean_range_right,
        var_range_right,
        bins,
        colors,
        edge_colors,
        scale=1.45,
    )
    _plot_dataset_pair(
        datasets["HateSpeech"][0],
        datasets["HateSpeech"][1],
        axes[1, 0],
        axes[1, 1],
        mean_range_left,
        var_range_left,
        bins,
        colors,
        edge_colors,
        scale=1.05,
    )
    _plot_dataset_pair(
        datasets["Aggression"][0],
        datasets["Aggression"][1],
        axes[1, 2],
        axes[1, 3],
        mean_range_right,
        var_range_right,
        bins,
        colors,
        edge_colors,
        scale=1.05,
    )

    titles = [
        ["Offensive-Mean", "Offensive-Var", "Toxic-Mean", "Toxic-Var"],
        ["HateSpeech-Mean", "HateSpeech-Var", "Aggression-Mean", "Aggression-Var"],
    ]
    for row in range(2):
        for col in range(4):
            axes[row, col].set_title(titles[row][col], fontsize=13, pad=6)
            axes[row, col].tick_params(axis="x", labelsize=10)
            axes[row, col].tick_params(axis="y", labelsize=10)
            if col in (0, 2):
                axes[row, col].set_xlabel("Mean")
            else:
                axes[row, col].set_xlabel("Variance")
            if col == 0:
                axes[row, col].set_ylabel("Proportion")

    fig.tight_layout(w_pad=1.2, h_pad=1.2)

    output_path = Path(output_path)
    fig.savefig(output_path, bbox_inches="tight")
    if save_png:
        fig.savefig(output_path.with_suffix(".png"), dpi=300, bbox_inches="tight")

    return datasets, fig


if __name__ == "__main__":
    table, _ = compute_dataset_stats()
    plot_dataset_distributions()
    table.to_csv("dataset_stats_summary.csv", index=False)
    print(table.to_string(index=False))
