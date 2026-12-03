import re
from pathlib import Path

import numpy as np
import pandas as pd


DEFAULT_DATASETS = ("offensive", "hatespeech", "toxic", "aggression")
DEFAULT_ENCODERS = ("sbert", "roberta")
TARGET_MODELS = ("Cum_CE_Hard", "Cum_CE_Soft", "Cum_KL_Hard", "Cum_KL_Soft")
METRICS = ("Brier", "ECE")
DATASET_TITLES = {
    "offensive": "Offensive",
    "hatespeech": "HateSpeech",
    "toxic": "Toxic",
    "aggression": "Aggression",
}
MODEL_LABELS = {
    "Cum_CE_Hard": "CumCE Likert Hard",
    "Cum_CE_Soft": "CumCE Likert Dist.",
    "Cum_KL_Hard": "CumKL Likert Hard",
    "Cum_KL_Soft": "CumKL Likert Dist.",
}
MODEL_COLORS = {
    "Cum_CE_Hard": "#6F3F3E",
    "Cum_CE_Soft": "#D96E6A",
    "Cum_KL_Hard": "#6F8A66",
    "Cum_KL_Soft": "#E8B45E",
}
PRED_FILE_RE = re.compile(
    r"(?P<timestamp>\d{8}_\d{6})_Geometry_pred_results_"
    r"(?P<dataset>.+)_S(?P<seed>\d+)_(?P<encoder>[^.]+)\.csv$"
)


def get_default_prediction_dir():
    """Return the uncertainty prediction folder, preferring the new run output path."""
    if "__file__" in globals():
        base = Path(__file__).resolve().parent
    else:
        base = Path.cwd()

    candidates = (
        base / "disagreement_prediction" / "result_uncertainty_prediction",
    )
    for candidate in candidates:
        if candidate.exists():
            return candidate

    return candidates[0]


def get_default_output_dir():
    base = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
    return base / "disagreement_prediction" / "result_uncertainty"


def parse_prediction_filename(path):
    match = PRED_FILE_RE.match(Path(path).name)
    if not match:
        return None
    info = match.groupdict()
    info["seed"] = int(info["seed"])
    info["path"] = Path(path)
    return info


def find_prediction_files(
    datasets=DEFAULT_DATASETS,
    encoders=DEFAULT_ENCODERS,
    prediction_dir=None,
):
    """Find prediction CSV files and assign run ids within dataset/encoder/seed."""
    prediction_dir = (
        get_default_prediction_dir() if prediction_dir is None else Path(prediction_dir)
    )
    if not prediction_dir.exists():
        raise FileNotFoundError(f"Prediction folder does not exist: {prediction_dir}")

    datasets = {dataset.lower() for dataset in datasets}
    encoders = {encoder.lower() for encoder in encoders}

    parsed = []
    for path in prediction_dir.glob("*_Geometry_pred_results_*_S*_*.csv"):
        info = parse_prediction_filename(path)
        if info is None:
            continue
        info["dataset"] = info["dataset"].lower()
        info["encoder"] = info["encoder"].lower()
        if info["dataset"] in datasets and info["encoder"] in encoders:
            parsed.append(info)

    if not parsed:
        raise FileNotFoundError(
            f"No prediction files found for datasets={sorted(datasets)} "
            f"and encoders={sorted(encoders)} in {prediction_dir}"
        )

    parsed = sorted(
        parsed,
        key=lambda item: (
            item["dataset"],
            item["encoder"],
            item["seed"],
            item["timestamp"],
        ),
    )

    files = []
    for _, group in pd.DataFrame(parsed).groupby(["dataset", "encoder", "seed"]):
        for run, (_, row) in enumerate(group.sort_values("timestamp").iterrows()):
            item = row.to_dict()
            item["run"] = run
            files.append(item)

    return files


def _temperature_from_token(token):
    return float(token.replace("p", "."))


def infer_target_columns(columns):
    target_cols = sorted(
        [col for col in columns if re.fullmatch(r"Target_\d+", col)],
        key=lambda col: int(col.rsplit("_", 1)[1]),
    )
    if not target_cols:
        raise ValueError("No Target_* columns found.")
    return target_cols


def infer_model_temperature_columns(columns, model, class_num):
    pattern = re.compile(rf"^{re.escape(model)}_T(?P<temperature>[0-9]+p[0-9]+)_(?P<class>\d+)$")
    by_temperature = {}

    for col in columns:
        match = pattern.match(col)
        if not match:
            continue
        temperature = _temperature_from_token(match.group("temperature"))
        class_idx = int(match.group("class"))
        by_temperature.setdefault(temperature, {})[class_idx] = col

    complete = {}
    for temperature, class_cols in by_temperature.items():
        if sorted(class_cols) == list(range(class_num)):
            complete[temperature] = [class_cols[idx] for idx in range(class_num)]

    return complete


def multiclass_brier(pred_prob, target_prob):
    """Mean multi-class Brier score: mean_i sum_k (p_ik - y_ik)^2."""
    return np.mean(np.sum((pred_prob - target_prob) ** 2, axis=1))


def multiclass_ece(pred_prob, target_prob, n_bins=10):
    """
    Multi-class ECE for soft labels.

    Confidence is max_k p_k. Bin accuracy is the mean target probability assigned
    to each sample's predicted class, so this works with soft annotation targets.
    """
    confidence = pred_prob.max(axis=1)
    pred_class = pred_prob.argmax(axis=1)
    soft_correctness = target_prob[np.arange(len(target_prob)), pred_class]

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0

    for i in range(n_bins):
        if i == n_bins - 1:
            mask = (confidence >= bins[i]) & (confidence <= bins[i + 1])
        else:
            mask = (confidence >= bins[i]) & (confidence < bins[i + 1])

        if not mask.any():
            continue

        bin_acc = soft_correctness[mask].mean()
        bin_conf = confidence[mask].mean()
        ece += mask.mean() * abs(bin_acc - bin_conf)

    return ece


def compute_file_metrics(path, models=TARGET_MODELS, n_bins=10):
    """Compute K-class Brier/ECE for one prediction CSV."""
    header = pd.read_csv(path, nrows=0)
    columns = list(header.columns)
    target_cols = infer_target_columns(columns)
    class_num = len(target_cols)

    model_columns = {}
    usecols = list(target_cols)
    for model in models:
        temp_cols = infer_model_temperature_columns(columns, model, class_num)
        if not temp_cols:
            continue
        model_columns[model] = temp_cols
        for cols in temp_cols.values():
            usecols.extend(cols)

    if not model_columns:
        raise ValueError(f"No requested model probability columns found in {path}")

    usecols = list(dict.fromkeys(usecols))
    df = pd.read_csv(path, usecols=usecols)
    target_prob = df[target_cols].to_numpy(dtype=np.float64)

    rows = []
    for model, temp_cols in model_columns.items():
        for temperature, pred_cols in sorted(temp_cols.items()):
            pred_prob = df[pred_cols].to_numpy(dtype=np.float64)
            rows.append(
                {
                    "model": model,
                    "temperature": temperature,
                    "Brier": multiclass_brier(pred_prob, target_prob),
                    "Brier_normalized": multiclass_brier(pred_prob, target_prob)
                    / class_num,
                    "ECE": multiclass_ece(pred_prob, target_prob, n_bins=n_bins),
                    "class_num": class_num,
                    "n_examples": len(df),
                }
            )

    return pd.DataFrame(rows)


def compute_prediction_metrics(
    datasets=DEFAULT_DATASETS,
    encoders=DEFAULT_ENCODERS,
    models=TARGET_MODELS,
    prediction_dir=None,
    n_bins=10,
):
    """Compute per-file K-class Brier/ECE from prediction-level probabilities."""
    files = find_prediction_files(
        datasets=datasets,
        encoders=encoders,
        prediction_dir=prediction_dir,
    )

    frames = []
    for info in files:
        metrics = compute_file_metrics(info["path"], models=models, n_bins=n_bins)
        metrics.insert(0, "dataset", info["dataset"])
        metrics.insert(1, "encoder", info["encoder"])
        metrics.insert(2, "split_seed", info["seed"])
        metrics.insert(3, "run", info["run"])
        metrics.insert(4, "source_file", info["path"].name)
        frames.append(metrics)

    return pd.concat(frames, ignore_index=True)


def summarize_metrics(metrics):
    group_cols = ["dataset", "encoder", "model", "temperature"]
    return (
        metrics.groupby(group_cols, as_index=False)
        .agg(
            Brier_mean=("Brier", "mean"),
            Brier_std=("Brier", lambda values: values.std(ddof=0)),
            Brier_normalized_mean=("Brier_normalized", "mean"),
            Brier_normalized_std=(
                "Brier_normalized",
                lambda values: values.std(ddof=0),
            ),
            ECE_mean=("ECE", "mean"),
            ECE_std=("ECE", lambda values: values.std(ddof=0)),
            n_runs=("Brier", "size"),
            n_examples=("n_examples", "first"),
            class_num=("class_num", "first"),
        )
        .sort_values(group_cols)
        .reset_index(drop=True)
    )


def summarize_overall_metrics(metrics):
    def unique_class_nums(values):
        return ",".join(str(value) for value in sorted(set(values)))

    group_cols = ["encoder", "model", "temperature"]
    overall = (
        metrics.groupby(group_cols, as_index=False)
        .agg(
            Brier_mean=("Brier", "mean"),
            Brier_std=("Brier", lambda values: values.std(ddof=0)),
            Brier_normalized_mean=("Brier_normalized", "mean"),
            Brier_normalized_std=(
                "Brier_normalized",
                lambda values: values.std(ddof=0),
            ),
            ECE_mean=("ECE", "mean"),
            ECE_std=("ECE", lambda values: values.std(ddof=0)),
            n_runs=("Brier", "size"),
            class_nums=("class_num", unique_class_nums),
        )
        .sort_values(group_cols)
        .reset_index(drop=True)
    )
    overall.insert(0, "dataset", "all")
    return overall


def plot_multiclass_temperature_curves(
    summary,
    encoder,
    metric="Brier",
    datasets=DEFAULT_DATASETS,
    models=TARGET_MODELS,
    output_path=None,
):
    """Plot one encoder's four dataset panels with equally spaced temperatures."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if metric not in METRICS:
        raise ValueError(f"metric must be one of {METRICS}, got {metric!r}")

    encoder = encoder.lower()
    plot_data = summary[summary["encoder"] == encoder].copy()
    if plot_data.empty:
        raise ValueError(f"No summary rows found for encoder={encoder!r}")

    value_col = f"{metric}_mean"
    std_col = f"{metric}_std"
    temperatures = sorted(plot_data["temperature"].unique())
    x_positions = np.arange(len(temperatures))
    x_lookup = {temperature: idx for idx, temperature in enumerate(temperatures)}
    temperature_one_x = x_lookup.get(1.0)

    plt.rcParams.update(
        {
            "font.size": 11,
            "axes.titlesize": 17,
            "axes.labelsize": 15,
            "legend.fontsize": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    fig, axes = plt.subplots(1, len(datasets), figsize=(18, 4.8), sharex=True)
    if len(datasets) == 1:
        axes = [axes]

    for ax, dataset in zip(axes, datasets):
        dataset = dataset.lower()
        dataset_data = plot_data[plot_data["dataset"] == dataset].copy()
        if dataset_data.empty:
            ax.set_visible(False)
            continue

        plotted_values = []

        for model in models:
            model_data = dataset_data[dataset_data["model"] == model].copy()
            if model_data.empty:
                continue
            model_data = model_data.sort_values("temperature")

            xs = model_data["temperature"].map(x_lookup).to_numpy(dtype=float)
            means = model_data[value_col].to_numpy(dtype=float)
            stds = model_data[std_col].to_numpy(dtype=float)
            color = MODEL_COLORS.get(model)
            plotted_values.append(means)

            ax.plot(
                xs,
                means,
                color=color,
                linewidth=1.6,
                label=MODEL_LABELS.get(model, model),
            )
            ax.fill_between(xs, means - stds, means + stds, color=color, alpha=0.13)

        ax.set_title(DATASET_TITLES.get(dataset, dataset.title()))
        ax.set_xticks(x_positions)
        ax.set_xticklabels([f"{temperature:g}" for temperature in temperatures])
        if temperature_one_x is not None:
            ax.axvline(
                temperature_one_x,
                color="#555555",
                linestyle="--",
                linewidth=1.1,
                alpha=0.65,
                zorder=0,
            )
        if plotted_values:
            ax.axhline(
                np.min(np.concatenate(plotted_values)),
                color="#333333",
                linestyle="--",
                linewidth=1.1,
                alpha=0.7,
                zorder=0,
            )
        ax.grid(axis="y", linestyle="--", alpha=0.25)
        ax.set_xlim(-0.25, len(temperatures) - 0.75)

    fig.supxlabel("Temperature", y=0.13, fontsize=16)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.03),
        ncol=4,
        frameon=False,
    )
    metric_titles = {
        "Brier": "Brier score with temperature scaling",
        "ECE": "ECE score with temperature scaling",
    }
    fig.suptitle(
        metric_titles.get(metric, f"{metric} score with temperature scaling"),
        y=0.99,
        fontsize=18,
    )
    fig.tight_layout(rect=(0, 0.16, 1, 0.95))

    if output_path is not None:
        fig.savefig(output_path, bbox_inches="tight", dpi=300)

    return fig


def plot_multiclass_calibration_curves(
    summary,
    encoder,
    datasets=DEFAULT_DATASETS,
    models=TARGET_MODELS,
    output_path=None,
):
    """Plot Brier and ECE for one encoder in a single stacked figure."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    encoder = encoder.lower()
    plot_data = summary[summary["encoder"] == encoder].copy()
    if plot_data.empty:
        raise ValueError(f"No summary rows found for encoder={encoder!r}")

    temperatures = sorted(plot_data["temperature"].unique())
    x_positions = np.arange(len(temperatures))
    x_lookup = {temperature: idx for idx, temperature in enumerate(temperatures)}
    temperature_one_x = x_lookup.get(1.0)

    plt.rcParams.update(
        {
            "font.size": 11,
            "axes.titlesize": 17,
            "axes.labelsize": 15,
            "legend.fontsize": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    fig, axes = plt.subplots(
        len(METRICS),
        len(datasets),
        figsize=(18, 8.4),
        sharex=True,
    )
    if len(datasets) == 1:
        axes = axes.reshape(len(METRICS), 1)

    for row_idx, metric in enumerate(METRICS):
        value_col = f"{metric}_mean"
        std_col = f"{metric}_std"

        for col_idx, dataset in enumerate(datasets):
            ax = axes[row_idx, col_idx]
            dataset = dataset.lower()
            dataset_data = plot_data[plot_data["dataset"] == dataset].copy()
            if dataset_data.empty:
                ax.set_visible(False)
                continue

            plotted_values = []

            for model in models:
                model_data = dataset_data[dataset_data["model"] == model].copy()
                if model_data.empty:
                    continue
                model_data = model_data.sort_values("temperature")

                xs = model_data["temperature"].map(x_lookup).to_numpy(dtype=float)
                means = model_data[value_col].to_numpy(dtype=float)
                stds = model_data[std_col].to_numpy(dtype=float)
                color = MODEL_COLORS.get(model)
                plotted_values.append(means)

                ax.plot(
                    xs,
                    means,
                    color=color,
                    linewidth=1.6,
                    label=MODEL_LABELS.get(model, model),
                )
                ax.fill_between(xs, means - stds, means + stds, color=color, alpha=0.13)

            ax.set_title(DATASET_TITLES.get(dataset, dataset.title()))
            ax.set_xticks(x_positions)
            ax.set_xticklabels([f"{temperature:g}" for temperature in temperatures])
            if temperature_one_x is not None:
                ax.axvline(
                    temperature_one_x,
                    color="#555555",
                    linestyle="--",
                    linewidth=1.1,
                    alpha=0.65,
                        zorder=0,
                    )
            if plotted_values:
                ax.axhline(
                    np.min(np.concatenate(plotted_values)),
                    color="#333333",
                    linestyle="--",
                    linewidth=1.1,
                    alpha=0.7,
                    zorder=0,
                )
            ax.grid(axis="y", linestyle="--", alpha=0.25)
            ax.set_xlim(-0.25, len(temperatures) - 0.75)

    fig.supxlabel("Temperature", y=0.08, fontsize=16)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.01),
        ncol=4,
        frameon=False,
    )
    fig.text(
        0.5,
        0.985,
        "Brier score with temperature scaling",
        ha="center",
        va="top",
        fontsize=18,
    )
    fig.text(
        0.5,
        0.55,
        "ECE score with temperature scaling",
        ha="center",
        va="top",
        fontsize=18,
    )
    fig.tight_layout(rect=(0, 0.09, 1, 0.94), h_pad=3.2)
    fig.subplots_adjust(hspace=0.5)

    if output_path is not None:
        fig.savefig(output_path, bbox_inches="tight", dpi=300)

    return fig


def write_analysis_confidence_2(output_dir=None, **kwargs):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_dir = get_default_output_dir() if output_dir is None else Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    metrics = compute_prediction_metrics(**kwargs)
    summary = summarize_metrics(metrics)
    overall = summarize_overall_metrics(metrics)

    metrics_path = output_dir / "confidence2_multiclass_metrics_by_run.csv"
    summary_path = output_dir / "confidence2_multiclass_summary.csv"
    overall_path = output_dir / "confidence2_multiclass_summary_overall.csv"

    metrics.to_csv(metrics_path, index=False)
    summary.to_csv(summary_path, index=False)
    overall.to_csv(overall_path, index=False)

    plot_paths = {}
    encoders = kwargs.get("encoders", DEFAULT_ENCODERS)
    datasets = kwargs.get("datasets", DEFAULT_DATASETS)
    models = kwargs.get("models", TARGET_MODELS)
    for encoder in encoders:
        pdf_path = output_dir / f"confidence2_multiclass_calibration_{encoder}.pdf"
        png_path = output_dir / f"confidence2_multiclass_calibration_{encoder}.png"
        fig = plot_multiclass_calibration_curves(
            summary,
            encoder=encoder,
            datasets=datasets,
            models=models,
            output_path=pdf_path,
        )
        fig.savefig(png_path, bbox_inches="tight", dpi=300)
        plt.close(fig)
        plot_paths[f"{encoder}_calibration_pdf"] = pdf_path
        plot_paths[f"{encoder}_calibration_png"] = png_path

    return {
        "metrics": metrics,
        "summary": summary,
        "overall": overall,
        "paths": {
            "metrics": metrics_path,
            "summary": summary_path,
            "overall": overall_path,
            **plot_paths,
        },
    }


if __name__ == "__main__":
    outputs = write_analysis_confidence_2()

    print("Saved multi-class confidence summaries:")
    for name, path in outputs["paths"].items():
        print(f"- {name}: {path}")

    print("\nOverall multi-class summary:")
    printable = outputs["overall"].copy()
    float_cols = printable.select_dtypes(include=[np.number]).columns
    printable[float_cols] = printable[float_cols].round(6)
    print(printable.to_string(index=False))
