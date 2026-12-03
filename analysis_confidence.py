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


def load_confidence_results(
    datasets=DEFAULT_DATASETS,
    encoders=DEFAULT_ENCODERS,
    models=TARGET_MODELS,
    result_dir=None,
):
    """Load sbert/roberta confidence rows for the requested datasets and models."""
    frames = []
    required_columns = {
        "model",
        "eval_temperature",
        "Brier",
        "ECE",
        "split_seed",
        "run",
        "dataset",
    }

    for dataset in datasets:
        for encoder in encoders:
            result_file = find_result_file(dataset, encoder, result_dir)
            df = pd.read_csv(result_file)
            missing_columns = required_columns - set(df.columns)
            if missing_columns:
                raise ValueError(
                    f"Missing required columns in {result_file.name}: {missing_columns}"
                )

            filtered = df[df["model"].isin(models)].copy()
            filtered["dataset"] = dataset.lower()
            filtered["encoder"] = encoder.lower()
            filtered["source_file"] = result_file.name
            filtered = filtered.rename(columns={"eval_temperature": "temperature"})
            frames.append(filtered)

    if not frames:
        raise ValueError("No result files were loaded.")

    return pd.concat(frames, ignore_index=True)


def summarize_confidence(results):
    """Aggregate Brier and ECE by dataset, encoder, model, and temperature."""
    group_cols = ["dataset", "encoder", "model", "temperature"]
    summary = (
        results.groupby(group_cols, as_index=False)
        .agg(
            Brier_mean=("Brier", "mean"),
            Brier_std=("Brier", lambda values: values.std(ddof=0)),
            ECE_mean=("ECE", "mean"),
            ECE_std=("ECE", lambda values: values.std(ddof=0)),
            n=("Brier", "size"),
            source_file=("source_file", "first"),
        )
        .sort_values(group_cols)
        .reset_index(drop=True)
    )
    return summary


def summarize_best_temperatures(summary):
    """Return the best temperature per dataset/encoder/model for Brier and ECE."""
    best_rows = []
    group_cols = ["dataset", "encoder", "model"]

    for group_values, group in summary.groupby(group_cols, sort=False):
        group = group.sort_values("temperature")
        base = dict(zip(group_cols, group_values))

        for metric in METRICS:
            best_idx = group[f"{metric}_mean"].idxmin()
            best = group.loc[best_idx]
            best_rows.append(
                {
                    **base,
                    "metric": metric,
                    "best_temperature": best["temperature"],
                    "best_mean": best[f"{metric}_mean"],
                    "best_std": best[f"{metric}_std"],
                    "n": best["n"],
                }
            )

    return pd.DataFrame(best_rows)


def summarize_overall_confidence(results):
    """Aggregate Brier and ECE across all requested datasets."""
    group_cols = ["encoder", "model", "temperature"]
    overall = (
        results.groupby(group_cols, as_index=False)
        .agg(
            Brier_mean=("Brier", "mean"),
            Brier_std=("Brier", lambda values: values.std(ddof=0)),
            ECE_mean=("ECE", "mean"),
            ECE_std=("ECE", lambda values: values.std(ddof=0)),
            n=("Brier", "size"),
        )
        .sort_values(group_cols)
        .reset_index(drop=True)
    )
    overall.insert(0, "dataset", "all")
    return overall


def make_temperature_pivot(summary, metric):
    """Create a wide table with one column per temperature for quick inspection."""
    if metric not in METRICS:
        raise ValueError(f"metric must be one of {METRICS}, got {metric!r}")

    pivot = summary.pivot_table(
        index=["dataset", "encoder", "model"],
        columns="temperature",
        values=f"{metric}_mean",
    )
    pivot = pivot.rename(columns=lambda temp: f"T={temp:g}")
    return pivot.reset_index()


def plot_confidence_temperature_curves(
    summary,
    encoder,
    metric="Brier",
    datasets=DEFAULT_DATASETS,
    models=TARGET_MODELS,
    output_path=None,
):
    """Plot calibration metric curves with equally spaced temperature positions."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if metric not in METRICS:
        raise ValueError(f"metric must be one of {METRICS}, got {metric!r}")

    encoder = encoder.lower()
    plot_data = summary[summary["encoder"] == encoder].copy()
    if plot_data.empty:
        raise ValueError(f"No summary rows found for encoder={encoder!r}")

    temperatures = sorted(plot_data["temperature"].unique())
    x_positions = np.arange(len(temperatures))
    x_lookup = {temperature: idx for idx, temperature in enumerate(temperatures)}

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

        for model in models:
            model_data = dataset_data[dataset_data["model"] == model].copy()
            if model_data.empty:
                continue
            model_data = model_data.sort_values("temperature")

            xs = model_data["temperature"].map(x_lookup).to_numpy(dtype=float)
            means = model_data[f"{metric}_mean"].to_numpy(dtype=float)
            stds = model_data[f"{metric}_std"].to_numpy(dtype=float)
            color = MODEL_COLORS.get(model)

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
        ax.grid(axis="y", linestyle="--", alpha=0.25)
        ax.set_xlim(-0.25, len(temperatures) - 0.75)

    axes[0].set_ylabel(f"{metric} Score")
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
    fig.suptitle(f"{encoder.upper()} Calibration by Temperature", y=0.99, fontsize=18)
    fig.tight_layout(rect=(0, 0.16, 1, 0.95))

    if output_path is not None:
        fig.savefig(output_path, bbox_inches="tight", dpi=300)

    return fig


def plot_overall_confidence_temperature_curves(
    overall_summary,
    metric="Brier",
    encoders=DEFAULT_ENCODERS,
    models=TARGET_MODELS,
    output_path=None,
):
    """Plot overall calibration curves from confidence_temperature_summary_overall."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if metric not in METRICS:
        raise ValueError(f"metric must be one of {METRICS}, got {metric!r}")

    plot_data = overall_summary[overall_summary["dataset"] == "all"].copy()
    if plot_data.empty:
        raise ValueError("No overall summary rows found with dataset='all'.")

    temperatures = sorted(plot_data["temperature"].unique())
    x_positions = np.arange(len(temperatures))
    x_lookup = {temperature: idx for idx, temperature in enumerate(temperatures)}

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

    fig, axes = plt.subplots(1, len(encoders), figsize=(10, 4.8), sharex=True)
    if len(encoders) == 1:
        axes = [axes]

    for ax, encoder in zip(axes, encoders):
        encoder = encoder.lower()
        encoder_data = plot_data[plot_data["encoder"] == encoder].copy()
        if encoder_data.empty:
            ax.set_visible(False)
            continue

        for model in models:
            model_data = encoder_data[encoder_data["model"] == model].copy()
            if model_data.empty:
                continue
            model_data = model_data.sort_values("temperature")

            xs = model_data["temperature"].map(x_lookup).to_numpy(dtype=float)
            means = model_data[f"{metric}_mean"].to_numpy(dtype=float)
            stds = model_data[f"{metric}_std"].to_numpy(dtype=float)
            color = MODEL_COLORS.get(model)

            ax.plot(
                xs,
                means,
                color=color,
                linewidth=1.8,
                label=MODEL_LABELS.get(model, model),
            )
            ax.fill_between(xs, means - stds, means + stds, color=color, alpha=0.14)

        ax.set_title(encoder.upper())
        ax.set_xticks(x_positions)
        ax.set_xticklabels([f"{temperature:g}" for temperature in temperatures])
        ax.grid(axis="y", linestyle="--", alpha=0.25)
        ax.set_xlim(-0.25, len(temperatures) - 0.75)

    axes[0].set_ylabel(f"{metric} Score")
    fig.supxlabel("Temperature", y=0.13, fontsize=16)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.03),
        ncol=2,
        frameon=False,
    )
    fig.suptitle(f"Overall {metric} Calibration by Temperature", y=0.99, fontsize=18)
    fig.tight_layout(rect=(0, 0.17, 1, 0.94))

    if output_path is not None:
        fig.savefig(output_path, bbox_inches="tight", dpi=300)

    return fig


def write_confidence_analysis(
    output_dir=None,
    datasets=DEFAULT_DATASETS,
    encoders=DEFAULT_ENCODERS,
    models=TARGET_MODELS,
    result_dir=None,
):
    """Write long, best-temperature, and wide calibration summary CSV files."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if output_dir is None:
        output_dir = Path(__file__).resolve().parent / "disagreement_prediction" / "result_uncertainty"
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    results = load_confidence_results(
        datasets=datasets,
        encoders=encoders,
        models=models,
        result_dir=result_dir,
    )
    summary = summarize_confidence(results)
    overall = summarize_overall_confidence(results)
    best = summarize_best_temperatures(summary)
    overall_best = summarize_best_temperatures(overall)
    brier_pivot = make_temperature_pivot(summary, "Brier")
    ece_pivot = make_temperature_pivot(summary, "ECE")
    overall_brier_pivot = make_temperature_pivot(overall, "Brier")
    overall_ece_pivot = make_temperature_pivot(overall, "ECE")

    summary_path = output_dir / "confidence_temperature_summary.csv"
    overall_path = output_dir / "confidence_temperature_summary_overall.csv"
    best_path = output_dir / "confidence_best_temperatures.csv"
    overall_best_path = output_dir / "confidence_best_temperatures_overall.csv"
    brier_path = output_dir / "confidence_brier_by_temperature.csv"
    ece_path = output_dir / "confidence_ece_by_temperature.csv"
    overall_brier_path = output_dir / "confidence_brier_by_temperature_overall.csv"
    overall_ece_path = output_dir / "confidence_ece_by_temperature_overall.csv"

    summary.to_csv(summary_path, index=False)
    overall.to_csv(overall_path, index=False)
    best.to_csv(best_path, index=False)
    overall_best.to_csv(overall_best_path, index=False)
    brier_pivot.to_csv(brier_path, index=False)
    ece_pivot.to_csv(ece_path, index=False)
    overall_brier_pivot.to_csv(overall_brier_path, index=False)
    overall_ece_pivot.to_csv(overall_ece_path, index=False)

    plot_paths = {}
    for encoder in encoders:
        for metric in METRICS:
            metric_lower = metric.lower()
            pdf_path = output_dir / f"confidence_{metric_lower}_temperature_{encoder}.pdf"
            png_path = output_dir / f"confidence_{metric_lower}_temperature_{encoder}.png"
            fig = plot_confidence_temperature_curves(
                summary,
                encoder=encoder,
                metric=metric,
                datasets=datasets,
                models=models,
                output_path=pdf_path,
            )
            fig.savefig(png_path, bbox_inches="tight", dpi=300)
            plt.close(fig)
            plot_paths[f"{encoder}_{metric_lower}_pdf"] = pdf_path
            plot_paths[f"{encoder}_{metric_lower}_png"] = png_path

    for metric in METRICS:
        metric_lower = metric.lower()
        pdf_path = output_dir / f"confidence_{metric_lower}_temperature_overall.pdf"
        png_path = output_dir / f"confidence_{metric_lower}_temperature_overall.png"
        fig = plot_overall_confidence_temperature_curves(
            overall,
            metric=metric,
            encoders=encoders,
            models=models,
            output_path=pdf_path,
        )
        fig.savefig(png_path, bbox_inches="tight", dpi=300)
        plt.close(fig)
        plot_paths[f"overall_{metric_lower}_pdf"] = pdf_path
        plot_paths[f"overall_{metric_lower}_png"] = png_path

    return {
        "summary": summary,
        "overall": overall,
        "best": best,
        "overall_best": overall_best,
        "brier_pivot": brier_pivot,
        "ece_pivot": ece_pivot,
        "overall_brier_pivot": overall_brier_pivot,
        "overall_ece_pivot": overall_ece_pivot,
        "paths": {
            "summary": summary_path,
            "overall": overall_path,
            "best": best_path,
            "overall_best": overall_best_path,
            "brier_pivot": brier_path,
            "ece_pivot": ece_path,
            "overall_brier_pivot": overall_brier_path,
            "overall_ece_pivot": overall_ece_path,
            **plot_paths,
        },
    }


if __name__ == "__main__":
    outputs = write_confidence_analysis()

    print("Saved confidence calibration summaries:")
    for name, path in outputs["paths"].items():
        print(f"- {name}: {path}")

    print("\nBest temperatures by metric:")
    display_cols = [
        "dataset",
        "encoder",
        "model",
        "metric",
        "best_temperature",
        "best_mean",
        "best_std",
        "n",
    ]
    printable = outputs["best"][display_cols].copy()
    float_cols = printable.select_dtypes(include=[np.number]).columns
    printable[float_cols] = printable[float_cols].round(6)
    print(printable.to_string(index=False))

    print("\nOverall best temperatures across datasets:")
    printable = outputs["overall_best"][display_cols].copy()
    float_cols = printable.select_dtypes(include=[np.number]).columns
    printable[float_cols] = printable[float_cols].round(6)
    print(printable.to_string(index=False))
