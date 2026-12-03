#!/usr/bin/env python3
"""Summarize uncertainty result CSVs at eval_temperature=1.0.

Reads files from disagreement_prediction/result_uncertainty by default and computes
mean/std for each metric grouped by dataset, encoder, probing, and model.
"""

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT_DIR = PROJECT_DIR / "disagreement_prediction" / "result_uncertainty"
DEFAULT_OUTPUT_DIR = PROJECT_DIR / "disagreement_prediction" / "result_uncertainty_summary"

ID_COLUMNS = {"model", "eval_temperature", "split_seed", "run", "dataset", "probing", "encoder", "source_file"}
DATASET_NAMES = (
    "sentence_similarity",
    "emobank_arousal",
    "sentiment",
    "hatespeech",
    "offensive",
    "toxic",
    "aggression",
)
RESULT_SUFFIX = "_results.csv"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Summarize result_uncertainty CSV metrics for eval_temperature=1.0."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=DEFAULT_INPUT_DIR,
        help="Directory containing *_results.csv files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for summary CSVs.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=1.0,
        help="Eval temperature to summarize (default: 1.0).",
    )
    parser.add_argument(
        "--pattern",
        default="*_results.csv",
        help="Glob pattern for result files (default: *_results.csv).",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=DATASET_NAMES,
        help="Only summarize these datasets.",
    )
    parser.add_argument(
        "--append",
        action="store_true",
        help="Merge into the existing summary without removing unrelated rows.",
    )
    return parser.parse_args()


def parse_dataset_encoder(path):
    """Parse dataset/encoder from names like *_uncertainty_toxic_mpnet_results.csv."""
    name = path.name
    for dataset in DATASET_NAMES:
        marker = "_uncertainty_{}_".format(dataset)
        if marker in name and name.endswith(RESULT_SUFFIX):
            encoder = name.split(marker, 1)[1].rsplit(RESULT_SUFFIX, 1)[0]
            for probing_suffix in ("_mlp_probing", "_linear_probing"):
                if encoder.endswith(probing_suffix):
                    encoder = encoder[: -len(probing_suffix)]
                    break
            return dataset, encoder
    return "unknown", path.stem


def to_float(value):
    if value is None:
        return None
    text = str(value).strip()
    if text == "" or text.lower() in {"nan", "none"}:
        return None
    try:
        number = float(text)
    except ValueError:
        return None
    if math.isnan(number) or math.isinf(number):
        return None
    return number


def read_rows(input_dir, pattern, temperature, datasets=None):
    rows = []
    metric_names = set()

    for path in sorted(input_dir.glob(pattern)):
        if not path.is_file():
            continue

        parsed_dataset, parsed_encoder = parse_dataset_encoder(path)
        with path.open(newline="") as handle:
            reader = csv.DictReader(handle)
            if not reader.fieldnames:
                continue

            metric_names.update(name for name in reader.fieldnames if name not in ID_COLUMNS)
            for row in reader:
                row_temp = to_float(row.get("eval_temperature", ""))
                if row_temp is None or not math.isclose(row_temp, temperature, rel_tol=0, abs_tol=1e-9):
                    continue

                row.setdefault("dataset", parsed_dataset)
                row["dataset"] = row.get("dataset") or parsed_dataset
                if datasets and row["dataset"] not in datasets:
                    continue
                row["encoder"] = parsed_encoder
                row["probing"] = row.get("probing") or "mlp_probing"
                row["source_file"] = path.name
                rows.append(row)

    metric_order = [
        "KL", "JS", "EMD", "Mean-MSE", "Mean-Pearson", "Var-Spearman",
        "Brier", "ECE", "Precision", "Recall", "F1", "AUC",
    ]
    ordered_metrics = [name for name in metric_order if name in metric_names]
    ordered_metrics.extend(sorted(metric_names - set(ordered_metrics)))
    return rows, ordered_metrics


def summarize(rows, metric_names):
    grouped = defaultdict(lambda: defaultdict(list))
    counts = defaultdict(int)

    for row in rows:
        key = (
            row.get("dataset", ""),
            row.get("encoder", ""),
            row.get("probing", ""),
            row.get("model", ""),
        )
        counts[key] += 1
        for metric in metric_names:
            value = to_float(row.get(metric, ""))
            if value is not None:
                grouped[key][metric].append(value)

    summary_rows = []
    for key in sorted(grouped):
        dataset, encoder, probing, model = key
        out = {
            "dataset": dataset,
            "encoder": encoder,
            "probing": probing,
            "model": model,
            "n": counts[key],
        }
        for metric in metric_names:
            values = grouped[key].get(metric, [])
            out["{}_mean".format(metric)] = mean(values) if values else ""
            out["{}_std".format(metric)] = stdev(values) if len(values) > 1 else 0.0 if values else ""
        summary_rows.append(out)

    return summary_rows


def merge_existing_rows(path, new_rows):
    if not path.exists():
        return new_rows

    with path.open(newline="") as handle:
        existing_rows = list(csv.DictReader(handle))

    key_columns = ("dataset", "encoder", "probing", "model")
    merged = {
        tuple(row.get(column, "") for column in key_columns): row
        for row in existing_rows
    }
    for row in new_rows:
        key = tuple(str(row.get(column, "")) for column in key_columns)
        merged[key] = row

    return list(merged.values())


def write_numeric_summary(path, rows, metric_names):
    fieldnames = ["dataset", "encoder", "probing", "model", "n"]
    for metric in metric_names:
        fieldnames.extend(["{}_mean".format(metric), "{}_std".format(metric)])

    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_pretty_summary(path, rows, metric_names):
    fieldnames = ["dataset", "encoder", "probing", "model", "n"] + metric_names
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            pretty = {name: row[name] for name in ["dataset", "encoder", "probing", "model", "n"]}
            for metric in metric_names:
                m = row.get("{}_mean".format(metric), "")
                s = row.get("{}_std".format(metric), "")
                pretty[metric] = "" if m == "" else "{:.4f} +/- {:.4f}".format(float(m), float(s))
            writer.writerow(pretty)


def main():
    args = parse_args()
    rows, metric_names = read_rows(
        args.input_dir,
        args.pattern,
        args.temperature,
        datasets=set(args.datasets) if args.datasets else None,
    )
    if not rows:
        raise SystemExit("No rows found for eval_temperature={} in {}".format(args.temperature, args.input_dir))

    summary_rows = summarize(rows, metric_names)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    temp_label = str(args.temperature).replace(".", "p")
    numeric_path = args.output_dir / "uncertainty_metrics_temperature_{}_summary.csv".format(temp_label)
    pretty_path = args.output_dir / "uncertainty_metrics_temperature_{}_pretty.csv".format(temp_label)

    if args.append:
        summary_rows = merge_existing_rows(numeric_path, summary_rows)

    write_numeric_summary(numeric_path, summary_rows, metric_names)
    write_pretty_summary(pretty_path, summary_rows, metric_names)

    print("Read {} rows at eval_temperature={}".format(len(rows), args.temperature))
    print("Wrote {} grouped rows".format(len(summary_rows)))
    print("Numeric summary: {}".format(numeric_path))
    print("Pretty summary:  {}".format(pretty_path))


if __name__ == "__main__":
    main()
