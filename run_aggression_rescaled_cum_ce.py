"""Train hard- and soft-target Cum-CE models on rescaled aggression labels.

The original aggression annotations are shifted to 0..6 by AggressionDataset.
This script symmetrically merges those labels, constructs both soft targets and
rounded-mean hard targets, trains Cum_CE_Hard and Cum_CE_Soft models, and writes
metric summaries plus per-example predictions.
"""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import random

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split

from data_processing.aggression_data import AggressionDataset
from data_processing.feature_loader import FeatureLoader
from evaluation.evaluator_uncertainty import ordinal_likert_evaluator
from models.baseline_models import MultiClassClassifier
from training.self_defined_loss import OrdinalCumulativeCE
from training.trainer_classes import Simple_Model_Trainer, TrainingConfig


PROJECT_DIR = Path(__file__).resolve().parent
RESULT_ROOT = PROJECT_DIR / "disagreement_prediction" / "aggression_rescaled_cum_ce"

SCALE_MAPS = {
    # Preserve the neutral midpoint and merge only the two outer pairs.
    5: np.asarray([0, 0, 1, 2, 3, 4, 4], dtype=np.int64),
    # Negative / neutral / positive around the original midpoint (label 3).
    3: np.asarray([0, 0, 0, 1, 2, 2, 2], dtype=np.int64),
}

DEFAULT_ENCODERS = [
    "minilm",
    "mpnet",
    "bert",
    "bert_large",
    "roberta",
    "roberta_large",
    "llama8b_mean",
    "qwen8b_mean",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run hard/soft Cum-CE on aggression labels merged to 5/3 points."
    )
    parser.add_argument("--encoder", nargs="+", default=["minilm"], choices=DEFAULT_ENCODERS)
    parser.add_argument("--scale", nargs="+", type=int, default=[5, 3], choices=[5, 3])
    parser.add_argument("--seed", nargs="+", type=int, default=[42, 36, 55, 23, 84])
    parser.add_argument("--runs", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument(
        "--temperature", nargs="+", type=float, default=[0.2, 0.5, 1.0, 1.5, 2.0, 4.0]
    )
    parser.add_argument("--device", choices=["cpu", "cuda"], default=None)
    return parser.parse_args()


def set_random_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def rescale_annotation_list(labels, scale: int) -> list[int]:
    labels = np.asarray(labels, dtype=np.int64)
    if labels.size == 0:
        raise ValueError("Aggression annotation_list cannot be empty")
    if labels.min() < 0 or labels.max() > 6:
        raise ValueError(f"Expected aggression labels in 0..6, got {labels.tolist()}")
    return SCALE_MAPS[scale][labels].tolist()


def soft_target(labels, scale: int) -> list[float]:
    counts = np.bincount(np.asarray(labels, dtype=np.int64), minlength=scale)
    return (counts / counts.sum()).astype(np.float32).tolist()


def rounded_mean_hard_target(labels, scale: int) -> tuple[int, list[float]]:
    # floor(x + 0.5) matches the rounding convention in AggressionDataset.
    hard_class = int(np.clip(np.floor(np.mean(labels) + 0.5), 0, scale - 1))
    one_hot = np.zeros(scale, dtype=np.float32)
    one_hot[hard_class] = 1.0
    return hard_class, one_hot.tolist()


def add_rescaled_targets(frame: pd.DataFrame, scale: int) -> pd.DataFrame:
    frame = frame.copy()
    merged_col = f"annotation_list_{scale}point"
    soft_col = f"annotation_soft_{scale}point"
    hard_class_col = f"annotation_hard_{scale}point_class"
    hard_col = f"annotation_hard_{scale}point"

    frame[merged_col] = frame["annotation_list"].apply(
        lambda labels: rescale_annotation_list(labels, scale)
    )
    frame[soft_col] = frame[merged_col].apply(lambda labels: soft_target(labels, scale))
    hard_pairs = frame[merged_col].apply(lambda labels: rounded_mean_hard_target(labels, scale))
    frame[hard_class_col] = hard_pairs.apply(lambda pair: pair[0])
    frame[hard_col] = hard_pairs.apply(lambda pair: pair[1])

    soft_matrix = np.stack(frame[soft_col].to_numpy())
    hard_matrix = np.stack(frame[hard_col].to_numpy())
    if soft_matrix.shape[1] != scale or hard_matrix.shape[1] != scale:
        raise AssertionError(f"{scale}-point targets do not have width {scale}")
    if not np.allclose(soft_matrix.sum(axis=1), 1.0):
        raise AssertionError(f"{scale}-point soft targets do not sum to one")
    if not np.allclose(hard_matrix.sum(axis=1), 1.0):
        raise AssertionError(f"{scale}-point hard targets are not one-hot")
    return frame


def flatten_metrics(metrics: dict) -> dict:
    flattened = {}
    for key, value in metrics.items():
        clean_key = key.strip().replace(" ", "").replace(":", "")
        if isinstance(value, (np.floating, np.integer)):
            value = float(value)
        flattened[clean_key] = value
    return flattened


def train_one_run(
    frame: pd.DataFrame,
    embedding_dict: dict,
    feature_loader: FeatureLoader,
    encoder: str,
    scale: int,
    split_seed: int,
    run: int,
    epochs: int,
    temperatures: list[float],
    device: torch.device,
) -> list[dict]:
    ids = frame.drop_duplicates("comment_id")["comment_id"].tolist()
    train_ids, temporary_ids = train_test_split(ids, test_size=0.4, random_state=split_seed)
    val_ids, test_ids = train_test_split(
        temporary_ids, test_size=0.5, random_state=split_seed
    )

    soft_col = f"annotation_soft_{scale}point"
    test_loader = feature_loader.build_dataloader(
        frame, test_ids, embedding_dict, target_column=soft_col, shuffle=False
    )

    input_dim = next(iter(embedding_dict.values())).shape[-1]
    target_matrix = torch.cat([target for _, target in test_loader]).numpy()
    prediction_columns = {
        "comment_id": test_ids,
        **{f"Target_{index}": target_matrix[:, index] for index in range(scale)},
    }
    metric_rows = []

    target_variants = {
        "Cum_CE_Hard": f"annotation_hard_{scale}point",
        "Cum_CE_Soft": soft_col,
    }
    for model_name, train_target_col in target_variants.items():
        train_loader = feature_loader.build_dataloader(
            frame,
            train_ids,
            embedding_dict,
            target_column=train_target_col,
            shuffle=True,
        )
        val_loader = feature_loader.build_dataloader(
            frame,
            val_ids,
            embedding_dict,
            target_column=train_target_col,
            shuffle=False,
        )
        model = MultiClassClassifier(
            input_dim=input_dim, num_classes=scale, hidden_dims=(512, 256)
        )
        config = TrainingConfig(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            criterion=OrdinalCumulativeCE(),
            optimizer=torch.optim.Adam(model.parameters(), lr=0.001),
            num_epochs=epochs,
            model_type=f"{model_name}_{scale}point",
            device=device,
        )
        Simple_Model_Trainer().train(config)

        for temperature in temperatures:
            metrics, predictions = ordinal_likert_evaluator(
                model, test_loader, temperature=temperature, threshold=0.5
            )
            row = {
                "model": model_name,
                "scale": scale,
                "encoder": encoder,
                "split_seed": split_seed,
                "run": run,
                "eval_temperature": temperature,
            }
            row.update(flatten_metrics(metrics))
            metric_rows.append(row)

            temperature_label = str(temperature).replace(".", "p")
            for index in range(scale):
                prediction_columns[
                    f"{model_name}_T{temperature_label}_{index}"
                ] = predictions[:, index]

    prediction_dir = RESULT_ROOT / "predictions"
    prediction_dir.mkdir(parents=True, exist_ok=True)
    prediction_path = prediction_dir / (
        f"aggression_{scale}point_{encoder}_S{split_seed}_R{run}_predictions.csv"
    )
    pd.DataFrame(prediction_columns).to_csv(prediction_path, index=False)
    return metric_rows


def main() -> None:
    args = parse_args()
    device = torch.device(
        args.device if args.device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested, but CUDA is unavailable")

    print(f"Using device: {device}")
    base_frame = AggressionDataset().load_and_preprocess_data()
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)

    for encoder in args.encoder:
        feature_loader = FeatureLoader(encoder=encoder, device=device)
        embedding_dict = feature_loader.build_comment_id_to_embedding_mapping(base_frame)

        for scale in args.scale:
            frame = add_rescaled_targets(base_frame, scale)
            all_metric_rows = []
            for split_seed in args.seed:
                for run in range(args.runs):
                    model_seed = split_seed * 1000 + run
                    set_random_seed(model_seed)
                    print(
                        f"Scale={scale}, encoder={encoder}, split_seed={split_seed}, "
                        f"run={run}, model_seed={model_seed}"
                    )
                    all_metric_rows.extend(
                        train_one_run(
                            frame=frame,
                            embedding_dict=embedding_dict,
                            feature_loader=feature_loader,
                            encoder=encoder,
                            scale=scale,
                            split_seed=split_seed,
                            run=run,
                            epochs=args.epochs,
                            temperatures=args.temperature,
                            device=device,
                        )
                    )

            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            metrics_path = RESULT_ROOT / (
                f"{timestamp}_aggression_{scale}point_{encoder}_cum_ce_metrics.csv"
            )
            pd.DataFrame(all_metric_rows).to_csv(metrics_path, index=False)
            print(f"Saved metrics to {metrics_path}")


if __name__ == "__main__":
    main()
