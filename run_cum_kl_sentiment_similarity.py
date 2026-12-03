"""Run cumulative-KL hard-majority and soft models on the two ordinal datasets."""

import argparse
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

from training.self_defined_loss import OrdinalCumulativeKL
from training.train_models_uncertainty_new import TrainModels


PROJECT_DIR = Path(__file__).resolve().parent
RESULT_ROOT = PROJECT_DIR / "disagreement_prediction" / "result_cum_kl_majority"
SUMMARY_DIR = RESULT_ROOT / "summary"
PREDICTION_DIR = RESULT_ROOT / "prediction"

SPLIT_SEEDS = [42, 36, 55, 23, 84]
EVAL_TEMPERATURES = [0.2, 0.5, 1.0, 1.5, 2.0, 4.0]
NUM_RUNS = 2
DATASETS = ["sentiment", "sentence_similarity"]
ENCODERS = [
    "minilm",
    "mpnet",
    "bert",
    "bert_large",
    "roberta",
    "roberta_large",
    "llama8b_mean",
    "qwen8b_mean",
]


class CumKLTrainModels(TrainModels):
    def _build_dataloaders(self):
        def build(target, ids, shuffle=True):
            return self.feature_loader.build_dataloader(
                self.dataframe,
                ids,
                self.comment_mapping_dict,
                target_column=target,
                shuffle=shuffle,
            )

        self.train_dist_dataloader = build("annotation_distribution", self.train_comment_id)
        self.val_dist_dataloader = build(
            "annotation_distribution", self.val_comment_id, False
        )
        self.test_dist_dataloader = build(
            "annotation_distribution", self.test_comment_id, False
        )

        # Deliberately use the annotator majority class, not rounded mean score.
        self.train_hard_dataloader = build(
            "annotation_hard_majority", self.train_comment_id
        )
        self.val_hard_dataloader = build(
            "annotation_hard_majority", self.val_comment_id, False
        )

    def train_models(self):
        predictions = {}
        results = []
        dim = next(iter(self.comment_mapping_dict.values())).shape[-1]

        runs = [
            (
                "Cum_KL_Hard",
                self.train_hard_dataloader,
                self.val_hard_dataloader,
            ),
            (
                "Cum_KL_Soft",
                self.train_dist_dataloader,
                self.val_dist_dataloader,
            ),
        ]
        for model_name, train_loader, val_loader in runs:
            self._train_likert_model(
                model_name,
                OrdinalCumulativeKL(),
                train_loader,
                val_loader,
                dim,
                predictions,
                results,
            )

        for i in range(self.num_classes):
            predictions[f"Target_{i}"] = self.test_target_dist[:, i]

        PREDICTION_DIR.mkdir(parents=True, exist_ok=True)
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        path = PREDICTION_DIR / (
            f"{timestamp}_pred_results_{self.data}_S{self.random_seed}_"
            f"{self.encoder}_{self.probing_name}.csv"
        )
        pd.DataFrame(predictions).to_csv(path, index=False)
        return pd.DataFrame(results)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--encoder", nargs="+", choices=ENCODERS, default=ENCODERS)
    parser.add_argument("--dataset", nargs="+", choices=DATASETS, default=DATASETS)
    return parser.parse_args()


def main():
    args = parse_args()
    for dataset in args.dataset:
        for encoder in args.encoder:
            frames = []
            print(f"\n===== Dataset = {dataset}, Encoder = {encoder} =====")
            for split_seed in SPLIT_SEEDS:
                for run in range(NUM_RUNS):
                    print(f"Split seed = {split_seed}, run = {run}")
                    trainer = CumKLTrainModels(
                        data=dataset,
                        seed=split_seed,
                        eval_temperatures=EVAL_TEMPERATURES,
                        encoder=encoder,
                        hidden_dims=(512, 256),
                        probing_name="mlp_probing",
                    )
                    frame = trainer.train_models()
                    frame["split_seed"] = split_seed
                    frame["run"] = run
                    frame["dataset"] = dataset
                    frame["probing"] = "mlp_probing"
                    frames.append(frame)

            SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            path = SUMMARY_DIR / (
                f"{timestamp}_cum_kl_{dataset}_{encoder}_mlp_probing_results.csv"
            )
            pd.concat(frames, ignore_index=True).to_csv(path, index=False)
            print(f"Saved results to {path}")


if __name__ == "__main__":
    main()
