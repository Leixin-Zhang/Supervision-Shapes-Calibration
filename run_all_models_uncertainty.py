from datetime import datetime
import argparse
from pathlib import Path

import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent
RESULT_ROOT = PROJECT_DIR / "disagreement_prediction"

SPLIT_SEEDS = [42, 36, 55, 23, 84]
EVAL_TEMPERATURES = [0.2, 0.5, 1.0, 1.5, 2.0, 4.0]
NUM_RUNS = 2

DEFAULT_DATASETS = [
    "offensive",
    "hatespeech",
    "toxic",
    "aggression",
    "sentiment",
    "sentence_similarity",
]
AVAILABLE_DATASETS = [
    "hatespeech",
    "offensive",
    "toxic",
    "aggression",
    *DEFAULT_DATASETS,
]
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


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run MLP uncertainty models for selected datasets and encoders."
    )
    parser.add_argument(
        "--encoder",
        nargs="+",
        default=DEFAULT_ENCODERS,
        choices=DEFAULT_ENCODERS,
        help="Mean-pooled embedding encoders to run.",
    )
    parser.add_argument(
        "--dataset",
        nargs="+",
        default=DEFAULT_DATASETS,
        choices=AVAILABLE_DATASETS,
        help="Datasets to run.",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    from training.train_models_uncertainty_new import TrainModels
    hidden_dims = (512, 256)
    probing_name = "mlp_probing"

    for dataset in args.dataset:
        for encoder in args.encoder:
            all_dfs = []

            print(f"\n===== Dataset = {dataset}, Encoder = {encoder} =====")
            print(f"Eval temperatures = {EVAL_TEMPERATURES}")

            for split_seed in SPLIT_SEEDS:
                print(f"Split seed = {split_seed}")

                for run in range(NUM_RUNS):
                    train_models = TrainModels(
                        data=dataset,
                        seed=split_seed,
                        eval_temperatures=EVAL_TEMPERATURES,
                        encoder=encoder,
                        hidden_dims=hidden_dims,
                        probing_name=probing_name,
                    )
                    result_df = train_models.train_models()
                    result_df["split_seed"] = split_seed
                    result_df["run"] = run
                    result_df["dataset"] = dataset
                    result_df["probing"] = probing_name
                    all_dfs.append(result_df)

            final_df = pd.concat(all_dfs, ignore_index=True)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            result_dir = RESULT_ROOT / "result_hard_mean_rounded_summary"
            result_dir.mkdir(parents=True, exist_ok=True)

            output_path = (
                result_dir
                / f"{timestamp}_uncertainty_{dataset}_{encoder}_{probing_name}_results.csv"
            )
            final_df.to_csv(output_path, index=False)
            print(f"Saved results to {output_path}")


if __name__ == "__main__":
    main()
