import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split

from data_processing.aggression_data import AggressionDataset
from data_processing.feature_loader import FeatureLoader
from data_processing.hatespeech_data import HateSpeech_Dataset
from data_processing.offensive_data import Offensive_Dataset
from data_processing.sentence_similarity_data import SentenceSimilarity_Dataset
from data_processing.sentiment_data import Sentiment_Dataset
from data_processing.toxicity_data import Toxic_Dataset
from evaluation.evaluator_uncertainty import binary_evaluator, ordinal_likert_evaluator
from models.baseline_models import Binary_Model, MultiClassClassifier
from training.self_defined_loss import (
    BinaryCELoss,
    CELoss,
    EMDLoss,
    KLDivergenceLoss,
    OrdinalCumulativeCE,
    OrdinalCumulativeKL,
)
from training.trainer_classes import Simple_Model_Trainer, TrainingConfig


PROJECT_DIR = Path(__file__).resolve().parents[1]
RESULT_ROOT = PROJECT_DIR / "disagreement_prediction"
PREDICTION_DIR = RESULT_ROOT / "result_hard_mean_rounded_prediction"


class TrainModels:
    def __init__(
        self,
        data="offensive",
        seed=42,
        encoder="sbert",
        eval_temperatures=None,
        device=None,
        hidden_dims=(512, 256),
        probing_name="mlp_probing",
    ):
        self.encoder = encoder
        self.data = data
        self.random_seed = seed
        self.hidden_dims = hidden_dims
        self.probing_name = probing_name
        self.device = torch.device(device) if device is not None else torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.eval_temperatures = [1.0] if eval_temperatures is None else list(eval_temperatures)

        self.dataset_loader, self.num_classes, self.binary_threshold = self._init_dataset(data)

        print("START")
        self.dataframe = self.dataset_loader.load_and_preprocess_data()

        print(f"Using device: {self.device}")
        print(f"Probing: {self.probing_name}, hidden_dims={self.hidden_dims}")
        self.feature_loader = FeatureLoader(encoder=encoder, device=self.device)
        self.comment_mapping_dict = self.feature_loader.build_comment_id_to_embedding_mapping(
            self.dataframe
        )

        print("length of dataset:", len(self.dataframe))
        self._prepare_data()

    def _init_dataset(self, data):
        if data == "toxic":
            return Toxic_Dataset(), 5, 0.35
        if data == "hatespeech":
            return HateSpeech_Dataset(), 3, 0.5
        if data == "offensive":
            return Offensive_Dataset(), 3, 0.5
        if data == "aggression":
            return AggressionDataset(), 7, 0.5
        if data == "sentiment":
            return Sentiment_Dataset(), 3, 0.5
        if data == "sentence_similarity":
            return SentenceSimilarity_Dataset(), 6, 0.5
        raise ValueError(f"Unknown dataset: {data}")

    def _prepare_data(self):
        self._split_data()
        self._build_dataloaders()

    def _split_data(self):
        unique_comment_ids = (
            self.dataframe
            .drop_duplicates(subset=["comment_id"])
            .comment_id
            .tolist()
        )

        train_ids, temp_ids = train_test_split(
            unique_comment_ids,
            test_size=0.4,
            random_state=self.random_seed,
        )

        val_ids, test_ids = train_test_split(
            temp_ids,
            test_size=0.5,
            random_state=self.random_seed,
        )

        self.train_comment_id = train_ids
        self.val_comment_id = val_ids
        self.test_comment_id = test_ids

        self.test_target_dist = np.stack(
            self.dataframe
            .set_index("comment_id")
            .loc[test_ids, "annotation_distribution"]
            .values
        )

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
        self.val_dist_dataloader = build("annotation_distribution", self.val_comment_id, False)
        self.test_dist_dataloader = build("annotation_distribution", self.test_comment_id, False)

        self.train_hard_dataloader = build("annotation_hard_mean_rounded", self.train_comment_id)
        self.val_hard_dataloader = build("annotation_hard_mean_rounded", self.val_comment_id, False)

        self.train_binary_hard_dataloader = build("binary_majority_hard", self.train_comment_id)
        self.val_binary_hard_dataloader = build("binary_majority_hard", self.val_comment_id, False)
        self.test_binary_hard_dataloader = build("binary_majority_hard", self.test_comment_id, False)

    def _temperature_label(self, temperature):
        return str(temperature).replace(".", "p")

    def _add_metrics_row(self, all_results, model_name, result, eval_temperature):
        row = {
            "model": model_name,
            "eval_temperature": eval_temperature,
        }
        row.update(self.flatten_eval_dict(result))
        all_results.append(row)

    def _evaluate_binary_model(self, model_name, model, test_loader, pred_distribution, all_results):
        for eval_temperature in self.eval_temperatures:
            result, binary_preds = binary_evaluator(
                model,
                test_loader,
                self.test_target_dist,
                temperature=eval_temperature,
                threshold=self.binary_threshold

            )
            print(f"{model_name} T={eval_temperature}", result)
            self._add_metrics_row(all_results, model_name, result, eval_temperature)

            t = self._temperature_label(eval_temperature)
            pred_distribution[f"{model_name}_T{t}"] = binary_preds

    def _evaluate_likert_model(self, model_name, model, pred_distribution, all_results):
        for eval_temperature in self.eval_temperatures:
            result, dist_preds = ordinal_likert_evaluator(
                model,
                self.test_dist_dataloader,
                temperature=eval_temperature,
                threshold=self.binary_threshold

            )
            print(f"{model_name} T={eval_temperature}", result)
            self._add_metrics_row(all_results, model_name, result, eval_temperature)

            t = self._temperature_label(eval_temperature)
            for i in range(dist_preds.shape[1]):
                pred_distribution[f"{model_name}_T{t}_{i}"] = dist_preds[:, i]

    def _train_binary_model(self, model_name, train_loader, val_loader, test_loader, dim, pred_distribution, all_results):
        print(f"============================{model_name} MODEL==================================")

        model = Binary_Model(input_dim=dim, hidden_dims=self.hidden_dims)
        trainer = Simple_Model_Trainer()

        config = TrainingConfig(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            criterion=BinaryCELoss(),
            optimizer=torch.optim.Adam(model.parameters(), lr=0.001),
            num_epochs=20,
            model_type=model_name,
            device=self.device,
        )

        trainer.train(config)
        self._evaluate_binary_model(model_name, model, test_loader, pred_distribution, all_results)

    def _train_likert_model(self, model_name, criterion, train_loader, val_loader, dim, pred_distribution, all_results):
        print(f"============================{model_name} MODEL==================================")

        model = MultiClassClassifier(
            input_dim=dim,
            num_classes=self.num_classes,
            hidden_dims=self.hidden_dims,
        )
        trainer = Simple_Model_Trainer()

        config = TrainingConfig(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            criterion=criterion,
            optimizer=torch.optim.Adam(model.parameters(), lr=0.001),
            num_epochs=20,
            model_type=model_name,
            device=self.device,
        )

        trainer.train(config)
        self._evaluate_likert_model(model_name, model, pred_distribution, all_results)

    def train_models(self):
        pred_distribution = {}
        all_results = []
        dim = next(iter(self.comment_mapping_dict.values())).shape[-1]

        self._train_binary_model(
            "Binary_Hard",
            self.train_binary_hard_dataloader,
            self.val_binary_hard_dataloader,
            self.test_binary_hard_dataloader,
            dim,
            pred_distribution,
            all_results,
        )

        likert_runs = [
            ("Cum_CE_Hard", OrdinalCumulativeCE(), self.train_hard_dataloader, self.val_hard_dataloader),
        ]

        for model_name, criterion, train_loader, val_loader in likert_runs:
            self._train_likert_model(
                model_name,
                criterion,
                train_loader,
                val_loader,
                dim,
                pred_distribution,
                all_results,
            )

        for i in range(self.num_classes):
            pred_distribution[f"Target_{i}"] = self.test_target_dist[:, i]

        PREDICTION_DIR.mkdir(parents=True, exist_ok=True)

        timestamp = time.strftime("%Y%m%d_%H%M%S")
        pred_df = pd.DataFrame(pred_distribution)
        pred_path = PREDICTION_DIR / f"{timestamp}_pred_results_{self.data}_S{self.random_seed}_{self.encoder}_{self.probing_name}.csv"
        pred_df.to_csv(pred_path, index=False)

        return pd.DataFrame(all_results)

    def flatten_eval_dict(self, eval_dict, prefix=""):
        flat = {}
        for k, v in eval_dict.items():
            k = k.strip().replace(" ", "").replace(":", "")
            key = f"{prefix}{k}"

            if isinstance(v, list):
                for i, item in enumerate(v):
                    flat[f"{key}_q{i}"] = float(item)
            elif isinstance(v, (np.floating, np.integer)):
                flat[key] = float(v)
            else:
                flat[key] = v

        return flat
