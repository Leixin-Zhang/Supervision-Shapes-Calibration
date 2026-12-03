import copy
import os
from dataclasses import dataclass
from typing import Callable, Dict, Any, Optional

import torch
import torch.nn as nn


@dataclass
class TrainingConfig:
    model: nn.Module
    train_loader: torch.utils.data.DataLoader
    val_loader: Optional[torch.utils.data.DataLoader]
    criterion: Callable
    optimizer: torch.optim.Optimizer
    num_epochs: int = 10
    eval_func: Optional[Callable] = None
    model_type: str = "simple"
    device: Optional[torch.device] = None

    def __post_init__(self):
        if self.device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class Simple_Model_Trainer:
    def train(
        self,
        config: TrainingConfig,
        early_stop_patience: int = 5,
        min_delta: float = 0.0,
        save_dir: str = "./checkpoints",
    ) -> Dict[str, Any]:
        os.makedirs(save_dir, exist_ok=True)
        config.model.to(config.device)

        history = {
            "train_loss": [],
            "val_loss": [],
            "val_metrics": [],
        }

        best_val_loss = None
        epochs_no_improve = 0
        best_model_state = None

        for epoch in range(config.num_epochs):
            config.model.train()
            epoch_loss = 0.0
            num_batches = 0

            for text, label in config.train_loader:
                text = text.to(config.device)
                label = label.to(config.device)

                config.optimizer.zero_grad()
                preds = config.model(text)

                if preds.dim() > label.dim():
                    preds = preds.squeeze(-1)

                loss = config.criterion(preds, label)
                loss.backward()
                config.optimizer.step()

                epoch_loss += loss.item()
                num_batches += 1

            train_loss = epoch_loss / num_batches
            history["train_loss"].append(train_loss)

            if config.val_loader is None:
                continue

            config.model.eval()
            val_loss = 0.0
            val_batches = 0

            with torch.no_grad():
                for text, label in config.val_loader:
                    text = text.to(config.device)
                    label = label.to(config.device)

                    preds = config.model(text)
                    if preds.dim() > label.dim():
                        preds = preds.squeeze(-1)

                    loss = config.criterion(preds, label)
                    val_loss += loss.item()
                    val_batches += 1

            val_loss /= val_batches
            history["val_loss"].append(val_loss)

            if best_val_loss is None or val_loss < best_val_loss - min_delta:
                best_val_loss = val_loss
                epochs_no_improve = 0
                best_model_state = copy.deepcopy(config.model.state_dict())
            else:
                epochs_no_improve += 1

            if epochs_no_improve >= early_stop_patience:
                print(f"Early stopping at epoch {epoch + 1}")
                if best_model_state is not None:
                    config.model.load_state_dict(best_model_state)
                break

        if best_model_state is not None:
            config.model.load_state_dict(best_model_state)

        return history
