
import torch
import torch.nn as nn
import torch.nn.functional as F


        


class MultiClassClassifier(nn.Module):
    """
    Neural network for classification with soft labels.
    Uses KL divergence loss for probability distributions.
    Set hidden_dims=None for a linear probing head.
    """
    def __init__(self, input_dim, num_classes, hidden_dims=(512, 256), dropout=0):
        super().__init__()

        layers = []
        prev_dim = input_dim

        if hidden_dims is not None:
            for hidden_dim in hidden_dims:
                layers.append(nn.Linear(prev_dim, hidden_dim))
                layers.append(nn.ReLU())
                layers.append(nn.Dropout(dropout))
                prev_dim = hidden_dim

        layers.append(nn.Linear(prev_dim, num_classes))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        """Forward pass - return logits"""
        return self.network(x)


class Binary_Model(nn.Module):
    def __init__(self, input_dim=384, hidden_dims=(512, 256), dropout=0):
        super(Binary_Model, self).__init__()

        layers = []
        prev_dim = input_dim

        self.input_norm = nn.BatchNorm1d(input_dim) if hidden_dims is not None else nn.Identity()
        if hidden_dims is not None:
            for hidden_dim in hidden_dims:
                layers.append(nn.Linear(prev_dim, hidden_dim))
                layers.append(nn.ReLU(inplace=True))
                layers.append(nn.Dropout(dropout))
                prev_dim = hidden_dim

        layers.append(nn.Linear(prev_dim, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        x = self.input_norm(x)
        return self.network(x).squeeze(-1)
