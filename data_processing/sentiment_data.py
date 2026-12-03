import hashlib
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd


class Sentiment_Dataset:
    LABEL_MAP = {
        "negative": 0,
        "neutral": 1,
        "positive": 2,
    }

    def load_and_preprocess_data(self):
        current_dir = Path(__file__).resolve().parent
        data_dir = current_dir.parent / "data" / "sentiment"
        split_paths = [
            data_dir / "dynasent-v1.1-round01-yelp-train.jsonl",
            data_dir / "dynasent-v1.1-round01-yelp-dev.jsonl",
            data_dir / "dynasent-v1.1-round01-yelp-test.jsonl",
        ]

        df = pd.concat(
            [pd.read_json(path, lines=True) for path in split_paths],
            ignore_index=True,
        )
        df = df.dropna(subset=["sentence", "label_distribution"]).copy()

        def make_id(text):
            return hashlib.sha256(str(text).encode("utf-8")).hexdigest()

        def annotation_list(label_distribution):
            labels = []
            for label_name, label_id in self.LABEL_MAP.items():
                annotators = label_distribution.get(label_name, [])
                labels.extend([label_id] * len(annotators))
            return labels

        def mixed_is_majority(label_distribution):
            mixed_count = len(label_distribution.get("mixed", []))
            class_counts = [
                len(label_distribution.get(label_name, []))
                for label_name in self.LABEL_MAP
            ]
            return mixed_count > 0 and mixed_count >= max(class_counts)

        # Mixed is outside the requested label space. If it wins or ties for
        # the most votes, the item has no unambiguous three-class majority.
        df = df[~df["label_distribution"].apply(mixed_is_majority)].copy()
        df["comment_id"] = df["sentence"].apply(make_id)
        df["annotation_list"] = df["label_distribution"].apply(annotation_list)

        # Match Offensive_Dataset's minimum of three usable annotations.
        df = df[df["annotation_list"].apply(len) >= 3]

        comment_df = (
            df.groupby("comment_id", sort=False)
            .agg(
                text=("sentence", "first"),
                annotation_list=(
                    "annotation_list",
                    lambda lists: [label for labels in lists for label in labels],
                ),
            )
            .reset_index()
        )

        def majority_vote(labels):
            majority = min(
                set(labels),
                key=lambda label: (-labels.count(label), label),
            )
            return [int(label == majority) for label in range(3)]

        def count_vector(labels):
            counts = Counter(labels)
            return [counts.get(label, 0) for label in range(3)]

        def distribution(labels):
            total = len(labels)
            counts = Counter(labels)
            return [counts.get(label, 0) / total for label in range(3)]

        comment_df["annotation_count"] = comment_df["annotation_list"].apply(len)
        comment_df["annotation_evidence"] = comment_df["annotation_list"].apply(
            count_vector
        )
        comment_df["annotation_distribution"] = comment_df["annotation_list"].apply(
            distribution
        )
        comment_df["annotation_hard"] = comment_df["annotation_list"].apply(
            majority_vote
        )
        comment_df["annotation_hard_majority"] = comment_df["annotation_hard"]
        comment_df["annotation_mean"] = comment_df["annotation_list"].apply(np.mean)
        comment_df["annotation_hard_mean_rounded_class"] = comment_df["annotation_mean"].apply(
            lambda value: int(np.clip(np.floor(value + 0.5), 0, 2))
        )
        comment_df["annotation_hard_mean_rounded"] = comment_df[
            "annotation_hard_mean_rounded_class"
        ].apply(lambda label: [int(index == label) for index in range(3)])
        comment_df["annotation_var"] = comment_df["annotation_list"].apply(np.var)

        def binary_majority_vote(labels):
            binary_labels = [int(label >= 1) for label in labels]
            return min(set(binary_labels), key=lambda label: (-binary_labels.count(label), label))

        comment_df["binary_majority_hard"] = comment_df["annotation_list"].apply(
            binary_majority_vote
        )

        threshold = 1
        comment_df["binary_soft"] = comment_df["annotation_distribution"].apply(
            lambda probabilities: sum(probabilities[threshold:])
        )
        comment_df["binary_hard"] = comment_df["binary_soft"].apply(
            lambda probability: int(probability >= 0.5)
        )

        return comment_df
