import hashlib
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd


class EmoBank_Arousal_Dataset:
    NUM_CLASSES = 5

    def load_and_preprocess_data(self):
        current_dir = Path(__file__).resolve().parent
        data_dir = current_dir.parent / "data" / "emobank"

        ratings_df = pd.read_csv(data_dir / "individual_reader_ratings.csv")
        text_df = pd.read_csv(data_dir / "raw.csv")

        ratings_df = ratings_df.dropna(subset=["id", "A"]).copy()
        text_df = text_df.dropna(subset=["id", "text"]).copy()

        df = ratings_df[["id", "A"]].merge(
            text_df[["id", "text"]],
            on="id",
            how="inner",
            validate="many_to_one",
        )

        # EmoBank uses a 1-5 scale. Shift it to zero-based class indices 0-4.
        df["arousal_label"] = df["A"].astype(int) - 1
        valid_labels = set(range(self.NUM_CLASSES))
        observed_labels = set(df["arousal_label"].unique())
        if not observed_labels.issubset(valid_labels):
            raise ValueError(
                f"Unexpected EmoBank arousal labels: {sorted(observed_labels)}"
            )

        def make_id(text):
            return hashlib.sha256(str(text).encode("utf-8")).hexdigest()

        df["comment_id"] = df["text"].apply(make_id)

        comment_df = (
            df.groupby("comment_id", sort=False)
            .agg(
                text=("text", "first"),
                annotation_list=("arousal_label", list),
            )
            .reset_index()
        )

        likert_values = list(range(self.NUM_CLASSES))

        def majority_vote(labels):
            majority = min(
                set(labels),
                key=lambda label: (-labels.count(label), label),
            )
            return [int(label == majority) for label in likert_values]

        def count_vector(labels):
            counts = Counter(labels)
            return [counts.get(label, 0) for label in likert_values]

        def distribution(labels):
            total = len(labels)
            counts = Counter(labels)
            return [counts.get(label, 0) / total for label in likert_values]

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
        comment_df["annotation_mean"] = comment_df["annotation_list"].apply(np.mean)
        comment_df["annotation_var"] = comment_df["annotation_list"].apply(np.var)

        threshold = 2
        comment_df["binary_soft"] = comment_df["annotation_distribution"].apply(
            lambda probabilities: sum(probabilities[threshold:])
        )
        comment_df["binary_hard"] = comment_df["binary_soft"].apply(
            lambda probability: int(probability >= 0.5)
        )

        return comment_df
