import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd


class SentenceSimilarity_Dataset:
    NUM_CLASSES = 6
    NUM_ANNOTATIONS = 5

    def load_and_preprocess_data(self):
        current_dir = Path(__file__).resolve().parent
        data_path = current_dir.parent / "data" / "sentence_similarity.csv"
        columns = [
            "provided_mean",
            "provided_count",
            "domain",
            "labels",
            "sentence_1",
            "sentence_2",
        ]

        # Despite the .csv extension, this file is a headerless TSV.
        df = pd.read_csv(
            data_path,
            sep="\t",
            header=None,
            names=columns,
            quoting=csv.QUOTE_NONE,
        )
        df = df.dropna(subset=["labels", "sentence_1", "sentence_2"]).copy()

        def parse_labels(value):
            return [int(label) for label in str(value).split()]

        df["annotation_list"] = df["labels"].apply(parse_labels)

        invalid_counts = df["annotation_list"].apply(len) != self.NUM_ANNOTATIONS
        if invalid_counts.any():
            rows = df.index[invalid_counts].tolist()[:5]
            raise ValueError(f"Expected five labels per item; invalid rows: {rows}")

        valid_labels = set(range(self.NUM_CLASSES))
        observed_labels = {
            label
            for labels in df["annotation_list"]
            for label in labels
        }
        if not observed_labels.issubset(valid_labels):
            raise ValueError(
                f"Unexpected sentence-similarity labels: {sorted(observed_labels)}"
            )

        def make_id(row):
            ordered_pair = json.dumps(
                [str(row["sentence_1"]), str(row["sentence_2"])],
                ensure_ascii=False,
                separators=(",", ":"),
            )
            return hashlib.sha256(ordered_pair.encode("utf-8")).hexdigest()

        df["comment_id"] = df.apply(make_id, axis=1)
        if df["comment_id"].duplicated().any():
            raise ValueError("Duplicate ordered sentence pairs found")

        # Keep a common text field for reporting. FeatureLoader uses the two
        # sentence columns below and never encodes this combined display text.
        df["text"] = df["sentence_1"] + " [SEP] " + df["sentence_2"]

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

        df["annotation_count"] = df["annotation_list"].apply(len)
        df["annotation_evidence"] = df["annotation_list"].apply(count_vector)
        df["annotation_distribution"] = df["annotation_list"].apply(distribution)
        df["annotation_hard"] = df["annotation_list"].apply(majority_vote)
        df["annotation_hard_majority"] = df["annotation_hard"]

        def binary_majority_vote(labels):
            if not labels:
                return 0
            binary_labels = [int(label >= 3) for label in labels]
            return int(pd.Series(binary_labels).mode().iloc[0]) if len(pd.Series(binary_labels).mode()) > 0 else 0

        df["binary_majority_hard"] = df["annotation_list"].apply(binary_majority_vote)
        df["annotation_mean"] = df["annotation_list"].apply(np.mean)
        df["annotation_hard_mean_rounded_class"] = df["annotation_mean"].apply(
            lambda value: int(np.clip(np.floor(value + 0.5), 0, 5))
        )
        df["annotation_hard_mean_rounded"] = df[
            "annotation_hard_mean_rounded_class"
        ].apply(lambda label: [int(index == label) for index in range(6)])
        df["annotation_var"] = df["annotation_list"].apply(np.var)

        threshold = 3
        df["binary_soft"] = df["annotation_distribution"].apply(
            lambda probabilities: sum(probabilities[threshold:])
        )
        df["binary_hard"] = df["binary_soft"].apply(
            lambda probability: int(probability >= 0.5)
        )

        return df[
            [
                "comment_id",
                "text",
                "sentence_1",
                "sentence_2",
                "domain",
                "annotation_list",
                "annotation_count",
                "annotation_evidence",
                "annotation_distribution",
                "annotation_hard",
                "annotation_hard_majority",
                "annotation_hard_mean_rounded_class",
                "annotation_hard_mean_rounded",
                "annotation_mean",
                "annotation_var",
                "binary_majority_hard",
                "binary_soft",
                "binary_hard",
            ]
        ].reset_index(drop=True)
