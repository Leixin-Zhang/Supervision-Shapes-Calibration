import json
import pandas as pd
from pathlib import Path
import torch
import numpy as np
from collections import Counter
import re
import hashlib


class AggressionDataset():


    def load_and_preprocess_data(self):
        current_dir = Path(__file__).resolve().parent
        data_dir = current_dir.parent / "data"
        path_1 = data_dir / 'aggression_annotated_comments.tsv'
        path_2 = data_dir / 'aggression_annotations.tsv'
        comment_df = pd.read_csv(path_1, delimiter = '\t')
        annotation_df = pd.read_csv(path_2, delimiter='\t')

        # ---------- clean text ----------
        comment_df["comment"] = comment_df["comment"].apply(self.clean_text)

        # ---------- shift labels ----------
        # original: [-3, 3]
        # shifted : [0, 6]
        annotation_df = annotation_df.copy()
        annotation_df["aggression_score"] = (
            annotation_df["aggression_score"] + 3
        ).astype(int)

        # ---------- unify text field ----------
        comment_df = comment_df.rename(columns={"comment": "text"})

        # ---------- attach text ----------
        annotation_df = annotation_df.merge(
            comment_df[["rev_id", "text"]],
            on="rev_id",
            how="left"
        )

        # ---------- stable id ----------
        def make_comment_id(comment):
            return hashlib.sha256(
                str(comment).encode("utf-8")
            ).hexdigest()

        annotation_df["comment_id"] = annotation_df["text"].apply(
            make_comment_id
        )

        # ---------- aggregate ----------
        grouped = annotation_df.groupby("comment_id")

        df = grouped.agg(
            text=("text", "first"),
            annotation_list=("aggression_score", list)
        ).reset_index()


        # ---------- helper ----------
        likert_values = list(range(7))

        def distribution(lst):
            c = Counter(lst)
            total = len(lst)

            if total == 0:
                return [0] * 7

            return [c.get(v, 0) / total for v in likert_values]

        def count_vector(lst):
            c = Counter(lst)
            return [c.get(v, 0) for v in likert_values]

        def majority_vote(lst):

            if not lst:
                return [0] * 7

            m = min(
                set(lst),
                key=lambda x: (-lst.count(x), x)
            )

            return [1 if i == m else 0 for i in range(7)]

        # ---------- feature engineering ----------

        df["annotation_count"] = df["annotation_list"].apply(len)

        df["annotation_distribution"] = df["annotation_list"].apply(distribution)

        df["annotation_evidence"] = df["annotation_list"].apply(count_vector)

        df["annotation_hard"] = df["annotation_list"].apply(majority_vote)
        df["annotation_hard_majority"] = df["annotation_hard"]

        def binary_majority_vote(lst):
            if not lst:
                return 0
            binary_labels = [int(v >= 3) for v in lst]
            return int(pd.Series(binary_labels).mode().iloc[0]) if len(pd.Series(binary_labels).mode()) > 0 else 0

        df["binary_majority_hard"] = df["annotation_list"].apply(binary_majority_vote)

        # ---------- binary annotation ----------

        threshold = 3

        
        df["binary_soft"] = df[
            "annotation_distribution"
        ].apply(
            lambda probs: sum(
                prob for label, prob in enumerate(probs)
                if label >= threshold
            )
        )

        df["binary_hard"] = df["binary_soft"].apply(
            lambda prob: int(prob >= 0.5)
        )


        # ---------- annotator statistics ----------
        # computed on ORIGINAL likert labels

        df["annotation_mean"] = df["annotation_list"].apply(np.mean)
        df["annotation_hard_mean_rounded_class"] = df["annotation_mean"].apply(
            lambda value: int(np.clip(np.floor(value + 0.5), 0, 6))
        )
        df["annotation_hard_mean_rounded"] = df[
            "annotation_hard_mean_rounded_class"
        ].apply(lambda label: [int(index == label) for index in range(7)])

        df["annotation_var"] = df["annotation_list"].apply(np.var)

        # ---------- rebalance ----------
        result_df = df.drop_duplicates("text").copy()

        major_class = [0, 0, 0, 1, 0, 0, 0]

        major_df = result_df[
            result_df["annotation_hard"].apply(
                lambda x: x == major_class
            )
        ]

        other_df = result_df[
            result_df["annotation_hard"].apply(
                lambda x: x != major_class
            )
        ]

        major_sampled = major_df.sample(
            frac=0.08,
            random_state=42
        )

        balanced_df = pd.concat([
            major_sampled,
            other_df
        ])

        balanced_df = balanced_df.sample(
            frac=1,
            random_state=42
        ).reset_index(drop=True)


        return balanced_df


    def clean_text(self, text):

        text = str(text)
        text = re.sub(r'<[^>]+>', ' ', text)
        text = re.sub(r'http[s]?://\S+|www\.\S+', ' ', text)
        text = text.replace('NEWLINE_TOKEN', ' ')
        text = text.replace('\n', ' ')
        text = text.replace('：', ':')
        text = text.replace('；', ';')
        text = re.sub(r'[:]{2,}', ':', text)
        text = re.sub(r'[!]{2,}', '!', text)
        text = re.sub(r'[?]{2,}', '?', text)
        text = re.sub(r'[.]{2,}', '.', text)
        text = re.sub(r'\b\w+\s*:\s*', ' ', text)   # User: Admin: Warning:
        text = re.sub(r'\s*:\s*', ' ', text)       
        text = re.sub(r'[^0-9a-zA-Z\u4e00-\u9fff.,!?()\- ]+', ' ', text)
        return text.strip()

