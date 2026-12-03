import hashlib
import numpy as np
import pandas as pd
from pathlib import Path
from collections import Counter

class Offensive_Dataset:


    def load_and_preprocess_data(self):

        # ---- load ----
        current_dir = Path(__file__).resolve().parent
        data_dir = current_dir.parent / "data"
        
        train_df = pd.read_csv(data_dir / 'SBIC.v2.trn.csv')
        dev_df   = pd.read_csv(data_dir / 'SBIC.v2.dev.csv')
        test_df  = pd.read_csv(data_dir / 'SBIC.v2.tst.csv')

        df = pd.concat([train_df, dev_df, test_df], axis=0)

        # ---- clean ----
        df = df.dropna(subset=["offensiveYN", "post"]).copy()

        # ---- create comment_id (same text = same comment) ----


        def make_id(x):
            return hashlib.sha256(x.encode("utf-8")).hexdigest()
        df["comment_id"] = df["post"].astype(str).apply(make_id)


        # ---- map labels: 0 -> 0, 0.5 -> 1, 1 -> 2 ----
        df["offensive_label"] = df["offensiveYN"].replace({
            0.0: 0,
            0.5: 1,
            1.0: 2
        }).astype(int)

        # ---- filter: at least 3 annotators ----
        df = df.groupby("comment_id").filter(lambda x: len(x) >= 3)

        # ===============================
        # aggregate comment-level
        # ===============================
        grouped = df.groupby("comment_id")

        comment_df = grouped.agg({
            "post": "first",
            "offensive_label": list
        }).reset_index()

        comment_df = comment_df.rename(columns={
            "post": "text",
            "offensive_label": "annotation_list"
        })

        # -------- helper functions -------- #

        def majority_vote(lst):
            if not lst:
                return [0, 0, 0]
            m = min(set(lst), key=lambda x: (-lst.count(x), x))
            return [1 if i == m else 0 for i in range(3)]

        def count_vector(lst):
            c = Counter(lst)
            return [c.get(0, 0), c.get(1, 0), c.get(2, 0)]

        def distribution(lst):
            total = len(lst)
            c = Counter(lst)
            return [
                c.get(0, 0) / total,
                c.get(1, 0) / total,
                c.get(2, 0) / total
            ]

        # -------- feature engineering -------- #

        comment_df["annotation_count"] = comment_df["annotation_list"].apply(len)
        comment_df["annotation_evidence"] = comment_df["annotation_list"].apply(count_vector)
        comment_df["annotation_distribution"] = comment_df["annotation_list"].apply(distribution)
        comment_df["annotation_hard"] = comment_df["annotation_list"].apply(majority_vote)
        comment_df["annotation_hard_majority"] = comment_df["annotation_hard"]

        def binary_majority_vote(lst):
            if not lst:
                return 0
            binary_labels = [int(v >= 1) for v in lst]
            return int(pd.Series(binary_labels).mode().iloc[0]) if len(pd.Series(binary_labels).mode()) > 0 else 0

        comment_df["binary_majority_hard"] = comment_df["annotation_list"].apply(binary_majority_vote)

        comment_df["annotation_mean"] = comment_df[
            "annotation_list"
        ].apply(np.mean)
        comment_df["annotation_hard_mean_rounded_class"] = comment_df["annotation_mean"].apply(
            lambda value: int(np.clip(np.floor(value + 0.5), 0, 2))
        )
        comment_df["annotation_hard_mean_rounded"] = comment_df[
            "annotation_hard_mean_rounded_class"
        ].apply(lambda label: [int(index == label) for index in range(3)])

        comment_df["annotation_var"] = comment_df[
            "annotation_list"
        ].apply(np.var)

        # ---------- binary distribution ----------
        threshold = 1

        # Sum probability mass for scores >= threshold index.
        comment_df["binary_soft"] = comment_df[
            "annotation_distribution"
        ].apply(
            lambda lst: sum(p for idx, p in enumerate(lst) if idx >= threshold)
        )

        comment_df["binary_hard"] = comment_df["binary_soft"].apply(
            lambda prob: int(prob >= 0.5)
        )

        return comment_df



    # def get_target_tensor(self, df, comment_ids, target_column='annotation_distribution'): # with comment_id order

    #     id_to_target = {row.comment_id: row[target_column] for _, row in df.iterrows()}

    #     values = [id_to_target[cid] for cid in comment_ids]

    #     first = values[0] if values else None

    #     if isinstance(first, (list, np.ndarray)):
    #         tensor_list = [torch.tensor(v, dtype=torch.float32) for v in values]
    #         return torch.stack(tensor_list)
    #     else:
    #         return torch.tensor(values, dtype=torch.float32)




    # def build_comment_id_to_embedding_mapping(self, df):

    #     comment_id_to_embedding = {}

    #     unique_df = df.drop_duplicates(subset=['comment_id'])
    #     comment_ids = unique_df['comment_id'].tolist()
    #     texts = unique_df['post'].tolist()

    #     embeddings = self.encoder.encode(texts) 

    #     comment_id_to_embedding = {cid: emb for cid, emb in zip(comment_ids, embeddings)}
    #     return comment_id_to_embedding



        
    # def load_and_preprocess_data(self):
    #     # # ---- load dataset ----
    #     current_dir = Path(__file__).parent
    #     train_path = current_dir / 'SBIC.v2.trn.csv'
    #     dev_path, test_path = current_dir / 'SBIC.v2.dev.csv' ,current_dir / 'SBIC.v2.tst.csv'

    #     train_df = pd.read_csv(train_path)
    #     dev_df = pd.read_csv(dev_path)
    #     test_df = pd.read_csv(test_path)
    #     off_df = pd.concat([train_df,dev_df,test_df],axis=0)

    #     # ---- remove invalid rows BEFORE any casting ----
    #     off_df = off_df.dropna(subset=["offensiveYN", "post"]).copy()
        
    #     # ---- create comment_id from unique text ----
    #     off_df["comment_id"] = off_df.groupby("post").ngroup()

    #     # ---- map labels: 0 -> 0, 0.5 -> 1, 1 -> 2 ----
    #     off_df["offensive_label"] = off_df["offensiveYN"].replace({0.0: 0, 0.5: 1, 1.0: 2}).astype(int)

    #     # ---- filter comments with at least 4 annotators ----
    #     selected_off_df = off_df.groupby("comment_id").filter(lambda x: len(x) >= 3)

    #     # ---- fill NA & cast bools (now safe) ----
    #     final_off_df = selected_off_df.fillna(0)
    #     bool_cols = final_off_df.select_dtypes(include=["bool"]).columns
    #     final_off_df[bool_cols] = final_off_df[bool_cols].astype(int)

    #     # # ---- aggregated binary label (>1 means offensive) ----
    #     # final_off_df["aggregated_label"] = (final_off_df.groupby("comment_id").offensive_label.transform(lambda x: (x.mean() > 1).astype(int)))

    #     one_hot = pd.get_dummies(final_off_df['offensive_label'])
    #     final_off_df['annotation_onehot'] = one_hot.values.tolist()

    #     # ---- annotation lists & stats ----
    #     comment_annotation_dict = dict(final_off_df.groupby("comment_id").offensive_label.apply(lambda x: sorted(list(x))))

    #     comment_var_dict = dict(final_off_df.groupby("comment_id").offensive_label.var())

    #     comment_count_dict = dict(final_off_df.comment_id.value_counts())

    #     final_off_df["annotation_list"] = final_off_df["comment_id"].map(comment_annotation_dict)
    #     final_off_df['annotation_mean'] = final_off_df.annotation_list.apply(lambda x: np.mean(x))
    #     final_off_df["annotation_var"] = final_off_df["comment_id"].map(comment_var_dict)
    #     final_off_df["annotation_disagreement"] = (final_off_df["annotation_var"] > 0).astype(float)
    #     final_off_df["annotation_count"] = final_off_df["comment_id"].map(comment_count_dict)

    #     # ---- annotation distributions ----
    #     likert_values = [0, 1, 2]

    #     def value_distribution(lst, values):
    #         return [lst.count(v) / len(lst) for v in values]
        
    #     def annotation_evidence_func(lst,values):
    #         return [lst.count(v) for v in values]

    #     final_off_df['annotation_evidence'] = final_off_df.annotation_list.apply(lambda x: annotation_evidence_func(x, likert_values))
    #     final_off_df['annotation_distribution'] = final_off_df.annotation_list.apply(lambda x: value_distribution(x, likert_values))


    #     # final_off_df.drop_duplicates(subset='comment_id')
        
    #     return final_off_df

