import datasets
import pandas as pd
import numpy as np
from collections import Counter
import hashlib

class HateSpeech_Dataset:

        
    def load_and_preprocess_data(self):

        dataset = datasets.load_dataset('ucberkeley-dlab/measuring-hate-speech')
        df = dataset['train'].to_pandas()

        def make_id(x):
            return hashlib.sha256(str(x).encode("utf-8")).hexdigest()
        df["comment_id"] = df["comment_id"].astype(str).apply(make_id)

        # filter: at least 4 annotators
        df = df.groupby('comment_id').filter(lambda x: len(x) >= 4)

        grouped = df.groupby('comment_id')
        

        comment_df = grouped.agg({
            'text': 'first',                      # comment text 
            'hatespeech': list                   # collect all hatepseech
        }).reset_index()

        comment_df = comment_df.rename(columns={
            'hatespeech': 'annotation_list'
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

        comment_df['annotation_count'] = comment_df['annotation_list'].apply(len)
        comment_df['annotation_evidence'] = comment_df['annotation_list'].apply(count_vector)
        comment_df['annotation_distribution'] = comment_df['annotation_list'].apply(distribution)
        comment_df['annotation_hard'] = comment_df['annotation_list'].apply(majority_vote)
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

    #     values = [id_to_target[int(cid)] for cid in comment_ids]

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
    #     texts = unique_df['text'].tolist()


    #     embeddings = self.encoder.encode(texts)

    #     comment_id_to_embedding = {int(cid): emb for cid, emb in zip(comment_ids, embeddings)}
    #     return comment_id_to_embedding

    # def get_text_tensor(df,comment_id,mapping_dict):
    #     df['text']
    #     return ...