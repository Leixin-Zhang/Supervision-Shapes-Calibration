import numpy as np
import datasets
import pandas as pd
import torch
from pathlib import Path
from sentence_transformers import SentenceTransformer

class OffensiveDataLoader:
    def __init__(self):

        self.sbert = SentenceTransformer("all-MiniLM-L6-v2")

    def load_and_preprocess_data(self):
        # # ---- load dataset ----
        current_dir = Path(__file__).parent
        train_path = current_dir / 'SBIC.v2.trn.csv'
        dev_path, test_path = current_dir / 'SBIC.v2.dev.csv' ,current_dir / 'SBIC.v2.tst.csv'

        train_df = pd.read_csv(train_path)
        dev_df = pd.read_csv(dev_path)
        test_df = pd.read_csv(test_path)
        off_df = pd.concat([train_df,dev_df,test_df],axis=0)

        # ---- remove invalid rows BEFORE any casting ----
        off_df = off_df.dropna(subset=["offensiveYN", "post"]).copy()
        # ---- create comment_id from unique text ----
        off_df["comment_id"] = off_df.groupby("post").ngroup()

        # ---- map labels: 0 -> 0, 0.5 -> 1, 1 -> 2 ----
        off_df["offensive_label"] = off_df["offensiveYN"].replace({0.0: 0, 0.5: 1, 1.0: 2}).astype(int)

        # ---- filter comments with at least 4 annotators ----
        selected_off_df = off_df.groupby("comment_id").filter(lambda x: len(x) >= 3)

        # ---- fill NA & cast bools (now safe) ----
        final_off_df = selected_off_df.fillna(0)
        bool_cols = final_off_df.select_dtypes(include=["bool"]).columns
        final_off_df[bool_cols] = final_off_df[bool_cols].astype(int)

        # # ---- aggregated binary label (>1 means offensive) ----
        # final_off_df["aggregated_label"] = (final_off_df.groupby("comment_id").offensive_label.transform(lambda x: (x.mean() > 1).astype(int)))

        one_hot = pd.get_dummies(final_off_df['offensive_label'])
        final_off_df['annotation_onehot'] = one_hot.values.tolist()

        # ---- annotation lists & stats ----
        comment_annotation_dict = dict(final_off_df.groupby("comment_id").offensive_label.apply(lambda x: sorted(list(x))))

        comment_var_dict = dict(final_off_df.groupby("comment_id").offensive_label.var())

        comment_count_dict = dict(final_off_df.comment_id.value_counts())

        final_off_df["annotation_list"] = final_off_df["comment_id"].map(comment_annotation_dict)
        final_off_df['annotation_mean'] = final_off_df.annotation_list.apply(lambda x: np.mean(x))
        final_off_df["annotation_var"] = final_off_df["comment_id"].map(comment_var_dict)
        final_off_df["annotation_disagreement"] = (final_off_df["annotation_var"] > 0).astype(float)
        final_off_df["annotation_count"] = final_off_df["comment_id"].map(comment_count_dict)

        # ---- annotation distributions ----
        likert_values = [0, 1, 2]

        def value_distribution(lst, values):
            return [lst.count(v) / len(lst) for v in values]
        
        def annotation_evidence_func(lst,values):
            return [lst.count(v) for v in values]

        final_off_df['annotation_evidence'] = final_off_df.annotation_list.apply(lambda x: annotation_evidence_func(x, likert_values))
        final_off_df['annotation_distribution'] = final_off_df.annotation_list.apply(lambda x: value_distribution(x, likert_values))

        # ---- binary cumulative distributions ----
        final_off_df["binary_distribution_>0"] = final_off_df.annotation_list.apply(lambda row: 1 - row.count(0) / len(row))

        final_off_df["binary_distribution_>1"] = final_off_df.annotation_list.apply(lambda row: row.count(2) / len(row))
        
        # final_off_df.drop_duplicates(subset='comment_id')
        
        return final_off_df



    def mean_to_hard_likert(self, mean_tensor, num_likert, device=None):
        # Round to nearest Likert value and clamp to valid range
        closest_idx = torch.clamp(
            mean_tensor.round().long(),
            min=0,
            max=num_likert - 1
        ).unsqueeze(1)  # (N, 1)

        # Create one-hot hard targets
        hard_targets = torch.zeros(
            mean_tensor.size(0),
            num_likert,
            device=device
        )

        hard_targets.scatter_(1, closest_idx, 1.0)

        return hard_targets
    

    def get_text_tensor(self, df, comment_ids, embeddings, mapping):

        filtered_df = df[df.comment_id.isin(comment_ids)]
        embedding_list = [embeddings[mapping[comment_id]] for comment_id in filtered_df.comment_id.values]
        return torch.tensor(np.array(embedding_list), dtype=torch.float32)


    def get_target_tensor(self, df, comment_ids, target_column):
        """
        Simplified version that handles both single values and lists.
        Assumes lists are already in proper format.
        """
        filtered_df = df[df.comment_id.isin(comment_ids)]
        values = filtered_df[target_column].tolist()  # Use .tolist() instead of .values
        
        # Check if first element is list-like
        first = values[0] if values else None
        
        if isinstance(first, (list, np.ndarray)):
            # If it's proportions - convert each to list
            tensor_list = [torch.tensor(v, dtype=torch.float32) if not isinstance(v, torch.Tensor) 
                        else v for v in values]
            return torch.stack(tensor_list)

        else:
            # It's scalar values
            return torch.tensor(values, dtype=torch.float32)
        
        
    def get_unique_comment_ids(self, df):
        unique_df = df.drop_duplicates(subset=['comment_id'])
        return unique_df.comment_id.tolist()
    
    def get_unique_text_embeddings(self, df):
        unique_df = df.drop_duplicates(subset=['comment_id'])
        text_list = unique_df.post.tolist()
        return self.sbert.encode(text_list)

    def comment_mapping_dict(self, df):
        unique_comment_ids = self.get_unique_comment_ids(df)
        return dict(zip(unique_comment_ids, range(len(unique_comment_ids))))


    