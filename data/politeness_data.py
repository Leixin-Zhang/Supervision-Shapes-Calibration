import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import torch
from sentence_transformers import SentenceTransformer


class PolitenessDataLoader():

    def __init__(self, num_classes=7):
        self.num_classes = num_classes
        self.sbert = SentenceTransformer("all-MiniLM-L6-v2")

    def load_and_preprocess_data(self):
        current_dir = Path(__file__).parent
        stack_df = pd.read_csv(current_dir/'stack-exchange.annotated.csv')
        wiki_df = pd.read_csv(current_dir/'wikipedia.annotated.csv')
        result_df = pd.concat([stack_df,wiki_df],axis=0)

        score_cols = ["Score1", "Score2", "Score3", "Score4", "Score5"]
        bins = [1+i*(25-1)/self.num_classes for i in range(self.num_classes+1)]
        for col in score_cols:
            result_df[f'Likert_{self.num_classes}_' + col] = pd.cut(result_df[col], bins=bins, labels=range(self.num_classes), right=True, include_lowest=True)
        unique_comments = result_df.Request.unique().tolist()
        comment_mapping = dict(zip(unique_comments, range(len(unique_comments))))
        result_df['comment_id'] = result_df.Request.map(comment_mapping)

        likert_score_cols = [f'Likert_{self.num_classes}_' + col for col in score_cols]
        result_df[likert_score_cols] = result_df[likert_score_cols].astype(int)


        # Create a single column with list of scores
        result_df['all_scores'] = result_df[likert_score_cols].values.tolist()

        # Group by comment and combine all lists
        grouped = result_df.groupby('comment_id')
        result_df['annotation_list'] = grouped['all_scores'].sum()
        result_df['annotaion_mean'] = result_df.annotation_list.apply(lambda x: np.mean(x))
        # result_df.drop('all_scores',axis=1)
        result_df['annotation_var'] = result_df.annotation_list.apply(lambda x: np.var(x))
        result_df['annotation_disagreement'] = (result_df.annotation_var > 0).astype(float)
        result_df['annotation_count'] = result_df.annotation_list.apply(lambda x: len(x))
        result_df['annotation_mean'] = result_df.annotation_list.apply(lambda x: np.mean(x))
        likert_bound = list(range(self.num_classes))
        def value_distribution(lst, values):
            return [lst.count(v) / len(lst) for v in values]

        result_df['annotation_distribution'] = result_df.annotation_list.apply(
            lambda x: value_distribution(x, likert_bound)
        )
        # ---------- Binary distributions at multiple thresholds ----------
        for t in likert_bound[:-1]:
            col_name = f"binary_distribution_>{int(t)}"
            result_df[col_name] = result_df.annotation_list.apply(
                lambda x: sum(v > t for v in x) / len(x)
            )

        exploded_df = result_df.explode('all_scores').reset_index(drop=True)
        num_classes = 7 
        exploded_df.rename(columns={'all_scores': 'annotator_label'}, inplace=True)
        exploded_df['annotation_onehot'] = exploded_df['annotator_label'].apply(
            lambda x: [1 if i == x else 0 for i in range(num_classes)]
        )
        
        return exploded_df
    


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
        text_list = unique_df.Request.tolist()
        return self.sbert.encode(text_list)

    def comment_mapping_dict(self, df):
        unique_comment_ids = self.get_unique_comment_ids(df)
        return dict(zip(unique_comment_ids, range(len(unique_comment_ids))))

