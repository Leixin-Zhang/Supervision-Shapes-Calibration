import pandas as pd
import numpy as np
from pathlib import Path
from collections import Counter
import hashlib


class Toxic_Dataset:

    def load_and_preprocess_data(self):

        # ---------- load ----------
        current_dir = Path(__file__).resolve().parent
        data_dir = current_dir.parent / "data"
        df = pd.read_json(data_dir / "toxicity_dataset.json", lines=True)

        # ---------- expand ratings ----------
        expanded_df = df.explode("ratings").reset_index(drop=True)

        ratings_df = pd.json_normalize(expanded_df["ratings"])

        df = pd.concat(
            [
                expanded_df.drop(columns=["ratings"]),
                ratings_df
            ],
            axis=1
        )

        # ---------- drop unnecessary columns ----------
        df = df.drop(columns=["source"], errors="ignore")

        # ---------- stable id ----------
        def make_comment_id(comment):
            return hashlib.sha256(
                str(comment).encode("utf-8")
            ).hexdigest()

        # ---------- unify text field ----------
        df = df.rename(columns={"comment": "text"})

        # ---------- assign ids ----------
        df["comment_id"] = df["text"].apply(make_comment_id)

        # ---------- aggregate comment-level ----------
        grouped = df.groupby("comment_id")

        comment_df = grouped.agg({
            "text": "first",
            "toxic_score": list
        }).reset_index()

        # Likert scale
        likert_values = [0, 1, 2, 3, 4]

        # -------- helper functions -------- #

        def majority_vote(lst):
            if not lst:
                return [0, 0, 0, 0, 0]
            m = min(set(lst), key=lambda x: (-lst.count(x), x))
            return [1 if i == m else 0 for i in range(5)]

        def count_vector(lst):
            c = Counter(lst)
            return [c.get(v, 0) for v in likert_values]

        def distribution(lst):
            total = len(lst)
            c = Counter(lst)
            return [c.get(v, 0) / total for v in likert_values]


        # -------- feature engineering -------- #

        comment_df["annotation_count"] = comment_df["toxic_score"].apply(len)
        comment_df["annotation_evidence"] = comment_df["toxic_score"].apply(count_vector)
        comment_df["annotation_distribution"] = comment_df["toxic_score"].apply(distribution)
        comment_df["annotation_hard"] = comment_df["toxic_score"].apply(majority_vote)
        comment_df["annotation_hard_majority"] = comment_df["annotation_hard"]
        comment_df['annotation_mean'] = comment_df['toxic_score'].apply(np.mean)
        comment_df["annotation_hard_mean_rounded_class"] = comment_df["annotation_mean"].apply(
            lambda value: int(np.clip(np.floor(value + 0.5), 0, 4))
        )
        comment_df["annotation_hard_mean_rounded"] = comment_df[
            "annotation_hard_mean_rounded_class"
        ].apply(lambda label: [int(index == label) for index in range(5)])
        comment_df['annotation_var'] = comment_df['toxic_score'].apply(np.var)

        threshold = 2

        def binary_majority_vote(lst):
            if not lst:
                return 0
            binary_labels = [int(v >= threshold) for v in lst]
            return int(pd.Series(binary_labels).mode().iloc[0]) if len(pd.Series(binary_labels).mode()) > 0 else 0

        comment_df["binary_majority_hard"] = comment_df["toxic_score"].apply(binary_majority_vote)

        # Compute probability mass for Likert scores >= threshold.
        # `annotation_distribution` contains probabilities per score (indexes 0..4),
        # so compare the index (score) to the threshold, not the probability value.
        comment_df["binary_soft"] = comment_df[
            "annotation_distribution"
        ].apply(
            lambda lst: sum(p for idx, p in enumerate(lst) if idx >= threshold)
        )

        comment_df["binary_hard"] = comment_df["binary_soft"].apply(
            lambda prob: int(prob >= 0.5)
        )


        return comment_df
    


    # def load_and_preprocess_data(self):
    #     current_dir = Path(__file__).parent
    #     json_path = current_dir / "toxicity_dataset.json"
    #     toxicity_df = pd.read_json(json_path, lines=True)


    #     # ---------- Expand ratings ----------
    #     expanded_df = toxicity_df.explode('ratings').reset_index(drop=True)
    #     result_df = pd.concat(
    #         [expanded_df.drop('ratings', axis=1),pd.json_normalize(expanded_df['ratings'])
    #         ], axis=1).drop('source', axis=1)

    #     # ---------- Reassign IDs ----------
    #     unique_comments = result_df.comment.unique().tolist()
    #     comment_mapping = dict(zip(unique_comments, range(len(unique_comments))))
    #     result_df['comment_id'] = result_df.comment.map(comment_mapping)

    #     unique_workers = result_df.worker_id.unique().tolist()
    #     annotator_mapping = dict(zip(unique_workers, range(len(unique_workers))))
    #     result_df['annotator_id'] = result_df.worker_id.map(annotator_mapping)

    #     result_df = result_df.drop_duplicates(
    #         subset=['annotator_id', 'comment_id'],
    #         keep='first'
    #     )

    #     one_hot = pd.get_dummies(result_df['toxic_score'])
    #     result_df['annotation_onehot'] = one_hot.values.tolist()

    #     # ---------- Basic binary label ----------
    #     # result_df['binary_toxic'] = (result_df.toxic_score > 0).astype(int)

    #     # ---------- Aggregate per comment ----------
    #     grouped = result_df.groupby('comment_id')

    #     comment_annotation_dict = grouped.toxic_score.apply(list).to_dict()
    #     comment_var_dict = grouped.toxic_score.var().fillna(0).to_dict()
    #     comment_count_dict = grouped.size().to_dict()

    #     # mean-based aggregated labels
    #     comment_agg_label_dict = grouped.toxic_score.apply(
    #         lambda x: int(x.mean() > 1)
    #     ).to_dict()

    #     result_df['annotation_list'] = result_df.comment_id.map(comment_annotation_dict)
    #     result_df['annotation_mean'] = result_df.annotation_list.apply(lambda x: np.mean(x))
    #     result_df['annotation_var'] = result_df.comment_id.map(comment_var_dict)
    #     result_df['annotation_disagreement'] = (result_df.annotation_var > 0).astype(float)
    #     result_df['annotation_count'] = result_df.comment_id.map(comment_count_dict)
    #     result_df['aggregated_label'] = result_df.comment_id.map(comment_agg_label_dict)

    #     # ---------- Distribution over Likert scale ----------
    #     likert_values = [0, 1, 2, 3, 4]

    #     def value_distribution(lst, values):
    #         return [lst.count(v) / len(lst) for v in values]

    #     result_df['annotation_distribution'] = result_df.annotation_list.apply(
    #         lambda x: value_distribution(x, likert_values)
    #     )

    #     def annotation_evidence_func(lst,values):
    #         return [lst.count(v) for v in values]
                
    #     result_df['annotation_evidence'] = result_df.annotation_list.apply(
    #         lambda x: annotation_evidence_func(x, likert_values)
    #     )

    #     # ---------- Binary distributions at multiple thresholds ----------
    #     for t in likert_values[:-1]:
    #         col_name = f"binary_distribution_>{t}"
    #         result_df[col_name] = result_df.annotation_list.apply(
    #             lambda x: sum(v > t for v in x) / len(x)
    #         )

    #     return result_df


    

        # # reorganize pandas df: expand rating columns which contains socio-demo of 5 annotators
        # expanded_df = toxicity_df.explode('ratings').reset_index(drop=True)
        # result_df = pd.concat([expanded_df.drop('ratings', axis=1),
        #                     pd.json_normalize(expanded_df['ratings'])],
        #                     axis=1).drop('source',axis=1)
        
        # # clean data: re-assign comment_id and annotator_id (1 ID corresponds to several comments in original dataset)
        # unique_comment = result_df.comment.unique().tolist()
        # comment_mapping = dict(zip(unique_comment,range(len(unique_comment))))
        # result_df = result_df.drop('comment_id',axis=1)
        # result_df['comment_id'] = result_df.apply(lambda row: comment_mapping[row.comment], axis = 1)
        # worker_id = result_df.worker_id.unique().tolist()
        # annotator_mapping = dict(zip(worker_id,range(len(worker_id))))
        # result_df['annotator_id'] = result_df.apply(lambda row: annotator_mapping[row.worker_id], axis=1)

        # result_df = result_df.drop_duplicates(subset=['annotator_id','comment_id'], keep='first')

        # # create binary_toxic_score column, convert 1-4 to 1 == toxic, 0 == non-toxic
        # result_df['binary_toxic_score'] = result_df.apply(lambda row: 0 if row.toxic_score == 0 else 1, axis=1)
        
        # # filter iems annotated by less than 20 annotators
        # # filtered_df = result_df.groupby('annotator_id').filter(lambda x: len(x)>20)
        # # filtered_df = filtered_df.groupby('comment_id').filter(lambda x: len(x)>4)
        
        # return result_df
    
    # def get_text_tensor(self, df, comment_ids, embeddings, mapping):

    #     filtered_df = df[df.comment_id.isin(comment_ids)]
    #     embedding_list = [embeddings[mapping[comment_id]] for comment_id in filtered_df.comment_id.values]
    #     return torch.tensor(np.array(embedding_list), dtype=torch.float32)


    # def get_target_tensor(self, df, comment_ids, target_column):
    #     filtered_df = df[df.comment_id.isin(comment_ids)]

    #     values = filtered_df[target_column].values

    #     # 🔹 CASE 1: distribution targets (list / np.ndarray per row)
    #     if isinstance(values[0], (list, np.ndarray)):
    #         return torch.tensor(
    #             np.stack(values),   
    #             dtype=torch.float32
    #         )

    #     # 🔹 CASE 2: scalar targets (binary, var, etc.)
    #     return torch.tensor(values, dtype=torch.float32)

    # def get_unique_comment_ids(self, df):
    #     unique_df = df.drop_duplicates(subset=['comment_id'])
    #     return unique_df.comment_id.tolist()

    # def get_unique_text_embeddings(self, df):
    #     unique_df = df.drop_duplicates(subset=['comment_id'])
    #     text_list = unique_df.comment.tolist()
    #     return self.sbert.encode(text_list)

    # def comment_mapping_dict(self, df): 
    #     unique_comment_ids = self.get_unique_comment_ids(df)
    #     return dict(zip(unique_comment_ids, range(len(unique_comment_ids))))

    # # data preparation for majority voted labels
    # def get_aggregated_data(self, df, comment_ids, text_embeddings):
            
    #         mapping = self.comment_mapping_dict(df)
    #         aggregated_df = (df[df.comment_id.isin(comment_ids)]
    #                         .groupby('comment_id')[['toxic_score']]
    #                         .agg(lambda x: (x.mean() >= 0.75).astype(int))
    #                         .reset_index()
    #                         .rename(columns={'toxic_score': 'aggregated_toxic_score'}))
            
    #         text_tensor = torch.tensor(np.array([text_embeddings[mapping[i]] for i in aggregated_df.comment_id.values]),dtype=torch.float32)            
    #         target_tensor = torch.tensor(aggregated_df.aggregated_toxic_score.values, dtype=torch.float32)
            
    #         return text_tensor, target_tensor
