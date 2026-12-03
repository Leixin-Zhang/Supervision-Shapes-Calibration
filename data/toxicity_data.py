import json
import pandas as pd
from pathlib import Path
import torch
import numpy as np
from sentence_transformers import SentenceTransformer
from collections import Counter

class ToxicDatasetLoader():
    def __init__(self):

        self.sbert = SentenceTransformer("all-MiniLM-L6-v2")

    def load_and_preprocess_data(self):
        current_dir = Path(__file__).parent
        json_path = current_dir / "toxicity_dataset.json"
        toxicity_df = pd.read_json(json_path, lines=True)


        # ---------- Expand ratings ----------
        expanded_df = toxicity_df.explode('ratings').reset_index(drop=True)
        result_df = pd.concat(
            [expanded_df.drop('ratings', axis=1),pd.json_normalize(expanded_df['ratings'])
            ], axis=1).drop('source', axis=1)

        # ---------- Reassign IDs ----------
        unique_comments = result_df.comment.unique().tolist()
        comment_mapping = dict(zip(unique_comments, range(len(unique_comments))))
        result_df['comment_id'] = result_df.comment.map(comment_mapping)

        unique_workers = result_df.worker_id.unique().tolist()
        annotator_mapping = dict(zip(unique_workers, range(len(unique_workers))))
        result_df['annotator_id'] = result_df.worker_id.map(annotator_mapping)

        result_df = result_df.drop_duplicates(
            subset=['annotator_id', 'comment_id'],
            keep='first'
        )

        one_hot = pd.get_dummies(result_df['toxic_score'])
        result_df['annotation_onehot'] = one_hot.values.tolist()

        # ---------- Basic binary label ----------
        # result_df['binary_toxic'] = (result_df.toxic_score > 0).astype(int)

        # ---------- Aggregate per comment ----------
        grouped = result_df.groupby('comment_id')

        comment_annotation_dict = grouped.toxic_score.apply(list).to_dict()
        comment_var_dict = grouped.toxic_score.var().fillna(0).to_dict()
        comment_count_dict = grouped.size().to_dict()

        # mean-based aggregated labels
        comment_agg_label_dict = grouped.toxic_score.apply(
            lambda x: int(x.mean() > 1)
        ).to_dict()

        result_df['annotation_list'] = result_df.comment_id.map(comment_annotation_dict)
        result_df['annotation_mean'] = result_df.annotation_list.apply(lambda x: np.mean(x))
        result_df['annotation_var'] = result_df.comment_id.map(comment_var_dict)
        result_df['annotation_disagreement'] = (result_df.annotation_var > 0).astype(float)
        result_df['annotation_count'] = result_df.comment_id.map(comment_count_dict)
        result_df['aggregated_label'] = result_df.comment_id.map(comment_agg_label_dict)

        # ---------- Distribution over Likert scale ----------
        likert_values = [0, 1, 2, 3, 4]

        def value_distribution(lst, values):
            return [lst.count(v) / len(lst) for v in values]

        result_df['annotation_distribution'] = result_df.annotation_list.apply(
            lambda x: value_distribution(x, likert_values)
        )

        def annotation_evidence_func(lst,values):
            return [lst.count(v) for v in values]
                
        result_df['annotation_evidence'] = result_df.annotation_list.apply(
            lambda x: annotation_evidence_func(x, likert_values)
        )

        # ---------- Binary distributions at multiple thresholds ----------
        for t in likert_values[:-1]:
            col_name = f"binary_distribution_>{t}"
            result_df[col_name] = result_df.annotation_list.apply(
                lambda x: sum(v > t for v in x) / len(x)
            )

        return result_df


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
    
    def get_text_tensor(self, df, comment_ids, embeddings, mapping):

        filtered_df = df[df.comment_id.isin(comment_ids)]
        embedding_list = [embeddings[mapping[comment_id]] for comment_id in filtered_df.comment_id.values]
        return torch.tensor(np.array(embedding_list), dtype=torch.float32)


    def get_target_tensor(self, df, comment_ids, target_column):
        filtered_df = df[df.comment_id.isin(comment_ids)]

        values = filtered_df[target_column].values

        # 🔹 CASE 1: distribution targets (list / np.ndarray per row)
        if isinstance(values[0], (list, np.ndarray)):
            return torch.tensor(
                np.stack(values),   
                dtype=torch.float32
            )

        # 🔹 CASE 2: scalar targets (binary, var, etc.)
        return torch.tensor(values, dtype=torch.float32)

    def get_unique_comment_ids(self, df):
        unique_df = df.drop_duplicates(subset=['comment_id'])
        return unique_df.comment_id.tolist()

    def get_unique_text_embeddings(self, df):
        unique_df = df.drop_duplicates(subset=['comment_id'])
        text_list = unique_df.comment.tolist()
        return self.sbert.encode(text_list)

    def comment_mapping_dict(self, df): 
        unique_comment_ids = self.get_unique_comment_ids(df)
        return dict(zip(unique_comment_ids, range(len(unique_comment_ids))))

    # data preparation for majority voted labels
    def get_aggregated_data(self, df, comment_ids, text_embeddings):
            
            mapping = self.comment_mapping_dict(df)
            aggregated_df = (df[df.comment_id.isin(comment_ids)]
                            .groupby('comment_id')[['toxic_score']]
                            .agg(lambda x: (x.mean() >= 0.75).astype(int))
                            .reset_index()
                            .rename(columns={'toxic_score': 'aggregated_toxic_score'}))
            
            text_tensor = torch.tensor(np.array([text_embeddings[mapping[i]] for i in aggregated_df.comment_id.values]),dtype=torch.float32)            
            target_tensor = torch.tensor(aggregated_df.aggregated_toxic_score.values, dtype=torch.float32)
            
            return text_tensor, target_tensor


    def get_pivot_df(self,result_df): # create df with all annotators' annotation for each comment
        pivot = result_df.pivot(index='comment_id', columns='annotator_id', values='binary_toxic_score')
        return pivot
    

    def get_one_hot_df(self,result_df):

        race_dummies = result_df['race'].str.get_dummies(sep=',').add_prefix('race_')
        socio_demo_columns = ['gender','identify_as_transgender', 'education', 'age_range', 
                            'lgbtq_status', 'political_affilation', 'is_parent', 'religion_important']

        df_encoded = pd.get_dummies(result_df, columns=socio_demo_columns, prefix=socio_demo_columns)
        df_result = pd.concat([df_encoded,race_dummies], axis=1)

        start_col = df_result.columns.get_loc('gender_Female')
        end_col = len(df_result.columns)
        one_hot_df = df_result.iloc[:,start_col:end_col].astype(int)

        return one_hot_df
    
    def get_one_hot_tensor(self,result_df):

        one_hot_df = self.get_one_hot_df(result_df)
        return torch.tensor(one_hot_df.to_numpy(),dtype=torch.float32)

    def log_based_weights(self, counts, max_weight=6.0, min_weight=0.6):

        weights = {}
        
        log_counts = np.log1p(counts)  # log(1 + count)
        max_log = np.max(log_counts)
        inverse_log_weights = max_log - log_counts + 1  # +1 
        
        current_min = np.min(inverse_log_weights)
        current_max = np.max(inverse_log_weights)
        
        for count, weight in zip(counts,inverse_log_weights):
            if current_max != current_min:
                normalized = min_weight + (weight - current_min) * (max_weight - min_weight) / (current_max - current_min)
            else:
                normalized = 1.0
            weights[count] = normalized
        
        return weights

    def get_socio_embedding_tensor(self, result_df):
    

        # Create a dictionary to cache embeddings and avoid repetitive encoding
        embedding_cache = {}

        race = result_df.apply(lambda row: 'race: '+ str(row.race), axis=1).values
        gender = result_df.apply(lambda row: 'gender:' + str(row.gender) + ', transgender' 
                                if row.identify_as_transgender == 'Yes' else 'gender: ' + str(row.gender), axis=1).values
        education = result_df.apply(lambda row: 'education:' + str(row.education), axis=1).values
        age = result_df.apply(lambda row: 'age:' + str(row.age_range) + ' years old', axis=1).values
        lgbtq = result_df.apply(lambda row: str(row.lgbtq_status), axis=1).values 
        politic = result_df.apply(lambda row: 'political affilation:' + str(row.political_affilation), axis=1).values
        parent = result_df.apply(lambda row: 'parent:' + str(row.is_parent), axis=1).values
        religion = result_df.apply(lambda row: 'religion:' + str(row.religion_important), axis=1).values
        # Combine all feature lists
        feature_lists = [race, gender, education, age, lgbtq, politic, parent, religion]

        # Get all unique texts across all features to minimize encoding
        all_texts = set()
        for feature_list in feature_lists:
            all_texts.update(feature_list)


        # Pre-compute embeddings for all unique texts
        for text in all_texts:
            if text not in embedding_cache:
                embedding_cache[text] = self.sbert.encode(text, convert_to_tensor=False)

        # Create embedded features for each socio-demo feature
        embedded_features = []
        for i in range(len(race)):
            feature_row = []
            for feature in feature_lists:
                feature_row.append(embedding_cache[feature[i]])
            embedded_features.append(feature_row)

        final_embeddings = torch.tensor(np.array(embedded_features),dtype=torch.float32)
        
        return final_embeddings

        