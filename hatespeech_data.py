import datasets
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from sentence_transformers import SentenceTransformer
from collections import Counter

class HateSpeechDatasetLoader:
    
    def __init__(self):
        self.sbert = SentenceTransformer("all-MiniLM-L6-v2")

    def load_and_preprocess_data(self):
        dataset = datasets.load_dataset('ucberkeley-dlab/measuring-hate-speech')
        hate_df = dataset['train'].to_pandas()
        
        #  filter comment annotated by less than k annotators)
        selected_hate_df = hate_df.groupby('comment_id').filter(lambda x: len(x) >= 3)
      
        # compute standard deviation of each comment
        comment_std_dict  = dict(selected_hate_df.groupby('comment_id').hatespeech.std())
        selected_hate_df['std'] = selected_hate_df.apply(lambda row: float(comment_std_dict[row.comment_id]), axis = 1)

        # fill na, change value type
        final_hate_df = selected_hate_df.fillna(0)
        bool_col = selected_hate_df.select_dtypes(include=['bool']).columns
        final_hate_df[bool_col] = final_hate_df[bool_col].astype(int)

        return final_hate_df
    

    def get_text_tensor(self, df, comment_ids, embeddings, mapping):

        filtered_df = df[df.comment_id.isin(comment_ids)]
        embedding_list = [embeddings[mapping[comment_id]] for comment_id in filtered_df.comment_id.values]
        return torch.tensor(np.array(embedding_list), dtype=torch.float32)


    def get_target_tensor(self, df, comment_ids, target_column='binary_hatespeech'):

        filtered_df = df[df.comment_id.isin(comment_ids)]
        return torch.tensor(filtered_df[target_column].values, dtype=torch.float32)

    def get_unique_comment_ids(self, df):
        unique_df = df.drop_duplicates(subset=['comment_id'])
        return unique_df.comment_id.tolist()
    
    def get_unique_text_embeddings(self, df):
        unique_df = df.drop_duplicates(subset=['comment_id'])
        text_list = unique_df.text.tolist()
        return self.sbert.encode(text_list)

    def comment_mapping_dict(self, df):
        unique_comment_ids = self.get_unique_comment_ids(df)
        return dict(zip(unique_comment_ids, range(len(unique_comment_ids))))

    # data preparation for majority voted labels
    def get_aggregated_data(self, df, comment_ids, text_embeddings):
            
            mapping = self.comment_mapping_dict(df)
            aggregated_df = (df[df.comment_id.isin(comment_ids)]
                            .groupby('comment_id')[['hatespeech']]
                            .agg(lambda x: (x.mean() > 0.5).astype(int))
                            .reset_index()
                            .rename(columns={'hatespeech': 'aggregated_hatespeech'}))
            
            text_tensor = torch.tensor(np.array([text_embeddings[mapping[i]] for i in aggregated_df.comment_id.values]),dtype=torch.float32)            
            target_tensor = torch.tensor(aggregated_df.aggregated_hatespeech.values, dtype=torch.float32)
            
            return text_tensor, target_tensor
    

    def get_one_hot_tensor(self, selected_hate_df):
        
        start_idx = selected_hate_df.columns.get_loc('annotator_gender_men')
        end_idx = selected_hate_df.columns.get_loc('annotator_sexuality_other')
        one_hot_df = selected_hate_df.iloc[:, start_idx: end_idx+1]
        
        return torch.tensor(one_hot_df.to_numpy(), dtype=torch.float32)
    
    def get_pivot_df(self,hate_df):
        pivot = hate_df.pivot(index='comment_id', columns='annotator_id', values='binary_hatespeech')
        return pivot
    

    def get_socio_embedding_tensor(self, df):
        annotator_embedding_mapping = self.annotator_embedding_dict(df)
        annotator_embeddings = torch.tensor(np.array([annotator_embedding_mapping[i] for i in df.annotator_id.values]), 
                                           dtype = torch.float32)
        return annotator_embeddings
    
    def annotator_embedding_dict(self, hate_df):
        
        gender_array = ('gender: ' + hate_df['annotator_gender'] + 
                        hate_df['annotator_transgender'].map({1: ', transgender', 0: ''})).values
        age_array = (hate_df['annotator_age'].apply(lambda x: f'{int(x)} years old' if pd.notna(x) else 'age: None')).values
        edu_array = ('education level: ' + hate_df['annotator_educ'].str.replace('_', ' ')).values
        income_array = ('income: ' + hate_df['annotator_income'].fillna('NONE').astype(str)).values
        ideology_array = ('ideology: ' + hate_df['annotator_ideology']).values

        religion = []
        rel_dummy_cols = [col for col in hate_df.columns if col.startswith('annotator_religion_')]
        for _, row in hate_df.iterrows():
            selected = [col.replace('annotator_religion_', '') for col in rel_dummy_cols if row[col] == 1]
            religion.append('religion: ' + ', '.join(selected) if selected else 'none')

        race = []
        race_dummy_cols = [col for col in hate_df.columns if col.startswith('annotator_race_')]
        for _, row in hate_df.iterrows():
            selected = [col.replace('annotator_race_', '') for col in race_dummy_cols if row[col] == 1]
            race.append('race: ' + ', '.join(selected) if selected else 'none')

        sexuality = []

        sex_dummy_cols = [col for col in hate_df.columns if col.startswith('annotator_sexuality_')]
        for _, row in hate_df.iterrows():
            selected = [col.replace('annotator_sexuality_', '') for col in sex_dummy_cols if row[col] == 1]
            sexuality.append('sexuality: ' + ', '.join(selected) if selected else 'none')

        ## 8 factors: gender, age, educ, income, ideology, religion, race, sexuality
        ## annotator_id: annotator_embedding

        annotator_embedding_dic = {}
        for df_id, annotator_id in enumerate(hate_df.annotator_id.values):
            if annotator_id not in annotator_embedding_dic.keys():
                annotator_embedding_dic[annotator_id] = self.sbert.encode([gender_array[df_id],age_array[df_id],edu_array[df_id],income_array[df_id],
                                    ideology_array[df_id],religion[df_id],race[df_id],sexuality[df_id]])
        
        return annotator_embedding_dic


 
