import torch
import numpy as np
import os
from pathlib import Path
from data_processing.text_encoder import BERT_CLS,BERT_MeanPooling,BERTLarge_MeanPooling,RoBERTa_MeanPooling,RoBERTaLarge_MeanPooling,MPNet_MeanPooling,Llama8B_LastTokenEmbedding,Qwen8B_LastTokenEmbedding,Llama8B_MeanPooling,Qwen8B_MeanPooling
from torch.utils.data import TensorDataset, DataLoader

 
class FeatureLoader():


        
    def __init__(self, encoder="minilm", device=None):

        self.device = device
        self.encoder = None

        if encoder in {"minilm", "sbert"}:
            self.encoder_name = "minilm"
            self._encoder_factory = self._build_minilm_encoder
        elif encoder == "mpnet":
            self.encoder_name = "mpnet"
            self._encoder_factory = lambda: MPNet_MeanPooling(device=self.device)
        elif encoder in {"bert", "bert_base", "bert-base"}:
            self.encoder_name = "bert"
            self._encoder_factory = lambda: BERT_MeanPooling(device=self.device)
        elif encoder in {"bert_large", "bert-large"}:
            self.encoder_name = "bert_large"
            self._encoder_factory = lambda: BERTLarge_MeanPooling(device=self.device)
        elif encoder in {"roberta", "roberta_base", "roberta-base"}:
            self.encoder_name = "roberta"
            self._encoder_factory = lambda: RoBERTa_MeanPooling(device=self.device)
        elif encoder in {"roberta_large", "roberta-large"}:
            self.encoder_name = "roberta_large"
            self._encoder_factory = lambda: RoBERTaLarge_MeanPooling(device=self.device)
        elif encoder in {"llama8b", "llama_8b", "llama-8b", "llama8b_lasttoken"}:
            self.encoder_name = "llama8b_lasttoken"
            self._encoder_factory = lambda: Llama8B_LastTokenEmbedding(device=self.device)
        elif encoder in {"qwen8b", "qwen_8b", "qwen-8b", "qwen8b_lasttoken"}:
            self.encoder_name = "qwen8b_lasttoken"
            self._encoder_factory = lambda: Qwen8B_LastTokenEmbedding(device=self.device)
        elif encoder in {"llama", "llama_mean", "llama8b_mean", "llama_8b_mean", "llama-8b-mean"}:
            self.encoder_name = "llama8b_mean"
            self._encoder_factory = lambda: Llama8B_MeanPooling(device=self.device)
        elif encoder in {"qwen", "qwen_mean", "qwen8b_mean", "qwen_8b_mean", "qwen-8b-mean"}:
            self.encoder_name = "qwen8b_mean"
            self._encoder_factory = lambda: Qwen8B_MeanPooling(device=self.device)
        else:
            raise ValueError(
                "Unknown encoder. Choose from: minilm, mpnet, bert, bert_large, "
                "roberta, roberta_large, llama8b, qwen8b, llama8b_mean, qwen8b_mean"
            )

    def _build_minilm_encoder(self):
        from sentence_transformers import SentenceTransformer
        return SentenceTransformer(
            "all-MiniLM-L6-v2",
            device=str(self.device) if self.device is not None else None,
        )

    def _get_encoder(self):
        if self.encoder is None:
            self.encoder = self._encoder_factory()
        return self.encoder


    def build_comment_id_to_embedding_mapping(self, df):
        cache_dir = Path(__file__).resolve().parents[1] / "embeddings"
        cache_dir.mkdir(exist_ok=True)
        cache_path = cache_dir / f"{self.encoder_name}_embeddings.pt"

        # ---------- 1. load cache ----------
        if cache_path.exists():
            mapping = torch.load(cache_path)
            print(f"Loaded cache: {len(mapping)} entries")
        else:
            mapping = {}

        # ---------- 2. remove duplicate ----------
        unique_df = df.drop_duplicates(subset=['comment_id']).reset_index(drop=True)

        # ---------- 3. find missing keys ----------
        missing_mask = ~unique_df['comment_id'].isin(mapping.keys())
        missing_df = unique_df[missing_mask]
        
        print(f"Missing embeddings: {len(missing_df)}")

        # ---------- 4. computing embeddings ----------
        if len(missing_df) > 0:
            pair_columns = None
            for candidate in (
                ("sentence_1", "sentence_2"),
                ("premise", "hypothesis"),
            ):
                if set(candidate).issubset(missing_df.columns):
                    pair_columns = candidate
                    break

            if pair_columns is not None:
                encoder = self._get_encoder()
                first_column, second_column = pair_columns
                first_embeddings = torch.as_tensor(
                    encoder.encode(missing_df[first_column].tolist())
                )
                second_embeddings = torch.as_tensor(
                    encoder.encode(missing_df[second_column].tolist())
                )
                new_embeddings = torch.cat(
                    [first_embeddings, second_embeddings],
                    dim=1,
                )
            else:
                encoder = self._get_encoder()
                new_embeddings = torch.as_tensor(encoder.encode(missing_df["text"].tolist()))

            new_ids = missing_df['comment_id'].tolist()

            new_mapping = {
                cid: emb
                for cid, emb in zip(new_ids, new_embeddings)
            }

            # ---------- 5. update cache ----------
            mapping.update(new_mapping)
           # ---------- 6. save ----------
            torch.save(mapping, cache_path)
            print(f"Updated cache saved: {len(mapping)} total entries")

        # A shared encoder cache can contain both single-sentence and paired
        # embeddings with different dimensions. Return only the current frame.
        return {
            cid: mapping[cid]
            for cid in unique_df["comment_id"].tolist()
        }


    # def build_comment_id_to_embedding_mapping(self, df):

    #     cache_path = Path(__file__).resolve().parent / f"{self.encoder_name}_embeddings.pt"

    #     if os.path.exists(cache_path):
    #         print(f"Loading embeddings from cache: {cache_path}")
    #         return torch.load(cache_path)


    #     unique_df = df.drop_duplicates(subset=['comment_id'])
    #     comment_ids = unique_df['comment_id'].tolist()

    #     # ---------- case 1：NLI TASK ----------
    #     if {"premise", "hypothesis"}.issubset(unique_df.columns):
    #         p_emb = torch.as_tensor(self.encoder.encode(unique_df["premise"].tolist()))
    #         h_emb = torch.as_tensor(self.encoder.encode(unique_df["hypothesis"].tolist()))
    #         embeddings = torch.cat([p_emb, h_emb], dim=1)

    #     # ---------- case 2: Other tasks ----------
    #     else:
    #         embeddings = torch.as_tensor(self.encoder.encode(unique_df["text"].tolist()))

    #     mapping = {
    #         cid: emb
    #         for cid, emb in zip(comment_ids, embeddings)
    #     }

    #     torch.save(mapping, cache_path)
    #     print(f"Saved embeddings to cache: {cache_path}")

    #     return mapping



    # def build_comment_id_to_embedding_mapping(self, df):

    #     unique_df = df.drop_duplicates(subset=['comment_id'])
    #     comment_ids = unique_df['comment_id'].tolist()

    #     # ---------- case 1：NLI TASK ----------


    #     if {"premise", "hypothesis"}.issubset(unique_df.columns):

    #         p_emb = torch.as_tensor(self.encoder.encode(unique_df["premise"].tolist()))
    #         h_emb = torch.as_tensor(self.encoder.encode(unique_df["hypothesis"].tolist()))

    #         embeddings = torch.cat([p_emb, h_emb], dim=1)

    #     # ---------- case 2: Other tasks ----------
    #     else:
    #         embeddings = torch.as_tensor(self.encoder.encode(unique_df["text"].tolist()))
        
    #     return {
    #         int(cid): emb
    #         for cid, emb in zip(comment_ids, embeddings)
    #     }


    def build_dataloader(
        self,
        df,
        comment_ids,     
        embedding_dict,
        target_column="annotation_distribution",
        batch_size=32,
        shuffle=True
    ):

        # =========================================================
        #  1. filter comment_id
        # =========================================================
        df = df.drop_duplicates(subset="comment_id").copy()
        df = df.set_index("comment_id").loc[comment_ids].reset_index()

        ids = df["comment_id"].tolist()

        # =========================================================
        #  2. build embedding tensor
        # =========================================================
        text_tensor = torch.stack([
            torch.as_tensor(embedding_dict[cid], dtype=torch.float32)
            for cid in ids
        ])

        # =========================================================
        #  3. build target tensor
        # =========================================================
        targets = df[target_column].tolist()
        first = targets[0] if len(targets) > 0 else None

        if first is None:
            raise ValueError("No data after filtering comment_ids")
        first = targets[0]

        if isinstance(first, (list, np.ndarray)):
            target_tensor = torch.tensor(targets, dtype=torch.float32)
        elif isinstance(first, (float, np.floating)):
            target_tensor = torch.tensor(targets, dtype=torch.float32)
        else:
            target_tensor = torch.tensor(targets, dtype=torch.long)

        # =========================================================
        #  4. dataloader
        # =========================================================
        dataset = TensorDataset(text_tensor, target_tensor)
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle
        )

        return dataloader


