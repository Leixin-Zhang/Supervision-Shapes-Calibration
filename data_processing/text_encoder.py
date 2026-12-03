import torch
from transformers import BertTokenizer, BertModel
from transformers import RobertaTokenizer, RobertaModel
from transformers import AutoTokenizer, AutoModel



'''
Encoder Classes for converting text to embeddings 

'''

class BERT_CLS:
    def __init__(self, device=None):
        self.tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
        self.model = BertModel.from_pretrained("bert-base-uncased")

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.model.eval()

    def encode(self, sentences, batch_size=32):
        all_embeddings = []

        with torch.no_grad():
            for i in range(0, len(sentences), batch_size):
                batch = sentences[i:i + batch_size]

                inputs = self.tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    return_tensors="pt"
                ).to(self.device)

                outputs = self.model(**inputs)

                cls_emb = outputs.last_hidden_state[:, 0, :]
                all_embeddings.append(cls_emb.cpu())

        return torch.cat(all_embeddings, dim=0)



class BERT_MeanPooling:

    def __init__(self, device=None):
        self.tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
        self.model = BertModel.from_pretrained("bert-base-uncased")

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.model.eval()

    def encode(self, sentences, batch_size=32):
        all_embeddings = []

        with torch.inference_mode():
            for i in range(0, len(sentences), batch_size):
                batch = sentences[i:i+batch_size]

                inputs = self.tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    return_tensors="pt"
                ).to(self.device)

                outputs = self.model(**inputs)

                token_embeddings = outputs.last_hidden_state
                attention_mask = inputs["attention_mask"]

                # mean pooling (optimized)
                mask = attention_mask.unsqueeze(-1)
                summed = (token_embeddings * mask).sum(dim=1)
                counts = mask.sum(dim=1).clamp(min=1e-9)

                mean_pooled = summed / counts
                all_embeddings.append(mean_pooled.cpu())

        return torch.cat(all_embeddings, dim=0)
    


class MPNet_MeanPooling:

    def __init__(self, device=None):
        self.tokenizer = AutoTokenizer.from_pretrained("sentence-transformers/all-mpnet-base-v2")
        self.model = AutoModel.from_pretrained("sentence-transformers/all-mpnet-base-v2")

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.model.eval()

    def encode(self, sentences, batch_size=32):
        all_embeddings = []

        with torch.inference_mode():
            for i in range(0, len(sentences), batch_size):
                batch = sentences[i:i+batch_size]

                inputs = self.tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    return_tensors="pt"
                ).to(self.device)

                outputs = self.model(**inputs)
                token_embeddings = outputs.last_hidden_state
                attention_mask = inputs["attention_mask"]

                mask = attention_mask.unsqueeze(-1)
                summed = (token_embeddings * mask).sum(dim=1)
                counts = mask.sum(dim=1).clamp(min=1e-9)
                mean_pooled = summed / counts
                all_embeddings.append(mean_pooled.cpu())

        return torch.cat(all_embeddings, dim=0)


class BERTLarge_MeanPooling:

    def __init__(self, device=None):
        self.tokenizer = BertTokenizer.from_pretrained("bert-large-uncased")
        self.model = BertModel.from_pretrained("bert-large-uncased")

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.model.eval()

    def encode(self, sentences, batch_size=32):
        all_embeddings = []

        with torch.inference_mode():
            for i in range(0, len(sentences), batch_size):
                batch = sentences[i:i+batch_size]

                inputs = self.tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    return_tensors="pt"
                ).to(self.device)

                outputs = self.model(**inputs)

                token_embeddings = outputs.last_hidden_state
                attention_mask = inputs["attention_mask"]

                mask = attention_mask.unsqueeze(-1)
                summed = (token_embeddings * mask).sum(dim=1)
                counts = mask.sum(dim=1).clamp(min=1e-9)

                mean_pooled = summed / counts
                all_embeddings.append(mean_pooled.cpu())

        return torch.cat(all_embeddings, dim=0)


class RoBERTa_MeanPooling:

    def __init__(self, device=None):
        self.tokenizer = RobertaTokenizer.from_pretrained("roberta-base")
        self.model = RobertaModel.from_pretrained("roberta-base")

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.model.eval()

    def encode(self, sentences, batch_size=32):
        all_embeddings = []

        with torch.inference_mode():
            for i in range(0, len(sentences), batch_size):
                batch = sentences[i:i+batch_size]

                inputs = self.tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    return_tensors="pt"
                ).to(self.device)

                outputs = self.model(**inputs)

                token_embeddings = outputs.last_hidden_state
                attention_mask = inputs["attention_mask"]

                mask = attention_mask.unsqueeze(-1)
                summed = (token_embeddings * mask).sum(dim=1)
                counts = mask.sum(dim=1).clamp(min=1e-9)

                mean_pooled = summed / counts
                all_embeddings.append(mean_pooled.cpu())

        return torch.cat(all_embeddings, dim=0)


class RoBERTaLarge_MeanPooling:

    def __init__(self, device=None):
        self.tokenizer = RobertaTokenizer.from_pretrained("roberta-large")
        self.model = RobertaModel.from_pretrained("roberta-large")

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.model.eval()

    def encode(self, sentences, batch_size=32):
        all_embeddings = []

        with torch.inference_mode():
            for i in range(0, len(sentences), batch_size):
                batch = sentences[i:i+batch_size]

                inputs = self.tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    return_tensors="pt"
                ).to(self.device)

                outputs = self.model(**inputs)

                token_embeddings = outputs.last_hidden_state
                attention_mask = inputs["attention_mask"]

                mask = attention_mask.unsqueeze(-1)
                summed = (token_embeddings * mask).sum(dim=1)
                counts = mask.sum(dim=1).clamp(min=1e-9)

                mean_pooled = summed / counts
                all_embeddings.append(mean_pooled.cpu())

        return torch.cat(all_embeddings, dim=0)



class CausalLM_LastTokenEmbedding:

    def __init__(self, model_name, device=None, max_length=512):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        self.max_length = max_length

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "right"

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.model.eval()

    def encode(self, sentences, batch_size=1):
        all_embeddings = []

        with torch.inference_mode():
            for i in range(0, len(sentences), batch_size):
                batch = sentences[i:i+batch_size]

                inputs = self.tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt"
                ).to(self.device)

                outputs = self.model(**inputs, use_cache=False)
                token_embeddings = outputs.last_hidden_state
                attention_mask = inputs["attention_mask"]

                last_token_idx = attention_mask.sum(dim=1) - 1
                batch_idx = torch.arange(token_embeddings.size(0), device=self.device)
                last_token_embeddings = token_embeddings[batch_idx, last_token_idx]
                all_embeddings.append(last_token_embeddings.float().cpu())

        return torch.cat(all_embeddings, dim=0)


class CausalLM_MeanPooling:

    def __init__(self, model_name, device=None, max_length=512):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        self.max_length = max_length

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "right"

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.model.eval()

    def encode(self, sentences, batch_size=1):
        all_embeddings = []

        with torch.inference_mode():
            for i in range(0, len(sentences), batch_size):
                batch = sentences[i:i+batch_size]

                inputs = self.tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt"
                ).to(self.device)

                outputs = self.model(**inputs, use_cache=False)
                token_embeddings = outputs.last_hidden_state
                attention_mask = inputs["attention_mask"]

                mask = attention_mask.unsqueeze(-1)
                summed = (token_embeddings * mask).sum(dim=1)
                counts = mask.sum(dim=1).clamp(min=1e-9)
                mean_pooled = summed / counts
                all_embeddings.append(mean_pooled.float().cpu())

        return torch.cat(all_embeddings, dim=0)


class Llama8B_LastTokenEmbedding(CausalLM_LastTokenEmbedding):

    def __init__(self, device=None, max_length=512):
        super().__init__(
            model_name="meta-llama/Llama-3.1-8B",
            device=device,
            max_length=max_length,
        )


class Qwen8B_LastTokenEmbedding(CausalLM_LastTokenEmbedding):

    def __init__(self, device=None, max_length=512):
        super().__init__(
            model_name="Qwen/Qwen3-8B",
            device=device,
            max_length=max_length,
        )


class Llama8B_MeanPooling(CausalLM_MeanPooling):

    def __init__(self, device=None, max_length=512):
        super().__init__(
            model_name="meta-llama/Llama-3.1-8B",
            device=device,
            max_length=max_length,
        )


class Qwen8B_MeanPooling(CausalLM_MeanPooling):

    def __init__(self, device=None, max_length=512):
        super().__init__(
            model_name="Qwen/Qwen3-8B",
            device=device,
            max_length=max_length,
        )
