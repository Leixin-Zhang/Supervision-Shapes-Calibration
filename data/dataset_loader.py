import numpy as np
import torch
from torch.utils.data import Dataset, TensorDataset, DataLoader, BatchSampler, SequentialSampler
from data.hatespeech_data import HateSpeechDatasetLoader 
from torch.utils.data import DataLoader, TensorDataset


def simple_dataloader(text_tensor,target_tensor,shuffle=False):
    '''
    Dataloader for loading text, target 
    '''
    dataset = TensorDataset(text_tensor, target_tensor)
    dataloader = DataLoader(dataset, batch_size=32, drop_last = (len(text_tensor) % 32 == 1), shuffle=shuffle)

    return dataloader


def pred_var_dataloader(text_tensor,target_tensor,var_tensor,shuffle=False):
    '''
    Dataloader for loading text, target and variation
    '''
    dataset = TensorDataset(text_tensor, target_tensor, var_tensor)
    dataloader = DataLoader(dataset, batch_size=32, drop_last=False,shuffle=shuffle)

    return dataloader

def annotator_feature_dataloader(annotator_tensor,text_tensor,target_tensor,shuffle):
    '''
    Dataloader for loading socio-demographic features, text, target 
    '''
    dataset = TensorDataset(annotator_tensor, text_tensor, target_tensor)
    dataloader = DataLoader(dataset, batch_size=32, drop_last = (len(annotator_tensor) % 32 == 1), shuffle=shuffle)

    return dataloader




class MultiTaskDataset(Dataset):
    
  
    def __init__(self, embedding_tensor, target_tensor, mask_tensor):
        
        self.embedding_tensor = embedding_tensor
        self.target_tensor = target_tensor
        self.mask_tensor = mask_tensor
        
        # test if the shape matches
        assert len(embedding_tensor) == len(target_tensor) == len(mask_tensor), \
        "Embedding, target, and mask tensors must have the same length."
        
    def __len__(self):
        return len(self.embedding_tensor)
        
    def __getitem__(self, idx):
        return self.embedding_tensor[idx], self.target_tensor[idx], self.mask_tensor[idx]


def multi_task_dataloader(pivot, embeddings, train_comment_id, comment_mapping_dict):
    """    
    Args:
        pivot_df: DataFrame with unique_text_id as index, 
                    unique_annotator_id as column name, 
                    filled with each annotator's label to each text, 
                    (NA when this annotator doesn't annotator the text/comment)
        embeddings: unique text/comment embeddings
        train comment_ids: text/comment_id list in train dataset
        comment_mapping_dict: comment_id to text embedding mapping 

    """  
    def create_aligned_data(comment_ids):
        embeddings_list = []
        targets_list = []
        masks_list = []
        
        for comment_id in comment_ids:

            embed_idx = comment_mapping_dict[comment_id]
            embeddings_list.append(embeddings[embed_idx])
   
            target_row = pivot.loc[comment_id]
            targets_list.append(target_row.fillna(0).values)
            masks_list.append(target_row.notna().astype(int).values)

        return (torch.tensor(np.array(embeddings_list), dtype=torch.float32),
                torch.tensor(np.array(targets_list), dtype=torch.float32),
                torch.tensor(np.array(masks_list), dtype=torch.float32))
    
    train_emb, train_tar, train_mask = create_aligned_data(train_comment_id)    
    train_dataset = MultiTaskDataset(train_emb, train_tar, train_mask)    
    train_dataloader = DataLoader(train_dataset, batch_size=32, shuffle=True)

    return train_dataloader


class ContrastiveDataset(Dataset):
    
    def __init__(self, social, text, target, comment_id):
        self.social = social
        self.text = text
        self.target = target
        self.comment_id = comment_id
    def __len__(self):
        return len(self.target)

    def __getitem__(self, idx):
        return (
            self.social[idx],
            self.text[idx],
            self.target[idx],
            self.comment_id[idx]
        )
    

class WeightedContrastiveDataset(Dataset):
    
    def __init__(self, social, text, target, comment_id, sample_weights):
        self.social = social
        self.text = text
        self.target = target
        self.comment_id = comment_id
        self.sample_weights = sample_weights
    def __len__(self):
        return len(self.target)

    def __getitem__(self, idx):
        return (
            self.social[idx],
            self.text[idx],
            self.target[idx],
            self.comment_id[idx],
            self.sample_weights[idx]
        )




def build_contrastive_train_dataloader(
    train_socio,
    train_text_tensor,
    train_target,
    train_comment_id,
    batch_size=512
):
    """
    Build dataloader for contrastive training.

    Args:
        train_socio: one-hot socio-demographic features for the training set
        train_text_tensor: text embeddings or token tensor for the training set
        train_target: training labels
        train_comment_id: comment IDs used for contrastive batch sampling
        batch_size: batch size for contrastive batches
    """

    train_dataset = ContrastiveDataset(
        train_socio,
        train_text_tensor,
        train_target,
        train_comment_id
    )

    batch_sampler = CommentIDBatchSampler(
        train_dataset.comment_id,
        batch_size=batch_size,
        shuffle=(len(train_text_tensor) % batch_size == 1)
    )

    train_dataloader = DataLoader(
        train_dataset,
        batch_sampler=batch_sampler
    )

    return train_dataloader


def build_contrastive_test_dataloader(
    test_socio,
    test_text_tensor,
    test_target,
    batch_size=32
):
    """
    Build dataloader for evaluation/testing.

    Args:
        test_socio: one-hot socio-demographic features for the test set
        test_text_tensor: text embeddings or token tensor for the test set
        test_target: test labels
        batch_size: batch size for evaluation
    """

    test_dataset = TensorDataset(
        test_socio,
        test_text_tensor,
        test_target
    )

    test_dataloader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False
    )

    return test_dataloader









def contrastive_dataloader(train_socio,train_text_tensor,train_target,train_comment_id,
                          test_socio,test_text_tensor,test_target):
    """
    Args:
        train socio: one_hot socio-demo features in the train set
        test socio: one_hot socio-demo features in the test set 
        ...

    """  
    train_dataset = ContrastiveDataset(train_socio, train_text_tensor, train_target, train_comment_id)
    
    batch_sampler = CommentIDBatchSampler(
        train_dataset.comment_id,
        batch_size=512,
        shuffle=(len(train_text_tensor)%512 ==1)
    )
    contrasive_train_dataloader = DataLoader(train_dataset, batch_sampler=batch_sampler)
    
    test_dataset = TensorDataset(test_socio, test_text_tensor, test_target)
    contrasive_test_dataloader = DataLoader(test_dataset, batch_size=32, shuffle=False)

    return contrasive_train_dataloader, contrasive_test_dataloader


class CommentIDBatchSampler:
    
    '''
    Try to put the training data with the same comment_ids into the same batch

    '''
    def __init__(self, comment_ids, batch_size, shuffle=True):
        self.comment_ids = comment_ids
        self.batch_size = batch_size
        self.shuffle = shuffle

        # group in terms of comment_ids
        self.id_to_indices = {}
        for idx, cid in enumerate(comment_ids):
            if cid not in self.id_to_indices:
                self.id_to_indices[cid] = []
            self.id_to_indices[cid].append(idx)

        # count of each comment_ids
        self.comment_lengths = {cid: len(indices) for cid, indices in self.id_to_indices.items()}

    def __iter__(self):
        # shuffle comment_ids
        comment_ids = list(self.id_to_indices.keys())
        if self.shuffle:
            np.random.shuffle(comment_ids)

        batch = []
        for cid in comment_ids:
            indices = self.id_to_indices[cid]
            if self.shuffle:
                np.random.shuffle(indices)

            # put the text with the same comment_id into the same batch
            batch.extend(indices)

            # yield if exceeding the batch size
            while len(batch) >= self.batch_size:
                yield batch[:self.batch_size]
                batch = batch[self.batch_size:]

        # deal with remaining data
        if len(batch) > 0:
            yield batch

    def __len__(self):
        return (len(self.comment_ids) + self.batch_size - 1) // self.batch_size


