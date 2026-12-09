import torch
import torch.nn as nn
from torchtyping import TensorType
from typing import List

class Solution:
    def get_dataset(self, positive: List[str], negative: List[str]) -> TensorType[float]:
        # 1. Build vocabulary: collect all unique words, sort them, assign integer IDs starting at 1
        # 2. Encode each sentence by replacing words with their IDs
        # 3. Combine positive + negative into one list of tensors
        # 4. Pad shorter sequences with 0s using nn.utils.rnn.pad_sequence(tensors, batch_first=True)
        
        ## step 1 build vocab
        pos_words = [word for sentence in positive for word in sentence.split()]
        neg_words = [word for sentence in negative for word in sentence.split()]
        all_words = pos_words + neg_words

        unique_words = set(all_words)

        sorted_words = sorted(unique_words)

        # ids = torch.tensor([i+1 for i in range(len(sorted))])
        ids = {}
        for i, word in enumerate(sorted_words):
            ids[word] = i+1

        ## step 2 encode each sentence by replacing words with their ids
        pos_encoded = []
        for sentence in positive:
            sent_encoded = []
            for word in sentence.split():
                sent_encoded.append(ids[word])
            pos_encoded.append(sent_encoded)

        neg_encoded = []
        for sentence in negative:
            sent_encoded = []
            for word in sentence.split():
                sent_encoded.append(ids[word])
            neg_encoded.append(sent_encoded)
        
        all_encoded = pos_encoded + neg_encoded
        print('all-encoded: ', all_encoded)

        all_encoded_tensors = [torch.tensor(seq) for seq in all_encoded]

        result = torch.nn.utils.rnn.pad_sequence(all_encoded_tensors, batch_first=True, padding_value=0)

        


        return result
        
        


