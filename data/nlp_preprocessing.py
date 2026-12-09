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
        pos_neg = positive + negative
        all_words = [word for sentence in pos_neg for word in sentence.split()]
        
        sorted_words = sorted(set(all_words))

        # ids = torch.tensor([i+1 for i in range(len(sorted))])
        ids = {word: i+1 for i, word in enumerate(sorted_words)}

        ## step 2 encode each sentence by replacing words with their ids
        all_encoded = []

        for sentence in pos_neg:
            all_encoded.append([ids[word] for word in sentence.split()])

        all_encoded_tensors = [torch.tensor(seq) for seq in all_encoded]

        result = torch.nn.utils.rnn.pad_sequence(all_encoded_tensors, batch_first=True, padding_value=0)

        
        return result
        
        


