import torch
import torch.nn as nn
from torchtyping import TensorType

class SingleHeadAttention(nn.Module):

    def __init__(self, embedding_dim: int, attention_dim: int):
        super().__init__()
        torch.manual_seed(0)
        # Create three linear projections (Key, Query, Value) with bias=False
        # Instantiation order matters for reproducible weights: key, query, value

        self.key = nn.Linear(embedding_dim, attention_dim, bias=False)
        self.query = nn.Linear(embedding_dim, attention_dim, bias=False)
        self.value = nn.Linear(embedding_dim, attention_dim, bias=False)

        

    def forward(self, embedded: TensorType[float]) -> TensorType[float]:
        # 1. Project input through K, Q, V linear layers
        # 2. Compute attention scores: (Q @ K^T) / sqrt(attention_dim)
        # 3. Apply causal mask: use torch.tril(torch.ones(...)) to build lower-triangular matrix,
        #    then masked_fill positions where mask == 0 with float('-inf')
        # 4. Apply softmax(dim=2) to masked scores
        # 5. Return (scores @ V) rounded to 4 decimal places
        
        K = self.key(embedded)
        Q = self.query(embedded)
        V = self.value(embedded)

        print('k shape: ', K.shape)
        print('Q shape: ', Q.shape)
        print('V shape: ', V.shape)

        ## attention scores
        attention_scores = (Q @ K.mT) / (attention_dim ** 0.5)
        print('attention_scores: ', attention_scores)

        x, y = attention_scores.shape[0], attention_scores.shape[1]
        # print('attention pattern shape:', attention_scores.shape)


        ## casual mask
        mask = torch.tril(torch.ones(attention_scores.shape))
        print('mask shape: ', mask.shape)
        print('mask: ', mask)

        ## apply mask to attention pattern
        masked_scores = attention_scores.masked_fill(mask == 0, float('-inf'))
        print('masked scores: ', masked_scores)

        ## apply softmax(dim=2) to masked scores
        scores = masked_scores.softmax(dim=2)

        print('final scores before @ V: ', scores)

        temp = torch.round((scores @ V), decimals=4)
        print('result: ', temp)
        print('result shape: ', temp.shape)

        return torch.round((scores @ V), decimals=4)
