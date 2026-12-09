import torch
import torch.nn as nn
from torchtyping import TensorType

class Solution(nn.Module):
    def __init__(self, vocabulary_size: int):
        super().__init__()
        torch.manual_seed(0)
        # Layers: Embedding(vocabulary_size, 16) -> Linear(16, 1) -> Sigmoid
        self.embedding = nn.Embedding(vocabulary_size, 16)
        self.linear = nn.Linear(16, 1)
        self.sig = nn.Sigmoid()


    def forward(self, x: TensorType[int]) -> TensorType[float]:
        # Hint: The embedding layer outputs a B, T, embed_dim tensor
        # but you should average it into a B, embed_dim tensor before using the Linear layer

        # Return a B, 1 tensor and round to 4 decimal places


        x = self.embedding(x)
        ## shape: [batch_size, seq_len, embedding_dim] = (2, 12, 16)
        print('embedding layer output (B, T, embed_dim)): ', x)
        # avg into B, embed_dim tensor before linear layer
        x = x.mean(dim=1) ## avged across the sequence dimension (dim=1)
        print('after avging: ', x)

        x = self.linear(x)

        x = self.sig(x)

        return torch.round(x, decimals=4)
