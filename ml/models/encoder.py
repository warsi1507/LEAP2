"""
Encoder module for converting integer truth tables into continuous functional embeddings.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class FunctionalEncoder(nn.Module):
    """
    An MLP-based encoder that transforms 32-bit integer truth tables into 
    normalized continuous embeddings. It uses contrastive learning to preserve 
    Boolean functional properties (e.g., Hamming distance).
    """
    def __init__(self, input_dim=32, hidden_dim=64, embed_dim=32, dropout=0.1):
        """
        Initializes the functional encoder.
        
        Args:
            input_dim (int): Number of bits in the truth table (default 32).
            hidden_dim (int): Dimensionality of the hidden layer.
            embed_dim (int): Dimensionality of the output functional embedding.
            dropout (float): Dropout probability for regularization.
        """
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embed_dim)
        )
        # Used for fast vectorized conversion from integer to binary representation
        self.register_buffer('shifts', torch.arange(32))

    def forward(self, tt_int):
        """
        Forward pass transforming integer truth tables to functional embeddings.
        
        Args:
            tt_int (torch.Tensor): A 1D tensor of 32-bit integer truth tables.
            
        Returns:
            Tuple[torch.Tensor, torch.Tensor]: The normalized L2 functional embeddings 
            and the raw binary representation of the truth tables.
        """
        # Convert integer truth tables to binary tensor format
        tt_bin = (tt_int.unsqueeze(1) >> self.shifts) & 1
        emb = self.mlp(tt_bin.float())
        return F.normalize(emb, p=2.0, dim=1), tt_bin.float()