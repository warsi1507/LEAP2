"""
Delay predictor module that combines functional and structural embeddings 
to estimate the technology-mapped delay of a structural cut.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class MultiHeadAttentionPooling(nn.Module):
    """
    A multi-head attention mechanism used to pool node features (root and leaves)
    of a cut into a fixed-size structural embedding.
    """
    def __init__(self, d=18, num_heads=2):
        """
        Initializes the attention pooling layer.
        
        Args:
            d (int): Dimensionality of the structural embeddings.
            num_heads (int): Number of attention heads.
        """
        super().__init__()
        assert d % num_heads == 0, "Dimension d must be divisible by num_heads"
        self.num_heads = num_heads
        self.head_dim = d // num_heads
        self.Wq = nn.Linear(d, d)
        self.Wk = nn.Linear(d, d)
        self.Wv = nn.Linear(d, d)

    def forward(self, root, leaves, padding_mask):
        """
        Forward pass for attention pooling.
        
        Args:
            root (torch.Tensor): Feature tensor of the root node of the cut.
                                 Shape: (B, D)
            leaves (torch.Tensor): Feature tensor of the leaf nodes.
                                   Shape: (B, K, D)
                                   
        Returns:
            torch.Tensor: The aggregated structural context embedding. Shape: (B, D)
        """
        B, K, D = leaves.shape
        q = self.Wq(root).view(B, self.num_heads, self.head_dim)
        k = self.Wk(leaves).view(B, K, self.num_heads, self.head_dim)
        v = self.Wv(leaves).view(B, K, self.num_heads, self.head_dim)
        q = q.unsqueeze(1)
        
        # Mask out non-existent padded leaves (all features zero)
        # mask = (leaves.abs().sum(dim=-1) > 0)
        # scores = (q * k).sum(-1) / (self.head_dim ** 0.5)
        # scores = scores.masked_fill(~mask.unsqueeze(-1), float('-inf'))
        # alpha = torch.softmax(scores, dim=1)
        scores = (q * k).sum(-1) / (self.head_dim ** 0.5)
        scores = scores.masked_fill(~padding_mask.unsqueeze(-1), float('-inf'))
        alpha = torch.softmax(scores, dim=1)
        
        context = (alpha.unsqueeze(-1) * v).sum(1)
        context = context.reshape(B, -1)
        return context


class StructuralEncoder(nn.Module):
    """
    An MLP to encode raw node features 
    into a continuous structural embedding.
    """
    def __init__(self, in_dim=3, hidden_dim=8, out_dim=18):
        """
        Initializes the structural encoder.
        
        Args:
            in_dim (int): Input dimensionality of the raw node features.
            hidden_dim (int): Hidden dimensionality of the structural encoder.
            out_dim (int): Output dimensionality of the structural embedding.
        """
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x):
        """
        Forward pass to encode node features.
        
        Args:
            x (torch.Tensor): The raw node features.
            
        Returns:
            torch.Tensor: The encoded continuous representations.
        """
        return self.net(x)


class DelayPredictor(nn.Module):
    """
    A regression model that predicts the estimated mapped delay of a cut.
    It fuses pre-trained functional embeddings with locally extracted structural 
    embeddings using attention, and passes them through an MLP.
    """
    def __init__(self, pretrained_encoder, num_heads=1):
        """
        Initializes the delay predictor.
        
        Args:
            pretrained_encoder (nn.Module): The frozen pre-trained functional encoder.
            num_heads (int): Number of attention heads for the structural pooling.
        """
        super().__init__()
        self.func_enc = pretrained_encoder
        
        # Freeze functional encoder parameters
        for p in self.func_enc.parameters():
            p.requires_grad = False
            
        self.struct_enc = StructuralEncoder(in_dim=3, out_dim=18)
        self.attn = MultiHeadAttentionPooling(d=18, num_heads=num_heads)
        self.final = nn.Sequential(
            nn.Linear(32 + 18, 64),
            nn.ReLU(),
            nn.Linear(64, 8),
            nn.ReLU(),
            nn.Linear(8, 1)
        )

    def forward(self, tt, features):
        """
        Forward pass to predict the technology-mapped delay.
        
        Args:
            tt (torch.Tensor): Integer truth tables of the cuts.
            features (torch.Tensor): Flattened node features containing both the root 
                                     and up to 5 leaves.
                                     
        Returns:
            torch.Tensor: Predicted mapped delays.
        """
        tt = tt.long()
        # Retrieve pre-trained functional embeddings
        h, _ = self.func_enc(tt)
        
        B = features.size(0)
        # Reshape to (Batch, 6 nodes, 3 features), assuming 6 max nodes (1 root + 5 leaves)
        features = features.view(B, 6, 3)
        root = features[:, 0]
        leaves = features[:, 1:]
        
        padding_mask = (leaves.abs().sum(dim=-1) > 0)
        
        zr = self.struct_enc(root)
        zl = self.struct_enc(leaves)
        f_struct = self.attn(zr, zl, padding_mask)
        
        # Fuse functional and structural embeddings
        x = torch.cat([h, f_struct], dim=1)
        out = self.final(x).squeeze(1)
        return out