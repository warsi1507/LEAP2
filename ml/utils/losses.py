"""
Loss functions used during model training.
"""

import torch
import torch.nn.functional as F

def functional_loss(embeddings1, embeddings2, tt_bin1, tt_bin2):
    """
    Compute the pairwise L1 loss between the normalized Hamming distance of truth tables
    and the cosine distance of their corresponding embeddings.
    
    This enforces that truth tables which are functionally similar (low Hamming distance)
    have embeddings that are close in the latent space (high cosine similarity).
    
    Args:
        embeddings1 (torch.Tensor): Embeddings for the first set of truth tables.
        embeddings2 (torch.Tensor): Embeddings for the second set of truth tables.
        tt_bin1 (torch.Tensor): Binary representations of the first set of truth tables.
        tt_bin2 (torch.Tensor): Binary representations of the second set of truth tables.
        
    Returns:
        torch.Tensor: The computed scalar L1 loss.
    """
    # Calculate the normalized true Hamming distance between the binary truth tables
    d_true = torch.abs(tt_bin1 - tt_bin2).sum(dim=1) / 32.0
    
    # Calculate the predicted distance as 1 - cosine similarity
    cos_sim = F.cosine_similarity(embeddings1, embeddings2, dim=1)
    d_pred = 1.0 - cos_sim
    
    return F.l1_loss(d_pred, d_true)