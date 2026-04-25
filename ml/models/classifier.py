"""
Classifier module for determining the implementability of technology-mapped cuts.
"""

import torch.nn as nn

class ClassifierHead(nn.Module):
    """
    A lightweight binary classification head that takes functional embeddings 
    and predicts whether a structural cut is implementable.
    """
    def __init__(self, embed_dim=32, hidden_dim=16):
        """
        Initializes the classifier.
        
        Args:
            embed_dim (int): Dimensionality of the input functional embeddings.
            hidden_dim (int): Dimensionality of the hidden layer.
        """
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.LeakyReLU(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, embeddings):
        """
        Forward pass to compute the pre-sigmoid logits for implementability.
        
        Args:
            embeddings (torch.Tensor): The functional embeddings.
            
        Returns:
            torch.Tensor: Logits indicating implementability.
        """
        return self.classifier(embeddings).squeeze(-1)