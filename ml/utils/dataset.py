import os
from typing import Union, List, Tuple, Any

import torch
from torch import Tensor
from torch.utils.data import Dataset

class CutDataset(Dataset):
    """Dataset for cut-level training data from .pt files."""
    
    def __init__(self, pt_file: Union[str, os.PathLike]):
        """
        Initializes the CutDataset by loading data from a .pt file.
        
        Args:
            pt_file: Path to the .pt file containing the dataset.
        """
        super().__init__()
        
        data = torch.load(pt_file, weights_only=False)
        keys = ['truth_tables', 'features', 'delays', 'implementable',
                'normalized_delays', 'areas', 'normalized_areas', 'combined_cost']
        
        is_dict = isinstance(data, dict)
        for key in keys:
            tensor = data[key] if is_dict else getattr(data, key)
            if isinstance(tensor, Tensor) or hasattr(tensor, 'detach'):
                tensor = tensor.detach()
            setattr(self, key, tensor)

    def __len__(self) -> int:
        return len(self.truth_tables)

    def __getitem__(self, idx: int) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        return (
            self.truth_tables[idx],
            self.features[idx],
            self.delays[idx],
            self.areas[idx],
            self.implementable[idx],
            self.normalized_delays[idx],
            self.normalized_areas[idx],
            self.combined_cost[idx]
        )


class PairDataset(Dataset):
    """Dataset that yields pairs of truth tables for contrastive learning."""
    
    def __init__(self, tt_array: Union[Tensor, Any], pair_indices: List[Tuple[int, int]]):
        """
        Initializes the PairDataset.
        
        Args:
            tt_array: Array or tensor of truth tables.
            pair_indices: List of index pairs for contrastive learning.
        """
        super().__init__()
        self.tt_array = torch.as_tensor(tt_array, dtype=torch.int32)
        self.pair_indices = pair_indices

    def __len__(self) -> int:
        return len(self.pair_indices)

    def __getitem__(self, idx: int) -> Tuple[Tensor, Tensor]:
        i, j = self.pair_indices[idx]
        return self.tt_array[i], self.tt_array[j]