"""
Training script for the functional encoder. 
Performs contrastive pre-training to map integer truth tables into continuous 
functional embeddings where Euclidean distance correlates with Hamming distance.
"""

import os
import random
import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, ConcatDataset
import numpy as np
from ml.utils import CutDataset, PairDataset, functional_loss
from ml.models import FunctionalEncoder

def parse_args():
    """Parses command-line arguments for training the functional encoder."""
    parser = argparse.ArgumentParser(description="Pretrain functional encoder")
    parser.add_argument("--data_dir", type=str, default="./ml/data", help="Directory with .pt files")
    parser.add_argument("--output_dir", type=str, default="./ml/models/weights", help="Where to save encoder")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--pairs_per_bin", type=int, default=2000)
    return parser.parse_args()

def main():
    """Main execution block for pretraining the functional encoder."""
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load all .pt files
    pt_files = [os.path.join(args.data_dir, f) for f in os.listdir(args.data_dir) if f.endswith('.pt')]
    datasets = [CutDataset(f) for f in pt_files]
    full_dataset = ConcatDataset(datasets)
    print(f"Total samples: {len(full_dataset)}")

    # Extract truth tables from training split (use full dataset for pair generation)
    # We'll use the whole dataset for contrastive pretraining (no need to split)
    all_tt = []
    loader = DataLoader(full_dataset, batch_size=args.batch_size, shuffle=False)
    for batch in loader:
        all_tt.append(batch[0])
    all_tt = torch.cat(all_tt).numpy()
    num_samples = len(all_tt)
    print(f"Generating pairs from {num_samples} samples...")

    # Pair generation with distance bins
    bins = {'near': (0.0, 0.2), 'medium': (0.2, 0.5), 'far': (0.5, 1.0)}
    pair_indices = []
    for bin_name, (low, high) in bins.items():
        bin_pairs = []
        attempts = 0
        max_attempts = args.pairs_per_bin * 100
        while len(bin_pairs) < args.pairs_per_bin and attempts < max_attempts:
            i = random.randint(0, num_samples-1)
            j = random.randint(0, num_samples-1)
            if i == j:
                continue

            hamming = int.bit_count(int(all_tt[i] ^ all_tt[j]) & 0xFFFFFFFF)
            norm_dist = hamming / 32.0
            if low <= norm_dist < high:
                bin_pairs.append((i, j))
            attempts += 1
        
        print(f"{bin_name}: generated {len(bin_pairs)} pairs")
        pair_indices.extend(bin_pairs)
    
    random.shuffle(pair_indices)
    print(f"Total pairs: {len(pair_indices)}")

    pair_dataset = PairDataset(all_tt, pair_indices)
    pair_loader = DataLoader(pair_dataset, batch_size=args.batch_size, shuffle=True, drop_last=True)

    encoder = FunctionalEncoder().to(device)
    optimizer = torch.optim.Adam(encoder.parameters(), lr=args.lr)

    for epoch in range(args.epochs):
        encoder.train()
        total_loss = 0.0
        for tt1, tt2 in pair_loader:
            tt1, tt2 = tt1.to(device), tt2.to(device)
            emb1, bin1 = encoder(tt1)
            emb2, bin2 = encoder(tt2)

            loss = functional_loss(emb1, emb2, bin1, bin2)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * tt1.size(0)
        
        avg_loss = total_loss / len(pair_dataset)
        print(f"Epoch {epoch+1:2d}: Functional Loss = {avg_loss:.4f}")

    torch.save(encoder.state_dict(), os.path.join(args.output_dir, "encoder_pretrained.pt"))
    print("Encoder saved.")

if __name__ == "__main__":
    main()