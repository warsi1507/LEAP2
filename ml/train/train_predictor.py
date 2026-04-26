"""
Training script for the delay predictor.
Trains a regression model to estimate the technology-mapped delay of a structural cut,
combining pre-trained functional embeddings with structural attention pooling.
"""

import os
import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, ConcatDataset, Subset, random_split
from ml.utils import CutDataset
from ml.models import FunctionalEncoder, DelayPredictor

def parse_args():
    """Parses command-line arguments for training the delay predictor."""
    parser = argparse.ArgumentParser(description="Train delay predictor")
    parser.add_argument("--data_dir", type=str, default="./ml/data")
    parser.add_argument("--model_dir", type=str, default="./ml/models/weights")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--num_heads", type=int, default=2, help="Number of attention heads")
    parser.add_argument("--plot", action="store_true", help="Plot training curves")
    return parser.parse_args()

def main():
    """Main execution block for training the delay predictor."""
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load all .pt files and keep only implementable samples
    pt_files = [os.path.join(args.data_dir, f) for f in os.listdir(args.data_dir) if f.endswith('.pt')]
    dataset_pred = []
    for f in pt_files:
        ds = CutDataset(f)
        # mask = ds.implementable.bool().squeeze()
        # indices = mask.nonzero(as_tuple=True)[0]
        mask = ds.implementable.bool().squeeze() & (ds.combined_cost.squeeze() >= 0)
        indices = mask.nonzero(as_tuple=True)[0]
        if len(indices) == 0:
            print(f"{os.path.basename(f)}: skipped (no implementable)")
            continue
        ds_filtered = Subset(ds, indices)
        dataset_pred.append(ds_filtered)
        print(f"{os.path.basename(f)}: {len(ds_filtered)}/{len(ds)} kept")
    if not dataset_pred:
        raise RuntimeError("No implementable samples found")
    full_dataset_pred = ConcatDataset(dataset_pred)
    print(f"Total implementable samples: {len(full_dataset_pred)}")

    # Split
    train_size = int(0.8 * len(full_dataset_pred))
    val_size = len(full_dataset_pred) - train_size
    train_dataset, val_dataset = random_split(full_dataset_pred, [train_size, val_size])
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)

    # Load pretrained encoder
    encoder = FunctionalEncoder().to(device)
    encoder.load_state_dict(torch.load(os.path.join(args.model_dir, "encoder_pretrained.pt"), map_location=device))
    encoder.eval()

    for p in encoder.parameters():
        p.requires_grad = False

    model = DelayPredictor(encoder, num_heads=args.num_heads).to(device)
    optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr)
    criterion = nn.SmoothL1Loss()  # Huber loss

    train_losses, val_losses = [], []

    for epoch in range(args.epochs):
        model.train()
        total_loss = 0
        for tt, feat, _, _, impl, _, _, cost in train_loader:
            tt, feat, cost = tt.to(device), feat.to(device), cost.to(device).float()
            assert (cost >= 0).all(), "Invalid cost detected"

            pred = model(tt, feat)
            loss = criterion(pred, cost)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * tt.size(0)
        train_loss = total_loss / len(train_loader.dataset)
        train_losses.append(train_loss)

        model.eval()
        val_loss = 0
        with torch.no_grad():
            for tt, feat, _, _, impl, _, _, cost in val_loader:
                tt, feat, cost = tt.to(device), feat.to(device), cost.to(device)
                assert (cost >= 0).all(), "Invalid cost detected"
                
                pred = model(tt, feat)
                loss = criterion(pred, cost)
                val_loss += loss.item() * tt.size(0)
        val_loss /= len(val_loader.dataset)
        val_losses.append(val_loss)
        print(f"Epoch {epoch+1}: Train Loss={train_loss:.4f} | Val Loss={val_loss:.4f}")

    torch.save(model.state_dict(), os.path.join(args.model_dir, f"delay_model_heads{args.num_heads}.pt"))
    print("Delay predictor saved.")

    if args.plot:
        import matplotlib.pyplot as plt
        plt.figure(figsize=(6,4))
        plt.plot(train_losses, label='Train')
        plt.plot(val_losses, label='Validation')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        plt.title(f'Delay Predictor (Heads={args.num_heads})')
        # plt.savefig(os.path.join(args.model_dir, "delay_training_curves.png"))
        plt.show()

if __name__ == "__main__":
    main()