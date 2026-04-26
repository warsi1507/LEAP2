"""
Training script for the implementability classifier.
Trains a binary classification head on top of the pre-trained functional encoder
to predict whether a given functional cut is implementable under mapping constraints.
"""

import os
import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, ConcatDataset, random_split
from sklearn.metrics import roc_auc_score
from ml.utils import CutDataset
from ml.models import FunctionalEncoder, ClassifierHead

def parse_args():
    """Parses command-line arguments for training the classifier."""
    parser = argparse.ArgumentParser(description="Train implementability classifier")
    parser.add_argument("--data_dir", type=str, default="./ml/data")
    parser.add_argument("--model_dir", type=str, default="./ml/models/weights")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--plot", action="store_true", help="Plot training curves")
    return parser.parse_args()

def main():
    """Main execution block for training the implementability classifier."""
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load full dataset
    pt_files = [os.path.join(args.data_dir, f) for f in os.listdir(args.data_dir) if f.endswith('.pt')]
    datasets = [CutDataset(f) for f in pt_files]
    full_dataset = ConcatDataset(datasets)
    total = len(full_dataset)
    train_size = int(0.8 * total)
    val_size = total - train_size
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)

    # Compute pos_weight
    train_impl = []
    for _, _, _, _, impl, _, _, _ in train_loader:
        train_impl.append(impl)
    train_impl = torch.cat(train_impl)
    num_pos = (train_impl == 1).sum().item()
    num_neg = (train_impl == 0).sum().item()
    pos_weight = num_neg / num_pos if num_pos > 0 else 1.0
    print(f"pos_weight = {pos_weight:.2f} (neg={num_neg}, pos={num_pos})")

    # Load pretrained encoder (frozen)
    encoder = FunctionalEncoder().to(device)
    encoder.load_state_dict(torch.load(os.path.join(args.model_dir, "encoder_pretrained.pt"), map_location=device))
    for p in encoder.parameters():
        p.requires_grad = False
    encoder.eval()

    classifier = ClassifierHead().to(device)
    optimizer = torch.optim.Adam(classifier.parameters(), lr=args.lr)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight], device=device))

    history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': [], 'val_auc': []}

    for epoch in range(args.epochs):
        classifier.train()
        total_loss, correct, total = 0.0, 0, 0
        for tt, _, _, _, impl, _, _, _ in train_loader:
            tt, impl = tt.to(device), impl.to(device)
            with torch.no_grad():
                emb, _ = encoder(tt)
            logits = classifier(emb)
            loss = criterion(logits, impl.float())
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * tt.size(0)
            pred = (torch.sigmoid(logits) > 0.5).long()
            correct += (pred == impl).sum().item()
            total += tt.size(0)
        train_loss = total_loss / total
        train_acc = correct / total

        classifier.eval()
        val_loss, val_correct, val_total = 0.0, 0, 0
        all_probs, all_targets = [], []
        with torch.no_grad():
            for tt, _, _, _, impl, _, _, _ in val_loader:
                tt, impl = tt.to(device), impl.to(device)
                emb, _ = encoder(tt)
                logits = classifier(emb)
                loss = criterion(logits, impl.float())
                val_loss += loss.item() * tt.size(0)
                probs = torch.sigmoid(logits)
                pred = (probs > 0.5).long()
                val_correct += (pred == impl).sum().item()
                val_total += tt.size(0)
                all_probs.append(probs.cpu())
                all_targets.append(impl.cpu())
        val_loss /= val_total
        val_acc = val_correct / val_total
        val_auc = roc_auc_score(torch.cat(all_targets).numpy(), torch.cat(all_probs).numpy())

        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['train_acc'].append(train_acc)
        history['val_acc'].append(val_acc)
        history['val_auc'].append(val_auc)

        print(f"Epoch {epoch+1:2d}: Train Loss={train_loss:.4f}, Acc={train_acc:.4f} | "
              f"Val Loss={val_loss:.4f}, Acc={val_acc:.4f}, AUC={val_auc:.4f}")

    torch.save(classifier.state_dict(), os.path.join(args.model_dir, "classifier_head.pt"))
    print("Classifier saved.")

    if args.plot:
        import matplotlib.pyplot as plt
        epochs_range = range(1, args.epochs+1)
        plt.figure(figsize=(14,4))
        plt.subplot(1,3,1)
        plt.plot(epochs_range, history['train_loss'], label='Train')
        plt.plot(epochs_range, history['val_loss'], label='Val')
        plt.xlabel('Epoch'); plt.ylabel('Loss'); plt.title('BCE Loss'); plt.legend()
        plt.subplot(1,3,2)
        plt.plot(epochs_range, history['train_acc'], label='Train')
        plt.plot(epochs_range, history['val_acc'], label='Val')
        plt.xlabel('Epoch'); plt.ylabel('Accuracy'); plt.title('Accuracy'); plt.legend()
        plt.subplot(1,3,3)
        plt.plot(epochs_range, history['val_auc'], label='Val AUC', color='green')
        plt.xlabel('Epoch'); plt.ylabel('AUC'); plt.title('ROC‑AUC'); plt.legend()
        plt.tight_layout()
        # plt.savefig(os.path.join(args.model_dir, "classifier_training_curves.png"))
        plt.show()

if __name__ == "__main__":
    main()