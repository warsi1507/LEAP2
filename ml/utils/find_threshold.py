"""
Script to compute optimal classification threshold using validation data.
Finds threshold that maximizes F1 score and reports precision/recall trade-offs.
"""

import os
import argparse
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import precision_recall_curve, f1_score
import matplotlib.pyplot as plt

from ml.utils import CutDataset
from ml.models import FunctionalEncoder, ClassifierHead


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Find optimal classification threshold")
    parser.add_argument("--data_file", type=str, default="./ml/data", help="Path to validation .pt file")
    parser.add_argument("--model_dir", type=str, default="./ml/models/weights", help="Directory containing trained models")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--plot", action="store_true", help="Plot F1 vs threshold curve")
    return parser.parse_args()


def main():
    """Main function to compute optimal threshold."""
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

   # Resolve input files (single file OR directory)
    data_files = []
    if os.path.isdir(args.data_file):
        for f in os.listdir(args.data_file):
            if f.endswith(".pt"):
                data_files.append(os.path.join(args.data_file, f))
    else:
        data_files.append(args.data_file)

    data_files.sort()

    print(f"Found {len(data_files)} dataset files")

    # Load models
    encoder = FunctionalEncoder().to(device)
    encoder.load_state_dict(torch.load(os.path.join(args.model_dir, "encoder_pretrained.pt"), map_location=device))
    encoder.eval()

    classifier = ClassifierHead().to(device)
    classifier.load_state_dict(torch.load(os.path.join(args.model_dir, "classifier_head.pt"), map_location=device))
    classifier.eval()

    all_probs = []
    all_labels = []

    # Loop over all dataset files
    for data_path in data_files:
        print(f"\nProcessing: {data_path}")

        dataset = CutDataset(data_path)
        loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)

        with torch.no_grad():
            for tt, _, _, impl, _ in loader:
                tt = tt.to(device)

                emb, _ = encoder(tt.long())
                logits = classifier(emb)
                probs = torch.sigmoid(logits).cpu().numpy()

                all_probs.extend(probs)
                all_labels.extend(impl.cpu().numpy())

    all_probs = np.array(all_probs)
    all_labels = np.array(all_labels)

    # Precision-Recall curve
    precisions, recalls, thresholds = precision_recall_curve(all_labels, all_probs)

    # Compute F1 scores
    f1_scores = 2 * (precisions[:-1] * recalls[:-1]) / (precisions[:-1] + recalls[:-1] + 1e-8)

    # Best threshold
    best_idx = np.argmax(f1_scores)
    best_threshold = thresholds[best_idx]

    print(f"\nBest threshold (max F1): {best_threshold:.4f}")
    print(f"Best F1 score: {f1_scores[best_idx]:.4f}")

    # Evaluate at fixed thresholds
    print("\nThreshold sweep:")
    for thresh in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]:
        preds = (all_probs > thresh)
        precision = (preds & all_labels).sum() / (preds.sum() + 1e-8)
        recall = (preds & all_labels).sum() / (all_labels.sum() + 1e-8)
        f1 = f1_score(all_labels, preds)

        print(f"Thresh={thresh:.1f} | Precision={precision:.3f} | Recall={recall:.3f} | F1={f1:.3f}")

    # Optional plot
    if args.plot:
        plt.figure()
        plt.plot(thresholds, f1_scores, label="F1 Score")
        plt.axvline(best_threshold, linestyle="--", label=f"Best @ {best_threshold:.3f}")
        plt.xlabel("Threshold")
        plt.ylabel("F1 Score")
        plt.title("F1 Score vs Threshold")
        plt.legend()
        plt.grid()
        plt.show()


if __name__ == "__main__":
    main()