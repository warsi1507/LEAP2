"""
Inference script for evaluating the end-to-end ML models on dataset files.
Runs the pre-trained functional encoder, classifier, and delay predictor models 
sequentially and profiles their execution times.
"""

import os
import argparse
import time
import numpy as np
import torch
from torch.utils.data import DataLoader
from ml.utils import CutDataset
from ml.models import FunctionalEncoder, ClassifierHead, DelayPredictor

def parse_args():
    """Parses command-line arguments for running inference."""
    parser = argparse.ArgumentParser(description="Run inference on a .pt file")
    parser.add_argument("--data_file", type=str, required=True, help="Path to .pt file")
    parser.add_argument("--model_dir", type=str, default="./ml/models/weights", help="Directory containing trained models")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--threshold", type=float, default=0.3, help="Classifier threshold for implementability")
    parser.add_argument("--num_heads", type=int, default=2, help="Number of attention heads (must match training)")
    parser.add_argument("--max_samples", type=int, default=None, help="Limit number of samples to evaluate")
    return parser.parse_args()

def main():
    """Main execution block for running inference on an evaluation dataset."""
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load dataset
    dataset = CutDataset(args.data_file)
    if args.max_samples is not None and args.max_samples < len(dataset):
        indices = list(range(args.max_samples))
        dataset = torch.utils.data.Subset(dataset, indices)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)

    # Load models
    encoder = FunctionalEncoder().to(device)
    encoder.load_state_dict(torch.load(os.path.join(args.model_dir, "encoder_pretrained.pt"), map_location=device))
    encoder.eval()

    classifier = ClassifierHead().to(device)
    classifier.load_state_dict(torch.load(os.path.join(args.model_dir, "classifier_head.pt"), map_location=device))
    classifier.eval()

    predictor = DelayPredictor(encoder, num_heads=args.num_heads).to(device)
    predictor.load_state_dict(torch.load(os.path.join(args.model_dir, f"delay_model_heads{args.num_heads}.pt"), map_location=device))
    predictor.eval()

    times_impl = []
    times_not_impl = []
    total_impl = 0
    total_not_impl = 0

    with torch.no_grad():
        for tt, feat, _, _, _ in loader:
            tt = tt.to(device)
            feat = feat.to(device)

            # Encoder + Classifier for all samples
            start = time.perf_counter()
            emb, _ = encoder(tt.long())
            logits = classifier(emb)
            probs = torch.sigmoid(logits)
            pred_cls = (probs > args.threshold).long()
            end_classifier = time.perf_counter()
            classifier_time = (end_classifier - start) / tt.size(0)

            # For implementable ones, run delay predictor
            impl_mask = pred_cls == 1
            if impl_mask.any():
                # We need to run predictor only on those samples
                # To be accurate, we time the predictor separately
                tt_impl = tt[impl_mask]
                feat_impl = feat[impl_mask]
                start_pred = time.perf_counter()
                _ = predictor(tt_impl, feat_impl)
                end_pred = time.perf_counter()
                pred_time = (end_pred - start_pred) / tt_impl.size(0) if tt_impl.size(0) > 0 else 0
                # For each implementable sample, total time = classifier_time + pred_time
                # But we must be careful: classifier_time is average for all samples in batch,
                # and pred_time only for impl ones. We'll approximate:
                for _ in range(impl_mask.sum().item()):
                    times_impl.append(classifier_time + pred_time)
                total_impl += impl_mask.sum().item()
            # Non-implementable: only classifier_time
            not_impl_mask = pred_cls == 0
            if not_impl_mask.any():
                for _ in range(not_impl_mask.sum().item()):
                    times_not_impl.append(classifier_time)
                total_not_impl += not_impl_mask.sum().item()

    print(f"Total samples evaluated: {total_impl + total_not_impl}")
    print(f"Implementable predicted: {total_impl} ({100*total_impl/(total_impl+total_not_impl):.1f}%)")
    print(f"Non-implementable predicted: {total_not_impl}")
    if times_impl:
        print(f"Avg time (implementable): {np.mean(times_impl)*1e6:.2f} us")
    if times_not_impl:
        print(f"Avg time (non-implementable): {np.mean(times_not_impl)*1e6:.2f} us")

if __name__ == "__main__":
    main()