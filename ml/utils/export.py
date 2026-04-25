import os
import argparse
import torch 
from ml.models import ClassifierHead, DelayPredictor, FunctionalEncoder

def parse_args():
    """Parses command-line arguments for exporting models to TorchScript."""
    parser = argparse.ArgumentParser(description="Export PyTorch models to TorchScript format")
    parser.add_argument("--src_dir", type=str, default="./ml/models/weights",
                        help="Directory containing the pretrained PyTorch weights (.pt files)")
    parser.add_argument("--dst_dir", type=str, default="./abc/torchscripts",
                        help="Directory to save the TorchScript models")
    parser.add_argument("--classifier", type=str, default="classifier_head.pt",
                        help="Classifier weights filename")
    parser.add_argument("--encoder", type=str, default="encoder_pretrained.pt",
                        help="Encoder weights filename")
    parser.add_argument("--predictor", type=str, default="delay_model_heads2.pt",
                        help="Delay Predictor weights filename")
    return parser.parse_args()

def main():
    """Main execution block for converting models to TorchScript."""
    args = parse_args()
    
    # Ensure the destination directory exists
    os.makedirs(args.dst_dir, exist_ok=True)
    
    # Initialize models
    encoder = FunctionalEncoder()
    classifier = ClassifierHead()
    delay_predictor = DelayPredictor(encoder)
    
    # Paths to the pre-trained weights
    encoder_path = os.path.join(args.src_dir, args.encoder)
    classifier_path = os.path.join(args.src_dir, args.classifier)
    delay_path = os.path.join(args.src_dir, args.predictor)
    
    # Verify files exist before attempting to load
    required_files = [encoder_path, classifier_path, delay_path]
    missing_files = [p for p in required_files if not os.path.exists(p)]
    
    if missing_files:
        print(f"Error: Could not find required weight files: {missing_files}")
        print(f"Please ensure they exist in '{args.src_dir}'.")
        return

    # Load weights (using weights_only=True for security)
    encoder.load_state_dict(torch.load(encoder_path, map_location="cpu", weights_only=True))
    classifier.load_state_dict(torch.load(classifier_path, map_location="cpu", weights_only=True))
    delay_predictor.load_state_dict(torch.load(delay_path, map_location="cpu", weights_only=True))
    
    # Set models to evaluation mode (crucial for dropout/batchnorm and TorchScript)
    encoder.eval()
    classifier.eval()
    delay_predictor.eval()
    
    # Convert to TorchScript
    print("Converting models to TorchScript...")
    try:
        encoder_scripted = torch.jit.script(encoder)
        classifier_scripted = torch.jit.script(classifier)
        delay_scripted = torch.jit.script(delay_predictor)
    except Exception as e:
        print(f"Error during TorchScript conversion: {e}")
        return
    
    # Save TorchScript models
    os.makedirs(args.dst_dir, exist_ok=True)
    encoder_scripted.save(os.path.join(args.dst_dir, "encoder_scripted.pt"))
    classifier_scripted.save(os.path.join(args.dst_dir, "classifier_scripted.pt"))
    delay_scripted.save(os.path.join(args.dst_dir, "delay_predictor_scripted.pt"))
    
    print(f"Models converted successfully and saved in '{args.dst_dir}'.")

if __name__ == "__main__":
    main()
