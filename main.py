import argparse
import os
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms
from model import OODDetector

def get_transform():
    # ViT-B/16 standard preprocessing
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

def run_detector(image_path, threshold=0.015):
    # Initialize implementation
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = OODDetector().to(device)
    model.eval()

    # Load and transform image
    if not os.path.exists(image_path):
        print(f"Error: Image path {image_path} does not exist.")
        return

    try:
        image = Image.open(image_path).convert('RGB')
    except Exception as e:
        print(f"Error loading image: {e}")
        return

    transform = get_transform()
    input_tensor = transform(image).unsqueeze(0).to(device)

    # Inference
    with torch.no_grad():
        features, reconstructed = model(input_tensor)
        
        # Calculate MSE: 1/N * sum((F_orig - F_recon)^2)
        mse_loss = nn.MSELoss()
        score = mse_loss(features, reconstructed).item()

    # Final Decision
    status = "ACCEPTED" if score < threshold else "REJECTED"
    
    print("-" * 30)
    print(f"Detection Results for image: {os.path.basename(image_path)}")
    print(f"Anomaly Score (MSE): {score:.6f}")
    print(f"OOD Decision: {status}")
    print("-" * 30)

    if status == "ACCEPTED":
        print("Result: Sample is within the normal distribution distribution.")
    else:
        print("Result: Sample detected as an out-of-distribution anomaly.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ViT-based OOD Detection Tool")
    parser.add_argument("-i", "--image", type=str, required=True, help="Path to the input image instance")
    parser.add_argument("-t", "--threshold", type=float, default=0.015, help="Anomaly score threshold (default: 0.015)")
    args = parser.parse_args()

    run_detector(args.image, args.threshold)
