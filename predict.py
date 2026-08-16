"""
predict.py — standalone inference for the Calibrated & Explainable Chest X-Ray Diagnosis model.

Loads best_model.pt (produced by the training notebook) and classifies one or more chest X-ray
images from the command line. This is what a reviewer or interviewer will run first to check the
project actually works outside the notebook.

Usage:
    python predict.py --image path/to/xray.png
    python predict.py --image path/to/xray.png --gradcam    # also saves a Grad-CAM overlay
    python predict.py --image dir/of/images/ --checkpoint best_model.pt

Requirements: torch, torchvision, pillow, grad-cam (only needed for --gradcam), numpy
"""

import argparse
import glob
import os

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import models, transforms

CLASSES = ["COVID", "Normal", "Lung_Opacity", "Viral Pneumonia"]
IMG_SIZE = 224

EVAL_TFMS = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def load_model(checkpoint_path, device):
    model = models.densenet121(weights=None)
    model.classifier = torch.nn.Linear(model.classifier.in_features, len(CLASSES))
    state_dict = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model


def predict_image(model, image_path, device, temperature=1.0):
    img = Image.open(image_path).convert("RGB")
    tensor = EVAL_TFMS(img).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(tensor)
        probs = F.softmax(logits / temperature, dim=1).cpu().numpy()[0]
    pred_idx = int(probs.argmax())
    return {
        "image": image_path,
        "predicted_class": CLASSES[pred_idx],
        "confidence": float(probs[pred_idx]),
        "all_probabilities": {c: float(p) for c, p in zip(CLASSES, probs)},
    }


def save_gradcam(model, image_path, device, out_path):
    from pytorch_grad_cam import GradCAM
    from pytorch_grad_cam.utils.image import show_cam_on_image
    import matplotlib.pyplot as plt

    target_layers = [model.features.denseblock4]
    cam = GradCAM(model=model, target_layers=target_layers)

    img = Image.open(image_path).convert("RGB")
    tensor = EVAL_TFMS(img).unsqueeze(0).to(device)
    grayscale_cam = cam(input_tensor=tensor)[0]

    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    img_np = tensor.squeeze(0).permute(1, 2, 0).cpu().numpy() * std + mean
    img_np = np.clip(img_np, 0, 1)

    visualization = show_cam_on_image(img_np, grayscale_cam, use_rgb=True)
    plt.imsave(out_path, visualization)
    print(f"  Grad-CAM saved to {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Chest X-ray inference")
    parser.add_argument("--image", required=True, help="Path to an image file or a directory of images")
    parser.add_argument("--checkpoint", default="best_model.pt", help="Path to the trained model weights")
    parser.add_argument("--temperature", type=float, default=1.0,
                         help="Calibration temperature learned during training (see results_summary.json)")
    parser.add_argument("--gradcam", action="store_true", help="Also save a Grad-CAM overlay per image")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    if not os.path.exists(args.checkpoint):
        raise FileNotFoundError(
            f"Checkpoint not found at '{args.checkpoint}'. Download best_model.pt from the training "
            f"notebook (Section 11) and place it in this directory, or pass --checkpoint <path>."
        )

    model = load_model(args.checkpoint, device)

    if os.path.isdir(args.image):
        image_paths = sorted(
            p for ext in ("*.png", "*.jpg", "*.jpeg")
            for p in glob.glob(os.path.join(args.image, ext))
        )
    else:
        image_paths = [args.image]

    if not image_paths:
        raise ValueError(f"No images found at '{args.image}'")

    for path in image_paths:
        result = predict_image(model, path, device, temperature=args.temperature)
        print(f"\n{path}")
        print(f"  Predicted: {result['predicted_class']}  (confidence: {result['confidence']:.3f})")
        for cls, prob in sorted(result["all_probabilities"].items(), key=lambda x: -x[1]):
            print(f"    {cls:16s} {prob:.3f}")
        if args.gradcam:
            out_path = os.path.splitext(path)[0] + "_gradcam.png"
            save_gradcam(model, path, device, out_path)


if __name__ == "__main__":
    main()
