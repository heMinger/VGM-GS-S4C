#!/usr/bin/env python3
"""
Generate pseudo semantic labels using Mask2Former (Cityscapes 19-class).

This script:
1. Loads Mask2Former from HuggingFace (Cityscapes semantic segmentation)
2. Processes KITTI-360 images
3. Saves pseudo labels as PNG (trainId format, matching S4C convention)
4. Optionally saves confidence maps

Usage:
    python scripts/generate_pseudo_labels.py \
        --input_dir /home/lmh/sscbench-mini-500/data_2d_raw/2013_05_28_drive_0009_sync/image_00/data_rect \
        --output_dir /home/lmh/sscbench-mini-500/pseudo_labels/2013_05_28_drive_0009_sync/image_00 \
        --save_confidence
"""

import argparse
import os
from pathlib import Path
from typing import Optional
import numpy as np
from PIL import Image
from tqdm import tqdm
import torch


def get_model_and_processor(model_name: str = "facebook/mask2former-swin-base-cityscapes-semantic"):
    """Load Mask2Former model and processor from HuggingFace."""
    try:
        from transformers import Mask2FormerForUniversalSegmentation, Mask2FormerImageProcessor
    except ImportError:
        raise RuntimeError(
            "transformers library not found. Install with:\n"
            "pip install transformers"
        )
    
    print(f"Loading model: {model_name}")
    processor = Mask2FormerImageProcessor.from_pretrained(model_name)
    model = Mask2FormerForUniversalSegmentation.from_pretrained(model_name)
    
    return model, processor


def process_image(
    image_path: Path,
    model,
    processor,
    device: torch.device,
    target_size: Optional[tuple] = None,
) -> tuple:
    """
    Process a single image and return semantic segmentation.
    
    Returns:
        seg_map: np.ndarray (H, W) with Cityscapes trainId values
        confidence: np.ndarray (H, W) with per-pixel confidence [0, 1]
    """
    # Load image
    image = Image.open(image_path).convert("RGB")
    original_size = image.size  # (W, H)
    
    # Preprocess
    inputs = processor(images=image, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}
    
    # Inference
    with torch.no_grad():
        outputs = model(**inputs)
    
    # Post-process to get semantic segmentation
    # Mask2Former returns class_queries_logits and masks_queries_logits
    # We use post_process_semantic_segmentation which gives us the final segmentation
    result = processor.post_process_semantic_segmentation(
        outputs, 
        target_sizes=[original_size[::-1]]  # (H, W)
    )[0]
    
    seg_map = result.cpu().numpy().astype(np.uint8)
    
    # Compute confidence from logits
    # Get per-pixel logits by computing weighted sum of mask logits
    masks_logits = outputs.masks_queries_logits[0]  # (num_queries, H', W')
    class_logits = outputs.class_queries_logits[0]  # (num_queries, num_classes+1)
    
    # Softmax over classes
    class_probs = torch.softmax(class_logits, dim=-1)  # (num_queries, num_classes+1)
    
    # Sigmoid over masks (each query predicts binary mask)
    mask_probs = torch.sigmoid(masks_logits)  # (num_queries, H', W')
    
    # Resize masks to original size
    mask_probs = torch.nn.functional.interpolate(
        mask_probs.unsqueeze(0),
        size=original_size[::-1],  # (H, W)
        mode="bilinear",
        align_corners=False
    )[0]  # (num_queries, H, W)
    
    # Compute per-pixel class probabilities
    # For each pixel, sum over queries: p(class|pixel) = sum_q p(class|q) * p(pixel in mask q)
    num_classes = class_probs.shape[-1] - 1  # exclude "no object" class
    
    # Exclude "no object" class for semantic segmentation
    semantic_class_probs = class_probs[:, :-1]  # (num_queries, num_classes)
    
    # Weighted combination: (num_queries, H, W) x (num_queries, num_classes) -> (num_classes, H, W)
    # Use einsum for efficiency
    pixel_class_probs = torch.einsum('qhw,qc->chw', mask_probs, semantic_class_probs)
    
    # Normalize
    pixel_class_probs = pixel_class_probs / (pixel_class_probs.sum(dim=0, keepdim=True) + 1e-6)
    
    # Get confidence as max probability
    confidence = pixel_class_probs.max(dim=0)[0].cpu().numpy().astype(np.float32)
    
    # Optionally resize to target size
    if target_size is not None:
        from PIL import Image as PILImage
        seg_pil = PILImage.fromarray(seg_map)
        seg_pil = seg_pil.resize((target_size[1], target_size[0]), PILImage.NEAREST)
        seg_map = np.array(seg_pil)
        
        conf_pil = PILImage.fromarray((confidence * 255).astype(np.uint8))
        conf_pil = conf_pil.resize((target_size[1], target_size[0]), PILImage.BILINEAR)
        confidence = np.array(conf_pil).astype(np.float32) / 255.0
    
    return seg_map, confidence


def main():
    parser = argparse.ArgumentParser(description="Generate pseudo semantic labels using Mask2Former")
    parser.add_argument("--input_dir", type=str, required=True, help="Directory containing input images")
    parser.add_argument("--output_dir", type=str, required=True, help="Directory to save pseudo labels")
    parser.add_argument("--model_name", type=str, 
                        default="facebook/mask2former-swin-base-cityscapes-semantic",
                        help="HuggingFace model name")
    parser.add_argument("--target_size", type=int, nargs=2, default=None,
                        help="Target size (H W) for output. None = original resolution")
    parser.add_argument("--save_confidence", action="store_true",
                        help="Save per-pixel confidence maps")
    parser.add_argument("--device", type=str, default="cuda",
                        help="Device to use (cuda/cpu)")
    parser.add_argument("--subfolder", type=str, default="data_rect",
                        help="Subfolder name for output (e.g., data_192x640 or data_rect)")
    parser.add_argument("--max_images", type=int, default=None,
                        help="Maximum number of images to process (for testing)")
    
    args = parser.parse_args()
    
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load model
    model, processor = get_model_and_processor(args.model_name)
    model = model.to(device)
    model.eval()
    
    # Create output directories
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir) / args.subfolder
    output_dir.mkdir(parents=True, exist_ok=True)
    
    if args.save_confidence:
        conf_dir = Path(args.output_dir) / f"{args.subfolder}_confidence"
        conf_dir.mkdir(parents=True, exist_ok=True)
    
    # Get image list
    image_files = sorted(input_dir.glob("*.png"))
    if not image_files:
        image_files = sorted(input_dir.glob("*.jpg"))
    
    if args.max_images:
        image_files = image_files[:args.max_images]
    
    print(f"Found {len(image_files)} images in {input_dir}")
    print(f"Output directory: {output_dir}")
    
    # Process images
    for img_path in tqdm(image_files, desc="Processing"):
        try:
            seg_map, confidence = process_image(
                img_path, model, processor, device,
                target_size=tuple(args.target_size) if args.target_size else None
            )
            
            # Save segmentation as PNG (uint8, trainId values)
            out_path = output_dir / img_path.name
            Image.fromarray(seg_map).save(out_path)
            
            # Save confidence as NPY
            if args.save_confidence:
                conf_path = conf_dir / (img_path.stem + ".npy")
                np.save(conf_path, confidence)
                
        except Exception as e:
            print(f"Error processing {img_path}: {e}")
            continue
    
    print(f"Done! Saved {len(image_files)} pseudo labels to {output_dir}")
    if args.save_confidence:
        print(f"Confidence maps saved to {conf_dir}")


if __name__ == "__main__":
    main()

