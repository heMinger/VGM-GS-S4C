#!/usr/bin/env python3
"""
Generate placeholder pseudo semantic labels for testing training pipeline.

This is a TEMPORARY solution when network access to HuggingFace is unavailable.
It creates simple heuristic-based labels:
- Top 40% of image: sky (trainId=10)
- Bottom 60%: road (trainId=0) 
- Everything else: building (trainId=2)

These labels are NOT accurate but allow testing the training pipeline.
Replace with proper Mask2Former labels when network is available.

Usage:
    python scripts/generate_placeholder_pseudo_labels.py \
        --input_dir /home/lmh/sscbench-mini-500/data_2d_raw/2013_05_28_drive_0009_sync/image_00/data_rect \
        --output_dir /home/lmh/sscbench-mini-500/pseudo_labels/2013_05_28_drive_0009_sync/image_00
"""

import argparse
import os
from pathlib import Path
import numpy as np
from PIL import Image
from tqdm import tqdm


# Cityscapes trainId mapping (for reference)
CITYSCAPES_TRAIN_ID = {
    'road': 0,
    'sidewalk': 1,
    'building': 2,
    'wall': 3,
    'fence': 4,
    'pole': 5,
    'traffic_light': 6,
    'traffic_sign': 7,
    'vegetation': 8,
    'terrain': 9,
    'sky': 10,
    'person': 11,
    'rider': 12,
    'car': 13,
    'truck': 14,
    'bus': 15,
    'train': 16,
    'motorcycle': 17,
    'bicycle': 18,
    'ignore': 255,
}


def generate_placeholder_segmentation(image: np.ndarray) -> np.ndarray:
    """
    Generate a simple heuristic-based segmentation.
    
    Args:
        image: np.ndarray (H, W, 3) RGB image
        
    Returns:
        seg_map: np.ndarray (H, W) with Cityscapes trainId values
    """
    H, W = image.shape[:2]
    seg_map = np.full((H, W), CITYSCAPES_TRAIN_ID['building'], dtype=np.uint8)
    
    # Top portion: sky
    sky_line = int(H * 0.4)
    seg_map[:sky_line, :] = CITYSCAPES_TRAIN_ID['sky']
    
    # Bottom portion: road
    road_line = int(H * 0.7)
    seg_map[road_line:, :] = CITYSCAPES_TRAIN_ID['road']
    
    # Middle portion: mix of vegetation and building based on color
    mid_region = image[sky_line:road_line]
    
    # Simple heuristic: green-ish pixels are vegetation
    green_mask = (mid_region[:, :, 1] > mid_region[:, :, 0]) & \
                 (mid_region[:, :, 1] > mid_region[:, :, 2])
    
    mid_seg = seg_map[sky_line:road_line]
    mid_seg[green_mask] = CITYSCAPES_TRAIN_ID['vegetation']
    seg_map[sky_line:road_line] = mid_seg
    
    return seg_map


def main():
    parser = argparse.ArgumentParser(description="Generate placeholder pseudo semantic labels")
    parser.add_argument("--input_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--target_size", type=int, nargs=2, default=None,
                        help="Target size (H W). Default: 192 640 (S4C convention)")
    parser.add_argument("--subfolder", type=str, default="data_192x640",
                        help="Subfolder name for output")
    parser.add_argument("--max_images", type=int, default=None)
    
    args = parser.parse_args()
    
    # Default to S4C resolution
    target_size = tuple(args.target_size) if args.target_size else (192, 640)
    
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir) / args.subfolder
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Get image list
    image_files = sorted(input_dir.glob("*.png"))
    if not image_files:
        image_files = sorted(input_dir.glob("*.jpg"))
    
    if args.max_images:
        image_files = image_files[:args.max_images]
    
    print(f"Found {len(image_files)} images")
    print(f"Output: {output_dir}")
    print(f"Target size: {target_size}")
    print(f"⚠️  WARNING: Using placeholder labels (heuristic-based, NOT accurate)")
    
    for img_path in tqdm(image_files, desc="Generating"):
        try:
            # Load image
            image = np.array(Image.open(img_path).convert("RGB"))
            
            # Generate placeholder segmentation
            seg_map = generate_placeholder_segmentation(image)
            
            # Resize to target size
            seg_pil = Image.fromarray(seg_map)
            seg_pil = seg_pil.resize((target_size[1], target_size[0]), Image.NEAREST)
            
            # Save
            out_path = output_dir / img_path.name
            seg_pil.save(out_path)
            
        except Exception as e:
            print(f"Error processing {img_path}: {e}")
    
    print(f"✓ Generated {len(image_files)} placeholder pseudo labels")
    print(f"⚠️  Remember to replace with proper Mask2Former labels when network is available!")


if __name__ == "__main__":
    main()

