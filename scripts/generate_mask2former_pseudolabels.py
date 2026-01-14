#!/usr/bin/env python3
"""
Generate pseudo semantic labels using local Mask2Former (Cityscapes 19-class).

This script:
1. Loads Mask2Former from local repository using detectron2 interface
2. Uses Swin-L backbone with Cityscapes semantic segmentation config
3. Processes KITTI-360 images at native resolution
4. Saves pseudo labels as PNG (trainId 0-18, 255 for low-confidence ignore)
5. Confidence threshold: pixels with max class score < threshold are set to 255 (ignore)

Usage:
    python scripts/generate_mask2former_pseudolabels.py \
        --mask2former_root /home/lmh/Mask2Former \
        --checkpoint /home/lmh/Mask2Former/ckpt/Swin-L.pkl \
        --kitti360_root /home/lmh/KITTI-mini/data_2d_raw \
        --output_root /home/lmh/KITTI-mini/mask2former_cityscapes_swinl \
        --confidence_threshold 0.8
"""

import argparse
import sys
from pathlib import Path
from typing import List, Optional
import numpy as np
import cv2
from tqdm import tqdm
import torch

# Add Mask2Former to path
def setup_mask2former_path(mask2former_root: str):
    """Add Mask2Former to Python path."""
    mask2former_root = Path(mask2former_root).resolve()
    if not mask2former_root.exists():
        raise RuntimeError(f"Mask2Former root not found: {mask2former_root}")
    sys.path.insert(0, str(mask2former_root))


def load_model(config_file: str, checkpoint: str, device: str = "cuda"):
    """Load Mask2Former model from config and checkpoint."""
    from detectron2.config import get_cfg
    from detectron2.projects.deeplab import add_deeplab_config
    from mask2former import add_maskformer2_config
    from detectron2.modeling import build_model
    from detectron2.checkpoint import DetectionCheckpointer
    
    cfg = get_cfg()
    add_deeplab_config(cfg)
    add_maskformer2_config(cfg)
    cfg.merge_from_file(config_file)
    cfg.MODEL.WEIGHTS = checkpoint
    cfg.MODEL.DEVICE = device
    cfg.MODEL.MASK_FORMER.TEST.SEMANTIC_ON = True
    cfg.MODEL.MASK_FORMER.TEST.INSTANCE_ON = False
    cfg.MODEL.MASK_FORMER.TEST.PANOPTIC_ON = False
    cfg.freeze()
    
    model = build_model(cfg)
    DetectionCheckpointer(model).load(cfg.MODEL.WEIGHTS)
    model.eval()
    
    # Get pixel normalization stats
    pixel_mean = torch.tensor(cfg.MODEL.PIXEL_MEAN).view(-1, 1, 1).to(device)
    pixel_std = torch.tensor(cfg.MODEL.PIXEL_STD).view(-1, 1, 1).to(device)
    
    return model, cfg, pixel_mean, pixel_std


def process_image(
    image_path: Path,
    model,
    pixel_mean: torch.Tensor,
    pixel_std: torch.Tensor,
    device: torch.device,
    confidence_threshold: float = 0.8,
) -> tuple:
    """
    Process a single image and return semantic segmentation.
    
    Args:
        image_path: Path to input image
        model: Mask2Former model
        pixel_mean: Pixel mean for normalization (3, 1, 1)
        pixel_std: Pixel std for normalization (3, 1, 1)
        device: Device to run inference on
        confidence_threshold: Pixels with max class prob < threshold are set to 255
        
    Returns:
        seg_map: np.ndarray (H, W) uint8 with Cityscapes trainId values (0-18, 255 for ignore)
        confidence: np.ndarray (H, W) float32 with per-pixel max class score
    """
    # Load image (BGR format from OpenCV)
    img_bgr = cv2.imread(str(image_path))
    if img_bgr is None:
        raise RuntimeError(f"Failed to load image: {image_path}")
    
    # Convert BGR to RGB and normalize
    img_rgb = img_bgr[:, :, ::-1].astype(np.float32)  # (H, W, 3)
    h, w = img_rgb.shape[:2]
    
    # Convert to tensor and normalize
    img_tensor = torch.from_numpy(img_rgb).permute(2, 0, 1).to(device)  # (3, H, W)
    img_tensor = (img_tensor - pixel_mean) / pixel_std
    
    # Run inference
    with torch.no_grad():
        # Wrap in batch format expected by detectron2
        inputs = [{"image": img_tensor, "height": h, "width": w}]
        outputs = model(inputs)[0]
    
    # Detectron2/Mask2Former returns per-class semantic scores in outputs["sem_seg"].
    # These scores are non-negative but NOT guaranteed to be logits (can be already probability-like
    # mask-aggregated scores and may not sum to 1 across classes). Applying softmax again will
    # artificially flatten confidences (~1/C) and can make thresholding discard everything.
    sem_scores = outputs["sem_seg"]  # (19, H, W) for Cityscapes

    # Use max class score as a confidence proxy and argmax as the label.
    max_scores, seg_map = torch.max(sem_scores, dim=0)  # (H, W) each
    
    # Apply confidence threshold: set low-confidence pixels to 255 (ignore)
    seg_map = seg_map.cpu().numpy().astype(np.uint8)
    confidence = max_scores.cpu().numpy().astype(np.float32)
    
    # Set pixels with confidence < threshold to 255 (ignore index)
    seg_map[confidence < confidence_threshold] = 255
    
    return seg_map, confidence


def process_sequence(
    sequence_dir: Path,
    output_dir: Path,
    model,
    pixel_mean: torch.Tensor,
    pixel_std: torch.Tensor,
    device: torch.device,
    cameras: List[str],
    confidence_threshold: float = 0.8,
    max_images: Optional[int] = None,
):
    """
    Process all images in a sequence directory.
    
    Args:
        sequence_dir: Path to sequence directory (e.g., 2013_05_28_drive_0000_sync)
        output_dir: Root output directory
        model: Mask2Former model
        pixel_mean: Pixel mean for normalization
        pixel_std: Pixel std for normalization
        device: Device to run inference on
        cameras: List of camera names to process (e.g., ["image_00"])
        confidence_threshold: Confidence threshold for ignore pixels
        max_images: Maximum number of images to process (for testing)
    """
    seq_name = sequence_dir.name
    
    for camera in cameras:
        input_dir = sequence_dir / camera / "data_rect"
        if not input_dir.exists():
            print(f"Warning: Input directory not found: {input_dir}, skipping...")
            continue
        
        # Create output directory maintaining structure
        output_seq_dir = output_dir / seq_name / camera / "data_rect"
        output_seq_dir.mkdir(parents=True, exist_ok=True)
        
        # Get image files
        image_files = sorted(input_dir.glob("*.png"))
        if not image_files:
            image_files = sorted(input_dir.glob("*.jpg"))
        
        if not image_files:
            print(f"Warning: No images found in {input_dir}, skipping...")
            continue
        
        if max_images:
            image_files = image_files[:max_images]
        
        print(f"Processing {len(image_files)} images from {seq_name}/{camera}...")
        
        # Process images
        for img_path in tqdm(image_files, desc=f"{seq_name}/{camera}", leave=False):
            try:
                seg_map, confidence = process_image(
                    img_path,
                    model,
                    pixel_mean,
                    pixel_std,
                    device,
                    confidence_threshold,
                )
                
                # Save segmentation as PNG (uint8, trainId values 0-18, 255 for ignore)
                output_path = output_seq_dir / img_path.name
                cv2.imwrite(str(output_path), seg_map)
                
            except Exception as e:
                print(f"Error processing {img_path}: {e}")
                continue


def main():
    parser = argparse.ArgumentParser(
        description="Generate pseudo semantic labels using local Mask2Former"
    )
    parser.add_argument(
        "--mask2former_root",
        type=str,
        default="/home/lmh/Mask2Former",
        help="Root directory of Mask2Former repository",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="/home/lmh/Mask2Former/ckpt/Swin-L.pkl",
        help="Path to model checkpoint (Swin-L.pkl)",
    )
    parser.add_argument(
        "--config_file",
        type=str,
        default=None,
        help="Path to config file. If not provided, uses Swin-L Cityscapes config",
    )
    parser.add_argument(
        "--kitti360_root",
        type=str,
        default="/home/lmh/KITTI-mini/data_2d_raw",
        help="Root directory of KITTI-360 data_2d_raw",
    )
    parser.add_argument(
        "--output_root",
        type=str,
        default="/home/lmh/KITTI-mini/mask2former_cityscapes_swinl",
        help="Root directory to save pseudo labels",
    )
    parser.add_argument(
        "--sequences",
        type=str,
        nargs="+",
        default=None,
        help="List of sequence names to process (e.g., 2013_05_28_drive_0000_sync). "
        "If not provided, processes all sequences found.",
    )
    parser.add_argument(
        "--cameras",
        type=str,
        nargs="+",
        default=["image_00"],
        help="List of camera names to process (default: image_00)",
    )
    parser.add_argument(
        "--confidence_threshold",
        type=float,
        default=0.8,
        help="Confidence threshold for ignore pixels (default: 0.8). "
        "Pixels with max class probability < threshold are set to 255.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Device to use (cuda/cpu)",
    )
    parser.add_argument(
        "--max_images",
        type=int,
        default=None,
        help="Maximum number of images to process per camera (for testing)",
    )
    
    args = parser.parse_args()
    
    # Setup Mask2Former path
    setup_mask2former_path(args.mask2former_root)
    
    # Determine config file
    if args.config_file is None:
        config_file = Path(args.mask2former_root) / "configs" / "cityscapes" / "semantic-segmentation" / "swin" / "maskformer2_swin_large_IN21k_384_bs16_90k.yaml"
    else:
        config_file = Path(args.config_file)
    
    if not config_file.exists():
        raise RuntimeError(f"Config file not found: {config_file}")
    
    if not Path(args.checkpoint).exists():
        raise RuntimeError(f"Checkpoint not found: {args.checkpoint}")
    
    # Setup device
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load model
    print(f"Loading model from {args.checkpoint}...")
    print(f"Using config: {config_file}")
    model, cfg, pixel_mean, pixel_std = load_model(
        str(config_file), args.checkpoint, str(device)
    )
    model = model.to(device)
    print("Model loaded successfully!")
    
    # Setup paths
    kitti360_root = Path(args.kitti360_root)
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    
    # Get sequences to process
    if args.sequences:
        sequences = [kitti360_root / seq for seq in args.sequences]
    else:
        sequences = sorted([d for d in kitti360_root.iterdir() if d.is_dir()])
    
    if not sequences:
        raise RuntimeError(f"No sequences found in {kitti360_root}")
    
    print(f"Found {len(sequences)} sequence(s) to process")
    print(f"Output directory: {output_root}")
    print(f"Confidence threshold: {args.confidence_threshold}")
    print(f"Processing cameras: {args.cameras}")
    print("-" * 60)
    
    # Process each sequence
    for seq_dir in sequences:
        if not seq_dir.is_dir():
            continue
        
        process_sequence(
            seq_dir,
            output_root,
            model,
            pixel_mean,
            pixel_std,
            device,
            args.cameras,
            args.confidence_threshold,
            args.max_images,
        )
    
    print("-" * 60)
    print(f"Done! Pseudo labels saved to {output_root}")


if __name__ == "__main__":
    main()


