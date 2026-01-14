from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, List, Optional

import numpy as np
import torch

from ssc_gs.bootstrap import bootstrap_workspace

bootstrap_workspace()

from ssc_gs.models.gaussians import sample_points_uniform
from ssc_gs.utils.camera import kitti360_normK_to_pixelK


@dataclass
class MapAnythingInitConfig:
    hf_model_name: str = "facebook/map-anything-apache"
    cache_dir: str = "mapanything_cache"
    max_points: int = 38_400  # GaussianFormer uses 38400 for KITTI-360
    use_amp: bool = True
    amp_dtype: str = "bf16"
    local_files_only: bool = False
    # Velodyne bounds for SSCBench/KITTI-360 SSC grid (0.2m, 256x256x32):
    # x in [0, 51.2), y in [-25.6, 25.6), z in [-2.0, 4.4)
    # We use these bounds to preferentially sample MapAnything points that fall into
    # the evaluation volume, avoiding wasting most samples on sky/ground/out-of-range points.
    ssc_voxel_origin_xyz: tuple[float, float, float] = (0.0, -25.6, -2.0)
    ssc_voxel_dims_xyz: tuple[int, int, int] = (256, 256, 32)
    ssc_voxel_size: float = 0.2
    # Height prior when sampling points in velodyne SSC grid.
    # Most SSC occupancy in KITTI-360 is concentrated near the ground plane.
    # We therefore prioritize sampling points with z <= ssc_height_prior_z_max,
    # and fill the rest from higher-z points within the grid.
    ssc_height_prior_z_max: float = 1.0
    ssc_height_prior_low_ratio: float = 0.85


class MapAnythingInitializer:
    def __init__(self, cfg: MapAnythingInitConfig, device: torch.device):
        self.cfg = cfg
        self.device = device
        self._model: Optional[Any] = None

    def _lazy_load_model(self) -> Any:
        if self._model is None:
            try:
                from mapanything.models import MapAnything  # pyright: ignore[reportMissingImports]
            except ModuleNotFoundError as e:
                raise RuntimeError(
                    "MapAnything dependencies are not available (import failed). "
                    "Either install MapAnything's requirements (including its 'uniception' dependency), "
                    "or run this script in offline mode with precomputed caches (no --use_online_mapanything)."
                ) from e

            # Avoid surprising network access when running on offline machines.
            self._model = MapAnything.from_pretrained(
                # self.cfg.hf_model_name,
                "/home/lmh/VGM-GS-S4C/map-anything/ckpt/map-anything",
		local_files_only=bool(self.cfg.local_files_only),
            ).to(self.device)
        return self._model

    def cache_path(self, sample_index: int) -> Path:
        return Path(self.cfg.cache_dir) / f"{sample_index:08d}.npz"

    def load_cached_points(
        self, 
        sample_index: int, 
        *, 
        world_to_velo: Optional[torch.Tensor] = None,
    ) -> Optional[torch.Tensor]:
        """Load cached points from disk, converting legacy caches if needed.
        
        Args:
            sample_index: Sample index for cache file naming.
            world_to_velo: (4,4) transform to convert legacy world coordinates to velodyne.
                           Required for legacy caches with "points_world" key.
                           Also used to determine target device for new format caches.
        
        Returns:
            points_velo: (N,3) in velodyne coordinates, or None if cache doesn't exist.
                        Tensor is on the same device as world_to_velo (if provided) or self.device.
        """
        p = self.cache_path(sample_index)
        if not p.exists():
            return None
        data = np.load(p)
        
        # Determine target device
        target_device = self.device
        if world_to_velo is not None:
            target_device = world_to_velo.device
        
        # Prefer new velodyne-native format
        if "points_velo" in data:
            pts = torch.from_numpy(data["points_velo"]).float().to(target_device)
            return pts

        # Legacy format: points_world - need conversion
        if "points_world" in data:
            pts_world = torch.from_numpy(data["points_world"]).float()
            if world_to_velo is not None:
                # Convert to velodyne coordinates
                # Ensure both tensors are on the same device
                device = world_to_velo.device
                pts_world = pts_world.to(device)
                w2v = world_to_velo.to(dtype=pts_world.dtype)
                ones = torch.ones((pts_world.shape[0], 1), device=device, dtype=pts_world.dtype)
                pts_h = torch.cat([pts_world, ones], dim=1)
                pts_velo = (w2v @ pts_h.t()).t()[:, :3]
                return pts_velo
            else:
                # Return as-is (caller must handle conversion)
                print(f"[WARN] Loading legacy cache {p} without world_to_velo transform")
                return pts_world
        
        return None

    def save_cached_points(self, sample_index: int, points_velo: torch.Tensor) -> None:
        """Save cached points in velodyne coordinates."""
        p = self.cache_path(sample_index)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(p, points_velo=points_velo.detach().cpu().numpy().astype(np.float32))

    @torch.no_grad()
    def infer_points_from_window(
        self,
        *,
        images_m11_chw: List[torch.Tensor],
        images_raw_01_chw: Optional[List[torch.Tensor]] = None,
        K_norm_list: List[torch.Tensor],
        camtoworld_list: List[torch.Tensor],
        world_to_velo: Optional[torch.Tensor] = None,
        image_paths: Optional[List[str]] = None,
        sample_index: int,
        force_recompute: bool = False,
        cached_only: bool = False,
    ) -> torch.Tensor:
        """Run MapAnything inference and return a merged point set in VELODYNE frame.

        Args:
            images_m11_chw: list of (3,H,W) in [-1,1] (resized)
            images_raw_01_chw: list of (3,H_raw,W_raw) in [0,1] (no resize)
            K_norm_list: list of (3,3) normalized intrinsics from S4C
            camtoworld_list: list of (4,4)
            world_to_velo: (4,4) transform from world to velodyne coordinates.
                           If None, points are returned in world coordinates (legacy).
            sample_index: used for cache naming

        Returns:
            points_velo: (N,3) in velodyne coordinates (if world_to_velo provided)
            points_world: (N,3) in world coordinates (if world_to_velo is None, legacy mode)
        """
        if not force_recompute:
            cached = self.load_cached_points(sample_index, world_to_velo=world_to_velo)
            if cached is not None:
                # Ensure tensor is on the correct device
                if cached.device != self.device:
                    cached = cached.to(self.device)
                return cached

        if bool(cached_only):
            raise RuntimeError(
                f"MapAnything cached-only mode: missing cache for sample_index={sample_index}. "
                f"Expected file: {self.cache_path(sample_index)}. "
                "Either precompute caches, disable MapAnything init, or allow online model loading."
            )

        try:
            from mapanything.utils.image import load_images, preprocess_inputs  # pyright: ignore[reportMissingImports]
        except ModuleNotFoundError as e:
            raise RuntimeError(
                "MapAnything utilities could not be imported. "
                "Install MapAnything dependencies or use cached initialization points."
            ) from e

        model = self._lazy_load_model()

        # Always keep external poses for cam->world mapping of predicted camera-frame points.
        c2w_list: list[torch.Tensor] = list(camtoworld_list)

        # Prefer raw image files when available.
        # SSCBench/S4C frequently resizes to (192,640) with aspect distortion.
        # MapAnything is sensitive to that and can collapse to near-field-only depth/points.
        if image_paths is not None and len(image_paths) > 0:
            processed = load_images(list(image_paths))
        elif images_raw_01_chw is not None:
            # Use raw tensors (no resize, [0, 1]) provided by dataset
            input_views = []
            for img_01, K_norm, c2w in zip(images_raw_01_chw, K_norm_list, camtoworld_list):
                # img_01 is (3, H, W) in [0, 1]
                # Convert to HWC [0, 255] uint8
                img_hwc = (img_01.permute(1, 2, 0).clamp(0, 1) * 255.0).to(torch.uint8)

                H, W = img_01.shape[1], img_01.shape[2]
                K_px = kitti360_normK_to_pixelK(K_norm.float(), width=W, height=H)

                input_views.append(
                    {
                        "img": img_hwc.cpu().numpy(),
                        "intrinsics": K_px.cpu().numpy(),
                        "camera_poses": c2w.cpu().numpy(),
                        "is_metric_scale": True,
                    }
                )
            
            # Use fixed_size to avoid resizing to 518x...
            H_raw, W_raw = images_raw_01_chw[0].shape[1], images_raw_01_chw[0].shape[2]
            processed = preprocess_inputs(
                input_views, 
                verbose=False,
                resize_mode="fixed_size",
                size=(W_raw, H_raw)
            )
        else:
            input_views = []
            for img_m11, K_norm, c2w in zip(images_m11_chw, K_norm_list, camtoworld_list):
                # convert to HWC in [0,255] uint8
                img_01 = (img_m11.float() + 1.0) * 0.5
                img_hwc = (img_01.permute(1, 2, 0).clamp(0, 1) * 255.0).to(torch.uint8)

                H, W = img_m11.shape[1], img_m11.shape[2]
                K_px = kitti360_normK_to_pixelK(K_norm.float(), width=W, height=H)

                input_views.append(
                    {
                        "img": img_hwc.cpu().numpy(),
                        "intrinsics": K_px.cpu().numpy(),
                        "camera_poses": c2w.cpu().numpy(),
                        "is_metric_scale": True,
                    }
                )

            processed = preprocess_inputs(input_views, verbose=False)
        outputs = model.infer(
            processed,
            memory_efficient_inference=True,
            ignore_calibration_inputs=False,
            ignore_pose_inputs=True,
            ignore_depth_inputs=False,
            ignore_depth_scale_inputs=False,
            ignore_pose_scale_inputs=False,
            use_amp=self.cfg.use_amp,
            amp_dtype=self.cfg.amp_dtype,
            apply_mask=True,
            mask_edges=True,
        )

        # Helper: two-stage sampling to prioritize points inside the SSC grid.
        def _sample_with_grid_priority(
            *,
            pts_any_hw3: torch.Tensor,
            mask_hw: torch.Tensor,
            inside_hw: torch.Tensor,
            max_points: int,
            z_hw: torch.Tensor | None = None,
        ) -> torch.Tensor:
            """Sample up to max_points from pts_any_hw3 prioritizing inside_hw pixels."""
            base_mask = (mask_hw & inside_hw)
            if base_mask.any():
                # If z is provided, apply a simple height prior: sample most points from low-z band.
                if z_hw is not None:
                    z_max = float(self.cfg.ssc_height_prior_z_max)
                    low_ratio = float(self.cfg.ssc_height_prior_low_ratio)
                    low_ratio = max(0.0, min(1.0, low_ratio))
                    k_low = int(round(max_points * low_ratio))

                    low_mask = base_mask & (z_hw <= z_max)
                    high_mask = base_mask & (~(z_hw <= z_max))

                    pts_parts = []
                    idx_taken = None

                    if low_mask.any() and k_low > 0:
                        pts_low, idx_low = sample_points_uniform(pts_any_hw3, low_mask, min(k_low, max_points))
                        pts_parts.append(pts_low)
                        idx_taken = idx_low
                    else:
                        idx_taken = torch.empty((0, 2), device=pts_any_hw3.device, dtype=torch.int64)

                    remaining = int(max_points - sum(int(t.shape[0]) for t in pts_parts))
                    if remaining > 0 and high_mask.any():
                        # Avoid reusing sampled pixels
                        hm = high_mask.clone()
                        if idx_taken.numel() > 0:
                            hm[idx_taken[:, 0], idx_taken[:, 1]] = False
                        if hm.any():
                            pts_hi, idx_hi = sample_points_uniform(pts_any_hw3, hm, remaining)
                            pts_parts.append(pts_hi)
                            idx_taken = torch.cat([idx_taken, idx_hi], dim=0) if idx_taken.numel() > 0 else idx_hi

                    pts_in = torch.cat(pts_parts, dim=0) if pts_parts else torch.empty((0, 3), device=pts_any_hw3.device, dtype=pts_any_hw3.dtype)
                    idx_in = idx_taken
                else:
                    pts_in, idx_in = sample_points_uniform(pts_any_hw3, base_mask, max_points)
            else:
                pts_in = torch.empty((0, 3), device=pts_any_hw3.device, dtype=pts_any_hw3.dtype)
                idx_in = torch.empty((0, 2), device=pts_any_hw3.device, dtype=torch.int64)

            remaining = int(max_points - int(pts_in.shape[0]))
            if remaining <= 0:
                return pts_in

            # Fallback sampling from any valid pixels not already selected.
            mask_rem = mask_hw.clone()
            if idx_in.numel() > 0:
                mask_rem[idx_in[:, 0], idx_in[:, 1]] = False
            if mask_rem.any():
                pts_out, _idx_out = sample_points_uniform(pts_any_hw3, mask_rem, remaining)
                return torch.cat([pts_in, pts_out], dim=0)

            return pts_in

        all_pts_world: list[torch.Tensor] = []
        all_pts_velo: list[torch.Tensor] = []
        for view_idx, pred in enumerate(outputs):
            if "metric_scaling_factor" in pred:
                print(f"[DEBUG] View {view_idx} metric_scaling_factor: {pred['metric_scaling_factor']}")
            
            # IMPORTANT: MapAnything runs its own preprocessing (resize/crop) and returns depths/points
            # in that internal pixel space along with matched intrinsics.
            # To avoid any resolution/intrinsics mismatch, we use MapAnything's pts3d_cam directly
            # and transform it to the *provided* world frame using the input camtoworld.
            pts_cam_hw3 = pred["pts3d_cam"][0].to(self.device)  # (H',W',3) in camera frame
            mask_hw = pred["mask"][0].squeeze(-1).to(self.device).bool()  # (H',W')

            c2w = c2w_list[view_idx].to(self.device, dtype=pts_cam_hw3.dtype)
            ones = torch.ones((*pts_cam_hw3.shape[:2], 1), device=self.device, dtype=pts_cam_hw3.dtype)
            pts_cam_h = torch.cat([pts_cam_hw3, ones], dim=-1)  # (H',W',4)
            pts_world_hw4 = pts_cam_h @ c2w.t()
            pts_world_hw3 = pts_world_hw4[..., :3]

            if world_to_velo is not None:
                # Compute velodyne pointmap to determine which pixels fall inside the SSC grid.
                w2v = world_to_velo.to(self.device, dtype=pts_world_hw3.dtype)
                ones_hw = torch.ones((*pts_world_hw3.shape[:2], 1), device=self.device, dtype=pts_world_hw3.dtype)
                pts_world_hw4 = torch.cat([pts_world_hw3, ones_hw], dim=-1)  # (H',W',4)
                pts_velo_hw3 = (pts_world_hw4 @ w2v.t())[..., :3]

                ox, oy, oz = map(float, self.cfg.ssc_voxel_origin_xyz)
                vx, vy, vz = map(int, self.cfg.ssc_voxel_dims_xyz)
                vs = float(self.cfg.ssc_voxel_size)
                mx = ox + vx * vs
                my = oy + vy * vs
                mz = oz + vz * vs
                inside_hw = (
                    (pts_velo_hw3[..., 0] >= ox)
                    & (pts_velo_hw3[..., 0] < mx)
                    & (pts_velo_hw3[..., 1] >= oy)
                    & (pts_velo_hw3[..., 1] < my)
                    & (pts_velo_hw3[..., 2] >= oz)
                    & (pts_velo_hw3[..., 2] < mz)
                )

                pts_velo = _sample_with_grid_priority(
                    pts_any_hw3=pts_velo_hw3,
                    mask_hw=mask_hw,
                    inside_hw=inside_hw,
                    max_points=int(self.cfg.max_points),
                    z_hw=pts_velo_hw3[..., 2],
                )
                all_pts_velo.append(pts_velo)
            else:
                # Legacy world-mode sampling (no grid filter available)
                pts_world, _ = sample_points_uniform(pts_world_hw3, mask_hw, int(self.cfg.max_points))
                all_pts_world.append(pts_world)

        if world_to_velo is not None:
            points_velo = torch.cat(all_pts_velo, dim=0)
            self.save_cached_points(sample_index, points_velo)
            return points_velo

        points_world = torch.cat(all_pts_world, dim=0)
        self.save_cached_points(sample_index, points_world)
        return points_world
