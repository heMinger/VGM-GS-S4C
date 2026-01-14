#!/usr/bin/env python3
from __future__ import annotations

import numpy as np

from ssc_gs.bootstrap import bootstrap_workspace

bootstrap_workspace()

from s4c.datasets.kitti_360.kitti_360_dataset import Kitti360Dataset


def main() -> None:
    ds = Kitti360Dataset(
        data_path="/home/lmh/KITTI-mini",
        pose_path="/home/lmh/KITTI-mini/poses",
        split_path=None,
        target_image_size=(192, 640),
        return_stereo=False,
        return_depth=False,
        return_fisheye=False,
        return_segmentation=False,
        frame_count=1,
        dilation=1,
        is_preprocessed=False,
    )

    cal = ds._calibs
    T_cam_to_pose = np.array(cal["T_cam_to_pose"]["00"], dtype=np.float64)
    T_velo_to_cam = np.array(cal["T_velo_to_cam"]["00"], dtype=np.float64)
    T_velo_to_pose = np.array(cal["T_velo_to_pose"], dtype=np.float64)

    # ===== CHECK 1: calibration chain consistency =====
    # By construction in kitti_360_dataset.py:
    #   T_velo_to_pose == T_cam_to_pose["00"] @ T_velo_to_cam["00"]
    A = T_cam_to_pose @ T_velo_to_cam
    D = T_velo_to_pose - A
    print("[CHECK1] T_velo_to_pose ?= T_cam_to_pose @ T_velo_to_cam")
    print(f"  fro_norm={float(np.linalg.norm(D)):.6e} max_abs={float(np.max(np.abs(D))):.6e}")

    # ===== CHECK 2: rotation matrices are valid =====
    for name, M in (("cam_to_pose", T_cam_to_pose), ("velo_to_cam", T_velo_to_cam), ("velo_to_pose", T_velo_to_pose)):
        R = M[:3, :3]
        ortho_err = float(np.linalg.norm(R.T @ R - np.eye(3)))
        det = float(np.linalg.det(R))
        print(f"[CHECK2] {name}: ortho_err={ortho_err:.6e} det={det:.6f}")

    # ===== CHECK 3: pose chain (poses.txt is pose->world in this code) =====
    seq, idx, _is_right = ds._datapoints[0]
    pose_to_world = np.array(ds._poses[seq][idx], dtype=np.float64)

    cam_to_world = pose_to_world @ T_cam_to_pose
    D2 = cam_to_world - (pose_to_world @ T_cam_to_pose)
    print("[CHECK3] cam_to_world == pose_to_world @ T_cam_to_pose (tautology sanity)")
    print(f"  fro_norm={float(np.linalg.norm(D2)):.6e} max_abs={float(np.max(np.abs(D2))):.6e}")

    # ===== CHECK 4: velodyne basis directions under pose =====
    velo_to_world = pose_to_world @ T_velo_to_pose
    p0 = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    pw0 = (velo_to_world @ p0)[:3]

    pz = np.array([0.0, 0.0, 1.0, 1.0], dtype=np.float64)
    pwz = (velo_to_world @ pz)[:3] - pw0

    print("[CHECK4] velodyne +Z (up) mapped into world")
    print(f"  vec={pwz} norm={float(np.linalg.norm(pwz)):.6f} dot_world_Z={float(pwz[2]):.6f}")


if __name__ == "__main__":
    main()

