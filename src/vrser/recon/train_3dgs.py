"""Step 2 (GPU): Lightweight Omni-Scan 3DGS reconstruction pipeline (gsplat + PyTorch, no external frameworks).

Supports single-arm or dual-arm (NERO + PiPER) captures processed by `vrser.recon.sam3_masks`:
  1. Tight full-res ROI cropping around the triangulated object bounding volume.
  2. Object-agnostic Visual Hull initialization (works for rigid cubes, blocks, cylinders, spheres).
  3. Omni-Scan training: Random background + Object Opacity Loss + bleed-free Gripper-Agnostic Loss.
  4. Bidirectional robust (Cauchy + Sobel edge) SO(3) handover alignment between Stage 1 and Stage 2.
  5. Exports: 12-view studio turntable, compact Viser `splats_web.npz`, standard `model_3dgs.ply`,
     and optional watertight 0.6mm TSDF mesh (`model_mesh.ply` + `model_mesh.glb`).

Usage:
    python -m vrser.recon.train_3dgs \
        --work-dir runs/<capture_id> \
        --out-dir runs/<capture_id>/omniscan_out \
        --export-mesh
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
import numpy as np

CV_TO_GL = np.diag([1.0, -1.0, -1.0, 1.0])


def _np_rodrigues(w: np.ndarray) -> np.ndarray:
    theta = float(np.linalg.norm(w))
    if theta < 1e-8:
        return np.eye(3, dtype=np.float64)
    k = w / theta
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]], dtype=np.float64)
    return np.eye(3) + math.sin(theta) * K + (1.0 - math.cos(theta)) * (K @ K)


def _look_at_w2c(eye: np.ndarray, target: np.ndarray, up=(0.0, 0.0, 1.0)) -> np.ndarray:
    z = target - eye
    z = z / np.linalg.norm(z)
    up_v = np.asarray(up, dtype=np.float64)
    if abs(np.dot(z, up_v)) > 0.98:
        up_v = np.array([0.0, 1.0, 0.0])
    x = np.cross(z, up_v)
    x = x / np.linalg.norm(x)
    y = np.cross(z, x)
    T_c2w = np.eye(4, dtype=np.float64)
    T_c2w[:3, :3] = np.stack([x, y, z], axis=1)
    T_c2w[:3, 3] = eye
    return np.linalg.inv(T_c2w)


def _project_sphere_bbox(c_world, r_m, T_w2c, K, H, W, pad_px=48):
    p_cam = T_w2c[:3, :3] @ c_world + T_w2c[:3, 3]
    z = max(float(p_cam[2]), r_m + 0.02)
    u = K[0, 0] * (p_cam[0] / z) + K[0, 2]
    v = K[1, 1] * (p_cam[1] / z) + K[1, 2]
    dist = float(np.linalg.norm(p_cam))
    rad_px = 0.5 * (K[0, 0] + K[1, 1]) * (r_m / math.sqrt(max(1e-6, dist * dist - r_m * r_m)))
    x0 = max(0, int(math.floor(u - rad_px - pad_px)))
    y0 = max(0, int(math.floor(v - rad_px - pad_px)))
    x1 = min(W, int(math.ceil(u + rad_px + pad_px)))
    y1 = min(H, int(math.ceil(v + rad_px + pad_px)))
    cw = max(64, ((x1 - x0 + 15) // 16) * 16)
    ch = max(64, ((y1 - y0 + 15) // 16) * 16)
    x1 = min(W, x0 + cw)
    x0 = max(0, x1 - cw)
    y1 = min(H, y0 + ch)
    y0 = max(0, y1 - ch)
    return x0, y0, x1, y1, (u, v), rad_px


def run_pipeline(args):
    import cv2
    import torch
    import torch.nn.functional as F
    import gsplat

    device = torch.device("cuda")
    t_total = time.time()

    # ---------------- Torch Helpers ----------------
    coords = torch.arange(11, dtype=torch.float32, device=device) - 5
    g = torch.exp(-(coords ** 2) / (2 * 1.5 ** 2))
    g = g / g.sum()
    ssim_win = (g[:, None] * g[None, :])[None, None, :, :].repeat(3, 1, 1, 1)
    sobel_x = torch.tensor([[[[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]]], device=device) / 4.0
    sobel_y = torch.tensor([[[[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]]]], device=device) / 4.0

    def rodrigues_batch(w):
        theta = torch.linalg.norm(w, dim=-1, keepdim=True)
        k = w / theta.clamp(min=1e-7)
        kx, ky, kz = k[..., 0], k[..., 1], k[..., 2]
        z = torch.zeros_like(kx)
        K_m = torch.stack(
            [torch.stack([z, -kz, ky], dim=-1), torch.stack([kz, z, -kx], dim=-1), torch.stack([-ky, kx, z], dim=-1)],
            dim=-2,
        )
        I = torch.eye(3, device=w.device, dtype=w.dtype).expand_as(K_m)
        small = (theta < 1e-5)[..., None]
        R = I + torch.sin(theta)[..., None] * K_m + (1.0 - torch.cos(theta)[..., None]) * (K_m @ K_m)
        return torch.where(small, I + K_m + 0.5 * (K_m @ K_m), R)

    def se3_from_rt(R, t):
        T = torch.eye(4, device=R.device, dtype=R.dtype)
        T[:3, :3] = R
        T[:3, 3] = t
        return T

    def ssim_map(img1, img2):
        mu1 = F.conv2d(img1, ssim_win, padding=5, groups=3)
        mu2 = F.conv2d(img2, ssim_win, padding=5, groups=3)
        mu1_sq, mu2_sq, mu1_mu2 = mu1 * mu1, mu2 * mu2, mu1 * mu2
        s1_sq = F.conv2d(img1 * img1, ssim_win, padding=5, groups=3) - mu1_sq
        s2_sq = F.conv2d(img2 * img2, ssim_win, padding=5, groups=3) - mu2_sq
        s12 = F.conv2d(img1 * img2, ssim_win, padding=5, groups=3) - mu1_mu2
        c1, c2 = 0.01 ** 2, 0.03 ** 2
        return (((2 * mu1_mu2 + c1) * (2 * s12 + c2)) / ((mu1_sq + mu2_sq + c1) * (s1_sq + s2_sq + c2) + 1e-8)).mean(dim=1, keepdim=True)

    def sobel_grad_mag(rgb_hw3):
        gray = (0.299 * rgb_hw3[:, :, 0] + 0.587 * rgb_hw3[:, :, 1] + 0.114 * rgb_hw3[:, :, 2])[None, None]
        gx = F.conv2d(gray, sobel_x, padding=1)
        gy = F.conv2d(gray, sobel_y, padding=1)
        return torch.sqrt(gx * gx + gy * gy + 1e-6)[0, 0]

    def render_3dgs(params, viewmat, K, W, H, bg_rgb, sh_degree=1):
        means = params["means"]
        quats = F.normalize(params["quats"], dim=-1)
        scales = torch.exp(params["scales"].clamp(-9.5, -4.4))
        opacs = torch.sigmoid(params["opacities"])
        shs = torch.cat([params["sh0"], params["shN"]], dim=1)
        rgb, alpha, meta = gsplat.rasterization(
            means=means,
            quats=quats,
            scales=scales,
            opacities=opacs,
            colors=shs,
            viewmats=viewmat[None],
            Ks=K[None],
            width=W,
            height=H,
            sh_degree=sh_degree,
            backgrounds=bg_rgb[None],
            near_plane=0.05,
            far_plane=1.8,
            render_mode="RGB",
            packed=False,
            absgrad=True,
        )
        return rgb[0], alpha[0, :, :, 0], meta

    # ---------------- Dataset Loader ----------------
    def load_stage_roi(stage_name: str, meta_stage: dict, T_target_from_stage, c_target: np.ndarray, r_env_m: float):
        sdir = args.work_dir / stage_name
        tf = json.loads((sdir / "transforms_clean.json").read_text(encoding="utf-8"))
        W_full, H_full = int(tf["w"]), int(tf["h"])
        K_full = np.array([[tf["fl_x"], 0.0, tf["cx"]], [0.0, tf["fl_y"], tf["cy"]], [0.0, 0.0, 1.0]], dtype=np.float64)
        kept = set(meta_stage["kept_stems"])
        k_extra = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        k_erode_in = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))

        views = []
        for fr in tf["frames"]:
            stem = Path(fr["file_path"]).stem
            if stem not in kept:
                continue
            bgr = cv2.imread(str(sdir / "images_undist" / f"{stem}.png"), cv2.IMREAD_COLOR)
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            m_obj = (cv2.imread(str(sdir / "mask_obj" / f"{stem}.png"), cv2.IMREAD_GRAYSCALE) > 127).astype(np.uint8)
            m_ign = (cv2.imread(str(sdir / "mask_ignore" / f"{stem}.png"), cv2.IMREAD_GRAYSCALE) > 127).astype(np.uint8)
            m_ign = cv2.dilate(m_ign, k_extra)

            T_c2w = np.asarray(fr["transform_matrix"], dtype=np.float64) @ CV_TO_GL
            if T_target_from_stage is not None:
                T_c2w = T_target_from_stage @ T_c2w
            T_w2c = np.linalg.inv(T_c2w)

            x0, y0, x1, y1, (su, sv), rad_px = _project_sphere_bbox(c_target, r_env_m, T_w2c, K_full, H_full, W_full, pad_px=48)
            H, W = y1 - y0, x1 - x0
            K_crop = K_full.copy()
            K_crop[0, 2] -= x0
            K_crop[1, 2] -= y0

            rgb_c = rgb[y0:y1, x0:x1]
            m_obj_c = m_obj[y0:y1, x0:x1]
            m_ign_c = m_ign[y0:y1, x0:x1]

            S_env = np.zeros((H, W), dtype=np.uint8)
            cv2.circle(S_env, (int(round(su - x0)), int(round(sv - y0))), int(round(rad_px)), 1, -1)
            m_ign_eff = m_ign_c & S_env
            m_valid = (1 - m_ign_eff).astype(np.float32)
            m_obj_f = (m_obj_c & (1 - m_ign_eff)).astype(np.float32)
            m_inner = cv2.erode((m_obj_f > 0.5).astype(np.uint8), k_erode_in).astype(np.float32)

            gray = cv2.cvtColor(bgr[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY).astype(np.float32)
            gmag = np.hypot(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
            ib = m_inner > 0.5
            tex_score = float(np.percentile(gmag[ib], 93)) * math.sqrt(max(1.0, float(ib.sum()) / 25000.0)) if ib.sum() > 1500 else 0.0

            views.append(
                {
                    "stage": stage_name,
                    "stem": stem,
                    "H": H,
                    "W": W,
                    "K": torch.tensor(K_crop, dtype=torch.float32, device=device),
                    "T_w2c": torch.tensor(T_w2c, dtype=torch.float32, device=device),
                    "rgb": torch.tensor(rgb_c, dtype=torch.float32, device=device),
                    "mask_obj": torch.tensor(m_obj_f, dtype=torch.float32, device=device),
                    "mask_valid": torch.tensor(m_valid, dtype=torch.float32, device=device),
                    "mask_inner": torch.tensor(m_inner, dtype=torch.float32, device=device),
                    "tex_score": tex_score,
                }
            )
        return views

    # ---------------- Object-Agnostic Visual Hull Surface Init ----------------
    def init_visual_hull(views, center_m: np.ndarray, radius_m: float, n_pts: int = 18000):
        """Carve a 3D voxel grid using unoccluded masks -> adapts automatically to cubes, blocks, cylinders, or balls."""
        half = radius_m * 1.25
        grid_res = 48
        lin = np.linspace(-half, half, grid_res, dtype=np.float32)
        gx, gy, gz = np.meshgrid(lin, lin, lin, indexing="ij")
        pts = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1) + center_m.astype(np.float32)[None, :]
        pts_t = torch.tensor(pts, dtype=torch.float32, device=device)

        inside_votes = torch.zeros(len(pts), dtype=torch.int32, device=device)
        obs_votes = torch.zeros(len(pts), dtype=torch.int32, device=device)
        color_sum = torch.zeros((len(pts), 3), dtype=torch.float32, device=device)

        with torch.no_grad():
            for v in views:
                R, t = v["T_w2c"][:3, :3], v["T_w2c"][:3, 3]
                p_cam = pts_t @ R.T + t[None, :]
                z = p_cam[:, 2]
                proj = p_cam @ v["K"].T
                u = (proj[:, 0] / z.clamp(min=1e-4)).round().long()
                vv = (proj[:, 1] / z.clamp(min=1e-4)).round().long()
                in_b = (z > 0.05) & (u >= 0) & (u < v["W"]) & (vv >= 0) & (vv < v["H"])
                idx = torch.nonzero(in_b, as_tuple=False).squeeze(-1)
                if len(idx) == 0:
                    continue
                val = v["mask_valid"][vv[idx], u[idx]] > 0.5
                idx_v = idx[val]
                if len(idx_v) == 0:
                    continue
                obs_votes[idx_v] += 1
                obj = v["mask_obj"][vv[idx_v], u[idx_v]] > 0.5
                idx_o = idx_v[obj]
                inside_votes[idx_o] += 1
                color_sum[idx_o] += v["rgb"][vv[idx_o], u[idx_o]]

        ratio = inside_votes.float() / obs_votes.clamp(min=1).float()
        occ = ((obs_votes >= 3) & (ratio >= 0.78)).reshape(grid_res, grid_res, grid_res)
        # Extract surface voxels (6-neighbor boundary)
        surf = occ.clone()
        surf[1:-1, 1:-1, 1:-1] &= ~(
            occ[:-2, 1:-1, 1:-1] & occ[2:, 1:-1, 1:-1]
            & occ[1:-1, :-2, 1:-1] & occ[1:-1, 2:, 1:-1]
            & occ[1:-1, 1:-1, :-2] & occ[1:-1, 1:-1, 2:]
        )
        s_idx = torch.nonzero(surf.ravel(), as_tuple=False).squeeze(-1)

        if len(s_idx) >= 500:
            rng = np.random.default_rng(42)
            s_np = s_idx.cpu().numpy()
            chosen = rng.choice(s_np, size=n_pts, replace=(len(s_np) < n_pts))
            chosen_t = torch.tensor(chosen, dtype=torch.long, device=device)
            voxel_size = (2.0 * half) / grid_res
            jitter = (torch.rand((n_pts, 3), device=device) - 0.5) * voxel_size
            init_pts = pts_t[chosen_t] + jitter
            init_rgb = (color_sum[chosen_t] / inside_votes[chosen_t].clamp(min=1).float()[:, None]).clamp(0.05, 0.95)
            print(f"[INIT] Visual Hull surface init: {len(s_idx):,} surface voxels -> {n_pts:,} Gaussians", flush=True)
        else:
            # Fallback: uniform Fibonacci shell around triangulated center
            idx = np.arange(n_pts, dtype=np.float64) + 0.5
            phi = np.arccos(1.0 - 2.0 * idx / n_pts)
            theta = np.pi * (1.0 + 5.0 ** 0.5) * idx
            dirs = np.stack([np.sin(phi) * np.cos(theta), np.sin(phi) * np.sin(theta), np.cos(phi)], axis=1)
            init_pts = torch.tensor(center_m[None, :] + dirs * radius_m, dtype=torch.float32, device=device)
            init_rgb = torch.full((n_pts, 3), 0.5, dtype=torch.float32, device=device)
            print(f"[INIT] Fallback spherical shell init: {n_pts:,} Gaussians", flush=True)

        sh0 = ((init_rgb - 0.5) / 0.28209479177387814)[:, None, :]
        quats = torch.zeros((n_pts, 4), dtype=torch.float32, device=device)
        quats[:, 0] = 1.0
        return {
            "means": init_pts,
            "scales": torch.full((n_pts, 3), math.log(max(0.0008, radius_m * 0.03)), dtype=torch.float32, device=device),
            "quats": quats,
            "opacities": torch.full((n_pts,), 0.6, dtype=torch.float32, device=device),
            "sh0": sh0,
            "shN": torch.zeros((n_pts, 3, 3), dtype=torch.float32, device=device),
        }

    # ---------------- Trainer ----------------
    def train_3dgs(views, init_state, center_m, r_prune_m, steps, max_gaussians, pose_max_trans_m, pose_max_rot_deg, tag):
        t0 = time.time()
        c_t = torch.tensor(center_m, dtype=torch.float32, device=device)
        params = torch.nn.ParameterDict({k: torch.nn.Parameter(v.clone().detach().to(device)) for k, v in init_state.items()})
        n_views = len(views)
        pose_rot_u = torch.nn.Parameter(torch.zeros((n_views, 3), device=device))
        pose_trans_u = torch.nn.Parameter(torch.zeros((n_views, 3), device=device))

        scene_scale = max(0.05, r_prune_m * 1.8)
        lr_means_init = 1.6e-4 * scene_scale * 10.0
        lr_means_final = lr_means_init * 0.03
        optimizers = {
            "means": torch.optim.Adam([params["means"]], lr=lr_means_init, fused=True),
            "scales": torch.optim.Adam([params["scales"]], lr=5.0e-3, fused=True),
            "quats": torch.optim.Adam([params["quats"]], lr=1.2e-3, fused=True),
            "opacities": torch.optim.Adam([params["opacities"]], lr=4.5e-2, fused=True),
            "sh0": torch.optim.Adam([params["sh0"]], lr=3.5e-3, fused=True),
            "shN": torch.optim.Adam([params["shN"]], lr=1.8e-4, fused=True),
        }
        pose_opt = torch.optim.Adam([pose_rot_u, pose_trans_u], lr=3.0e-3, fused=True)
        strategy = gsplat.DefaultStrategy(
            prune_opa=0.025,
            grow_grad2d=0.00022,
            grow_scale3d=0.02,
            prune_scale3d=0.08,
            refine_start_iter=350,
            refine_stop_iter=int(steps * 0.72),
            reset_every=2200,
            refine_every=120,
            absgrad=True,
        )
        strategy.check_sanity(params, optimizers)
        strat_state = strategy.initialize_state(scene_scale=scene_scale)

        max_rot_rad = math.radians(pose_max_rot_deg)
        pose_warmup = min(900, steps // 6)
        rng = np.random.default_rng(123)
        order = []

        def get_viewmat(vi):
            dR = rodrigues_batch(torch.tanh(pose_rot_u[vi]) * max_rot_rad)
            dt = torch.tanh(pose_trans_u[vi]) * pose_max_trans_m
            return se3_from_rt(dR, dt) @ views[vi]["T_w2c"]

        for step in range(steps):
            if not order:
                order = rng.permutation(n_views).tolist()
            vi = order.pop()
            v = views[vi]

            frac = step / max(1, steps - 1)
            for pg in optimizers["means"].param_groups:
                pg["lr"] = lr_means_init * ((lr_means_final / lr_means_init) ** frac)

            bg = torch.rand(3, device=device)
            pred_rgb, pred_alpha, info = render_3dgs(params, get_viewmat(vi), v["K"], v["W"], v["H"], bg, sh_degree=0 if step < 800 else 1)
            strategy.step_pre_backward(params, optimizers, strat_state, step, info)

            m_obj, m_val = v["mask_obj"], v["mask_valid"]
            m_bg = m_val * (1.0 - m_obj)
            gt_comp = v["rgb"] * m_obj[:, :, None] + bg[None, None, :] * (1.0 - m_obj[:, :, None])

            w_pix = m_val * (1.0 + 3.0 * m_obj)
            l1_rgb = (torch.abs(pred_rgb - gt_comp).mean(dim=-1) * w_pix).sum() / (w_pix.sum() + 1e-6)
            gt_for_ssim = torch.where(m_val[:, :, None] > 0.5, gt_comp, pred_rgb.detach())
            s_map = ssim_map(pred_rgb.permute(2, 0, 1)[None], gt_for_ssim.permute(2, 0, 1)[None])[0, 0]
            ssim_loss = ((1.0 - s_map) * w_pix).sum() / (w_pix.sum() + 1e-6)

            loss_opa_all = (torch.abs(pred_alpha - m_obj) * m_val).sum() / (m_val.sum() + 1e-6)
            loss_opa_bg = (pred_alpha * m_bg).sum() / (m_bg.sum() + 1e-6)
            loss_opa_fg = ((1.0 - pred_alpha) * m_obj).sum() / (m_obj.sum() + 1e-6)

            scales_m = torch.exp(params["scales"].clamp(-9.5, -4.4))
            max_sc = scales_m.max(dim=-1).values
            min_sc = scales_m.min(dim=-1).values
            loss_scale = F.relu(max_sc - 0.003).mean() * 40.0 + F.relu(max_sc / (min_sc + 1e-6) - 4.5).mean() * 0.02

            loss_pose = 0.0
            if step >= pose_warmup:
                loss_pose = (
                    pose_rot_u.mean(dim=0).pow(2).sum() * 0.02
                    + pose_trans_u.mean(dim=0).pow(2).sum() * 0.02
                    + (pose_rot_u.pow(2).mean() + pose_trans_u.pow(2).mean()) * 5e-4
                )

            loss = 0.78 * l1_rgb + 0.22 * ssim_loss + 0.35 * loss_opa_all + 0.45 * loss_opa_bg + 0.20 * loss_opa_fg + loss_scale + loss_pose
            loss.backward()

            for opt in optimizers.values():
                opt.step()
                opt.zero_grad(set_to_none=True)
            if step >= pose_warmup:
                pose_opt.step()
            pose_opt.zero_grad(set_to_none=True)

            strategy.step_post_backward(params, optimizers, strat_state, step, info, packed=False)

            if step > 400 and step % 400 == 0 and step < steps - 400:
                with torch.no_grad():
                    dists = torch.linalg.norm(params["means"] - c_t[None, :], dim=-1)
                    sc_max = torch.exp(params["scales"]).max(dim=-1).values
                    opas = torch.sigmoid(params["opacities"])
                    keep = (dists <= r_prune_m) & (sc_max <= 0.008) & (opas >= 0.015)
                    if keep.sum() > max_gaussians:
                        topk = torch.topk(opas * keep.float(), max_gaussians).indices
                        keep2 = torch.zeros_like(keep)
                        keep2[topk] = True
                        keep = keep2
                    if int((~keep).sum()) > 0 and int(keep.sum()) > 1000:
                        for k in list(params.keys()):
                            old_p = params[k]
                            new_p = torch.nn.Parameter(old_p.data[keep].clone())
                            params[k] = new_p
                            opt = optimizers[k]
                            st_old = opt.state.get(old_p, {})
                            opt.param_groups[0]["params"] = [new_p]
                            opt.state.clear()
                            if "exp_avg" in st_old:
                                opt.state[new_p] = {
                                    "step": st_old["step"],
                                    "exp_avg": st_old["exp_avg"][keep].clone(),
                                    "exp_avg_sq": st_old["exp_avg_sq"][keep].clone(),
                                }
                        for sk, sv in list(strat_state.items()):
                            if isinstance(sv, torch.Tensor) and sv.shape[0] == keep.shape[0]:
                                strat_state[sk] = sv[keep].clone()

            if (step + 1) % 2000 == 0 or step == steps - 1:
                print(
                    f"[{tag}] {step+1}/{steps} | l1={l1_rgb.item():.4f} ssim={1-ssim_loss.item():.4f} "
                    f"opa_bg={loss_opa_bg.item():.4f} N={len(params['means']):,} ({time.time()-t0:.1f}s)",
                    flush=True,
                )

        psnrs, refined_w2c = [], []
        with torch.no_grad():
            white = torch.ones(3, device=device)
            for vi, v in enumerate(views):
                vm = get_viewmat(vi)
                refined_w2c.append(vm.detach().cpu().numpy())
                pr, _, _ = render_3dgs(params, vm, v["K"], v["W"], v["H"], white, sh_degree=1)
                m = v["mask_obj"] > 0.5
                mse = ((pr[m] - v["rgb"][m]) ** 2).mean().item() if m.any() else 1.0
                psnrs.append(-10.0 * math.log10(max(mse, 1e-8)))
            max_t_mm = float((torch.tanh(pose_trans_u) * pose_max_trans_m).norm(dim=-1).max().item() * 1000.0)
            max_r_deg = float(math.degrees((torch.tanh(pose_rot_u) * max_rot_rad).norm(dim=-1).max().item()))

        return (
            {k: v.detach().clone() for k, v in params.items()},
            {
                "mean_obj_psnr_db": round(float(np.mean(psnrs)), 2),
                "min_obj_psnr_db": round(float(np.min(psnrs)), 2),
                "max_obj_psnr_db": round(float(np.max(psnrs)), 2),
                "num_gaussians": int(len(params["means"])),
                "max_pose_trans_mm": round(max_t_mm, 2),
                "max_pose_rot_deg": round(max_r_deg, 2),
                "elapsed_s": round(time.time() - t0, 1),
            },
            refined_w2c,
        )

    # ---------------- Bidirectional Robust + Edge Alignment ----------------
    def align_bidirectional(s1_params, s2_params, views_s1, views_s2_snapped, c1_m, T_snap, out_dir: Path):
        t0 = time.time()
        s1_eval = sorted(views_s1, key=lambda v: v["tex_score"], reverse=True)[:10]
        s2_eval = sorted(views_s2_snapped, key=lambda v: v["tex_score"], reverse=True)[:10]
        for v in s1_eval + s2_eval:
            v["gt_grad"] = sobel_grad_mag(v["rgb"]).detach()

        c1_t = torch.tensor(c1_m, dtype=torch.float32, device=device)
        T_cp = torch.eye(4, device=device); T_cp[:3, 3] = c1_t
        T_cn = torch.eye(4, device=device); T_cn[:3, 3] = -c1_t
        T_snap_t = torch.tensor(T_snap, dtype=torch.float32, device=device)
        white = torch.ones(3, device=device)

        def make_delta(w_vec, dt_vec):
            return se3_from_rt(torch.eye(3, device=device), dt_vec) @ T_cp @ se3_from_rt(rodrigues_batch(w_vec), torch.zeros(3, device=device)) @ T_cn

        def pair_loss(pr, pa, v):
            m = ((v["mask_inner"] > 0.5) & (pa > 0.90) & (pr.mean(dim=-1) > 0.15)).float()
            denom = m.sum() + 1e-6
            if denom.item() < 600:
                return None
            l_c = (torch.log1p((torch.abs(pr - v["rgb"]).mean(dim=-1) / 0.045) ** 2) * m).sum() / denom
            l_e = (torch.log1p((torch.abs(sobel_grad_mag(pr) - v["gt_grad"]) / 0.03) ** 2) * m).sum() / denom
            return 0.55 * l_c + 0.45 * l_e

        def eval_pose(T_d, b1, b2):
            T_d_inv = torch.linalg.inv(T_d)
            tot, cnt = 0.0, 0
            for v in b2:
                pr, pa, _ = render_3dgs(s1_params, v["T_w2c"] @ T_d_inv, v["K"], v["W"], v["H"], white, sh_degree=1)
                pl = pair_loss(pr, pa, v)
                if pl is not None:
                    tot = tot + pl; cnt += 1
            T_s1_s2 = T_d @ T_snap_t
            for v in b1:
                pr, pa, _ = render_3dgs(s2_params, v["T_w2c"] @ T_s1_s2, v["K"], v["W"], v["H"], white, sh_degree=1)
                pl = pair_loss(pr, pa, v)
                if pl is not None:
                    tot = tot + pl; cnt += 1
            return tot / max(1, cnt)

        grid_vals = np.deg2rad([-9, -6, -3, 0, 3, 6, 9])
        cands = [np.zeros(3, dtype=np.float64)]
        for rx in grid_vals:
            for ry in grid_vals:
                for rz in grid_vals:
                    if abs(rx) + abs(ry) + abs(rz) > 0 and math.sqrt(rx*rx + ry*ry + rz*rz) <= math.radians(12.0):
                        cands.append(np.array([rx, ry, rz], dtype=np.float64))

        with torch.no_grad():
            scores = np.array([
                float(eval_pose(make_delta(torch.tensor(w, dtype=torch.float32, device=device), torch.zeros(3, device=device)), s1_eval[:5], s2_eval[:5]).item())
                for w in cands
            ])
        starts = [np.zeros(3)] + [cands[i] for i in np.argsort(scores)[:3]]
        best = {"loss": 1e9, "w": np.zeros(3), "dt": np.zeros(3)}
        max_rot, max_dt = math.radians(12.5), 0.0020

        for w_init in starts:
            u_w = torch.nn.Parameter(torch.tensor(np.arctanh(np.clip(w_init / max_rot, -0.95, 0.95)), dtype=torch.float32, device=device))
            u_t = torch.nn.Parameter(torch.zeros(3, dtype=torch.float32, device=device))
            opt = torch.optim.Adam([u_w, u_t], lr=0.03)
            for it in range(60):
                opt.zero_grad()
                T_d = make_delta(torch.tanh(u_w) * max_rot, torch.tanh(u_t) * max_dt)
                b1 = [s1_eval[(it * 4 + j) % len(s1_eval)] for j in range(min(4, len(s1_eval)))]
                b2 = [s2_eval[(it * 4 + j) % len(s2_eval)] for j in range(min(4, len(s2_eval)))]
                loss = eval_pose(T_d, b1, b2)
                loss.backward()
                opt.step()
            with torch.no_grad():
                w_eff, dt_eff = torch.tanh(u_w) * max_rot, torch.tanh(u_t) * max_dt
                fl = float(eval_pose(make_delta(w_eff, dt_eff), s1_eval, s2_eval).item())
                if fl < best["loss"]:
                    best = {"loss": fl, "w": w_eff.cpu().numpy(), "dt": dt_eff.cpu().numpy()}

        T_cp_np = np.eye(4); T_cp_np[:3, 3] = c1_m
        T_cn_np = np.eye(4); T_cn_np[:3, 3] = -c1_m
        T_rot_np = np.eye(4); T_rot_np[:3, :3] = _np_rodrigues(best["w"])
        T_sh_np = np.eye(4); T_sh_np[:3, 3] = best["dt"]
        T_delta = T_sh_np @ T_cp_np @ T_rot_np @ T_cn_np
        T_align = T_delta @ T_snap

        # Save 4-row alignment verification image
        rows = []
        with torch.no_grad():
            T_d_t = torch.tensor(T_delta, dtype=torch.float32, device=device)
            T_d_inv_t = torch.linalg.inv(T_d_t)

            def make_row(v, pr0, pr1, title):
                gt = (v["rgb"].cpu().numpy() * 255).clip(0, 255).astype(np.uint8)
                p0 = (pr0.cpu().numpy() * 255).clip(0, 255).astype(np.uint8)
                p1 = (pr1.cpu().numpy() * 255).clip(0, 255).astype(np.uint8)
                bl = cv2.addWeighted(gt, 0.5, p1, 0.5, 0)
                def box(im, lab):
                    c = cv2.cvtColor(cv2.resize(im, (280, 280)), cv2.COLOR_RGB2BGR)
                    cv2.putText(c, lab, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (20, 20, 220), 2)
                    return c
                return np.hstack([box(gt, f"{title} GT"), box(p0, "Other @ 0deg"), box(p1, "Other @ Aligned"), box(bl, "50/50 Overlay")])

            for v in s2_eval[:2]:
                p0, _, _ = render_3dgs(s1_params, v["T_w2c"], v["K"], v["W"], v["H"], white, sh_degree=1)
                p1, _, _ = render_3dgs(s1_params, v["T_w2c"] @ T_d_inv_t, v["K"], v["W"], v["H"], white, sh_degree=1)
                rows.append(make_row(v, p0, p1, f"S2#{v['stem']}"))
            for v in s1_eval[:2]:
                p0, _, _ = render_3dgs(s2_params, v["T_w2c"] @ T_snap_t, v["K"], v["W"], v["H"], white, sh_degree=1)
                p1, _, _ = render_3dgs(s2_params, v["T_w2c"] @ (T_d_t @ T_snap_t), v["K"], v["W"], v["H"], white, sh_degree=1)
                rows.append(make_row(v, p0, p1, f"S1#{v['stem']}"))
        if rows:
            cv2.imwrite(str(out_dir / "align_check.jpg"), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 92])

        return T_align, {
            "delta_rot_deg_xyz": [round(float(x), 3) for x in np.rad2deg(best["w"])],
            "delta_rot_norm_deg": round(float(np.rad2deg(np.linalg.norm(best["w"]))), 3),
            "delta_trans_mm_xyz": [round(float(x * 1000.0), 3) for x in best["dt"]],
            "aligned_l1": round(float(best["loss"]), 5),
            "elapsed_s": round(time.time() - t0, 1),
        }

    # ---------------- Export Helpers ----------------
    def render_turntable(params, center_m, radius_m, out_path: Path):
        tile, f = 512, 920.0
        K = torch.tensor([[f, 0.0, tile / 2.0], [0.0, f, tile / 2.0], [0.0, 0.0, 1.0]], dtype=torch.float32, device=device)
        dist = max(0.14, radius_m * 4.8)
        bg = torch.tensor([0.90, 0.92, 0.94], dtype=torch.float32, device=device)
        angles = [
            (0, 0, "Eq 0 deg"), (45, 0, "Eq 45 deg"), (90, 0, "Eq 90 deg"), (135, 0, "Eq 135 deg"),
            (180, 0, "Eq 180 deg"), (225, 0, "Eq 225 deg"), (270, 0, "Eq 270 deg"), (315, 0, "Eq 315 deg"),
            (0, 55, "Top +55 / Az 0"), (180, 55, "Top +55 / Az 180"),
            (0, -55, "Bot -55 / Az 0"), (180, -55, "Bot -55 / Az 180"),
        ]
        tiles = []
        with torch.no_grad():
            for az_d, el_d, label in angles:
                az, el = math.radians(az_d), math.radians(el_d)
                eye = center_m + dist * np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
                w2c = torch.tensor(_look_at_w2c(eye, center_m), dtype=torch.float32, device=device)
                rgb, _, _ = render_3dgs(params, w2c, K, tile, tile, bg, sh_degree=1)
                bgr = cv2.cvtColor((rgb.clamp(0, 1).cpu().numpy() * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
                cv2.rectangle(bgr, (0, 0), (tile - 1, tile - 1), (200, 206, 214), 1)
                cv2.rectangle(bgr, (10, 10), (210, 40), (30, 41, 59), -1)
                cv2.putText(bgr, label, (18, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (241, 245, 249), 1, cv2.LINE_AA)
                tiles.append(bgr)
        grid = np.vstack([np.hstack(tiles[0:4]), np.hstack(tiles[4:8]), np.hstack(tiles[8:12])])
        cv2.imwrite(str(out_path), grid, [cv2.IMWRITE_JPEG_QUALITY, 94])

    def export_splats_and_ply(params, center_m, r_prune_m, out_dir: Path, max_splats: int = 60000):
        with torch.no_grad():
            means = params["means"] - torch.tensor(center_m, dtype=torch.float32, device=device)[None, :]
            opacs = torch.sigmoid(params["opacities"])
            scales = torch.exp(params["scales"].clamp(-9.5, -4.4))
            quats = F.normalize(params["quats"], dim=-1)
            rgbs = (params["sh0"][:, 0, :] * 0.28209479177387814 + 0.5).clamp(0.0, 1.0)
            keep = (opacs >= 0.05) & (torch.linalg.norm(means, dim=-1) <= r_prune_m) & (scales.max(dim=-1).values <= 0.007)
            idx = torch.nonzero(keep, as_tuple=False).squeeze(-1)
            if len(idx) > max_splats:
                idx = idx[torch.topk(opacs[idx], max_splats).indices]

            m_s, o_s, s_s, q_s, c_s = means[idx], opacs[idx], scales[idx], quats[idx], rgbs[idx]
            w, x, y, z = q_s[:, 0], q_s[:, 1], q_s[:, 2], q_s[:, 3]
            R = torch.stack(
                [
                    torch.stack([1 - 2*(y*y + z*z), 2*(x*y - w*z), 2*(x*z + w*y)], dim=-1),
                    torch.stack([2*(x*y + w*z), 1 - 2*(x*x + z*z), 2*(y*z - w*x)], dim=-1),
                    torch.stack([2*(x*z - w*y), 2*(y*z + w*x), 1 - 2*(x*x + y*y)], dim=-1),
                ],
                dim=-2,
            )
            RS = R * s_s[:, None, :]
            covs = RS @ RS.transpose(-1, -2)
            bbox_mm = ((m_s.max(dim=0).values - m_s.min(dim=0).values) * 1000.0).cpu().numpy().tolist()

            np.savez_compressed(
                str(out_dir / "splats_web.npz"),
                centers=m_s.cpu().numpy().astype(np.float32),
                covariances=covs.cpu().numpy().astype(np.float32),
                rgbs=c_s.cpu().numpy().astype(np.float16),
                opacities=o_s[:, None].cpu().numpy().astype(np.float16),
            )

            # Standard 3DGS binary PLY
            N = len(idx)
            arr = np.zeros((N, 17), dtype=np.float32)
            arr[:, 0:3] = m_s.cpu().numpy()
            arr[:, 6:9] = params["sh0"][idx, 0, :].cpu().numpy()
            arr[:, 9] = params["opacities"][idx].cpu().numpy()
            arr[:, 10:13] = params["scales"][idx].clamp(-9.5, -4.4).cpu().numpy()
            arr[:, 13:17] = q_s.cpu().numpy()
            header = (
                "ply\nformat binary_little_endian 1.0\n"
                f"element vertex {N}\n"
                "property float x\nproperty float y\nproperty float z\n"
                "property float nx\nproperty float ny\nproperty float nz\n"
                "property float f_dc_0\nproperty float f_dc_1\nproperty float f_dc_2\n"
                "property float opacity\n"
                "property float scale_0\nproperty float scale_1\nproperty float scale_2\n"
                "property float rot_0\nproperty float rot_1\nproperty float rot_2\nproperty float rot_3\n"
                "end_header\n"
            )
            with open(out_dir / "model_3dgs.ply", "wb") as f:
                f.write(header.encode("ascii"))
                f.write(arr.tobytes())
        return int(N), [round(b, 1) for b in bbox_mm]

    def export_tsdf_mesh(params, center_m, radius_m, out_dir: Path):
        import open3d as o3d
        import trimesh

        m_c = params["means"] - torch.tensor(center_m, dtype=torch.float32, device=device)[None, :]
        quats = F.normalize(params["quats"], dim=-1)
        scales = torch.exp(params["scales"].clamp(-9.5, -4.4))
        opacs = torch.sigmoid(params["opacities"])
        shs = torch.cat([params["sh0"], params["shN"]], dim=1)

        W = H = 480
        fx = fy = 840.0
        K_t = torch.tensor([[fx, 0.0, W / 2.0], [0.0, fy, H / 2.0], [0.0, 0.0, 1.0]], dtype=torch.float32, device=device)
        intr = o3d.camera.PinholeCameraIntrinsic(W, H, fx, fy, W / 2.0, H / 2.0)
        vol_len = max(0.096, radius_m * 2.8)
        vol = o3d.pipelines.integration.UniformTSDFVolume(
            length=vol_len,
            resolution=160,
            sdf_trunc=vol_len / 40.0,
            color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8,
            origin=np.full(3, -vol_len / 2.0, dtype=np.float64),
        )
        dist = max(0.16, radius_m * 4.8)
        with torch.no_grad():
            for i in range(64):
                phi = math.acos(1.0 - 2.0 * (i + 0.5) / 64.0)
                theta = math.pi * (1.0 + 5.0 ** 0.5) * (i + 0.5)
                eye = dist * np.array([math.sin(phi) * math.cos(theta), math.sin(phi) * math.sin(theta), math.cos(phi)])
                T_w2c = _look_at_w2c(eye, np.zeros(3))
                out, alpha, _ = gsplat.rasterization(
                    means=m_c, quats=quats, scales=scales, opacities=opacs, colors=shs,
                    viewmats=torch.tensor(T_w2c, dtype=torch.float32, device=device)[None],
                    Ks=K_t[None], width=W, height=H, sh_degree=1,
                    near_plane=0.05, far_plane=1.5, render_mode="RGB+ED", packed=False,
                )
                rgb_np = (out[0, :, :, :3].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
                ed_np = out[0, :, :, 3].cpu().numpy()
                al_np = alpha[0, :, :, 0].cpu().numpy()
                d_mm = np.where((al_np > 0.75) & (ed_np > 0.05) & (ed_np < dist * 1.6), ed_np * 1000.0, 0.0).astype(np.uint16)
                rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
                    o3d.geometry.Image(np.ascontiguousarray(rgb_np)),
                    o3d.geometry.Image(np.ascontiguousarray(d_mm)),
                    depth_scale=1000.0, depth_trunc=dist * 1.8, convert_rgb_to_intensity=False,
                )
                vol.integrate(rgbd, intr, T_w2c)

        mesh = vol.extract_triangle_mesh()
        mesh.compute_vertex_normals()
        tri_c, tri_n, _ = mesh.cluster_connected_triangles()
        if len(tri_n):
            mesh.remove_triangles_by_mask(np.asarray(tri_c) != int(np.argmax(tri_n)))
            mesh.remove_unreferenced_vertices()
        mesh = mesh.filter_smooth_taubin(number_of_iterations=2)
        mesh.compute_vertex_normals()
        o3d.io.write_triangle_mesh(str(out_dir / "model_mesh.ply"), mesh, write_ascii=False)
        verts = np.asarray(mesh.vertices, dtype=np.float32)
        faces = np.asarray(mesh.triangles, dtype=np.int32)
        vcols = np.concatenate([(np.clip(np.asarray(mesh.vertex_colors), 0, 1) * 255).astype(np.uint8), np.full((len(verts), 1), 255, dtype=np.uint8)], axis=1)
        trimesh.Trimesh(vertices=verts, faces=faces, vertex_colors=vcols, process=False).export(str(out_dir / "model_mesh.glb"))
        print(f"[MESH] Exported {len(verts):,} verts, {len(faces):,} tris -> model_mesh.ply / .glb", flush=True)

    # ---------------- Main Orchestration ----------------
    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((args.work_dir / "curated_manifest.json").read_text(encoding="utf-8"))
    has_s1 = "stage_1_nero" in manifest
    has_s2 = "stage_2_piper" in manifest
    if not (has_s1 or has_s2):
        raise SystemExit("No stage_1_nero or stage_2_piper found in curated_manifest.json")

    if has_s1 and has_s2:
        s1_meta, s2_meta = manifest["stage_1_nero"], manifest["stage_2_piper"]
        c1 = np.asarray(s1_meta["object_center_m"], dtype=np.float64)
        r1 = float(s1_meta["object_radius_m"])
        c2 = np.asarray(s2_meta["object_center_m"], dtype=np.float64)
        r2 = float(s2_meta["object_radius_m"])
        r_env = max(r1, r2) * 1.22
        T_ho = np.asarray(manifest["T_nero_from_piper_kinematic"], dtype=np.float64)
        T_snap = T_ho.copy()
        T_snap[:3, 3] += c1 - (T_ho[:3, :3] @ c2 + T_ho[:3, 3])

        views_s1 = load_stage_roi("stage_1_nero", s1_meta, None, c1, r_env)
        views_s2_loc = load_stage_roi("stage_2_piper", s2_meta, None, c2, r_env)
        s1_params, s1_stats, _ = train_3dgs(views_s1, init_visual_hull(views_s1, c1, r1, 16000), c1, r_env, args.steps_stage, 55000, 0.004, 1.5, "S1")
        s2_params, s2_stats, _ = train_3dgs(views_s2_loc, init_visual_hull(views_s2_loc, c2, r2, 16000), c2, r_env, args.steps_stage, 55000, 0.004, 1.5, "S2")

        views_s2_snap = load_stage_roi("stage_2_piper", s2_meta, T_snap, c1, r_env)
        T_align, align_info = align_bidirectional(s1_params, s2_params, views_s1, views_s2_snap, c1, T_snap, args.out_dir)

        views_all = views_s1 + load_stage_roi("stage_2_piper", s2_meta, T_align, c1, r_env)
        final_params, merged_stats, refined_w2c = train_3dgs(
            views_all, init_visual_hull(views_all, c1, 0.5 * (r1 + r2), 20000), c1, r_env, args.steps_merge, 75000, 0.004, 1.5, "MERGE_360"
        )
        c_final, r_final = c1, 0.5 * (r1 + r2)
    else:
        stage_key = "stage_1_nero" if has_s1 else "stage_2_piper"
        s_meta = manifest[stage_key]
        c_final = np.asarray(s_meta["object_center_m"], dtype=np.float64)
        r_final = float(s_meta["object_radius_m"])
        r_env = r_final * 1.22
        views_all = load_stage_roi(stage_key, s_meta, None, c_final, r_env)
        final_params, merged_stats, refined_w2c = train_3dgs(
            views_all, init_visual_hull(views_all, c_final, r_final, 18000), c_final, r_env, args.steps_merge, 65000, 0.004, 1.5, stage_key
        )
        s1_stats = merged_stats if has_s1 else {}
        s2_stats = merged_stats if has_s2 else {}
        align_info = {"delta_rot_norm_deg": 0.0, "delta_trans_mm_xyz": [0.0, 0.0, 0.0], "aligned_l1": 0.0}
        T_align = np.eye(4)

    torch.save({k: v.cpu() for k, v in final_params.items()}, args.out_dir / "model_3dgs.pt")
    render_turntable(final_params, c_final, r_final, args.out_dir / "turntable_12view.jpg")
    n_splats, bbox_mm = export_splats_and_ply(final_params, c_final, r_env, args.out_dir)
    if args.export_mesh:
        export_tsdf_mesh(final_params, c_final, r_final, args.out_dir)

    cams_s1, cams_s2 = [], []
    for vi, v in enumerate(views_all):
        T_c2w = np.linalg.inv(refined_w2c[vi])
        T_c2w[:3, 3] -= c_final
        (cams_s1 if v["stage"] == "stage_1_nero" else cams_s2).append(T_c2w.tolist())

    report = {
        "pipeline": "VRSER Omni-Scan 3DGS (gsplat + Visual Hull Init + Random BG + Gripper-Agnostic Loss)",
        "gpu": torch.cuda.get_device_name(0),
        "total_elapsed_s": round(time.time() - t_total, 1),
        "curated_views": {
            "stage_1_nero": manifest["stage_1_nero"]["kept_count"] if has_s1 else 0,
            "stage_2_piper": manifest["stage_2_piper"]["kept_count"] if has_s2 else 0,
            "total": len(views_all),
        },
        "stage_1_stats": s1_stats,
        "stage_2_stats": s2_stats,
        "alignment": align_info,
        "merged_360_stats": merged_stats,
        "exported_splats": n_splats,
        "bbox_mm": bbox_mm,
        "object_center_m": c_final.tolist(),
        "T_nero_from_piper_aligned": T_align.tolist(),
        "cams_s1_centered": cams_s1,
        "cams_s2_centered": cams_s2,
    }
    (args.out_dir / "omni_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"ALL DONE in {time.time() - t_total:.1f}s -> {args.out_dir}", flush=True)


def main():
    ap = argparse.ArgumentParser(description="Train Omni-Scan 3DGS from curated SAM 3 masks and export turntable / 3DGS / mesh.")
    ap.add_argument("--work-dir", type=Path, required=True, help="Directory generated by vrser.recon.sam3_masks")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory for 3DGS checkpoint, turntable, splats_web.npz, PLY/GLB")
    ap.add_argument("--steps-stage", type=int, default=4000, help="Training steps for individual Stage 1 / Stage 2 alignment anchors")
    ap.add_argument("--steps-merge", type=int, default=14000, help="Training steps for final 360° merged 3DGS")
    ap.add_argument("--export-mesh", action="store_true", help="Also extract 0.6mm TSDF mesh (.ply + .glb) using Open3D")
    args = ap.parse_args()
    run_pipeline(args)


if __name__ == "__main__":
    main()
