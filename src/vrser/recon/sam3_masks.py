"""Step 1 (GPU): Undistort dual-arm D455 captures + SAM 3 dual-masking (object + gripper ignore) + frame curation.

Usage:
    python -m vrser.recon.sam3_masks \
        --capture-dir records/captures/<capture_id> \
        --out-dir runs/<capture_id> \
        --sam3-weights /path/to/sam3-weights \
        --prompt "cube"
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
import numpy as np

CV_TO_GL = np.diag([1.0, -1.0, -1.0, 1.0])


def _load_sam3(weights_path: str):
    import torch
    from transformers import Sam3Model, Sam3Processor

    t0 = time.time()
    model = Sam3Model.from_pretrained(weights_path, dtype=torch.bfloat16).to("cuda").eval()
    proc = Sam3Processor.from_pretrained(weights_path)
    print(f"Loaded SAM 3 from {weights_path} in {time.time() - t0:.1f}s", flush=True)
    return model, proc


def _run_sam3_text(model, proc, pil_img, text: str, threshold: float = 0.25):
    import torch

    inputs = proc(images=pil_img, text=text, return_tensors="pt").to("cuda")
    with torch.no_grad():
        out = model(**inputs)
    res = proc.post_process_instance_segmentation(
        out, threshold=threshold, mask_threshold=0.5, target_sizes=[pil_img.size[::-1]]
    )[0]
    if len(res["masks"]):
        masks = res["masks"].cpu().numpy() > 0
        scores = res["scores"].float().cpu().numpy()
    else:
        masks = np.zeros((0, pil_img.size[1], pil_img.size[0]), dtype=bool)
        scores = np.zeros((0,), dtype=np.float32)
    return masks, scores


def _project_tcp_pixel(T_tcp_from_cam_gl, K: np.ndarray):
    T_tcp_cam_cv = np.asarray(T_tcp_from_cam_gl, dtype=np.float64) @ CV_TO_GL
    T_cam_tcp_cv = np.linalg.inv(T_tcp_cam_cv)
    p_cam = T_cam_tcp_cv[:3, 3]
    if p_cam[2] <= 1e-4:
        return None, float(p_cam[2])
    uv = K @ (p_cam / p_cam[2])
    return (float(uv[0]), float(uv[1])), float(p_cam[2])


def _segment_gripper(model, proc, bgr: np.ndarray, m_obj: np.ndarray, dilate_px: int = 6):
    import cv2
    from PIL import Image

    H, W = m_obj.shape
    pil_img = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    prompts = [
        ("robot gripper", 0.20),
        ("robotic claw", 0.18),
        ("robotic arm", 0.25),
    ]
    m_grip_raw = np.zeros((H, W), dtype=np.uint8)
    for text, thr in prompts:
        ms, _ = _run_sam3_text(model, proc, pil_img, text, threshold=thr)
        for k in range(len(ms)):
            area = int(ms[k].sum())
            if 300 <= area <= H * W * 0.48:
                m_grip_raw |= ms[k].astype(np.uint8)

    # Fallback repair if gripper touching the object was missed (dark matte black claw pixels)
    halo = cv2.dilate(m_obj, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)))
    if int((m_grip_raw & halo).sum()) < 150:
        for text, thr in (("black gripper", 0.12), ("black clamp", 0.12), ("mechanical finger", 0.12)):
            ms, _ = _run_sam3_text(model, proc, pil_img, text, threshold=thr)
            for k in range(len(ms)):
                area = int(ms[k].sum())
                if 300 <= area <= H * W * 0.48:
                    m_grip_raw |= ms[k].astype(np.uint8)

        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        dark = ((hsv[:, :, 2] < 82) & (hsv[:, :, 1] < 115)).astype(np.uint8) & (1 - m_obj)
        halo_wide = cv2.dilate(m_obj, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (71, 71)))
        n_cc, labels, stats, _ = cv2.connectedComponentsWithStats(dark, connectivity=8)
        for cc in range(1, n_cc):
            if stats[cc, cv2.CC_STAT_AREA] < 250:
                continue
            comp = labels == cc
            if np.any(comp & (halo_wide > 0)) or np.any(comp & (m_grip_raw > 0)):
                m_grip_raw |= comp.astype(np.uint8)

    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilate_px + 1, 2 * dilate_px + 1))
    m_grip_raw = cv2.morphologyEx(m_grip_raw, cv2.MORPH_CLOSE, k_close)
    m_grip_clean = m_grip_raw & (1 - m_obj)
    return cv2.dilate(m_grip_clean, k_dil)


def _triangulate_object_robust(frames_info: list[dict], K: np.ndarray):
    ranked = sorted(frames_info, key=lambda x: x["vis_area_px"], reverse=True)
    use = ranked[: max(12, int(len(ranked) * 0.65))]

    def solve(subset):
        A = np.zeros((3, 3), dtype=np.float64)
        b = np.zeros(3, dtype=np.float64)
        for f in subset:
            o, d = f["cam_origin"], f["ray_dir"]
            P = np.eye(3) - np.outer(d, d)
            A += P
            b += P @ o
        c = np.linalg.solve(A, b)
        errs, rads = [], []
        f_avg = 0.5 * (K[0, 0] + K[1, 1])
        for f in subset:
            v = c - f["cam_origin"]
            proj = float(np.dot(v, f["ray_dir"]))
            errs.append(float(np.linalg.norm(v - proj * f["ray_dir"])))
            rads.append(proj * f["rad_px"] / f_avg)
        return c, float(np.median(rads)), np.asarray(errs, dtype=np.float64)

    c, r, errs = solve(use)
    keep = [use[i] for i in np.argsort(errs)[: max(10, int(len(use) * 0.8))]]
    c, r, errs = solve(keep)
    return c, r, float(np.sqrt(np.mean(errs ** 2)))


def process_stage(
    stage_name: str,
    capture_dir: Path,
    out_dir: Path,
    model,
    proc,
    prompt: str,
    fallback_prompts: list[str],
    dilate_px: int = 6,
    min_vis_ratio: float = 0.42,
    max_ray_err_mm: float = 5.0,
) -> dict:
    import cv2
    from PIL import Image

    src_stage = capture_dir / stage_name
    dst_stage = out_dir / stage_name
    for sub in ("images_undist", "mask_obj", "mask_ignore", "overlays"):
        (dst_stage / sub).mkdir(parents=True, exist_ok=True)

    tf = json.loads((src_stage / "transforms.json").read_text(encoding="utf-8"))
    W, H = int(tf["w"]), int(tf["h"])
    K = np.array(
        [[tf["fl_x"], 0.0, tf["cx"]], [0.0, tf["fl_y"], tf["cy"]], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    K_inv = np.linalg.inv(K)
    dist = np.array([tf.get("k1", 0.0), tf.get("k2", 0.0), tf.get("p1", 0.0), tf.get("p2", 0.0), tf.get("k3", 0.0)], dtype=np.float64)
    map1, map2 = cv2.initUndistortRectifyMap(K, dist, None, K, (W, H), cv2.CV_32FC1)
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    frames_info = []
    clean_frames = []

    for fr in tf["frames"]:
        stem = Path(fr["file_path"]).stem
        bgr_raw = cv2.imread(str(src_stage / fr["file_path"]), cv2.IMREAD_COLOR)
        if bgr_raw is None:
            continue
        bgr = cv2.remap(bgr_raw, map1, map2, interpolation=cv2.INTER_LINEAR)
        cv2.imwrite(str(dst_stage / "images_undist" / f"{stem}.png"), bgr)

        pil_img = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        uv_tcp, _ = _project_tcp_pixel(fr["transform_matrix"], K)

        # 1. Object segmentation anchored near projected TCP center
        obj_masks, obj_scores = _run_sam3_text(model, proc, pil_img, prompt, threshold=0.22)
        for fb in fallback_prompts:
            if len(obj_masks) > 0:
                break
            obj_masks, obj_scores = _run_sam3_text(model, proc, pil_img, fb, threshold=0.18)

        m_obj = np.zeros((H, W), dtype=np.uint8)
        if len(obj_masks) > 0:
            best_i, best_rank = -1, -1e9
            for k in range(len(obj_masks)):
                mk = obj_masks[k]
                area = int(mk.sum())
                if area < 400 or area > W * H * 0.55:
                    continue
                ys, xs = np.nonzero(mk)
                cy, cx = float(ys.mean()), float(xs.mean())
                d_px = math.hypot(cx - uv_tcp[0], cy - uv_tcp[1]) if uv_tcp else 0.0
                contains = 1.0 if (uv_tcp and 0 <= int(uv_tcp[1]) < H and 0 <= int(uv_tcp[0]) < W and mk[int(uv_tcp[1]), int(uv_tcp[0])]) else 0.0
                rank = float(obj_scores[k]) * 2.0 + contains * 1.5 - d_px / 200.0
                if rank > best_rank:
                    best_rank, best_i = rank, k
            if best_i >= 0:
                m_obj = cv2.morphologyEx(obj_masks[best_i].astype(np.uint8), cv2.MORPH_CLOSE, k_close)
                n_cc, lbl, st, _ = cv2.connectedComponentsWithStats(m_obj, connectivity=8)
                if n_cc > 2:
                    largest = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
                    m_obj = (lbl == largest).astype(np.uint8)

        # 2. Dilated gripper ignore mask
        m_ign = _segment_gripper(model, proc, bgr, m_obj, dilate_px=dilate_px)

        cv2.imwrite(str(dst_stage / "mask_obj" / f"{stem}.png"), m_obj * 255)
        cv2.imwrite(str(dst_stage / "mask_ignore" / f"{stem}.png"), m_ign * 255)

        # Quick QA overlay (green=object, red=gripper ignore)
        vis = bgr.copy()
        vis[m_obj > 0] = (vis[m_obj > 0] * 0.55 + np.array([0, 220, 0]) * 0.45).astype(np.uint8)
        vis[m_ign > 0] = (vis[m_ign > 0] * 0.55 + np.array([0, 0, 230]) * 0.45).astype(np.uint8)
        cv2.imwrite(str(dst_stage / "overlays" / f"{stem}.jpg"), cv2.resize(vis, (640, 360)), [cv2.IMWRITE_JPEG_QUALITY, 85])

        T_c2w = np.asarray(fr["transform_matrix"], dtype=np.float64) @ CV_TO_GL
        ys, xs = np.nonzero(m_obj)
        if len(xs) >= 100:
            (cx2, cy2), rad_px = cv2.minEnclosingCircle(np.stack([xs, ys], axis=1).astype(np.float32))
        else:
            cx2, cy2, rad_px = W / 2.0, H / 2.0, 1.0

        ray_c = K_inv @ np.array([cx2, cy2, 1.0])
        ray_c /= np.linalg.norm(ray_c)
        vis_obj = m_obj & (1 - m_ign)

        frames_info.append(
            {
                "stem": stem,
                "cam_origin": T_c2w[:3, 3],
                "ray_dir": T_c2w[:3, :3] @ ray_c,
                "rad_px": float(rad_px),
                "vis_area_px": int(vis_obj.sum()),
                "vis_pct": float(vis_obj.mean() * 100.0),
                "ign_pct": float(m_ign.mean() * 100.0),
            }
        )
        clean_frames.append({"file_path": f"images_undist/{stem}.png", "transform_matrix": fr["transform_matrix"]})

    # Write undistorted pinhole transforms_clean.json
    tf_clean = {
        "camera_model": "PINHOLE",
        "fl_x": tf["fl_x"],
        "fl_y": tf["fl_y"],
        "cx": tf["cx"],
        "cy": tf["cy"],
        "w": W,
        "h": H,
        "k1": 0.0,
        "k2": 0.0,
        "p1": 0.0,
        "p2": 0.0,
        "k3": 0.0,
        "frames": clean_frames,
    }
    (dst_stage / "transforms_clean.json").write_text(json.dumps(tf_clean, indent=2), encoding="utf-8")

    # Robust triangulation & curation
    c_obj, r_obj, ray_rms = _triangulate_object_robust(frames_info, K)
    med_vis_area = float(np.percentile([f["vis_area_px"] for f in frames_info], 75)) if frames_info else 1.0
    kept_stems, rows = [], []
    for f in frames_info:
        v = c_obj - f["cam_origin"]
        ray_err_mm = float(np.linalg.norm(v - np.dot(v, f["ray_dir"]) * f["ray_dir"]) * 1000.0)
        vis_ratio = f["vis_area_px"] / max(1.0, med_vis_area)
        reasons = []
        if vis_ratio < min_vis_ratio or f["vis_pct"] < 1.2:
            reasons.append(f"low_vis({vis_ratio:.2f})")
        if ray_err_mm > max_ray_err_mm:
            reasons.append(f"ray_err({ray_err_mm:.2f}mm)")
        keep = len(reasons) == 0
        if keep:
            kept_stems.append(f["stem"])
        rows.append(
            {
                "stem": f["stem"],
                "keep": keep,
                "reasons": reasons,
                "vis_pct": round(f["vis_pct"], 2),
                "vis_ratio": round(vis_ratio, 3),
                "ign_pct": round(f["ign_pct"], 2),
                "ray_err_mm": round(ray_err_mm, 2),
            }
        )

    print(
        f"[{stage_name}] center={np.round(c_obj * 1000, 2).tolist()} mm, "
        f"radius={r_obj * 1000:.2f} mm, ray_RMS={ray_rms * 1000:.2f} mm | "
        f"KEPT {len(kept_stems)}/{len(frames_info)}",
        flush=True,
    )
    return {
        "stage": stage_name,
        "total": len(frames_info),
        "kept_count": len(kept_stems),
        "kept_stems": kept_stems,
        "object_center_m": c_obj.tolist(),
        "object_radius_m": float(r_obj),
        "ray_rms_mm": round(ray_rms * 1000.0, 3),
        "frames": rows,
    }


def main():
    ap = argparse.ArgumentParser(description="Undistort VRSER capture + SAM 3 object/gripper masks + frame curation.")
    ap.add_argument("--capture-dir", type=Path, required=True, help="Capture directory (contains stage_1_nero, stage_2_piper, handover_transform.json)")
    ap.add_argument("--out-dir", type=Path, required=True, help="Working output directory for masks & curated_manifest.json")
    ap.add_argument("--sam3-weights", type=str, required=True, help="Local path or HuggingFace ID for SAM 3 weights")
    ap.add_argument("--prompt", type=str, default="object", help="Primary SAM 3 text prompt for the target object (e.g. 'cube', 'box', 'tennis ball')")
    ap.add_argument("--fallback-prompts", type=str, default="box,block,object", help="Comma-separated fallback prompts")
    ap.add_argument("--dilate-px", type=int, default=6, help="Gripper ignore mask dilation radius in pixels")
    ap.add_argument("--min-vis-ratio", type=float, default=0.42, help="Minimum visible object ratio vs 75th percentile frame")
    ap.add_argument("--max-ray-err-mm", type=float, default=5.0, help="Maximum ray triangulation error in mm")
    args = ap.parse_args()

    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    model, proc = _load_sam3(args.sam3_weights)
    fallbacks = [s.strip() for s in args.fallback_prompts.split(",") if s.strip()]

    stages = {}
    for stage_name in ("stage_1_nero", "stage_2_piper"):
        if (args.capture_dir / stage_name / "transforms.json").is_file():
            stages[stage_name] = process_stage(
                stage_name,
                args.capture_dir,
                args.out_dir,
                model,
                proc,
                prompt=args.prompt,
                fallback_prompts=fallbacks,
                dilate_px=args.dilate_px,
                min_vis_ratio=args.min_vis_ratio,
                max_ray_err_mm=args.max_ray_err_mm,
            )

    ho_path = args.capture_dir / "handover_transform.json"
    T_ho = np.eye(4, dtype=np.float64)
    if ho_path.is_file():
        ho = json.loads(ho_path.read_text(encoding="utf-8"))
        T_ho = np.asarray(ho["tcp_nero_from_tcp_piper"], dtype=np.float64)

    manifest = {
        "created_at": time.time(),
        "elapsed_s": round(time.time() - t0, 1),
        "capture_dir": str(args.capture_dir.resolve()),
        "prompt": args.prompt,
        "T_nero_from_piper_kinematic": T_ho.tolist(),
        **stages,
    }
    manifest_path = args.out_dir / "curated_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Saved {manifest_path} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
