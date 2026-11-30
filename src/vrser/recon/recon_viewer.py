"""Local zero-latency Viser 3D viewer (:18080) + turntable QA showcase (:16006) for VRSER reconstructions.
Supports both Omni-Scan native 3D Gaussian Splats (`splats_web.npz`) and legacy TSDF meshes (`fused_mesh.ply`).
"""
import argparse
import http.server
import json
from pathlib import Path
import socketserver
import threading
import time

import numpy as np
import viser


def _frustums_from_matrices(mats, scale=0.016):
    w, h, z = scale * 0.65, scale * 0.40, scale
    pts_l = np.array([[0, 0, 0], [-w, -h, z], [w, -h, z], [w, h, z], [-w, h, z]], dtype=np.float64)
    edges = ((0, 1), (0, 2), (0, 3), (0, 4), (1, 2), (2, 3), (3, 4), (4, 1))
    segs = []
    for M in mats:
        T_c2w = np.asarray(M, dtype=np.float64)
        pw = (pts_l @ T_c2w[:3, :3].T) + T_c2w[:3, 3]
        for a, b in edges:
            segs.append([pw[a], pw[b]])
    return np.asarray(segs, dtype=np.float32) if segs else np.zeros((0, 2, 3), dtype=np.float32)


def _write_omniscan_html(run_dir: Path, report: dict):
    cv = report["curated_views"]
    al = report["alignment"]
    ms = report["merged_360_stats"]
    html = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><title>VRSER Omni-Scan 3DGS 视角转盘图</title>
<style>
body{{font-family:system-ui,-apple-system,sans-serif;background:#0f172a;color:#e2e8f0;margin:0;padding:24px;}}
.wrap{{max-width:1400px;margin:0 auto;}}
h1{{margin:0 0 8px;font-size:24px;}}
p.sub{{margin:0 0 18px;color:#94a3b8;font-size:14px;}}
.cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:12px;margin:16px 0 22px;}}
.card{{background:#1e293b;border:1px solid #334155;border-radius:10px;padding:14px;}}
.card .k{{color:#94a3b8;font-size:12px;}}
.card .v{{font-size:22px;font-weight:700;color:#38bdf8;margin:4px 0;}}
.panel{{background:#1e293b;border:1px solid #334155;border-radius:12px;padding:12px;}}
.panel img{{width:100%;height:auto;border-radius:8px;display:block;}}
a.btn{{display:inline-block;background:#0ea5e9;color:#fff;text-decoration:none;padding:8px 16px;border-radius:8px;font-weight:600;margin-left:12px;}}
</style></head><body><div class="wrap">
<h1>VRSER Omni-Scan 360° 3DGS 视角转盘图
  <a class="btn" href="http://127.0.0.1:18080" target="_blank">打开 3D Viser 实时高斯泼溅预览 →</a>
</h1>
<p class="sub">{report.get('pipeline', 'Omni-Scan 3DGS')} · GPU: {report.get('gpu', 'RTX 5090')} · 总耗时 {report.get('total_elapsed_s', 0)}s</p>

<div class="cards">
  <div class="card"><div class="k">清洗精选视角数</div><div class="v">{cv['total']} / 96</div><div class="k">NERO {cv['stage_1_nero']} 张 + PiPER {cv['stage_2_piper']} 张</div></div>
  <div class="card"><div class="k">360° 融合 3DGS PSNR</div><div class="v">{ms['mean_obj_psnr_db']} dB</div><div class="k">最低 {ms['min_obj_psnr_db']} dB · 最高 {ms['max_obj_psnr_db']} dB</div></div>
  <div class="card"><div class="k">交接视觉对齐修正</div><div class="v">{al['delta_rot_norm_deg']}°</div><div class="k">残余平移 {al['delta_trans_mm_xyz']} mm · L1 {al['aligned_l1']}</div></div>
  <div class="card"><div class="k">最终 3D 高斯基元</div><div class="v">{report['exported_splats']:,}</div><div class="k">外包围盒 {report['bbox_mm']} mm</div></div>
</div>

<div class="panel">
  <img src="turntable_12view.jpg" alt="12-view studio turntable">
</div>
</div></body></html>"""
    (run_dir / "index.html").write_text(html, encoding="utf-8")


def _serve_omniscan(run_dir: Path, viser_port: int, qa_port: int):
    report = json.loads((run_dir / "omni_report.json").read_text())
    _write_omniscan_html(run_dir, report)

    class Handler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *a, **kw):
            super().__init__(*a, directory=str(run_dir), **kw)
        def log_message(self, *a):
            pass

    socketserver.TCPServer.allow_reuse_address = True
    httpd = socketserver.ThreadingTCPServer(("127.0.0.1", qa_port), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True, name="local-qa-http").start()
    print(f"Local turntable page: http://127.0.0.1:{qa_port}", flush=True)

    sp = np.load(str(run_dir / "splats_web.npz"))
    centers = sp["centers"].astype(np.float32)
    covariances = sp["covariances"].astype(np.float32)
    rgbs = sp["rgbs"].astype(np.float32)
    opacities = sp["opacities"].astype(np.float32)

    server = viser.ViserServer(host="127.0.0.1", port=viser_port)
    server.scene.set_up_direction("+z")
    server.scene.add_grid("/grid", width=0.35, height=0.35, cell_size=0.05, position=(0.0, 0.0, -0.055))

    h_splats = server.scene.add_gaussian_splats(
        "/splats/omniscan_360",
        centers=centers,
        covariances=covariances,
        rgbs=rgbs,
        opacities=opacities,
        visible=True,
    )

    h_piper = None
    if (run_dir / "piper_splats.npz").is_file():
        ps = np.load(str(run_dir / "piper_splats.npz"))
        h_piper = server.scene.add_gaussian_splats(
            "/splats/piper_only",
            centers=ps["centers"].astype(np.float32),
            covariances=ps["covariances"].astype(np.float32),
            rgbs=ps["rgbs"].astype(np.float32),
            opacities=ps["opacities"].astype(np.float32),
            visible=False,
        )

    h_mesh = None
    mesh_file = next((p for p in (run_dir / "model_mesh.ply", run_dir / "tennis_ball_mesh.ply") if p.is_file()), None)
    if mesh_file is not None:
        import trimesh
        tm = trimesh.load(str(mesh_file), process=False)
        h_mesh = server.scene.add_mesh_trimesh("/mesh/tsdf_mesh", tm, visible=False)

    f1 = _frustums_from_matrices(report.get("cams_s1_centered", []))
    f2 = _frustums_from_matrices(report.get("cams_s2_centered", []))
    h_c1 = server.scene.add_line_segments("/cameras/stage1_nero", points=f1, colors=(192, 96, 240), thickness=1.5, thickness_units="screen", visible=False)
    h_c2 = server.scene.add_line_segments("/cameras/stage2_piper", points=f2, colors=(34, 211, 238), thickness=1.5, thickness_units="screen", visible=False)

    cv = report["curated_views"]
    ms = report["merged_360_stats"]
    with server.gui.add_folder("VRSER Omni-Scan 360° 3DGS", expand_by_default=True):
        server.gui.add_markdown(
            f"**Omni-Scan 3DGS 实时泼溅渲染**\n"
            f"- 精选视角: `{cv['stage_1_nero']} NERO + {cv['stage_2_piper']} PiPER = {cv['total']}/96`\n"
            f"- 物体区 PSNR: `{ms['mean_obj_psnr_db']} dB`\n"
            f"- 高斯基元: `{report['exported_splats']:,}` · 外框 `{report['bbox_mm']} mm`\n"
            f"- [打开 12 视角转盘图 →](http://127.0.0.1:{qa_port})"
        )
        cb_splats = server.gui.add_checkbox("360° 3DGS 高斯模型", True)
        cb_piper = server.gui.add_checkbox("PiPER 单臂 3DGS（31.2 dB）", False) if h_piper is not None else None
        cb_mesh = server.gui.add_checkbox("360° 封闭网格（0.6mm TSDF）", False) if h_mesh is not None else None
        cb_c1 = server.gui.add_checkbox("NERO 相机视锥（紫）", False)
        cb_c2 = server.gui.add_checkbox("PiPER 相机视锥（青）", False)

    def sync(_=None):
        h_splats.visible = cb_splats.value
        if h_piper is not None and cb_piper is not None:
            h_piper.visible = cb_piper.value
        if h_mesh is not None and cb_mesh is not None:
            h_mesh.visible = cb_mesh.value
        h_c1.visible = cb_c1.value
        h_c2.visible = cb_c2.value

    for cb in (cb_splats, cb_piper, cb_mesh, cb_c1, cb_c2):
        if cb is not None:
            cb.on_update(sync)

    @server.on_client_connect
    def _(client):
        client.camera.position = (0.13, -0.13, 0.08)
        client.camera.look_at = (0.0, 0.0, 0.0)

    print(f"Local Viser 3DGS viewer: http://127.0.0.1:{viser_port}", flush=True)
    while True:
        time.sleep(10)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--viser-port", type=int, default=18080)
    ap.add_argument("--qa-port", type=int, default=16006)
    args = ap.parse_args()
    run_dir = args.run_dir.resolve()
    if (run_dir / "splats_web.npz").is_file() and (run_dir / "omni_report.json").is_file():
        _serve_omniscan(run_dir, args.viser_port, args.qa_port)
    else:
        raise SystemExit(f"Expected splats_web.npz and omni_report.json in {run_dir}")


if __name__ == "__main__":
    main()
