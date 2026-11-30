# 操作手册（标定 / 双臂采图 / 3DGS 预览）

## 1. 日常启动与状态检查

```bash
# 查看主工作台与 D455 相机服务状态
systemctl --user status vrser.service
systemctl --user status piperlab-calibration.service

# 重启 VRSER 主服务
systemctl --user restart vrser.service
```

访问地址：
- VRSER 双臂工作台：`http://127.0.0.1:8770`
- 本地 3DGS 实时预览：`http://127.0.0.1:18080`
- 12 视角转盘展示页：`http://127.0.0.1:16006`

---

## 2. 双臂全自动多视角采集流程

1. 打开 `http://127.0.0.1:8770`，切换至 **「双臂拍摄交接」** 标签页；
2. 确认两臂 CAN 状态在线并使能（如未使能在左侧连接状态栏一键使能）；
3. 设置 `每臂拍摄张数`（默认 48，即双臂共 96 视角）与停稳静置时间（默认 `0.35 s`）；
4. 点击 **「调优并锁定 D455 手动曝光/白平衡 (50Hz)」** 消除照明闪烁；
5. 点击 **「规划双臂拍摄与交接轨迹」**，通过 3D 预览与时间轴滑块检查轨迹、碰撞及虚拟相机视锥；
6. 确认无误后点击 **「确认执行（实机）」**，系统将自动完成：
   - Stage 1：NERO 抓取 → 48 视角球面扫拍 → 归位交接点
   - Handover：PiPER 90° 接手并记录实测 `handover_transform.json` → NERO 松手回零
   - Stage 2：PiPER 48 视角补拍 → 放置物体并回零
7. 采集产物自动保存于 `records/captures/cap-<timestamp>/`，包含：
   - `stage_1_nero/` 与 `stage_2_piper/`（`images/*.png`, `depth/*.png`, `frames.jsonl`, `transforms.json`）
   - `handover_transform.json`、`combined_transforms.json`、`camera_settings.json`、`calibration_snapshot.json`

---

## 3. 标定工作台（按需运行）

当更换机械臂安装位置、相机支架或夹爪指尖时，运行对应独立标定工作台：

```bash
# 双臂手眼与闭环标定（更新 config/calibration.json）
.venv/bin/python -m vrser.calibration.calibration_workbench

# 夹爪宽度与力控标定（更新 config/gripper_calibration.json 与 records/gripper-force-calibration.json）
.venv/bin/python -m vrser.calibration.gripper_workbench
```

---

## 4. 云端 GPU 轻量化 3DGS 训练（不含权重）

在任意带 NVIDIA GPU 的机器（如 AutoDL RTX 5090）上安装本项目及 `[recon]` 可选依赖后，只需指定本地 SAM 3 权重目录即可两步跑完：

```bash
pip install -e ".[recon]"

# 1. 去畸变 + SAM 3 物体/夹爪双掩码 + 自动筛帧
python -m vrser.recon.sam3_masks \
  --capture-dir /path/to/cap-<id> \
  --out-dir /path/to/work/<id> \
  --sam3-weights /path/to/sam3-weights \
  --prompt "cube"

# 2. Omni-Scan 3DGS 训练 + 双向对齐 + 导出转盘图 / 3DGS / 网格
python -m vrser.recon.train_3dgs \
  --work-dir /path/to/work/<id> \
  --out-dir /path/to/work/<id>/omniscan_out \
  --export-mesh
```

---

## 5. 本地查看 3DGS 重建结果

将云端训练输出的 `omniscan_v2/` 目录（包含 `splats_web.npz`、`omni_report.json`、`turntable_12view.jpg`，可选 `piper_splats.npz`、`tennis_ball_mesh.ply`）放至 `records/reconstructions/<capture_id>/omniscan_v2/`，启动预览器：

```bash
.venv/bin/python -m vrser.recon.recon_viewer \
  records/reconstructions/cap-20261129T230115-166626/omniscan_v2 \
  --viser-port 18080 --qa-port 16006
```
