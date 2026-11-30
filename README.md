# VRSER

基于双臂机械臂（PiPER + NERO）和固定 RealSense D455 相机的自动多视角采图、空中交接与 3DGS 重建系统。

## 流程

```mermaid
flowchart LR
    A[双臂手眼与闭环标定] --> B[NERO 抓取并拍 48 视角]
    B --> C[双臂空中 90° 交接]
    C --> D[PiPER 补拍 48 视角]
    D --> E[SAM 3 物体与夹爪掩码]
    E --> F[单阶段 3DGS + 双向对齐]
    F --> G[360° 联合 3DGS 与网格导出]
```

## 阶段成果

### 1. 双臂自动采图与交接工作台

已跑通全自动 96 视角采集流程（NERO 48 帧 + 空中交接 + PiPER 48 帧），包含轨迹/碰撞预览、D455 手动曝光锁定以及标准 `transforms.json` 导出。

![双臂工作台](docs/assets/workbench.jpg)

### 2. SAM 3 掩码分割与双臂视角对齐

绿色为目标物体，红色为膨胀后的夹爪忽略掩码（防止训练时在物体表面挖洞）。按可见面积与边缘误差筛掉 19 张差帧，保留 77 帧训练，并通过双向特征对齐修正交接时的微滚转。

![SAM 3 双掩码](docs/assets/sam3_masks.jpg)

![双向对齐核验](docs/assets/align_check.jpg)

### 3. 360° 3DGS 重建效果（12 视角转盘）

使用 77 帧双臂视角联合训练，导出 60,000 个高斯基元及 13.3 万面 TSDF 网格，外包围盒 `66.1 × 65.0 × 65.1 mm`，去除夹爪噪点后字迹与接缝基本闭合。

![360° 3DGS 转盘](docs/assets/turntable_360.jpg)

### 4. PiPER 单臂对照（31.2 dB）

仅用 PiPER 36 帧单独训练时，无遮挡侧（如 `Eq 315°`）字迹较清晰，但左右 `90° / 270°` 存在夹爪压住的盲区；合并后变糊主要由网球被双臂正交捏扁（`3.7 mm`）及机械臂外参误差导致。

![PiPER 单臂转盘](docs/assets/turntable_piper.jpg)

### 5. 刚性方块实测（固定大臂单向腕旋 + 360° 联合 30.76 dB）

改用刚性带字长方体，并采用**固定大臂、仅单向旋转手腕轴**（NERO J5 `311°` / PiPER J6 `235°`，每臂 36 帧，经 SAM 3 筛帧保留 42 帧）后，消除软体捏扁与大臂晃动，**360° 联合 3DGS 平均 PSNR 提升至 `30.76 dB`（峰值 `35.18 dB`）**，标签手写字迹与矩形棱角清晰无重影（模型已导出至服务端 `output/`，含 `58,246` 面 `.glb/.ply` 网格）。

![刚性方块 360° 3DGS 转盘](docs/assets/box_turntable_360.jpg)

![刚性方块双向对齐核验](docs/assets/box_align_check.jpg)

## 后续改进

- 换刚性不反光物体，拉近相机距离（或改用更高分辨率 RGB 相机）
- 改用大臂固定、手腕单向旋转扫描（`-10° ~ +70°`）减少齿隙并补齐顶部盲区
- 以机械臂 FK 为初值，在物体掩码内加视觉特征 BA 精修相机位姿
- 增加镜头周围柔光补光灯与哑光黑布背景

## 运行

```bash
# 本地安装（机器人控制 + 可视化）
.venv/bin/pip install --no-build-isolation --no-deps -e .

# 启动双臂工作台 (http://127.0.0.1:8770)
.venv/bin/python -m vrser

# 云端 GPU 重建（不含权重，仅需指定本地 SAM 3 权重目录）
python -m vrser.recon.sam3_masks --capture-dir <capture_dir> --out-dir <work_dir> --sam3-weights <sam3_weights> --prompt "cube"
python -m vrser.recon.train_3dgs --work-dir <work_dir> --out-dir <out_dir> --export-mesh

# 启动本地 3DGS 预览 (http://127.0.0.1:18080 / :16006)
.venv/bin/python -m vrser.recon.recon_viewer <out_dir>
```

详细模块说明与操作步骤见 [docs/architecture.md](docs/architecture.md) 和 [docs/operation_guide.md](docs/operation_guide.md)。
