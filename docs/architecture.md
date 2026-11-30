# 系统架构与模块说明

## 1. 总体分层架构

VRSER 采用「分层解耦 + 子进程硬件隔离」架构，确保离线规划、Web 可视化与实时 CAN 运动控制互不阻塞，且所有实机运动均受单文件锁 `records/motion.lock` 保护。

```mermaid
flowchart TB
    UI["vrser.ui (Viser Web 工作台 :8770)<br/>app / pick_panel / tcp_control / workspace_cloud"]
    PLAN["vrser.planning (离线轨迹与视角规划)<br/>motion_planning / pick_planner / multiview_planner / handover_planner"]
    EXEC["vrser.execution (任务编排执行)<br/>pick_executor (5阶段单锁 Worker)"]
    KIN["vrser.kinematics (运动学与碰撞)<br/>kinematics / collisions / joint_trajectory"]
    HW["vrser.hardware (底层通信与驱动)<br/>can_reader / bridge / connections / control_enable / motion_driver"]
    CAL["vrser.calibration (标定工具)<br/>calibration_core / calibration_workbench / gripper_calibration / gripper_workbench"]
    RECON["vrser.recon (重建结果预览 :18080 / :16006)<br/>recon_viewer (Viser 原生 3DGS + 转盘页)"]

    UI --> PLAN
    UI --> EXEC
    UI --> HW
    PLAN --> KIN
    EXEC --> PLAN
    EXEC --> HW
    EXEC --> CAL
    HW --> KIN
    CAL --> HW
    CAL --> KIN
```

---

## 2. 子包职责清单

| 子包 | 模块 | 核心职责 |
|---|---|---|
| `vrser.paths` | `paths.py` | 统一管理 `PROJECT_ROOT`、`CONFIG_DIR`、`MODELS_DIR`、`RECORDS_DIR` 及 `config_file()` 回退查找 |
| `vrser.hardware` | `can_reader.py`, `bridge.py`, `connections.py`, `control_enable.py`, `motion_driver.py` | SocketCAN 只读反馈解析、双臂实时状态缓存、受保护的使能/失能子进程、官方 `pyAgxArm` 实机轨迹下发 |
| `vrser.kinematics` | `kinematics.py`, `collisions.py`, `joint_trajectory.py` | URDF 正运动学、连杆凸包与 D455 支撑杆 FCL 碰撞检测、C² 平滑拐角与时间参数化 |
| `vrser.planning` | `motion_planning.py`, `pick_planner.py`, `multiview_planner.py`, `handover_planner.py` | 避障点到点路径规划、顶抓位姿求解、48 视角/臂球面扫描规划、双臂交接完整轨迹规划 |
| `vrser.execution` | `pick_executor.py` | 孤立子进程下串行执行抓取 → NERO 扫拍 → 空中交接 → PiPER 扫拍 → 放置回零，并同步触发 D455 无损采图 |
| `vrser.calibration` | `calibration_core.py`, `calibration_workbench.py`, `gripper_calibration.py`, `gripper_workbench.py` | 双臂外参/手眼/闭环标定数学求解与 Web UI；夹爪宽度映射与力控阈值标定 |
| `vrser.ui` | `app.py`, `pick_panel.py`, `tcp_control.py`, `workspace_cloud.py` | Viser 双臂数字孪生主界面、双臂拍摄交接交互面板、TCP 点动回零与工作区点云预览 |
| `vrser.recon` | `sam3_masks.py`, `train_3dgs.py`, `recon_viewer.py` | GPU 端 SAM 3 物体/夹爪双掩码与筛帧、Omni-Scan 3DGS 训练对齐与网格导出、本地 Viser 3DGS 预览器（`:18080 / :16006`） |

---

## 3. 子进程与并发安全约定

所有会下发 CAN 控制帧或执行长耗时规划的模块，均通过 `sys.executable -m vrser.<subpkg>.<mod>` 启动独立子进程：

- `vrser.hardware.control_enable`：机械臂使能 / 失能
- `vrser.hardware.motion_driver --worker`：单臂点动 / 回零运动执行
- `vrser.planning.motion_planning`：TCP 目标轨迹离线规划
- `vrser.planning.handover_planner`：双臂拍摄与交接轨迹离线规划
- `vrser.execution.pick_executor --worker`：完整 5 阶段双臂采图与交接实机执行

所有实机执行器在运行期间持有 `records/motion.lock` 文件排他锁，防止双臂控制指令并发冲突。
