# HAIC rx_p2_27dof_0721 适配说明

本文记录 HAIC 从 G1/TienKung 扩展到 rx_p2_27dof_0721 时涉及的代码、配置和 motion 数据变化，并给出 `move_mybox` 任务的完整使用流程。

当前支持状态：

| 机器人 | 资产格式 | 已接入任务 | 状态 |
| --- | --- | --- | --- |
| G1 | USD | `cfg/task/G1/haic/` 下 11 个任务 | 仓库原生支持 |
| TienKung | URDF | `TienKung/haic/move_mybox` | 已完成 |
| rx_p2_27dof_0721 | URDF | `RxP2/haic/move_mybox` | 已完成 |

rx_p2 当前只适配了 `move_mybox`。G1 的 cart、wheelchair 等任务需要独立的任务 YAML、motion retarget 和接触位置调整才能移植。

## 环境要求

与主 [README.md](README.md) 一致：

- Python 3.11
- Isaac Sim 5.1.0
- Isaac Lab v2.3.2
- NVIDIA GPU 及对应驱动
- `pip install -e .` 已执行

retarget 脚本还依赖 MuJoCo（≥3.8）、NumPy 和 SciPy。以下命令均假设当前目录是 HAIC 仓库根目录。

## rx_p2 与 G1 / TienKung 的主要差异

| 项目 | G1 | TienKung | rx_p2_27dof_0721 |
| --- | --- | --- | --- |
| 资产入口 | `assets/g1.py` | `assets/tienkung.py` | `assets/rx_p2.py` |
| 资产格式 | USD（仓库内） | URDF（外部路径） | URDF（外部路径） |
| 注册名 | `g1` | `tienkung` | `rx_p2` |
| Isaac 关节数 | 29 | 20 | 27 |
| 关节命名前缀 | `left_` / `right_` | `_{l\|r}_` 后缀 | `[rl]_` 前缀 |
| 腰部关节 | 3 DoF | 无 | 3 DoF（waist_yaw/roll/pitch） |
| 手腕关节 | 每侧 3 DoF（roll/pitch/yaw） | 无 | 每侧 2 DoF（roll/pitch，无 yaw） |
| 根部 body | `pelvis` | `pelvis` | `base_link` |
| 足端 body | `left/right_ankle_roll_link` | `ankle_roll_l/r_link` | `l/r_ankle_roll_link` |
| 手端 body | `left/right_wrist_yaw_link` | `left_hand` / `right_hand` | `l/r_wrist_pitch_link` |
| 手端碰撞体 | 资产自带 | 运行时添加 r=0.05 球 | 运行时添加 r=0.03 球 |
| 初始 root 高度 | 0.76 m | 0.89 m | 0.65 m |
| qpos=0 站立高度 | — | — | 0.524 m |
| 总质量 | — | — | 19.475 kg |

以上命名差异统一覆盖在：

- `cfg/task/base/hdmi-rx_p2-base.yaml`
- `cfg/task/RxP2/haic/move_mybox.yaml`

## 新增文件一览

| 文件 | 作用 |
| --- | --- |
| `active_adaptation/assets/rx_p2.py` | `RX_P2_CFG` — URDF 路径、27 关节 actuator 组、初始姿态 |
| `active_adaptation/assets/__init__.py` | 注册 `"rx_p2": RX_P2_CFG` |
| `cfg/task/base/hdmi-rx_p2-base.yaml` | rx_p2 专用基础 config — 关节/body 正则、reward、termination 等 |
| `cfg/task/RxP2/haic/move_mybox.yaml` | `RxP2TrackMyBox` 任务配置 |
| `scripts/retarget_g1_object_to_rx_p2.py` | G1 → rx_p2 MuJoCo IK retarget 脚本 |
| `data/motion/rx_p2/mirobotA/box_1/` | 已生成的 rx_p2 motion 数据 |

## 机器人资产

### URDF 路径

`active_adaptation/assets/rx_p2.py` 默认路径：

```text
/home/sia_luo/Project/mondo-ai/md_assets/rx_p2_27dof_0721/rx_p2_27dof_0721.urdf
```

路径变更时通过环境变量覆盖，无需改源码：

```bash
export RX_P2_URDF=/absolute/path/to/rx_p2_27dof_0721.urdf
```

### 关节结构

| 关节组 | 关节名（regex） | 数量 | effort (Nm) | vel (rad/s) |
| --- | --- | --- | --- | --- |
| legs | `[rl]_hip_pitch/roll_joint`、`[rl]_knee_joint` | 6 | 40.6 | 10 |
| hip_yaw | `[rl]_hip_yaw_joint` | 2 | 18.4 | 13.7 |
| feet | `[rl]_ankle_pitch/roll_joint` | 4 | 36.8 | 13.7 |
| waist_yaw | `waist_yaw_joint` | 1 | 40.6 | 10 |
| waist | `waist_roll/pitch_joint` | 2 | 36.8 | 13.7 |
| arms | `[rl]_shoulder_pitch/roll/yaw_joint`、`[rl]_elbow_joint` | 8 | 18.4–40.6 | 10–13.7 |
| wrists | `[rl]_wrist_roll/pitch_joint` | 4 | 18.4 | 13.7 |

PD 增益由 TienKung 验证参数按 effort 比例缩放，例如腿部髋关节 k=100、踝关节 k=20、肩关节 k=50。

## Motion 数据

### 文件结构

```text
data/motion/rx_p2/mirobotA/box_1/
├── meta.json
└── motion.npz
```

`meta.json` 核心字段：

```json
{
  "body_names": ["base_link", "waist_yaw_link", ..., "l_wrist_pitch_link", "mybox"],
  "joint_names": ["waist_yaw_joint", ..., "l_ankle_roll_joint"],
  "contact_body_names": [
    "l_ankle_roll_link",
    "r_ankle_roll_link",
    "l_wrist_pitch_link",
    "r_wrist_pitch_link"
  ],
  "fps": 50.0
}
```

### 当前数据统计

| 项目 | 值 |
| --- | --- |
| 帧数 | 548 帧（含放箱后 2× 减速恢复 + 50 帧静态站立） |
| 源数据 | G1 `box_1`，410 帧，50 fps |
| 关节数 | 27 |
| robot body 数 | 28 + 1（mybox） |
| 有效接触帧 | 251 帧（继承自 G1 源） |
| 左脚接触 | 548 帧 |
| 右脚接触 | 541 帧 |
| IK target RMS | 平均 ~0.08 m |

### 接触参数（已写入任务 YAML）

```yaml
contact_eef_pos_offset:           # wrist_pitch_link 局部坐标系下手心接触中心
  - [ 0.00993, -0.01108, -0.00194]  # 左手
  - [ 0.00990,  0.01096,  0.00261]  # 右手

contact_target_pos_offset:        # 箱体局部坐标系下左右侧面接触点
  - [-0.12074,  0.18000,  0.02954]  # 左侧
  - [-0.09144, -0.18000,  0.06543]  # 右侧
```

## 从 G1 重新生成 motion 数据

如果需要更改 retarget 参数或源数据，重新运行：

```bash
python scripts/retarget_g1_object_to_rx_p2.py \
    --source data/motion/g1/mirobotA/box_1 \
    --output data/motion/rx_p2/mirobotA/box_1
```

重新生成后，将终端输出的 `contact_eef_offsets` 和 `surface_contact_anchors` 手动更新到 `cfg/task/RxP2/haic/move_mybox.yaml`。

### 常用参数

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--hand-collider-radius` | 0.03 | 手端 collider 物理半径（m） |
| `--hand-contact-clearance` | 0.015 | 手心到箱体表面的参考间距（m） |
| `--object-smoothing-window` | 11 | 接触段 object 姿态平滑窗口（帧） |
| `--motion-smoothing-window` | 21 | root/joint/foot 轨迹平滑窗口（帧） |
| `--joint-limit-factor` | 0.9 | IK 可用关节范围比例 |
| `--post-release-time-scale` | 2.0 | 放箱后恢复动作时长倍率（范围 [1, 2]） |
| `--post-release-hold-frames` | 50 | 末尾追加的静态站立帧数 |
| `--mjcf` | 默认 MJCF 路径 | rx_p2 MuJoCo 模型路径 |

快速验证脚本和 MJCF 可用性（只处理 2 帧）：

```bash
python scripts/retarget_g1_object_to_rx_p2.py \
    --source data/motion/g1/mirobotA/box_1 \
    --output /tmp/rx_p2-retarget-smoke \
    --max-frames 2 \
    --max-nfev 2
```

## 使用流程

### 1. 回放 motion（验证数据正确性）

```bash
python scripts/play.py \
    algo=ppo_haic_train \
    task=RxP2/haic/move_mybox \
    task.num_envs=1 \
    task.command.replay_motion=true
```

无窗口模式：

```bash
python scripts/play.py \
    algo=ppo_haic_train \
    task=RxP2/haic/move_mybox \
    task.num_envs=1 \
    headless=true \
    wandb.mode=disabled \
    +task.command.replay_motion=true
```

### 2. 小规模训练冒烟测试

用 64 个环境完成一轮 PPO 更新，确认配置无误：

```bash
python scripts/train.py \
    algo=ppo_haic_train \
    task=RxP2/haic/move_mybox \
    task.num_envs=64 \
    total_frames=2048 \
    save_interval=-1 \
    eval_render=false \
    wandb.mode=disabled
```

### 3. Teacher policy 训练

```bash
python scripts/train.py \
    algo=ppo_haic_train \
    task=RxP2/haic/move_mybox \
    task.num_envs=256 \
    exp_name=rx_p2-box-v1 \
    wandb.mode=online
```

根据显存逐步增加 `task.num_envs`，不要直接使用基础配置中的 4096。

### 4. Student policy 微调

```bash
python scripts/train.py \
    algo=ppo_haic_finetune \
    task=RxP2/haic/move_mybox \
    task.num_envs=256 \
    checkpoint_path=run:<teacher-wandb-run-path> \
    exp_name=rx_p2-box-student-v1 \
    wandb.mode=online
```

本地 checkpoint 路径：

```bash
python scripts/train.py \
    algo=ppo_haic_finetune \
    task=RxP2/haic/move_mybox \
    task.num_envs=256 \
    checkpoint_path=/absolute/path/to/checkpoint_final.pt \
    exp_name=rx_p2-box-student-v1 \
    wandb.mode=disabled
```

### 5. 评估 checkpoint

```bash
# teacher
python scripts/play.py \
    algo=ppo_haic_train \
    task=RxP2/haic/move_mybox \
    checkpoint_path=run:<teacher-wandb-run-path>

# student
python scripts/play.py \
    algo=ppo_haic_finetune \
    task=RxP2/haic/move_mybox \
    checkpoint_path=run:<student-wandb-run-path>
```

## 扩展其他任务

rx_p2 目前只适配了 `move_mybox`。新增任务步骤：

1. 新建 `cfg/task/RxP2/haic/<task>.yaml`，参考 `G1/haic/<task>.yaml` 结构，`defaults` 改为 `/task/base/hdmi-rx_p2-base`。
2. 运行 retarget 脚本生成对应 motion 数据（若源数据存在）。
3. 将 retarget 输出的 `contact_eef_offsets` 和 `surface_contact_anchors` 填入任务 YAML。
4. 按"使用流程"依次执行 replay → 冒烟训练 → 正式训练。

## 常见问题

### 找不到 URDF

```bash
export RX_P2_URDF=/absolute/path/to/rx_p2_27dof_0721.urdf
```

### retarget 时 `nq` 校验失败

```text
ValueError: Expected rx_p2 nq=34, got X
```

确认使用的是 rx_p2_27dof_0721 的 MJCF（27 个关节 + 7 自由度浮动基座 = nq 34）。若使用了其他版本的 MJCF，通过 `--mjcf` 指定正确路径。

### `body_contact` 报 shape 错误

检查源 G1 数据的 `meta.json` 是否包含 `contact_body_names`。老格式 G1 数据缺少该字段时，retarget 脚本会自动使用 8 列 `LEGACY_G1_CONTACT_BODY_NAMES`，与 `body_contact.shape[-1]=8` 匹配。

### 手端接触奖励始终为零

依次检查：

- `contact_sensor_prim_path` 是否覆盖 `[rl]_wrist_pitch_link`
- `contact_eef_body_name` 是否为 `[l_wrist_pitch_link, r_wrist_pitch_link]`
- motion 中 `object_contact` 和 `body_contact` 在接触帧是否为真
- `contact_eef_pos_offset` 是否已从 retarget 输出更新

### 训练时 root body 相关 reward 或 termination 报错

`hdmi-base.yaml` 默认 root 为 `pelvis` 和 `torso_link`。rx_p2 的 `hdmi-rx_p2-base.yaml` 已将所有相关字段覆盖为 `base_link`。若仍报错，确认任务 YAML 的 `defaults` 指向的是 `/task/base/hdmi-rx_p2-base` 而不是 `hdmi-base`。
