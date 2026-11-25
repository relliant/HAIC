# HAIC 集群训练日志

在 Mondo AI 集群（`baidu_4090`，单卡）上跑 rx_p2 / G1 的 HAIC 训练，记录每次 iteration 的改动、动机、结果。

**平台文档**：[~/Tools/cluster/mondo-cluster-training.md](~/Tools/cluster/mondo-cluster-training.md)

---

## 关键 finding 汇总

发现顺序即失败-修复的时间线。

### F1. `motion.npz` 里 box 的 xy 未按 LEG_SCALE 缩放（真 bug）

**位置**：[scripts/retarget_g1_object_to_rx_p2_slope.py](scripts/retarget_g1_object_to_rx_p2_slope.py) 原实现

**症状**：retarget 输出的 rx_p2 motion 里，mybox 的世界坐标仍是 G1 原尺度（前几十帧 box 在 x=0.50 静止），rx_p2 短臂在同一世界位置只能够到 x≈0.26 → **手到盒子 3D 距离 30cm，`object_contact=1` 但物理上根本没接触**（直到 f149 才真正贴上，晚了 42 帧）。

**修复**：在 [retarget_g1_object_to_rx_p2_slope.py:756](scripts/retarget_g1_object_to_rx_p2_slope.py#L756) 后新增：
```python
# xy 按 pelvis 相对位移 × LEG_SCALE_POS 缩放
_pelvis_xy = source["body_pos_w"][:frame_count, pelvis_source_index_early, :2].astype(np.float64)
_box_rel_xy = source_object_positions[:, :2] - _pelvis_xy
source_object_positions[:, :2] = _pelvis_xy + _box_rel_xy * LEG_SCALE_POS
```

修复后抓握期均距从 12.6cm 降到 4.9cm，主搬运段 2-3cm。

**旧 motion 备份**：`data/motion/rx_p2/mirobotA/box_slope.pre_xy_scale_fix/`。

### F2. `contact_target_pos_offset` 无 bug（我误诊了）

一度以为 [command.py:539](active_adaptation/envs/mdp/commands/hdmi/command.py#L539) 读的 `spawn.scale` 永远是默认 (1,1,1)，需要预乘 0.736。**empirical 测试证明这是错的** —— [spawn.py:302](active_adaptation/assets/spawn.py#L302) 的 clone wrapper 会把 per-env 采样的 `scale` tensor 存回 `cfg.scale`，command.py 读到的正是 `(num_envs, 3)` 张量。yaml 保持原始 `±0.18` 是正确的。

诊断方法（万一未来又怀疑）：在 command.py:539 处加 print，跑一次 shell 类型烟测看输出。

### F3. Reward hacking 是 box_slope 反复失败的核心

同一个 reward config，policy 反复找"手悬盒子附近拿部分分"的 local optimum，`eef_contact_exp` 卡在 0.24~0.27。motion 修完之后 failure mode 从"根本够不到"变成"够到但握不住"（`cum_lost_contact_steps` 从 0.06 涨到 0.25），但曲线整体形态一样。**v5 试图通过提升 contact 权重 + 降低 joint_pos_limits 惩罚来打破这个僵局**。

---

## 全部 runs 一览

按提交时间倒序。所有 run 都在 wandb project `sztu-humanoid/haic`。

| Job ID | Wandb name | Wandb ID | Robot / Task | 状态 | 关键结果 |
|---|---|---|---|---|---|
| **35915** | `tienkung-move-mybox-v4-arm-symmetry` | — | TienKung / move_mybox | SUBMITTED | +F4-3 手臂对称 |
| **35899** | `tienkung-move-mybox-v3-feet-fixed` | — | TienKung / move_mybox | RUNNING | F4-1 F4-2 修完 |
| **35519** | `rx_p2-box-slope-v6-warmstart-mybox` | d53bzccq | RxP2 / box_slope | RUNNING | **v6 warmstart，success 53% ✅** |
| 35520 | `g1-move-mybox-student` | — | G1 / move_mybox | RUNNING | ppo_haic_finetune, 从 g63jajrt |
| 35506 | `g1-box-slope-resume` | — | G1 / box_slope | RUNNING | 从 phijzjwt checkpoint 续训 |
| 35154 | `rx_p2-box-slope-v5-reward-tuned` | urn30wi5 | RxP2 / box_slope | finished | success=0, eef_ct 满分但 obj_err↑ |
| 35143 | `g1-box-slope-baseline` | phijzjwt | G1 / box_slope | finished | success=0.77 |
| 35142 | `g1-move-mybox-baseline` | g63jajrt | G1 / move_mybox | finished | success=0.95 |
| 34801 | `rx_p2-box-slope-v4-motion-only` | xxi4kbk8 | RxP2 / box_slope | finished | success=0, motion 修但 policy 学不出 |
| 34785 | v3 (双缩放污染) | — | RxP2 / box_slope | STOPPED | 数据不可用 |
| 34763 | v2 (yaml 预缩放, 我的误诊) | — | RxP2 / box_slope | STOPPED | 数据不可用 |
| 34440 | `rx_p2-box-slope-v1` (bug 版) | qq8llnbc | RxP2 / box_slope | crashed | success=0 |
| 34439 | `rx_p2-box-4gpu-v1` | tlmxqrv4 | RxP2 / move_mybox | RUNNING | **success ≈ 88% ✅**（teacher, v6 从这里 warmstart） |
| hbmmu63g | `rx_p2-box-student-v1` | hbmmu63g | RxP2 / move_mybox | RUNNING | ppo_haic_finetune, 已收敛坏解 20% |
| qwes7pqf | `rx_p2-box-student-v2-ori-air-tuned` | qwes7pqf | RxP2 / move_mybox | RUNNING | student v2, success 35%+，明显好于 v1 |
| 5naj33rm | `rx_p2-box-lift-v2` | 5naj33rm | RxP2 / move_mybox | crashed | 老 teacher，success 86% |

---

## 按版本记录

### rx_p2 move_mybox 系列

#### Teacher — 34439 (`ppo_haic_train`)

- Job: 34439, Wandb: `rx_p2-box-4gpu-v1`, id=`tlmxqrv4`
- YAML: [jobs/haic_train.yaml](jobs/haic_train.yaml)（单卡, `algo=ppo_haic_train`, 无 checkpoint）
- 起于 2026-08-27 01:11
- 关键节点：
  - 692M frames（~10h）：`success 0`
  - 1.33B frames（~13h）：**`success = 0.84`**
  - 2.59B frames（~24h）：**`success = 0.88`**
- 结论：**第一个从零训通的 rx_p2 任务**。未做任何 config 改动，用仓库 default（`hdmi-rx_p2-base.yaml` + `move_mybox.yaml` 里现有的 anti-hacking overrides）就跑通了。
- 证明**训练链路、rx_p2 asset、move_mybox retarget、reward config 全部可用**。
- 这个 teacher checkpoint（`tlmxqrv4:20000`）被用来 warmstart `rx_p2 box_slope v6` → 是解锁 slope 训练的关键跳板。

#### Student v1 — hbmmu63g (`ppo_haic_finetune`)

- Wandb: `rx_p2-box-student-v1`, id=`hbmmu63g`
- Checkpoint 源：**老 teacher** `5naj33rm`（`rx_p2-box-lift-v2`, 86% success，crashed）
- Config: 仓库 default move_mybox.yaml（同 teacher）
- 结果（167M frames, 22h）：**success 15-20%**（震荡收敛），停止爬升
- 病灶（视觉观察 + wandb metrics）：
  1. **头砸盒子**：`tracking_upper_body_ori = 0.23`（base weight 0.5 太弱），policy 前倾头去凑接触
  2. **左腿踢**：`feet_air_lift` 惩罚区间 `[0.15, 0.30]` 太宽，高抬腿几乎无惩罚
  3. **大步幅**：`feet_air_time.thres = 0.3` 秒 → 大步才拿分
  4. Actor entropy 塌到 -1.6，`mean_std` 0.26 已经锁定
- 判定：**收敛到坏 local optimum**，继续训边际收益接近 0

#### Student v2 — qwes7pqf (`ppo_haic_finetune` + move_mybox reward tuning)

- Wandb: `rx_p2-box-student-v2-ori-air-tuned`, id=`qwes7pqf`
- Checkpoint 源：同 v1（`5naj33rm`）
- 改动仅在 [cfg/task/RxP2/haic/move_mybox.yaml](cfg/task/RxP2/haic/move_mybox.yaml) 的 reward 段：

  | 项 | base default | v2 值 | 治什么 |
  |---|---|---|---|
  | `tracking_upper_body_ori` weight | 0.5 | **1.0** | 头砸盒子 |
  | `tracking_root_ori` weight | 0.5 | **1.0** | 上身前倾 |
  | `feet_air_time.thres` | 0.3 | **0.2** | 大步幅（低阈值让短步也拿分）|
  | `feet_air_lift` window | [0.15, 0.30] | **[0.08, 0.15]** | 甩腿高抬（收窄让高抬受惩罚）|

  也补了 `tracking_upper_body_ori` 的 `body_names` 明确列出 sim 里存在的 upper body 刚体（`waist_pitch_link` / `[rl]_shoulder_pitch_link` / `[rl]_elbow_link` / `[rl]_wrist_pitch_link`，注意 RxP2 URDF 已经把 waist_yaw/roll、shoulder_roll/yaw、wrist_roll 合并成 fixed joint 不出现在 sim 侧）
- 结果对比（相近 frames）：

  | 指标 | v1 @ 182M | v2 @ 206M |
  |---|---|---|
  | success | 0.19 | **0.35 (+78%)** |
  | tracking_upper_body_ori | 0.23 | **0.68 (2.9× ↑)** |
  | tracking_root_ori | 0.28 | **0.70 (2.5× ↑)** |
  | body_ori_error_local（越小越好）| 0.58 | **0.32** |
  | actor/mean_std | 0.25 (锁定) | 0.20 (仍有探索空间) |
- 决定：让 v1 停跑释放显卡，v2 继续训到 500M-1B frames 看能否达到 60%+ success

#### Student v4 — 36134（对齐 G1 v2 的 minimal recipe，从 teacher fresh）

- Wandb: `rx_p2-box-student-v4-g1v2-recipe`
- Checkpoint 源：**teacher `tlmxqrv4`**（88% success）—— **fresh finetune 不 continue**
- 动机：v2 (`qwes7pqf`) / v3 (`36086`) 都不能 sim2real（play 前倾）。原因不是 balance reward 不够，是 **student 的 adapt 模块估计 privileged features 有 ~40% 误差**（priv_loss 卡在 0.40）。用户想先试更简单的 recipe 是否能收敛得更好（少 reward 项 = 少梯度冲突 = adapt 可能收敛得更彻底）
- Recipe：**精简 v3 的过度约束，对齐 G1 v2**：

  | 项 | v3 | v4 | 变化 |
  |---|---|---|---|
  | `tracking_lower_body_pos` weight | 1.0 | 0.5（base）| 去覆盖 |
  | `tracking_upper_body_ori` body_names | 含 waist_pitch_link | 只 shoulder/elbow/wrist | 去 waist |
  | `tracking_waist_ori`（v3 addition）| weight 1.0, sigma 0.3 | 无 | 去掉 |
  | `object_pos_tracking.sigma` | 0.15 | 0.3（base）| 放宽 |
  | `eef_contact_exp.gain` | 1.0 | 1.5（base）| 放宽 |
  | `feet_air_time.soft_discount` | 0.3 | 1.0（对齐 G1 v2）| 放宽 |
- 保留：`tracking_upper_body_ori` weight 1.0 / `tracking_root_ori` weight 1.0 / `feet_air_time.thres 0.2` / `feet_air_lift [0.08, 0.15]`
- 预期观察：
  - training success 可能比 v2/v3 略低（更少 reward pressure）但 **`adapt/priv_loss` 有希望降低**
  - **`ppo_haic_finetune` play** 应该更接近 sim2real 需要的稳定性
  - 如果 v4 训 24-36h 后 `priv_loss < 0.30` 且 finetune-play 能站稳搬箱 → recipe 简化的方向对
  - 如果 v4 依然 priv_loss ~0.40 → 说明**必须做 obs schema 改动**（把 root_linvel_b 等加入 policy obs），reward 层面无解

#### Student v3 — 36086 → 36139（v2 continue + waist tight-sigma tracking）

- Wandb（重跑）: `55-rx_p2-box-student-v3-waist-tight`, id=**`5gorecs7`**
- Checkpoint 源：**v2 (`qwes7pqf`)**（success 52%，不重新从 teacher 起）
- 观察：v2 play 时任务能完成但**搬箱时头/躯干靠近盒子，sim2real 会撞到**

- 诊断（**F6 finding**）：v2 已经把 `waist_pitch_link` 加进 `tracking_upper_body_ori` body_names，但**远远不够压制前倾**：
  1. `tracking_upper_body_ori` 用 `keypoint_ori_tracking_local_product` — 相对 root 的 ori。sigma=1.0（1 rad = 57°）**过宽**：waist 弯 20° 只减 6% reward
  2. 是 **product** 结构，1 个 waist_pitch_link 和 4 个 arm body（shoulder×2, elbow×2, wrist×2 = 6 body）—— waist 信号被稀释到 1/7
  3. 参考里 waist_pitch 全程 mean 1°、max 10.5°；policy 学到的比这大得多
- 修法（**F6 fix**）：在 [cfg/task/RxP2/haic/move_mybox.yaml](cfg/task/RxP2/haic/move_mybox.yaml) 追加一个专用 waist tracking：
  ```yaml
  tracking_waist_ori(keypoint_ori_tracking_local_product):
    body_names: ["waist_pitch_link"]
    weight: 1.0
    sigma: 0.3   # 紧到让 20° waist 弯 → 减 51% reward
  ```
  保持 v2 的 `tracking_upper_body_ori`（还是 sigma=1.0）不动，专用 reward 单独 penalize waist。
- 结果（28h, 3B frames）：**`success = 0.62`**（v2 52% → v3 62%，涨 10 个点），checkpoint_22000 存下

  Job 36086 是最早的 v3，跑了 70M frames 被误停（无 checkpoint）；36139 是恢复 yaml 后重投的同 recipe，实际 v3 数据都在这个 wandb run 里。

#### Student v5 — 37113（v3 continue，冲更高 success）

- Wandb: `rx_p2-box-student-v5-continue-v3`
- Checkpoint 源：**v3 (`5gorecs7`) 的 latest checkpoint_22000**（success 62%）
- 改动：**无**（同 v3 yaml，只换 checkpoint_path）
- 目的：v3 曲线还没收敛完，62% 继续训到 65-70%+
- Slot 管理：这次提交时集群还有 1 slot，没停任何 job

#### Student v6 — 38143（v3 continue + 狠 waist + waist 硬终止）

- Wandb: `rx_p2-box-student-v6-strict-waist`
- Checkpoint 源：**v3 (`5gorecs7`)** latest（67% success @ 6.76B frames）
- 动机：v3 训完 play 依然确定性头砸盒。诊断：v3 的 `tracking_waist_ori` 稳态 0.75（还有 25% 上升空间），sigma 0.3 让 waist 弯 20° 只减 51% —— **约束不够狠**。且 base termination `cum_body_pos_error_local.threshold=0.5m` 太松，头前伸 50cm 都不触发。
- 改动：**加狠 waist 约束（reward + termination 双管）**：

  | 项 | v3 | v6 |
  |---|---|---|
  | `tracking_waist_ori.weight` | 1.0 | **3.0** (3×) |
  | `tracking_waist_ori.sigma` | 0.3 | **0.15** (2× 更紧) |
  | Waist 弯 5° 罚 | −14% | **−46%** |
  | Waist 弯 10° 罚 | −43% | **−89%** |
  | Waist 位置硬终止 | 无 | **`cum_body_pos_error_waist(cum_body_pos_error_local)` body="waist_pitch_link" threshold=0.1** |
- 加终止的语法（**踩坑**）：yaml 里最初写了 `cum_body_pos_error_waist(cum_body_pos_error_local)` —— 想同 reward 一样用 parenthetical instance 语法起新实例。**但 HAIC termination loading 不支持这个语法**（[base.py:314](active_adaptation/envs/base.py#L314) `term_cls = mdp.Termination.registry[key]` —— key 直接查表），报 `KeyError`。修法：直接覆盖 base 的 `cum_body_pos_error_local`，把 body_names 从 `.*` 改到 `waist_pitch_link`，threshold 从 0.5 收到 0.1。副作用：base 对其它 body 的通用 pos 检查失去，但 `cum_body_ori_error_local`（仍 `.*`）+ `cum_body_pos_error`（torso_link 专用）+ object 相关 termination 已覆盖体位漂移的其它模式。
- 预期：
  - `tracking_waist_ori` 稳态从 0.75 → 0.90+（对应 waist 弯 <5°）
  - `cum_body_pos_error_waist` termination frequency 会 spike 然后随训练降低
  - `train/stats/success` 短期可能下降（更严 constraint），长期回升
  - `ppo_haic_finetune` play 头砸盒问题消失
- 实际（3.5h stopped @ 38148）：`success=0.64`, `tracking_waist_ori=2.03`（3× weight 让稳态值飙到 2+，但 waist 姿态实际改善有限），`adapt/priv_loss=0.60`（略差于 v3 的 0.58）。曲线趋近收敛但表现并没有比 v3 更好 → v3-v6 一直卡在 priv_loss ~0.55-0.60 说明 sim2real 瓶颈**不在 reward tuning，而在 adapt 模块无法从 proprioception 完整重建 privileged features**。停 v6 转向 v8。

#### F7. 对照论文（arxiv 2602.11758）实现细节

对齐检查后（详见 [paper 对照 comparison](/tmp/haic_paper.txt)）：

**匹配**：
- Two-stage 结构对齐：`algo=ppo_haic_train`（Stage 1，teacher PPO + L_WM + distill）+ `algo=ppo_haic_finetune`（Stage 2，student PPO + L_WM 继续，EMA world model rollout）
- L_WM 结构对齐（`priv_loss + object_loss`，λ_obj = λ_priv = 1.0 隐式）
- EMA smoothing 对齐（[ppo_haic.py:642-643](active_adaptation/learning/ppo/ppo_haic.py#L642-L643)，τ=0.04）
- 观测空间对齐 Table IX（proprio history steps `[0,1,2,3,4,8]`, priv history `[0..8]`, root_linvel_b, body_pos_b/vel_b/height, applied_action/torque, object state, ref diff local, ref root global 等全对）
- PPO 超参数对齐 Table XII（4096 envs, 32 rollout, 8 minibatches, 3 epochs, γ=0.99, GAE 0.95, clip 0.2, entropy 0.001, max_grad_norm 1.0, desired_kl 0.01, lr 3e-4）
- 网络结构对齐（Actor [512,256,256], Critic [512,256,128], ELU）
- Regularization reward 权重精确匹配（action_rate 0.1, joint_vel 5e-4, joint_pos_limits 10.0, joint_torque_limits 0.01, survival 1.0）

**不匹配（v6 表现停滞的两个可疑点）**：
1. **Distillation loss 用 MSE 而非 KL**：[ppo_haic.py:621](active_adaptation/learning/ppo/ppo_haic.py#L621) 之前是 `(dist_teacher.mean - dist_student.mean).square().mean()` —— **仅约束均值，不约束 scale/std**。论文 Eq.(4) 明确是 `D_KL(π_S ‖ π_T)`。→ v8 修复。
2. **Task 层 reward override 偏离论文 Table X 的 ratio**：move_mybox.yaml 里 motion tracking 权重从 0.5 提到 1.0，object_pos_tracking 从 1.0 提到 2.5，object_ori 从 1.0 提到 1.5，还多加了一个 waist=3.0 sigma=0.15。虽然是 anti-hack 的补丁，但打破了 paper 的 motion 0.5 / object 1.0 / foot 0.5 平衡 —— 可能让 policy 过拟合 waist，牺牲整体 tracking。→ v9 修复。

#### Student v8 — 38321（**F7-fix 1**：KL distill）

- Job: **38321**, YAML: [jobs/haic_train_v8_kl_distill.yaml](jobs/haic_train_v8_kl_distill.yaml)
- Algo: `ppo_haic_train`（**Stage 1 retrain from scratch**，因为 distill 只在 Stage 1 生效）
- 唯一改动：[ppo_haic.py:621-623](active_adaptation/learning/ppo/ppo_haic.py#L621-L623) MSE → `D.kl_divergence(dist_student, dist_teacher).mean()`。同时新增 `adapt/adapt_mean_mse` 监控项，保留对旧 run 曲线的可比性
- Task config：**沿用当前 [move_mybox.yaml](cfg/task/RxP2/haic/move_mybox.yaml) 的 v6 overrides**（waist=3.0, waist termination, object_pos=2.5 等），单变量控制
- 预期观察：
  - `adapt/adapt_loss`（现在是 KL 值）从大值快速下降 → 稳定在 <1
  - `adapt/adapt_mean_mse` 应显著低于 v3-v6 的 MSE 稳态（旧 run adapt_loss 曲线 ~0.001-0.005）
  - Teacher `train/stats/success` 应能达到原 teacher `tlmxqrv4` 的 88%（KL distill 不影响 teacher，只影响 student 分支）
  - **关键指标**：v8 结束时 `actor_adapt`（student 分支）分布应更贴近 teacher —— play `algo=ppo_haic_finetune`（用 student 分支 rollout）应显示比 v3-v6 明显更稳的姿态

#### F8. **v4 是 move_mybox student 里 sim2real 最好的版本**（用户视觉评估）

用户可视化 v1-v6 的训练结果后判定：**v4 (`m8dufod2` = 36134, SUCCEEDED @ 89h)** 表现最好，无头砸盒、无左偏、姿态最接近参考 motion。

- 从 v4 saved `.hydra/config.yaml` 精确复现 v4 recipe：

  | 项 | v3 (5gorecs7) | **v4 (m8dufod2)** | v6 (38148 停) | Paper/base |
  |---|---|---|---|---|
  | `tracking_upper_body_ori.weight` | 1.0 | **1.0** | 1.0 | 0.5 |
  | `tracking_upper_body_ori.body_names` | 含 waist_pitch | **只 shoulder/elbow/wrist_pitch** | 含 waist_pitch | .*_shoulder/elbow/wrist |
  | `tracking_root_ori.weight` | 1.0 | **1.0** | 1.0 | 0.5 |
  | `tracking_root_ori.body_names` | base_link | **base_link** | base_link | pelvis (G1) |
  | `tracking_lower_body_pos.weight` | 1.0 | **0.5** (base) | 1.0 | 0.5 |
  | `tracking_waist_ori` 专项 | 1.0/0.3 | **无** | 3.0/0.15 | 无 |
  | `object_pos_tracking` w/σ | 2.5 / 0.15 | **1.0 / 0.5** (base=paper) | 2.5 / 0.15 | 1.0 / 0.5 |
  | `object_ori_tracking.weight` | 1.5 | **1.0** (paper) | 1.5 | 1.0 |
  | `eef_contact_exp.gain` | 1.0 | **5.0** (base!) | 1.0 | 未明说 |
  | `feet_air_time` w/thres/discount | 0.5 / 0.2 / 0.3 | **0.5 / 0.2 / 1.0** | 0.5 / 0.2 / 0.3 | 0.5/未明说 |
  | `feet_air_lift` low/high | [0.08, 0.15] | **[0.08, 0.15]** | [0.08, 0.15] | 0.5 |
  | `joint_pos_limits.weight` | 10.0 | **10.0** (base/paper) | 10.0 | 10.0 |
  | Waist termination | 无 | **无** | threshold 0.1 | 无 |
- **反直觉观察**：
  1. `eef_contact_exp.gain=5.0` 是 base default，我们 v2-v6 都改成 1.0 是"担心 dominant reward hacking" —— **v4 保留 5.0 反而最好**。原假设"gain 太大导致 policy 学不动 tracking"是**错的**。
  2. `object_pos_tracking.weight=2.5 sigma=0.15`（v3/v6 用）看似激励更强，但**破坏了 motion 0.5 / object 1.0 的 paper balance**，导致 policy 过度关注 object 而牺牲 body posture。v4 用 paper 1.0 反而更好。
- **v4 recipe 本质**：paper Table X + **仅两条 balance 补丁**（upper_body_ori/root_ori 0.5→1.0）+ **feet 收窄窗口**（防止高抬腿甩）。全部其它 reward 项都是 base default（≈ paper）。
- **F8 → v9 修正**：`move_mybox_paper.yaml` **不应该**是全 paper 0.5 base，而应该是**v4 recipe 复刻**。已按此重写。

#### F9. `student_residual` 默认开启导致老 checkpoint play 报错 / 摔倒 —— 已移除

`99e68c9`（08-21）给 `PPOConfig` 加了 `student_residual: bool = True`，让 `actor_adapt`（student 分支）输出变成对 `ref_joint_pos` 的**残差**（`ref_jpos + action`），并在 `load_state_dict` 里加了一段"迁移"逻辑：检测到老 checkpoint 没有 `student_residual` 标记时，**用 teacher `actor` 的权重覆盖 student `actor_adapt`**。

- 影响：merge 到主线（`1813489`，09-02）后，play 任何 v3-v6 时代的老 student checkpoint 都会：
  1. `actor_adapt` 被错误替换成 teacher 权重（teacher 权重接收的是 `PRIV_PRED_KEY` 陌生分布，输出乱）
  2. 输出又被当成 residual 叠加到 `ref_jpos` 上（关节命令翻倍）
  3 → **一 play 就摔倒**
- 修法：**直接移除 `student_residual` 整段逻辑**（不是加开关绕过），[ppo_haic.py](active_adaptation/learning/ppo/ppo_haic.py) 里 `actor_adapt` 恢复成无 residual 的普通 `build_actor` 调用，`load_state_dict` 也去掉迁移分支
- **意外的一致性**：v4（F8 认定 sim2real 最好的版本）本来就是在这段代码合并**之前**训的，天然不带 residual。所以移除后 v9 的训练方式和 v4 保持一致，不会破坏"v9 vs v4 唯一变量是 teacher checkpoint"的对比设计
- 已同步到 NAS。**v8 (38321) 训练进程已在内存中运行，不受此文件改动影响**（08-31 提交时的代码快照已固定）；v9 是全新提交，会使用移除后的新代码

#### F10. TienKung obs schema 演进导致老 checkpoint play 报 vecnorm 尺寸不匹配

同一次 merge（`99e68c9`）给 [hdmi-tienkung-base.yaml](cfg/task/base/hdmi-tienkung-base.yaml) 加了 `observation.command.ref_joint_vel_future` 和 `observation.policy.joint_vel_history`（共 ~100 维）。Play 08-28 提交的 TienKung baseline（`w4bwwy81`，326 维 vecnorm）时，当前 env 拼出 426 维 → `vecnorm.load_state_dict` 报 `RuntimeError: size mismatch (426 vs 326)`。

- 修法（play 时用 hydra override 去掉新 obs 项，不改代码）：
  ```bash
  python scripts/play.py algo=ppo_haic_train task=TienKung/haic/move_mybox \
      ~task.observation.command ~task.observation.policy.joint_vel_history \
      checkpoint_path=run:sztu-humanoid/haic/w4bwwy81
  ```
- 新起的 TienKung job 不受影响（用最新 obs schema 训练即可）

#### Student v9 — 40717（**F7-fix 1 + F8 + F9**：KL distill + v4 recipe + no residual）

- Job: **40717**, YAML: [jobs/haic_train_v9_paper_reward.yaml](jobs/haic_train_v9_paper_reward.yaml)
- Algo: `ppo_haic_finetune`（Stage 2, continue from v8）
- Checkpoint 源：**v8 (`alw7hil4`)**，起 v9 时 v8 进度 step 42086/76293 (55%)，`success=0.9125`, `priv_loss=0.149`
- Task config: [cfg/task/RxP2/haic/move_mybox_paper.yaml](cfg/task/RxP2/haic/move_mybox_paper.yaml) —— **精确复刻 v4 recipe**（不是全 paper base）
- v9 与 v4 的**唯一变量**：teacher checkpoint 源
  - v4 用旧 MSE-distill teacher (`tlmxqrv4`, 88% success)，无 residual（代码更早）
  - v9 用新 KL-distill teacher (v8, 91%+ success)，同样无 residual（F9 移除后对齐）
- v9 意义：**隔离测试 KL distill 相对 MSE distill 的收益**。同 reward recipe + 同无 residual 下：
  - 若 v9 > v4 → KL distill 确实改善 student 分支（paper Eq.4 有价值）
  - 若 v9 ≈ v4 → distill loss 类型对最终 student 影响小，sim2real 瓶颈其它地方
  - 若 v9 < v4 → v8 的 KL distill 训练可能有超参需调（λ_distill 太大压坏 student？）
- 预期：
  - 前 50-100M frames：`train/stats/success` 短期下降（重新收敛到 v9 reward landscape），随后回升
  - `adapt/priv_loss` 参照系：v3/v5/v6 卡 0.55-0.60；v8 teacher 端已到 0.149。v9 应显著低于 v3-v6

#### F11. **priv_loss 数值纠偏 + "priv_loss 低 ≠ sim2real 好"**

用完整 wandb history（不是单点 summary）核实 v3/v4 最终收敛值后发现之前记录有误：

| Run | priv_loss（**最终收敛值**） | success（最终） | 用户视觉评估 |
|---|---|---|---|
| v3 (`5gorecs7`, 76293 iter 跑完) | **0.535** | 68.3% | 有头砸盒问题 |
| v4 (`m8dufod2`, 76293 iter 跑完) | **~0.90-1.0**（比 v3 还高） | 60-64% | ★ F8 认定 sim2real 最好 ★ |

之前写"v6 priv_loss 卡 0.60"是**v6 只跑 3.5h/2809 步的早期快照**（从 v3 continue 后很快被停），不是收敛值，跟 v3 真实收敛值 0.535 不矛盾。但**关键新发现**：v3 的 priv_loss 比 v4 低近 2 倍，视觉评估却是 v4 更好。→ **priv_loss 只衡量 student 重建特权特征的准确度，不直接衡量策略整体动作质量**。v3 的 waist 硬约束可能让特权状态更容易预测（动作更受限），但代价是姿态不自然。**以后不能只用 priv_loss 判断 sim2real 质量，必须结合 play 可视化**。

#### v9 中期观察（step 15776/76293 = 20.7%，2026-09-03）

| 指标 | v9 | v4 同期（apples-to-apples） |
|---|---|---|
| `train/stats/success` | 0.56-0.58 | 0.549-0.559 |
| `adapt/priv_loss` | 1.14（从初始 13.4 陡降，仍在降） | ~1.00 |

- v9 与 v4 训练轨迹**高度同步**，暂无明显领先或落后
- priv_loss 从 13.4 起跳到 1.14 是**预期内**现象：v8 (Stage 1) 的 adapt_module 只见过 teacher 走出的"标准"轨迹，切到 `ppo_haic_finetune`（student 自己探索）后遇到陌生状态分布，loss 骤升再逐步收敛——对应论文 Stage 2 "world model continuously adapts to student's exploration" 的机制
- Termination 分布：`cum_object_pos_error` 占 35%（主要终止原因），因为 paper recipe 的 `object_pos_tracking` 比 v6 宽松（1.0/0.5 vs 2.5/0.15），训练 20% 时还在学精确箱子跟随，预期会随训练下降
- 结论：训练进度只有 1/5，现在判断好坏太早。下次检查点：50-60% iter，最终仍需 play 可视化验证（不能只看 priv_loss，见 F11）

#### F12. **"假平台期"陷阱** —— step ~16000 处的增速骤降不代表收敛

用户在 v9 step ~17000 (22.3%) 时观察到曲线"看起来接近收敛"。用 4000-step bucket 对 v4 全程曲线复盘后发现：**v4 自己在完全相同的 step 位置（~16000, 也是它自己训练进度的 21%）出现过一样的"增速骤降"假象**：

| Step bucket | v9 success | v4 success（同 step，非同 %） |
|---|---|---|
| 0-4000 | 0.379 | 0.387 |
| 4000-8000 | 0.532 | 0.528 |
| 8000-12000 | 0.552 | 0.548 |
| 12000-16000 | 0.562 | 0.554 |
| 16000-20000 | 0.565 | 0.564 |

两条曲线几乎逐点重合。但 v4 完整曲线告诉我们后续走向：

| Step bucket | v4 success |
|---|---|
| 16000-20000 | 0.564 |
| 32000-48000 | 0.59→0.61 |
| 64000-76000（终，96h 跑完） | **0.62-0.63**（涨 7 个百分点） |

即：v4 在 step 0-4000 快速爬升到 0.53，然后 4000-16000（占总训练 16%）几乎停滞在 0.55-0.56，**如果那时候看曲线也会得出"接近收敛"的错误判断** —— 但实际上后续 60000 步（78% 的训练量）里持续缓慢爬升，最终多涨了 7 个百分点才真正收敛。

**结论**：`success` 曲线的增速在训练早期（~20% 处）出现骤降是这个 task 的**正常曲线形状**，不是收敛信号。**判断是否真收敛，至少要看到 50%+ iter 之后曲线是否还在爬**，不能只看局部斜率变化。v9 目前（22.3%）远没到能下结论的阶段。

#### F13. G1 student v2 参考排查 —— `cum_object_pos_error` termination 阈值是隐藏的结构性差异

用户要求排查"G1 student v2 表现很好"（priv_loss **0.341**, success **92.2%**，`ymc396np`）有没有可参考之处。核实结论：

1. **Reward recipe 没有新东西可抄**：RxP2 v4 早就照抄了 G1 v2 的 recipe（v4 的 exp_name 就叫 `g1v2-recipe`），v9（继承 v4）在 reward 层面已经和 G1 v2 几乎一致（`tracking_upper_body_ori/root_ori` weight 1.0、`object_pos_tracking` 1.0/sigma 0.5、`eef_contact_exp.gain=5.0`、`feet_air_time thres=0.2` 全部对得上）。
2. **但发现一个藏在 base 配置里的结构性差异**：`cum_object_pos_error` termination threshold —— G1 继承 `hdmi-base.yaml` 的 **0.5m**（base default），RxP2 继承 `hdmi-rx_p2-base.yaml` 里专门收紧到 **0.15m**（[hdmi-rx_p2-base.yaml:171-175](cfg/task/base/hdmi-rx_p2-base.yaml#L171-L175)，注释写明当年是为了防"只推不搬"的 reward hack）。这条不在 `move_mybox.yaml` 里，容易被忽略。
3. **实测影响（wandb termination 归因占比）**：

   | | G1 v2 (`ymc396np`) | RxP2 v9（同期训练进度） |
   |---|---|---|
   | `cum_object_pos_error` 占终止原因 | **0.8%** | **35.5%** |

   43 倍差异。RxP2 几乎三分之一的 episode 因箱子稍微偏移就被提前砍断，训练信号被频繁打断，可能是 RxP2 系列 priv_loss/success 普遍不如 G1 v2 的重要原因之一。
4. **假设**：这条阈值是为了防"从零训 teacher"阶段的 reward hack，但 v9 是从已经训好的 v8 teacher（success 91%+）finetune，push-only 早就不是问题了，继续用这么严的阈值可能已经过度约束。

#### Student v10 — 41472（**F13 验证**：放宽 `cum_object_pos_error` 阈值）

- Job: **41472**, YAML: [jobs/haic_train_v10_loose_termination.yaml](jobs/haic_train_v10_loose_termination.yaml)
- 与 v9 的**唯一变量**：`task.termination.cum_object_pos_error.threshold` 从 0.15 → **0.5**（G1/base default），通过 hydra CLI override 而非新建 task yaml（不影响 `move_mybox_paper.yaml` 本身，也不影响 rx_p2-base 共享配置）
- Checkpoint 源：**精确锁定 v9 用的同一个 checkpoint** `run:sztu-humanoid/haic/alw7hil4:42000`（v8 的 checkpoint_42000.pt），避免"teacher 版本不同"这个额外变量混进来
- 已验证 hydra 存档 `config.yaml` 里 `cum_object_pos_error: {threshold: 0.5}` 生效
- 预期：
  - 若 F13 假设成立 → v10 的 `cum_object_pos_error` termination 占比应显著低于 v9 的 35.5%，success/priv_loss 曲线应比 v9 更快爬升，向 G1 v2 的水平靠近
  - 若 v10 ≈ v9 或更差 → 说明 termination 阈值不是主因，RxP2 vs G1 的差距更可能来自机身本身的动力学差异（G1 更重更稳定）或其它未识别因素

#### v10 早期验证（step ~830/76293 = 1.1%，2026-09-03）—— **F13 假设强烈成立**

用户目测已经感觉 v10 明显好于之前的 RxP2 student 版本，拉 wandb 数据核实（v9/v10 严格同 step 对比，非同训练时长）：

| 指标 | v9 @ step 832 | v10 @ step 834 |
|---|---|---|
| `train/stats/success` | 0.264 | **0.767**（近 3 倍） |
| `cum_object_pos_error` 终止占比 | 60.5% | **5.2%**（降 12 倍） |
| `episode_len` | — | 418 步（明显变长） |
| `adapt/priv_loss` | 2.45 | **4.30**（反而更高） |

- **success 爬升速度远超历史模式**：v10 step 480 就到 0.50，step 800 到 0.77；而 v9/v4 历史上要到 step ~4000 才勉强到 0.51-0.53，然后卡在 0.55-0.56 一大段（见 F12）
- **反常但可解释的信号**：priv_loss 比 v9 同期更高。推测原因：episode 变长（418 步）→ policy 探索的状态范围更广 → adapt_module 短期内遇到更多没见过的 proprio-priv 配对，预测更难。不代表方向错，success/termination 已经强烈支持 F13 的机制（少被打断 → 能走完流程 → 更容易被评估为成功）
- **提醒**（复用 F12 教训）：不能因为早期曲线好看就下"已收敛"结论，priv_loss 的追赶情况需要在 20-30% iter 时再核实

#### v9 / v10 最终结果对比（均已 SUCCEEDED 跑完，2026-09-07）

| | v9（100%，`7d5db48z`） | v10（100%，`0i18d171`） |
|---|---|---|
| **success（终值）** | 0.644 | **0.914**（+27 个百分点） |
| **priv_loss（终值）** | **1.081** | 2.190（更高） |

F13 假设在收敛后依然成立：放宽 `cum_object_pos_error` 阈值让 success 大幅提升，但 priv_loss 终值反而更高，说明"任务完成率"和"student 对特权特征的重建精度"这两个指标出现了背离——放宽约束换来了更长、更完整的 episode（更容易被判定"完成"），但 adapt_module 要预测的状态分布更宽，重建误差不降反升。

#### F14. 排查 v10 priv_loss 偏高是否是 KL distill 造成——用 v9/v10 共享同一 checkpoint 已可排除

v9 和 v10 用的是**完全同一个 v8 checkpoint**（`alw7hil4:42000`，同样的 KL-distill 产物），唯一变量是 termination 阈值。如果 priv_loss 偏高是蒸馏方案（KL vs 旧 MSE）造成的，v9 应该也会卡住——但 v9 全程稳步下降到 1.08，只有 v10 卡在 2+。这已经从逻辑上排除了"KL distill 导致 priv_loss 变差"的假设：Stage 1 的蒸馏代码（KL 或 MSE）只在 `phase=="train"` 时执行（[ppo_haic.py:610](active_adaptation/learning/ppo/ppo_haic.py#L610)），v9/v10 都是 `phase=="finetune"`，根本不会跑到这段代码。`adapt/priv_loss` 衡量的是完全独立的另一件事（`adapt_module` 从 proprio 重建 `priv_feature` 的误差，即 L_WM 的 priv 项）。

#### Student v11 — 44926（**F14 二次验证**：换回 v4 当年用的 MSE-distill teacher）

尽管逻辑上已经排除了蒸馏方案的影响，用户要求做一次直接对照实验，用 v4 当时实际使用的 MSE-distill teacher（`tlmxqrv4`）替换 v10 的 KL-distill teacher（v8），其它全部保持和 v10 完全一致：

- Job: **44926**, YAML: [jobs/haic_train_v11_mse_teacher_loose_term.yaml](jobs/haic_train_v11_mse_teacher_loose_term.yaml)
- 与 v10 的**唯一变量**：checkpoint 源 —— `run:sztu-humanoid/haic/tlmxqrv4`（v4 当年用的原始 teacher，MSE-distill 时代，无 residual）替换 v10 用的 `alw7hil4:42000`（v8, KL-distill）
- 其它保持和 v10 完全相同：`task=RxP2/haic/move_mybox_paper` + `task.termination.cum_object_pos_error.threshold=0.5`
- 已验证：hydra 存档 `config.yaml` 里 `checkpoint_path: run:sztu-humanoid/haic/tlmxqrv4`、`termination.cum_object_pos_error: {threshold: 0.5}`、`algo.phase: finetune` 均生效；全部子模块（`actor`/`actor_adapt`/`adapt_module`/`critic` 等）从 checkpoint 成功加载
- 预期：
  - 若 v11 的 priv_loss 依然卡在高位（类似 v10 的 2+）→ 坐实"termination 放宽导致探索范围变大"才是 priv_loss 偏高的原因，跟蒸馏方案（KL/MSE）无关，F14 得到双重验证
  - 若 v11 的 priv_loss 明显更低（接近 v9 的 1.08 或更低）→ 说明蒸馏方案和 termination 之间存在未预料的交互作用，需要重新分析

#### v11 早期观察（step ~2656/76293 = 3.5%，2026-09-07）—— **F14 收敛到 v10 同一平台，起点不同的原因已查明**

用户观察到"priv_loss 初始值比 v10 好一点，但过一段时间反而上升了"。逐 step 对比 v10/v11：

| Step | v10 priv_loss | v11 priv_loss |
|---|---|---|
| 0（起点） | 13.46 | **4.31**（明显更低） |
| 160 | — | 2.63（继续下探） |
| 480 | 4.99 | 3.91（开始回升） |
| 960 | 4.13 | 3.50 |
| 1920 | 3.43 | 3.67 |
| ~2650 | **~3.21** | **~3.22**（几乎重合） |

- **起点差异的原因**：v8（KL-distill）Stage 1 训练时把 adapt_module 优化到极低 priv_loss（终值 0.122），但是在 `move_mybox.yaml` 严格 termination 约束的**窄状态分布**下达成的；切到 v9/v10 的宽松 recipe 后分布突变剧烈，priv_loss 炸到 13.46。`tlmxqrv4`（v11 用的老 teacher）训练时用的是更早、更宽松的配方，adapt_module 没有被逼到那么窄的分布，迁移冲击小得多（起点只到 4.31）
- **后续回升到同一水平的原因**：不管从哪个 teacher 出发，只要 recipe 一样（尤其是 `cum_object_pos_error` 阈值放宽到 0.5），policy 自己探索出来的轨迹分布最终趋同，priv_loss 也趋同 —— 现在两条曲线在 step ~2650 已经基本重合（3.21 vs 3.22）
- **意义**：这进一步支持 F14 —— priv_loss 的平台高度由 **termination 阈值决定的状态分布**决定，跟蒸馏方案（KL/MSE）关系不大，起点不同只是"从哪个分布出发"的差异，收敛后会被同一个新 recipe 的目标分布拉到同一区间
- 训练只到 3.5%，按 F12 教训还早，需继续观察两条曲线是否**一直贴合到收敛**（贴合→F14 双重确证；后期分叉→说明还有别的因素）

#### Student v10-continue — 45927（resume 冲更低 priv_loss）

用户认为 v10 收敛时的 priv_loss（2.19）还能再降，起 continue：

- Job: **45927**, wandb `yopqery1`, YAML: [jobs/haic_train_v10_continue.yaml](jobs/haic_train_v10_continue.yaml)
- Checkpoint 源：**v10 (`0i18d171`) 的 `checkpoint_final.pt`**（100% 训完，success 91.4%, priv_loss 2.19）
- 改动：**无**（task/termination override 与 v10 完全一致），只换 checkpoint_path，模式同 box_slope v5/v7 的 continue 做法
- 技术要点：`scripts/train.py` 的训练循环是 `for i in range(total_iters)`（固定跑一整个 `cfg.total_frames` 对应的 iter 数），`env.set_progress(start_iter + i)` 只用来同步 env 内部 curriculum/进度计数，**不会因为 checkpoint 里的 `last_iter` 而缩短本次循环长度**。所以 resume 不需要改 `total_frames`，会再完整跑一轮 76293 iter，从 v10 结束的状态继续训
- 已验证：VecNorm、`actor`/`actor_adapt`/`adapt_module`/`critic` 等全部子模块从 checkpoint 成功加载
- 预期：观察 priv_loss 能否突破 v10 的 2.19 平台（继续下降 or 已经到达这个 recipe 下的真实下限）

**总览**：rx_p2 mybox student 谱系：
```
teacher tlmxqrv4 (88%) [MSE distill 时代, 无 residual]
    └── v2 (qwes7pqf, 52%)
    │         └── v3 (5gorecs7 = 36139, 67%) [waist tight-sigma] × SUCCEEDED 92h
    │                   ├── v5 (37113, continue v3) × SUCCEEDED 88h
    │                   └── v6 (38148, 64%, waist_ori 2.03) [收敛但不比 v3 好] ← 停
    └── v4 (m8dufod2 = 36134, minimal G1v2 recipe) ★ 用户判定 sim2real 最好 ★ SUCCEEDED 89h
    │
    └── v11 (44926) [同 v10 recipe + F14: 换回 tlmxqrv4 (MSE-distill teacher)] ← 训练中

v8 (38321) [F7-fix 1: KL distill teacher, Stage 1 from scratch, success 92.9%+] SUCCEEDED
    ├── v9 (40717) [F7-fix 1 + F8 + F9: KL distill teacher + v4 recipe + no residual] SUCCEEDED, success 64.4%, priv_loss 1.08
    └── v10 (41472) [同 v9 + F13: 放宽 object_pos_error termination 0.15→0.5] SUCCEEDED, success 91.4%, priv_loss 2.19
          └── v10-continue (45927) [resume from checkpoint_final，冲更低 priv_loss] ← 训练中
```

参考对照：G1 student v2 (`ymc396np`, priv_loss 0.341, success 92.2%, `cum_object_pos_error` 终止占比 0.8%)

#### 提交前的失败注脚 —— body_names 必须只列 sim 里存在的刚体

第一次 v2 提交（35558）挂在：
```
ValueError: Not all regular expressions are matched!
  waist_yaw_link: []
  [rl]_shoulder_roll_link: []
  [rl]_wrist_roll_link: []
```
原因：我照抄了 motion.npz 里的 body_names（28 个），但 rx_p2 URDF 里 `merge_fixed_joints=False` 只保留 **16 个可动 body**（yaw/roll 类都被合并到 pitch 里）。修法：`grep` 或看错误信息里的 `Available strings`，用 sim 侧的 body_names 而非 motion 侧。

### rx_p2 box_slope 系列

所有 box_slope 版本共用 [jobs/haic_train_box_slope.yaml](jobs/haic_train_box_slope.yaml)（v5 独立文件 `haic_train_box_slope_v5.yaml`），差异在 [cfg/task/RxP2/haic/box_slope.yaml](cfg/task/RxP2/haic/box_slope.yaml) 和 motion.npz。

#### v1 — baseline

- Job 34440, wandb `rx_p2-box-slope-v1`, id=`qq8llnbc`
- 配置：仓库 default box_slope task + default reward
- 结果：跑到 708M frames 才 crashed（wandb 那头没保住），`success=0`，`eef_ct=0.273`，`lost_ct=0.055`（policy 学会"从不接触"）
- 病因：motion.npz 有 bug（F1），手根本够不到盒子

#### v2 — yaml `contact_target_pos_offset` 预乘（**我的错**）

- Job 34763，运行 1 秒即 stopped
- **改动**：把 [cfg/task/RxP2/haic/box_slope.yaml](cfg/task/RxP2/haic/box_slope.yaml) 里 `contact_target_pos_offset` 从 `±0.18` 改到 `±0.13246`（预乘 0.736）
- **动机**：假设 `command.py:539` 没有自动 scale，需要 config 端预处理
- **结果**：仅提交测试，未真正训练
- **教训**：见 F2 —— 我的假设错了，command.py 已经在做 per-env scale。回滚。

#### v3 — motion 修好 + v2 yaml（双缩放污染）

- Job 34785，stopped
- **改动**：retarget 脚本加了 xy 缩放（F1 修复）**+** yaml 还是 v2 的预乘值 → 双重缩放
- **结果**：target 落到盒子内部（0.097m/侧 vs 盒表面 0.132m/侧），停掉，数据不可用

#### v4 — motion 修好 + yaml 回退到原始

- Job 34801，wandb `rx_p2-box-slope-v4-motion-only`, id=`xxi4kbk8`
- **改动**：retarget 脚本 F1 修复 **+** yaml 里 `contact_target_pos_offset` 恢复 `±0.18`
- 结果（539M frames）：
  - `success=0`（依然）
  - `eef_ct=0.239`（略低于 v1 的 0.273）
  - **`lost_ct=0.218`（v1 是 0.055，涨 4×）** ← **failure mode 从"够不到"变成"够到但握不住"**
  - `obj_err=0.835`（略低于 v1 的 0.934）
- **诊断**：motion fix 让 policy 能真的碰盒子了，但 reward 结构不足以让它学会**保持**接触 → 找到"手悬盒子附近拿部分分"的 local optimum

#### v5 — motion 修好 + reward 调整

- Job 35154，wandb `rx_p2-box-slope-v5-reward-tuned`, id=`urn30wi5`
- 改动（相对 v4，仅 [cfg/task/RxP2/haic/box_slope.yaml](cfg/task/RxP2/haic/box_slope.yaml)）：

  | 项 | v4 | v5 | 意图 |
  |---|---|---|---|
  | `object_tracking.eef_contact_exp.weight` | 1.0 | **3.0** | 抓握 upside 3× |
  | `object_tracking.eef_contact_exp.gain` | 1.5 | **3.0** | 曲线更陡，真贴上和差一点差距拉大 |
  | `loco.joint_pos_limits.weight` | 15.0 | **5.0** | 减小抓握时"关节接近极限"的对冲惩罚 |

- 最终（1B frames, finished）：**success=0**，`eef_ct=3.64` ↑（抓握本身学会了，指标满分附近）但 `cum_object_pos_error=0.98` ↑↑（盒子还是没被搬到目标位置）。
- 诊断：单调 reward 调整没能突破 rx_p2 短臂/短躯的物理限制。policy 学会紧紧抓着盒子但不能把它搬到参考轨迹要求的位置。

#### v6 — motion 修好 + warmstart from rx_p2 move_mybox（**关键突破**）

- Job 35519，wandb `rx_p2-box-slope-v6-warmstart-mybox`, id=`d53bzccq`
- 改动（相对 v4，yaml 主要区别）：
  - `algo=ppo_haic_train`
  - **`checkpoint_path=run:sztu-humanoid/haic/tlmxqrv4:20000`** ← 从 rx_p2 move_mybox teacher 的 iter 20000 checkpoint 加载权重
  - yaml 恢复 v4 版（不动 reward，保持公平对比）
- **结果（1B frames finished）：`train/stats/success = 0.60` ✅**
  - 从 v4/v5 的 0% success → 60%
  - 手臂已经会"抓握 + 搬运"的基础动作（来自 move_mybox teacher），slope task 只需要额外学"上坡 + 保持"
  - 相当于用 curriculum learning 绕开了 slope 上从零训练难以收敛的局部最优
  - **但曲线未收敛**（success 到 1B 时斜率仍向上），需要 resume 继续训
- **含义**：rx_p2 box_slope 从零训是**极难**（motion 对了、reward 也调了都 0%），但**用已训好的 move_mybox 权重 warmstart 后可训**。适用于其它 slope 类 task（box_stair / box_slopestair 等）

#### v7 — v6 continue（`checkpoint_final.pt` 续训）

- Job 36087，exp_name `rx_p2-box-slope-v7-resume`，wandb id **`dhz2diqk`**
- Checkpoint 源：**v6 (`d53bzccq`) 的 `checkpoint_final.pt`**（1B frames, success 60%）
- 改动：无（同 v6 yaml，只换 checkpoint_path）
- 目的：曲线未收敛（v6 结束时 success 60% 且斜率向上），继续训到 2-3B frames
- 预期：
  - 前 100M frames：success 保持 60%+（无冷启动）
  - 500M-1B frames：期待 75%+
  - 注意 `actor/mean_std` 是否再次塌陷 —— v6 结束应该已经 std 较小
- 进度快照 @ 2026-08-31 10:35（71h 训练时长）：iter 59200/76293 = **78%**，还剩 ~20h

#### Student v1 — 38517（**首个 box_slope student**）

- Job **38517**, YAML: [jobs/haic_train_box_slope_student_v1.yaml](jobs/haic_train_box_slope_student_v1.yaml)
- Checkpoint 源：**v7 (`dhz2diqk`)** latest（提交时 v7 @ 78% iter，还未 checkpoint_final）
- Algo: `ppo_haic_finetune`（Stage 2，pure student PPO + L_WM continue，无 distill）
- Task config：**沿用当前 [box_slope.yaml](cfg/task/RxP2/haic/box_slope.yaml)**（v5 aggressive `eef_contact_exp weight=3.0 gain=3.0`，`joint_pos_limits weight=5.0`，`feet_*` 全 enabled 1.0）
- 与 move_mybox student v1-v6 的关键区别：
  - box_slope 有 slope terrain + slope-native motion，无 anti-hack overrides（没加 waist termination / waist=3.0 那些）
  - Teacher v7 是从 v6 warmstart-mybox 演化来，student `actor_adapt` 继承 v6→v7 全程 MSE distill 的产物（v8 KL distill 改动**不影响**此 run）
- 预期观察：
  - 前 100M frames：finetune 从 teacher 分布迁移到 student 分布，success 可能短期下降然后回升
  - `adapt/priv_loss` 参照 move_mybox student 都卡 0.55-0.60 —— slope task 由于 terrain 变化更多，初期可能更高（0.7+），逐步降
  - 关键 sim2real 指标：play 时能否在 slope 上稳定搬箱（v7 teacher 只训 `actor` 不训 student）
- Slot 管理：为腾 slot 停了 TienKung v4 arm-symmetry (35915)

---

## TienKung 系列（`retarget_g1_object_to_tienkung.py` 三重 fix）

TienKung 从 G1 motion retarget 而来。原版 retarget 有多个几何问题，一次训练（`24-tienkung-box-student-v1` 老 run + `47-tienkung-move-mybox-baseline` 初测）都表现差（success 0，`joint_pos_error` 高，`adapt/priv_loss` 卡 0.336 不降）。逐步修补：

### F4. TienKung retarget 三个几何 bug

**F4-1 双膝内碰**：G1 → TienKung 髋关节链顺序不同（G1: `hip_pitch→roll→yaw`, TK: `hip_roll→pitch→yaw`）。MuJoCo IK 求解 TK 关节角度以匹配 G1 的膝盖世界坐标时，会用大 `hip_roll`（±31~37°）+ 大 `hip_yaw`（±29°）抵消位置误差 → 蹲下时双膝 y 距离仅 6.3cm（G1: 23.5cm）→ 视觉膝盖相互穿模，训练 policy 追随时姿态怪。

**F4-2 脚穿地面 20cm**：TK 腿长 0.93m vs G1 0.75m（长 24%），IK 直接照抄 G1 的 pelvis_z 目标（0.34m 最深蹲）时，TK 短腿关节被强制超范围，脚踝 z 掉到 **−0.22m**（地面下 22cm）。

**F4-3 手臂不对称（一直一弯）**：G1 后处理释放盒子后 elbow L=+1.25, R=+1.24（对称都弯 72°）；TK 逐帧 IK 求解时（`initial_joints = 0.8*prev + 0.2*G1`），一旦某帧陷入非对称 local optimum，后续帧沿袭 → 释放后 elbow L=+0.07（伸直）R=−1.45（弯 83°），左右手看着完全不同。

### 修法：4 处改动全部在 [scripts/retarget_g1_object_to_tienkung.py](scripts/retarget_g1_object_to_tienkung.py)

| 修法 | 治什么 | 参数 |
|---|---|---|
| **B. `--hip-ryaw-reg` L2 正则** | F4-1（双膝内撞）| default `1.0`，逼 hip_roll/hip_yaw 靠近 0 |
| **Leg-ratio z-scaling** | F4-2（脚陷地）| 自动 `leg_ratio = TK_pelvis-ankle / G1_pelvis-ankle ≈ 1.235`。在 IK 阶段把 root_target 和 position_targets 的 z 按 ratio 缩放（不含 box）|
| **Residual floor offset** | F4-2 残余 mm 级 penetration | 收尾 shift（约 +3.8cm）保证 min ankle ≥ 0.035 |
| **A. `--arm-symmetry-reg` L2 对称** | F4-3（手臂一直一弯）| default `0.5`，L/R elbow 同号相等、shoulder_roll 镜像等 |

`joint_limit_factor` **保持 0.9**（曾经调到 0.5 治膝内撞，但 knee 弯不下去脚就陷地。B 项一出，0.5 不再必要；改回 0.9 让 knee 有充分 flex 空间）。

### TienKung motion 数据对比

| 指标 | bug 原版 | v3 (F4-1 F4-2 修) | v4 (+F4-3 修) |
|---|---|---|---|
| 双膝 y 最小距离 | **0.063** ← 撞 | 0.249 | **0.248** ✅ |
| ankle_z 最小 | **−0.20** ← 穿地 | **0.035** | **0.035** ✅ |
| 释放后 elbow 对称度 L−R | +1.52（乱） | +1.52（未修） | **0.02** ✅ |
| 释放后 shoulder_roll 镜像度 L+R | 0.41（乱） | 0.41（未修） | **0.001** ✅ |
| 手到盒 3D（抓握期均值）| 0.24 | 0.26 | 0.26 |
| IK target_rms（中段）| ~0.09 | ~0.05 | ~0.05 |

### 已知未修

- **F4-4 ankle_pitch 直接 copy G1 有 offset**：G1 站立 ankle_pitch ≈ −0.4 rad，TK 继承。TK 世界系脚踝方向 z-tilt 只有 4°（近水平），但视觉上脚可能看着"总朝前俯"。尚未确认这是不是问题，先训一版看效果。

### TienKung runs

| Job | Wandb name | Wandb ID | 状态 | 备注 |
|---|---|---|---|---|
| 35899 | `tienkung-move-mybox-v3-feet-fixed` | TBD | RUNNING | 修完 F4-1 F4-2，未修 F4-3 |
| **35915** | `tienkung-move-mybox-v4-arm-symmetry` | TBD | SUBMITTED | 追加 F4-3 修，并行跑做对照 |
| 35752 | `tienkung-move-mybox-v2-knees-fixed` | TBD | earlier | 只修 F4-1（膝盖），脚穿地未修 |
| 47（老 run）| `tienkung-move-mybox-baseline` | — | crashed | 全 bug 版参考 |

---

## G1 baseline 对照

对照目的：如果 G1 能 solve 同 task，说明训练链路 OK，rx_p2 失败是**机器人-任务错配**；如果 G1 也不行，说明 task 本身难。

| Wandb name | Wandb ID | Task | 起步 12M frames 表现 |
|---|---|---|---|
| `g1-move-mybox-baseline` | g63jajrt | move_mybox | **`eef_ct=2.03`**（远高于 rx_p2 训练稳态） |
| `g1-box-slope-baseline` | phijzjwt | box_slope | **`eef_ct=0.60`**（12M frames 已超 rx_p2 v4 稳态 0.24） |

**含义**：G1 一开始就能有效抓握。rx_p2 抓握困难主要来自"短臂 + 短躯 + retarget 妥协"，而不是 reward 或训练 bug。

---

## G1 move_mybox student 系列

### F5. Student 训练指标高但 play 前倾失败 —— 缺 balance prior

**症状**：G1 student v1（hzhlhrik, `ppo_haic_finetune` 从 `g63jajrt`）训练指标看着完美：
- `success = 0.91` @ 911M frames
- `eef_contact_all = 0.94`（94% 时间接触盒子）
- `cum_object_pos_error = 0.016`（几乎从不因盒偏位终止）
- `episode_len = 339`（走完 84% 任务）

**但 play 时**：机器人向前倾倒，任务失败。**Teacher（同一 checkpoint）play OK**。

**中间诊断（已排除）**：
- Play `ExplorationType.MODE`（deterministic）→ 换成 `RANDOM`（stochastic）仍前倾。**排除 train-deterministic gap**
- `adapt/priv_loss = 0.40` 卡住不降 —— student 只能从 policy obs 重建 60% 的 priv 特征。但这是**加剧因子**不是根因（RxP2 student v2 priv_loss 也高但表现好）。

**根因（对比 G1 skateboard student 能 play 成功的差异得出）**：
| 维度 | Skateboard（能 play）| move_mybox（前倾）|
|---|---|---|
| contact_eef | 踝关节（脚踏板）| 手腕 |
| task 物理耦合 | **脚被板约束住**，policy 前倾→脚滑出板→强惩罚 | 手拿盒子跟身体走，policy 前倾不影响 tracking |
| `feet_air_time_skateboard` weight | **5.0**（强 balance prior）| `feet_air_time` weight 0.5（弱） |
| tracking_root_ori weight | 0.5（base default） | 0.5（base default） |
| 终止阈值 | `min_steps: 5000` 几乎禁用 | base default 25 步 |

**Skateboard 任务本身有物理 + reward 双重约束把 robot 保持在稳定姿态里**。move_mybox 完全没有 —— policy 可以随意前倾只要手还抓着盒子。student 的 adapt 一有偏差 → 前倾 → 累积 → play 时倒下。

**G1 move_mybox.yaml v1 的问题**：`tracking_*` overrides 全部注释掉，只用 base default（weight 0.5，太弱）。相当于用**最弱的 balance prior 训 student**。

### v1 — hzhlhrik（`ppo_haic_finetune`，base default reward）

- Job 35520，wandb `g1-move-mybox-student`, id=`hzhlhrik`
- Checkpoint 源：`g63jajrt`（G1 teacher, 95% success）
- yaml：仓库原版 [G1/haic/move_mybox.yaml](cfg/task/G1/haic/move_mybox.yaml)（tracking overrides 注释掉，全 base default）
- 结果（911M frames, 8.6h）：**training success 0.91，play 前倾失败**
- 已停（36014 v2 需要 GPU 释放）

### v2 — 36014（`ppo_haic_finetune` + balance reward tuning）

- Job 36014，exp_name `g1-move-mybox-student-v2-balance`
- Checkpoint 源：同 v1（`g63jajrt`）
- 改动仅在 [cfg/task/G1/haic/move_mybox.yaml](cfg/task/G1/haic/move_mybox.yaml) reward 段，**镜像 RxP2 student v2 (qwes7pqf) 的成功配方**：

  | 项 | base default（v1）| v2 值 | 治什么 |
  |---|---|---|---|
  | `tracking_upper_body_ori` weight | 0.5 | **1.0** | 抑制头/上身前倾 |
  | `tracking_root_ori` weight | 0.5 | **1.0** | 抑制 pelvis 前倾 |
  | `feet_air_time.thres` | 0.3 | **0.2** | 大步幅（低阈值让短步也拿分）|
  | `feet_air_lift` window | [0.10, 0.18] | **[0.08, 0.15]** | 高抬腿甩腿（收窄让高抬受惩罚）|

- 预期：类比 RxP2 student v2 (2h → success 19% → 35%)，G1 student v2 应该在训练指标不掉的情况下 **play 时 robot 站得住、不前倾**

---

## Baseline YAML（用于起新 job）

所有 job 用 `type: shell` + `shared_workspace`（因为 `type: robot_trainer` 需要打定制镜像来避免 pip install 每次重装依赖，短期没做）。参考 [~/Tools/cluster/mondo-cluster-training.md](~/Tools/cluster/mondo-cluster-training.md) 第 4.2 节。

Jobs 目录（在 NAS `/data/nas_ray/home/siyu.luo/HAIC/jobs/`）：
- `haic_smoke.yaml`：单卡 wandb offline 烟测
- `haic_train.yaml`：rx_p2 move_mybox 训练
- `haic_train_box_slope.yaml`：rx_p2 box_slope v1-v4
- `haic_train_box_slope_v5.yaml`：v5 独立文件
- `haic_train_g1_move_mybox.yaml`：G1 move_mybox baseline
- `haic_train_g1_box_slope.yaml`：G1 box_slope baseline

关键 env vars（都通过 yaml `os_env_vars`）：
- `WANDB_API_KEY`：wandb online 上传
- `RX_P2_URDF`: `/data/nas_ray/home/siyu.luo/assets/rx_p2_27dof_0721/rx_p2_27dof_0721.urdf` —— rx_p2 tasks 用（G1 tasks 不读，留着无害）

---

## 未解决问题 / 待办

- **v5 结果验证**：等 200M+ frames 后看 `eef_ct` / `lost_ct` / `success` 走势。如果还是 plateaus，考虑 v6：
  - 加 imitation loss 前期做 warm start（`replay_motion=true` 阶段 → RL 阶段）
  - 或用 `rx_p2 move_mybox` 训练完的 checkpoint 做初始化（迁移学习）
- **`ppo_haic.py` 新版差异**：pull 下来的 commit `a895d76` 改了 56 行 ppo_haic，v4/v5 用的是新版；v1 是老版。曲线对比时留意这个变量
- **本地未 commit 的 code 改动**：
  - `scripts/retarget_g1_object_to_rx_p2_slope.py`（F1 修复）—— 值得 commit + push
  - `cfg/task/RxP2/haic/box_slope.yaml`（v5 reward 调整）—— 值得 commit
  - `active_adaptation/envs/mdp/commands/hdmi/command.py`：**未净改动**（一度加过 debug print，已移除）
- **`box_stair` / `box_slopestair` / `box_stairslope`**：这些任务也是 slope 系列 retarget，很可能有同款 F1 bug。等 box_slope 训通了同法修
- **`command.py` scale scale_range 兼容性**：目前 spawn wrapper 只在 body_scale 有随机化时起作用。如果未来某 task 想要固定 scale（不用 body_scale randomization），需要另一条路径。目前不影响
