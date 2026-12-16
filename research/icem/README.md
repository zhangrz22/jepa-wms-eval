# iCEM 规划基线

依据 [CoRL 2020 论文](https://proceedings.mlr.press/v155/pinneri21a.html)和[作者实现](https://github.com/martius-lab/iCEM/blob/98c1c1fe2bfc94a87e4658b6c793f4e81bc30203/icem/controllers/icem.py)适配 JEPA-WMs。默认评测仍为 CEM。模型、任务目标、成功判据和种子沿用发布配置。

## 启动与检查

在独立工作目录 ~/world-model/jepa-wms-icem 下运行。默认使用 ~/miniconda3/envs/jepa-wms 和上一级共享数据目录。可设置 JEPAWM_PYTHON、JEPAWM_CKPT、JEPAWM_DSET、DINOV2_LOCAL_REPO。

```bash
bash research/icem/launch.sh
python research/icem/report.py /data3/zhangrongzhou/world-model/icem/v1
```

启动命令持续调度，另开终端查看进度。单独重现实验可传新输出目录作为启动命令的第一个参数。每 15 秒扫描 6–9 号空闲 3090，每卡一组。PointMaze 受 mujoco-py 的渲染设备编号限制，仅用 6、7。每组失败重排一次。重启时跳过 done，未完成组从头开始。同目录文件锁防止重复调度。

每种模型运行 PointMaze、Push-T、Wall 各 96 局，MetaWorld Reach 和 Reach-Wall 各 48 局，共 768 局。查看 scheduler.log 和各组 run.log。planning-0.jsonl 记录每次观测编码至动作返回 CPU 的同步墙钟时间、峰值分配显存、各轮新评分数、最优代价及逐局结果。eval.csv 汇总正式指标。

## 适配约定

[参数](planner.yaml)是本地统一设置。沿用 300 初始样本、10 个精英和最多 6 步预测。每轮样本数除以 1.25 取整，下限 20。时间相关噪声的功率谱指数为 2，在每个物理动作维度沿时间生成并归一化边际方差，之后每五步打包。保留前 3 名并复用同一观测的代价。均值和标准差保留 10% 旧值，最后一轮加入均值候选，返回最优已评分序列。

单次开环执行 6 步，30 轮共评估 1742 条新序列。MetaWorld 每次执行最多 3 步，15 轮共 1442 条，重规划另重新评估最多 3 条平移精英，补采尾部。新一局清空记忆。沿用归一化动作坐标和初始标准差，PointMaze、Wall、MetaWorld 按物理动作范围 [-1,1] 转换边界。Push-T 使用相对位移，不适用绝对坐标裁剪。以上差异应在比较原版 iCEM 时披露。

```bash
PYTHONPATH=jepa-wms python research/icem/test_planner.py
CUDA_VISIBLE_DEVICES=6 bash research/icem/run.sh pusht dino-wm --planner icem --smoke
```

## 速度优先配置

保留默认 original 配置和 v1 数据。fast 在 planner.yaml 之上应用 fast.yaml，十组使用相同预算。每轮新候选为 150、100、66、44、29、20、20、20，共 449 条。复用同观测的精英代价，闭环重规划最多额外评分 3 条平移精英。预测深度、目标函数、动作执行协议和浮点精度保持原配置。

```bash
ICEM_PROFILE=fast bash research/icem/launch.sh
python research/icem/report.py /data3/zhangrongzhou/world-model/icem/fast-v1
CUDA_VISIBLE_DEVICES=6 bash research/icem/run.sh pusht dino-wm --planner icem --icem-profile fast
```

比较两种预算时同时报告实际成功局数和单次规划 P50/P95。v1 只有 PointMaze 和 Push-T 各两个模型跑满，其他任务不能据此计算相对 v1 的加速比。

## 折中配置 balanced

```bash
ICEM_PROFILE=balanced bash research/icem/launch.sh
python research/icem/report.py /data3/zhangrongzhou/world-model/icem/balanced-v1
```

十组均为 240 个初始候选，衰减系数 1.35，10 个精英，16 轮共 994 条新序列，闭环最多另评 3 条平移精英。选择依据是 fast 在 Push-T × JEPA-WM 前 71 局仅成功 32 局，该任务属于调参数据。传入输出目录后可加 `--pusht-only` 或 `--exclude-pusht`，分开调度两部分。全量启动时会跳过同目录已完成的组。
