# 冻结 Push-T 模型的候选动作筛选

这个实验保留发布的 DINO-WM 权重、目标函数和全部 30 轮搜索。首轮完整评估 300 条动作序列，收集本次规划的初始代价样本。后续每轮仍生成 300 条动作，其中 60 条由完整世界模型评分，取精算代价最低的 10 条更新 CEM。每种方法单独推进自己的搜索轨迹。完整对照 `dense` 每轮均精算 300 条。

## 运行一组配对

先按[仓库首页](../../README.md)配置环境、数据、权重和 DINOv2 源码。下列命令从仓库根目录运行。选一张空闲的 RTX 3090，把相同的 `CUDA_VISIBLE_DEVICES` 值用于各组。任务 0–11 用于开发，任务 12–23 为保留开发任务。启动器会拒绝覆盖已有结果，请为新的重复实验指定新的输出目录。

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=0
python research/pusht_recovery/run.py dense --tasks 12 --output logs/recovery
python research/pusht_recovery/run.py random --tasks 12 --output logs/recovery
python research/pusht_recovery/run.py dct --tasks 12 --output logs/recovery
```

每次运行把动作、模型规划耗时、物理终态、成败和图像指纹写到 `<output>/<method>/task_XXXX/result.json`。对比相同任务的图像指纹、种子与设备，再计算“完整耗时 / 方法耗时”。一次规划计时包含当前观测编码、CPU 侧选择与拟合、GPU 推理、动作返回以及同步。数据回放、预热、目标编码和模拟器执行在计时区间外。默认清单使用 Push-T 的 train 轨迹。显式传入同字段的 `--manifest` 可选择其他固定训练或验证片段。

## 方法

- `random` 每轮均匀随机抽 60 条；`anchor` 保留当前均值动作再随机抽 59 条。
- `dct` 将每条动作还原成 30 × 2 的时间序列，每个维度取最低三个余弦频率。先随机精算 30 条，用它们及最近三轮已算过的代价拟合六维局部二次函数，再精算预计代价最低的另外 30 条。
- `dc_only` 只使用整段动作的两个坐标均值；`projection` 使用固定六维随机投影；`history_dct` 保留低频表示、忽略当前 30 条探针的分数进行拟合。三个对照共享相同的两批查询预算。

投影和回归只用于决定哪些动作值得完整评分。模拟器执行以及世界模型的输入均保留原来的动作序列。不同机器人、绝对动作空间或闭环执行方式需要独立验证该时序假设。

## 等预算的前后段对照

`schedule_development.json` 为另一批 24 条固定训练轨迹。将同一清单显式传给每个对照。`early_dc` 将 10 轮完整预算放在前段，剩余 20 轮使用两维均值筛选。`late_dc` 在第 1 轮和最后 9 轮完整评分，中间 20 轮使用相同筛选。`early_random` 与 `early_dc` 的预算时序相同，低预算轮均匀随机抽 60 条。`uniform140` 每轮随机抽 140 条。这四组都向完整世界模型查询 4200 条候选。

```bash
python research/pusht_recovery/run.py early_dc --manifest research/pusht_recovery/schedule_development.json --tasks 0 --output logs/schedule
```

96 局验证使用 `validation.json`。`late_random` 在第一轮与末九轮完整评分，中间 20 轮随机抽 60 条。完整配对验证对同一清单运行 `dense`、`early_random`、`late_random` 和 `uniform140`。固定每个任务的物理卡；多卡时可按任务编号分片，同时轮换各方法的执行顺序。

完成相同任务后，用 `python research/pusht_recovery/analyze.py logs/schedule/dense logs/schedule/early_dc` 检查配对身份、统计成败翻转、延迟及按轨迹聚类的 95% 区间。系统按实际保存的任务数统计；正式的验证报告需覆盖清单全部 96 局。

完整验证示例（单卡顺序运行时间较长）：

```bash
for method in dense early_random late_random uniform140; do
  python research/pusht_recovery/run.py "$method" --manifest research/pusht_recovery/validation.json --tasks $(seq 0 95) --output logs/allocation96
done
python research/pusht_recovery/analyze.py logs/allocation96/late_random logs/allocation96/early_random
python research/pusht_recovery/analyze.py logs/allocation96/dense logs/allocation96/early_random
```

[实验记录与确认结果](../../docs/archive/EXPERIMENTS.md)
