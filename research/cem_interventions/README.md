# 完整评分的时机、可恢复性与跨任务复测

本目录是独立研究入口。模型权重、任务目标函数和开环执行方式来自发布配置。完整基线每轮用冻结模型评分 300 个候选、取 10 个精英，共 30 轮。缩减查询的控制组每轮仍生成 300 个提议，未被选中的条目不参与精英更新。

## 固定任务与方法

- 开发阶段在 20 条此前未用过的 Push-T 训练轨迹上测量 DINO-WM。仅在指定连续五轮评分 60 条，前后所有轮恢复完整；四个窗口从第 1、6、11、21 轮开始，各省 1200 次查询。早、晚窗口也测试在 60 条中取 2 个精英，以保持原 1/30 分位。每轮的 6 组均值动作都可从原始起点重放。
- 迁移开发在上述前 10 条 Push-T 轨迹上切换 JEPA-WM，PointMaze × DINO-WM 独立采样 10 组随机初态和目标。比较完整、前置、后置、均摊、iCEM 风格及探针式自适应预算。
- 保留验证使用另外 42 个 Push-T 验证片段（每条轨迹两个）或 42 组 PointMaze 随机状态。各组任务内同卡、同种子。PointMaze 的位置成功阈值为 0.5；Push-T 同时要求位置与角度达标。跨域成功率分别报告。[开发方案](PROTOCOL.md) · [验证方案](TRANSFER_PROTOCOL.md)

## 运行与复核

按[项目首页](../../README.md)准备两套 Push-T 权重、PointMaze 的 DINO-WM 权重、对应数据、DINOv2 和 MuJoCo/D4RL 环境。以下命令在仓库根目录运行，输出目录用于存放原始结果。开发入口会在相同 GPU 上轮换方法；恢复任务时跳过已有完整 JSON。

```bash
export OPENBLAS_NUM_THREADS=1
export LD_LIBRARY_PATH="$HOME/.mujoco/mujoco210/bin:/usr/lib/nvidia${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
out="$PWD/logs/cem_interventions"
mkdir -p "$out"
python research/cem_interventions/launch.py "$out"
python research/cem_interventions/continue_study.py "$out"
```

`launch.py` 在可见宿主上的空闲 RTX 3090 启动开发进程后返回；`continue_study.py` 按原设备分配等待、接续验证。需要逐卡手动运行时，使用 `study.py --gpu INDEX --slots N --slot J --output DIR`；验证时另加 `--stage validation` 并使用独立输出目录。设备按物理索引选择。在 EGL 枚举和 CUDA 索引不同的主机上，使用 `INTERVENTION_RENDER_DEVICE` 指定有效的 MuJoCo 渲染卡，CUDA 推理仍使用指定计算卡。批量运行时可在启动前设置 `INTERVENTION_RENDER_DEVICES=0,1,2,3,4,5,6,7`，按物理卡编号循环分配渲染设备。本机有 10 张计算卡、8 个 EGL 设备。

```bash
python research/cem_interventions/test_policies.py
python research/cem_interventions/analyze.py "$out"
python research/cem_interventions/replay.py "$out"
python research/cem_interventions/describe.py "$out"
python research/cem_interventions/validation_stats.py "$out/validation"
python research/cem_interventions/validate_report.py "$out/validation"
```

`paired.csv` 记录逐任务成功与实际耗时；`contrasts.csv` 记录配对翻转、区间和验证阶段的检验；`replay.csv` 是开发集物理重放；`mean_drift.csv` 是均值动作相对完整参考的 RMS 偏离。历史候选池上的探针诊断可用 `probe_audit.py CAPTURE_DIR OUT_DIR` 重建，要求每个任务有完整池的动作和真值代价。

## 对照的适用范围

自适应策略用两份探针的精英均值差选择额外精算轮。总预算与固定策略同为 4200，但当轮补算会启动第二个 GPU 批次。iCEM 风格实现使用有色噪声、递减种群、跨轮精英保留、分布平滑和最终最优已评分序列。为对齐原评测，将动作保存在发布模型的归一化坐标中，执行整个六步序列，并把精英再评分计入预算；实现与原论文在线 MPC 的动作裁剪、缓存精英和跨控制步平移有所不同。所有延迟以同卡实测为准。[原论文](https://arxiv.org/abs/2008.06389) · [作者源码](https://github.com/martius-lab/iCEM/blob/98c1c1fe2bfc94a87e4658b6c793f4e81bc30203/icem/controllers/icem.py)

## 96 局复核

固定使用此前 96 个验证片段，每个任务与原始完整参考和前置预算使用同一张物理卡。在原十卡机器上，每卡运行一次 `study.py --stage confirmation96 --gpu J --slot J --slots 10 --output DIR`（将 J 替换为相应编号）。用 `confirmation_stats.py DIR OLD_ALLOCATION96_DIR` 核对卡、任务、种子与起点/目标图像哈希，并输出配对 CSV。该统计步骤需要历史逐局 result.json。[复核方案](CONFIRMATION96.md)

同一 42 局验证中还比较了早期窗口保留 2 或 10 个精英。全部完整参考生成后，在各参考卡执行 `study.py --stage ratio42 --gpu J --slot J --slots N --output DIR/validation`。程序按已保存的参考卡 UUID 选择任务。42 局全部落盘后重新运行 `validation_stats.py` 和 `validate_report.py`，即可重建含该对照的汇总。

96 局时间相关性消融沿用 `confirmation96` 的目录、卡和参数，将阶段改为 `--stage ablation96`。只将动作噪声的频率权重设为常数；原有有色噪声和白噪声均使用相同 FFT 流程、归一化方差和随机创新。重新运行 `confirmation_stats.py` 可生成同卡配对比较。[消融方案](ABLATION96.md)
