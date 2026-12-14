# GRASP 规划器评测

基于[作者 JEPA-WMs 分支](https://github.com/michael-psenka/jepa-wms-grasp)的 GRASPPlanner 重写 GD 同步路径。使用作者 README 示例参数，详见 [planner.yaml](planner.yaml)。这是一组固定配置的本地适配实验，未针对各任务调参。保留 Meta 发布的环境、种子、权重和执行协议。默认入口仍运行 CEM。

## 算法与差异

冻结世界模型，以零动作、初始和目标视觉潜状态间的线性插值初始化。每次规划用 Adam 优化 500 步，动作学习率 0.02，虚拟状态学习率 0.001。每 50 步内噪声从 0.1 降到 0，目标权重从 5 降到 0。每轮末尾另用 50 步 Adam 通过完整自回归轨迹优化动作，学习率 0.1。每次规划共 500 步联合更新和 500 步同步更新。

按作者实现，独立单步预测截断输入状态梯度，使用初始本体状态。同步时递推本体状态，仅优化终点视觉误差。原 CEM 的本体误差权重不参与 GRASP。将作者逐时间步循环改成沿批维并行，噪声使用本地规划生成器。仅实现 README 所用线性衰减和 GD 同步。论文中的其他预算和模型内求解时间不可直接与本项目环境成功率及延迟比较。

## 运行

在仓库根目录激活 jepa-wms 环境，按主 README 准备权重和数据。run.sh 默认从仓库上一级读取共享资源。单次运行请指定允许的显卡。

```bash
PYTHONPATH=jepa-wms python research/grasp/test_grasp.py
CUDA_VISIBLE_DEVICES=4 bash research/grasp/run.sh pusht dino-wm --planner grasp --smoke
CUDA_VISIBLE_DEVICES=5 bash research/grasp/run.sh metaworld jepa-wm --variant reach-wall --planner grasp
python research/grasp/dispatch.py /data3/zhangrongzhou/world-model/grasp/v1
python research/grasp/report.py /data3/zhangrongzhou/world-model/grasp/v1
```

调度器只在 4–9 号空闲 RTX 3090 上补位，PointMaze 限于其中 4–7 号。每组单卡。Push-T、PointMaze、Wall 各 96 局，Reach 和 Reach-Wall 各 48 局，每个任务分别运行两种模型。重启调度器时跳过完成组。未完成组从头重跑。冒烟模式仅两步联合更新和一步同步。

planning-0.jsonl 按调用记录观测编码至动作返回 CPU 的同步墙钟秒数、峰值分配字节数和逐局成败。目标编码、环境交互与输出视频耗时不计入规划延迟。报告按规划调用计算 p50/p95，按环境局数统计成功率。
