# 复核分叉实验

## 离线重算

从仓库根目录执行，使用 Python 和 NumPy。保留 Python 断言。程序从原始分片重建训练规则，核对已冻结的阈值与系数，然后用冻结参数重算验证集的所有分叉和同预算排序。训练集不用于报告泛化效果。以下命令只检查已归档的分叉数据，独立计时完成后可去掉 `--replay-only` 核对计时数据。

```bash
set -eo pipefail
R=results/2026-12-15/branches
OUT=$(mktemp -d)
(cd results/2026-12-15 && sha256sum --quiet -c SHA256SUMS)
OPENBLAS_NUM_THREADS=1 python experiments/branch_report.py "$R" --replay-only --out "$OUT"
cmp "$R/replay.csv" "$OUT/replay.csv"
cmp "$R/summary.json" "$OUT/summary.json"
python experiments/test_branch_transfer.py
python experiments/branch_transfer.py "$R" --out "$OUT"
for f in transfer.csv transfer.json allocation_counts.json; do
  cmp "$R/$f" "$OUT/$f"
done
```

[迁移脚本](../../../experiments/branch_transfer.py)读取相同的日志，重新拟合每折与全量训练的两档规则。`transfer.csv` 中 `main` 为原十步，`fixed` 为长档，`adaptive` 按第一个判断点的代价比选档，`random` 在全部起点中随机分配短档，`matched` 仅在满足原代价比限制的起点中随机分配。`oof` 表示训练分区五折留出。两列随机对照的局数和时间均为期望。时间字段均来自分叉估算。`allocation_counts.json` 记录同预算对照相对长档的成功数差及对应的分配数，建议用支持任意精度整数的工具读取。

[分叉脚本](../../../experiments/branch_replay.py)记录每局的第一次精修、强制重启及模拟器回放结果。日志每一行对应一个模型和一个起点。相同动作只计一次，代价和时间均保留原始精度。

- `episode`、`manifest_sha256`、`init_obs_sha256`、`goal_obs_sha256` 标识任务、种子及观测。重算时还核对两种模型使用的起始图像和目标。
- `cuts[t]` 记录第 t 步的八个预测代价、全局与均值起点纪录、邻域均值、邻域检查后选定的代价与动作摘要。动作对应的实际成败、位置误差和角度误差在 `outcomes` 中。末步位置误差小于 20 且角度误差小于 20° 才记成功。
- `retry_action` 和 `retry_cost` 为重启候选。开重启时只在它的代价更低时替换首次结果。原始规则是首次方案相对首轮最佳的代价比超过 0.45 时重启。动作和重启结果均从同一初始状态回放。
- `forced_s` 计入首次搜索、完整精修、邻域检查及一次强制重启。其后才回放各个分叉。`tail_s` 是各步评分后到第 10 步评分后的时间差，`retry_s` 是强制重启的耗时。估算总时间为 `forced_s - tail_s - (1 - 是否重启) * retry_s`。计时点和记录动作本身也有开销。估算值只能用于同轨迹分析。
- `live` 下的每一份 `plans_*.jsonl` 是独立测时，默认方法与两个候选方法轮换执行。逐局配对加速是两者耗时之比的中位数，累计节时为 1 减去两组总耗时之比。模拟器回放、目标编码和编译预热均不计时。首局接入检查只保留退出码。

[离线分析脚本](../../../experiments/branch_value.py)使用以下方法名。整数表示首次精修停步位置。10 对应当前主方法。`record` 和 `remaining` 分别重放上一轮的连续 3 步未进展和按剩余步数提前结束。`none` 禁用重启，`all` 强制运行一次重启。`ratio` 只沿原代价比调整阈值，`risk` 预测首次规划失败风险，`value` 预测重启净收益。`guarded5` 使用训练分区确定的精修中点边界。带 `_matched` 的方法消费与同轮主方法相同的重启次数，需要先看完整批次的分数，只做排序诊断，不能作为在线速度。

## 重跑计算

先按仓库文档配置已发布的模型和环境。使用独占空闲的 RTX 5090，每个模型 4 个分片。运行前确保当前仓库路径对应 `JEPAWM_HOME`。本次分叉使用提交 `81ddb78`，重启规则在 `96b6c9e` 实现，追加的中点规则和最终实测使用 `246fad5`，两阶段均可用当前版本重跑。若要严格分开版本，请用各自版本的工作树，共用同一输出目录。

```bash
set -eo pipefail
export JEPAWM_HOME="$PWD"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=4
RUN="$JEPAWM_LOGS/branches_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$RUN/live"
cp -r results/2026-12-15/branches/manifests "$RUN/"
for model in dino-wm jepa-wm; do
  "$JEPAWM_PYTHON" experiments/branch_replay.py "$RUN" --model "$model" --workers 4
done
python experiments/branch_value.py "$RUN" --fit-only
for model in dino-wm jepa-wm; do
  target="$RUN/live/$model"
  mkdir "$target"
  cp -r "$RUN/manifests" "$RUN/gates.json" "$target/"
  "$JEPAWM_PYTHON" experiments/ablation_study.py "$target" --workers 4 \
    --model "$model" --splits val96_seed1_r8 fresh84 --arms main calibrated guarded5
done
python experiments/branch_report.py "$RUN" --out "$RUN"
```

归档仅保留一份公共清单和参数，实测目录的重复副本不需要上传。GPU 重跑可能产生数值和计时波动。复核归档统计时使用已有日志即可。

### 单独复测第 9 步

使用提交 `b9c908c` 或当前版本的清单和程序，另建 `cut9` 目录，沿用上文的环境和路径。等两个模型全部完成后执行最后一行。归档中的对应目录齐备后，也可以仅对已保存的分片使用最后一行，将输入改为 `$R`、输出改为 `$OUT`。

```bash
mkdir "$RUN/cut9"
for model in dino-wm jepa-wm; do
  target="$RUN/cut9/$model"
  mkdir "$target"
  cp -r "$RUN/manifests" "$target/"
  "$JEPAWM_PYTHON" experiments/ablation_study.py "$target" --workers 1 \
    --model "$model" --splits cut42 --arms main repeat cut9
done
python experiments/branch_timing.py "$RUN" --out "$RUN"
```

### 独占被打断时

两项计时各自用单独的输出目录。若一项因 GPU 争用退出，保留原始输出和父进程的 `timing.exit`。确认父进程与所有分片均已退出后，可用 `python experiments/resume_branches.py 原始目录 新目录` 接续。对第 9 步实验加 `--cut42`。脚本只对已知的两类争用错误重试，逐局核对已落盘的完整前缀，检查样本、模型、配置、设备类型和运行顺序。被中断的整组不写入结果。其它报错需单独排查。
