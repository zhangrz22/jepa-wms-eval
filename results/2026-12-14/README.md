# 冻结世界模型规划实验日志

[本轮 PDF](merged.pdf) · [新版论文](../../docs/merged.pdf) · [中文报告](../../docs/MERGED_RESULTS.md) · [汇总表](summary.csv) · [逐局结果](episodes.csv) · [完整统计](../../docs/acceptance.json)

本次发布包含 88 个成功分片、1,592 条配对记录和 10,102 条方法执行记录。[版本清单](provenance.json)列出每轮的代码提交、日志路径和任务清单指纹。预热局、未完成的配对和续跑时重复的前缀不计入。多轮实验复用同一批起点，不能把各轮相加当作独立样本。18 局子集已包含在 185 局压力测试中。

| 实验 | 逐局日志所在目录 |
|---|---|
| 两个分支的对照 | [开发集](evidence/dev21/) · [Push-T A](evidence/val96_seed1_r8/) · [Push-T B](evidence/main96/) |
| DINO-WM × Push-T | [窄版消融](evidence/ablation/) · [宽版消融](evidence/wide/) · [压力测试](evidence/stress/) |
| JEPA-WM × Push-T | [验证集 A](evidence/pusht_jepa/) |
| MetaWorld | [Reach](evidence/reach/) · [Reach-Wall](evidence/wall/) |
| MetaWorld 追加对照 | [减速](evidence/damping/) · [方向反馈](evidence/feedback/) |
| AMD 独立实验 | [复测](evidence/amd/) · [梯度诊断](evidence/grad/) |

每组的 `plans_*.jsonl` 包含配置、种子、执行顺序、动作哈希、耗时和模拟器结果。`exit_*` 记录退出码，`pairs.json` 给出方法间的配对比较。统计文件中的 `four_groups` 为四种预选配置的排名，`recommendations` 包含后续到达任务对照，`reach_replay` 记录跨轮目标图像差异及敏感性分析。

## 离线复算

在仓库根目录执行以下命令。复算只需要 Python 和 NumPy，本次使用 NumPy 2.5.5。请保留 Python 断言。输出目录中的 `index.html` 可直接离线打开。

```bash
set -e
D=results/2026-12-14
E="$D/evidence"
OUT="$(mktemp -d)"
sha256sum --quiet -c "$D/SHA256SUMS"
python experiments/acceptance.py --primary "$E" --ablation "$E/ablation" --transfer "$E" \
  --amd "$E/amd" --grad "$E/grad" --wide "$E/wide" --stress "$E/stress" \
  --damping "$E/damping" --feedback "$E/feedback" --out "$OUT"
cmp "$OUT/acceptance.json" docs/acceptance.json
cmp "$OUT/summary.csv" "$D/summary.csv"
cmp "$OUT/episodes.csv" "$D/episodes.csv"
echo "$OUT/index.html"
```

本轮 PDF 保留 12 月 14 日的版本，原始 [Typst 源文件](https://github.com/zhangrz22/jepa-wms-eval/blob/aa444e1b7b39f0285774a15ea6121c0999d3cb04/docs/merged.typ) 可在提交 `aa444e1` 中重编译。后续规划决策实验与[新版论文](../../docs/merged.pdf)单独发布。
