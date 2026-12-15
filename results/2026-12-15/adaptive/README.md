# 自适应计算预算实验

[方法与触发条件](../../../docs/METHOD.md) · [新版论文](../../../docs/merged.pdf) · [机器可读统计](../../../docs/decisions.json)

## 三轮实验如何区分

第一轮使用提交 `379f3a5`。DINO-WM × Push-T 的主方法为 `spectral300`。分开改变搜索结束条件、首次 Adam 结束条件和允许重启的条件，并测试前两项合用。开发集比较 5 个版本，验证集同时重跑完整 BF16 CEM。比较使用相同初始观测、目标图像和规划种子。

- [开发集](dev21/)每条来源轨迹抽取 1 个起点，共 21 局。
- [验证清单 A](val96_seed1_r8/)共 96 局。两份清单来自同一批 21 条轨迹，起点不同，且之前用于开发。

第二轮的 Push-T 使用提交 `98f503c`。MetaWorld 在首局检查中因检查方法名的顺序出错而中止，尚未产生评测记录。修正检查顺序后使用 `680e0d3` 重新运行。[跨模型实验](../progress/)对比当前主方法、只改精修的 `record_refine`、同时改变搜索和精修的 `progress`。在 Push-T 上，`progress` 也根据首轮候选代价分布决定是否重启。每组都沿用主方法的采样宽度、精修上限和重启权限。MetaWorld 保留方向反馈和每局 7 次重规划。单次重规划的候选数会变，整局累计计时。

第三轮使用提交 `4437b0b`。观察到第二轮的 DINO-WM 失败后，增加[剩余步数实验](../remaining/)。四组任务原样保留，另加 DINO-WM × Push-T 的清单 B。两份 Push-T 清单共享来源轨迹，分开报告。

## 第一轮结果

DINO-WM × Push-T 的清单 A 每种方法有 96 局。表中时间单位为秒。节时与成功率差以本轮主方法为参照，新增和丢失都按局计数。

| 方法 | 成功数 | 新增 / 丢失 | P50 | P95 | 累计 | 节时 | 成功率差的 95% 区间，百分点 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 完整 CEM | 61 | 5 / 19 | 14.126 | 14.503 | 1363.50 | — | −24.18 至 −5.26 |
| 主方法 | 75 | — | 1.694 | 3.550 | 212.09 | — | — |
| `adaptive_handoff` | 73 | 0 / 2 | 1.681 | 3.544 | 205.09 | 3.30% | −5.48 至 0 |
| `adaptive_refine` | 75 | 1 / 1 | 1.646 | 3.547 | 205.17 | 3.27% | −3.41 至 +2.83 |
| `adaptive_both` | 73 | 0 / 2 | 1.602 | 3.558 | 199.23 | 6.07% | −5.48 至 0 |
| `selective_restart` | 69 | 0 / 6 | 1.683 | 3.344 | 183.91 | 13.29% | −10.39 至 −2.32 |

- **何时继续搜索？** 放宽交接条件让 20 局提前切到精修，累计减少 23 轮 CEM。第 51、76 局由成功变为失败，合用提前结束精修后仍丢失这两局。
- **何时结束精修？** 只改 Adam 时，61 局提早结束，首次精修从 960 步减到 739 步。第 39 局转为成功，第 51 局转为失败。95% 区间下界低于 −3 个百分点，仍无法排除质量风险。
- **何时值得重启？** 放宽接受条件使 28 次重启减少到 11 次。省掉的 17 次中有 6 次原本能把失败变成成功。大部分局都没有改变，逐局配对加速中位数只有 1.003 倍。

第 39 局说明了为什么要同轮配对。位置误差必须严格小于 20。本轮主方法为 21.018，提前结束精修为 19.965。第二轮重跑主方法时为 19.849。这三次角度误差都小于 7°。同一个起点会因重跑主方法而跨过成功线，不能把一次翻转视为稳定提升。

相对完整 CEM，本轮主方法的逐局加速中位数为 8.47 倍，提前结束精修为 8.65 倍。后者相对主方法为 1.043 倍。完整 CEM 每轮除 300 条候选外还预测均值轨迹，因此每局模型步数为 $30(300+1)\times 6=54{,}180$。开发集的五个版本均成功 17/21，不能据此推断验证集也持平。

## 统计口径

各轮每个配置先预热，随后在同一张空闲 RTX 5090 上按局轮换执行顺序。每个分片用独占检查，单局接入检查和编译时间不计入统计。每局规划耗时从观测编码到动作回传，不含目标编码、模拟器执行时间。计时包括触发判断、梯度计算及实际执行的重启。原始 JSONL 中每局记录具体参数、执行顺序、打分次数和成败，闭环记录还包含各次重规划明细。

逐局加速是每局参考耗时除以候选耗时后取中位数。整批节时是 1 减去两组总耗时之比。成功率差取候选减参考，按来源轨迹配对重采样 10,000 次，MetaWorld 按完整局重采样。区间未对多次比较校正。单个方法在某清单上用时下降且成功数持平，不足以说明它在其他任务上也能守住质量。

## 复核已归档的结果

在仓库根目录执行。只需要 Python 和 NumPy。脚本核验退出码、任务与种子、执行顺序、动作和模型步预算、精修步数与重启决策。论文中的数字直接读取两个 JSON 文件。早期宽度和控制器消融使用 [12 月 14 日的统计](../../../docs/acceptance.json)，本轮和 iCEM 使用 `decisions.json`。

```bash
R=results/2026-12-15
OUT=$(mktemp -d)
(cd "$R" && sha256sum --quiet -c SHA256SUMS)
python experiments/decision_study.py "$R" --out "$OUT/decisions.json"
cmp "$OUT/decisions.json" docs/decisions.json
typst compile docs/merged.typ "$OUT/merged.pdf"

# 生成可直接打开的离线看板，保留原有分支和控制器实验
E=results/2026-12-14/evidence
python experiments/acceptance.py --primary "$E" --ablation "$E/ablation" --transfer "$E" \
  --amd "$E/amd" --grad "$E/grad" --wide "$E/wide" --stress "$E/stress" \
  --damping "$E/damping" --feedback "$E/feedback" --decisions "$OUT/decisions.json" --out "$OUT"
echo "$OUT/index.html"
```

## 重跑配对评测

准备好发布模型和数据，在仓库根目录加载评测环境。下方命令使用归档清单和四个分片。每次启动会先做单局检查。四个迁移任务可以独立运行。每个任务会按自己的模型与环境将 `main` 展开成具体配置名。

```bash
R=results/2026-12-15
OUT="$JEPAWM_LOGS/budget_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$OUT"
for split in dev21 val96_seed1_r8; do
  run="$OUT/$split"
  mkdir "$run"
  cp -r "$R/adaptive/manifests" "$run/"
  arms=(main adaptive_handoff adaptive_refine adaptive_both selective_restart)
  if [ "$split" = val96_seed1_r8 ]; then arms=(base "${arms[@]}"); fi
  "$JEPAWM_PYTHON" experiments/ablation_study.py "$run" --workers 4 \
    --model dino-wm --splits "$split" --arms "${arms[@]}"
done
for triple in 'dino dino-wm val96_seed1_r8' 'jepa jepa-wm val96_seed1_r8' \
              'reach dino-wm mw_reach_ep48' 'wall jepa-wm mw_reach_wall_ep48'; do
  read -r label model split <<< "$triple"
  run="$OUT/progress_$label"
  mkdir "$run"
  cp -r "$R/progress/$label/manifests" "$run/"
  cp "$R/adaptive/manifests/pusht_dev21.json" "$run/manifests/"
  "$JEPAWM_PYTHON" experiments/ablation_study.py "$run" --workers 4 \
    --model "$model" --splits "$split" --arms main record_refine progress
done
for triple in 'dino dino-wm val96_seed1_r8' 'dino_b dino-wm main96' \
              'jepa jepa-wm val96_seed1_r8' 'reach dino-wm mw_reach_ep48' \
              'wall jepa-wm mw_reach_wall_ep48'; do
  read -r label model split <<< "$triple"
  run="$OUT/remaining_$label"
  mkdir "$run"
  cp -r "$R/remaining/$label/manifests" "$run/"
  cp "$R/adaptive/manifests/pusht_dev21.json" "$run/manifests/"
  if [ "$split" = main96 ]; then cp results/2026-12-14/evidence/inputs.jsonl "$run/"; fi
  "$JEPAWM_PYTHON" experiments/ablation_study.py "$run" --workers 4 \
    --model "$model" --splits "$split" --arms main remaining_refine
done
```
