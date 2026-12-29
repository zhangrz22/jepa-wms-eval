# SPAR · Spectral Planning with Action Refinement

Planning with frozen latent world models on **Push-T, PointMaze, Wall and MetaWorld Reach-Wall**, using DINO-WM and JEPA-WM. The models stay frozen. SPAR searches for coherent motion with five rounds of temporally correlated proposals, then improves eight action sequences in parallel using gradients through the predictor. It can repeat the search once when progress is small.

[Poster (PDF)](paper/poster.pdf) · [Method and planner options](spar/) · [Reported results](paper/) · [研究历程与未采用方案](docs/RESEARCH_HISTORY.md) · [中文安装与早期实验](README.zh-CN.md)

![Reported success and geometric mean planning latency for all nine planners](paper/results.svg)

The supplied RTX 3090 table reports **85.16% mean success** and **11.64 seconds per planning call** for SPAR. This is **5.25×** faster than CEM-Opt, which uses the accelerated predictor, and **9.40×** faster than Original CEM, which includes the engineering difference. Full SpecCEM reaches the same mean success at 60.90 s. Against iCEM, the aggregate speedup is 1.24×, with iCEM faster in all four DINO-WM settings.

**Evidence limits.** These figures come from the [supplied summary](paper/planning-results.csv). The per-call 3090 logs were unavailable. Some open-loop entries match an earlier adaptive study, and Original CEM has only four timed calls per open-loop setting. The code implements the written protocol for fresh evaluation. See the [version audit](paper/#before-claiming-replication) before attributing a table cell to a particular implementation. The [5090 paired experiments](results/2026-12-14/) used a separate protocol and include episode records.

## Start without a GPU

Run commands from the repository root. Python 3.8+ and the standard library suffice to check all 72 rows, denominators, rounded results and the chart.

```bash
python paper/verify.py
python -m unittest paper.test_verify
python paper/commands.py --method SPAR --print-config
```

The last command prints eight commands for inspecting the resolved YAML. It never schedules evaluations. Omit `--method SPAR` to list all nine planners. The [chart generator](paper/figure.py) reads the same CSV as the verifier.

For CPU tests use a separate Python 3.12 environment. The suite exercises the planner on differentiable synthetic objectives, checks the 72 configurations and runs the historical regression tests. The upstream dataset and model tests have additional requirements.

```bash
python -m pip install torch==2.7.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-cpu.txt
OMP_NUM_THREADS=2 python -m pytest -q spar/tests paper experiments research
bash jepa-wms/scripts/benchmark.sh wall jepa-wm --planner spar --print-config
```

## Run the simulator

Use the [setup guide](docs/SETUP.md) for a separate CUDA environment, data, checkpoints and simulators. Model weights and datasets are external. Select one idle GPU for comparable timings.

```bash
bash jepa-wms/scripts/benchmark.sh pusht dino-wm --planner spar --check
bash jepa-wms/scripts/benchmark.sh pusht dino-wm --planner spar --smoke
bash jepa-wms/scripts/benchmark.sh pusht dino-wm --planner spar
bash jepa-wms/scripts/benchmark.sh metaworld jepa-wm --variant reach-wall --planner spar
```

`--smoke` runs one SPAR episode with the full planner budget. The paper profile enables hand feedback on Reach-Wall. Pass `--variant reach-wall --hand-guidance` to the corresponding baselines. Omitting `--planner` selects the released CEM path. The earlier paired runner's `--arms main` is the [adaptive 5090 method](docs/METHOD.md).

Each run writes a local manifest, resolved configuration, per-rank logs for the instrumented planners and aggregate evaluator output. [How to compare runs](spar/#timing-and-records) explains warm-up, replans and timing denominators.

## Repository map

| Directory | Where to start |
|---|---|
| [spar/](spar/) | [Budget and projection](spar/protocol.py) → [spectral sampling](spar/sampling.py) → [search and refinement](spar/planner.py) → [execution and timing](spar/agent.py) |
| [paper/](paper/) | [Poster](paper/poster.pdf), [reported table](paper/planning-results.csv), [verification](paper/verify.py) and [fresh comparison commands](paper/commands.py) |
| [jepa-wms/](jepa-wms/) | Upstream models and simulators, [benchmark launcher](jepa-wms/scripts/benchmark.py) and [task configurations](jepa-wms/configs/evals/simu_env_planning/) |
| [research/](research/) | Alternative planners, ablations and diagnostic studies, grouped by question |
| [experiments/](experiments/) | Fixed-manifest comparisons, replay and offline analysis |
| [results/](results/) | Dated archives, raw episode logs, aggregate exports and checksum instructions |
| [docs/](docs/) | [Setup](docs/SETUP.md), [research history](docs/RESEARCH_HISTORY.md) and [earlier drafts](docs/archive/) |

## Attribution and use

Built on [Meta FAIR JEPA-WMs](https://github.com/facebookresearch/jepa-wms/tree/13cf1d9c7e476f53c17714d2e0f1dc239a883ce0). Local changes include the evaluator, planner implementations, predictor paths and experiment tooling. See [LICENSE](LICENSE) (CC BY-NC 4.0, noncommercial), [upstream license](jepa-wms/LICENSE) and [third-party notices](jepa-wms/THIRD-PARTY-LICENSES.md). Obtain external assets under their respective terms. The poster is included with permission. The manuscript and source bundle remain outside this tree.
