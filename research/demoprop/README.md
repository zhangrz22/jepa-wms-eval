# DemoProp-Restrict

Run `bash research/demoprop/start.sh` from this worktree. The nohup queue uses idle RTX 3090s
6–9, limiting PointMaze to 6 or 7 for EGL. Each failed group retries once. Relaunching skips
completed groups. The earlier Warm Start / Average queue used paper-local-v1, separate from restrict-v1.

```bash
~/miniconda3/envs/jepa-wms/bin/python research/demoprop/report.py /data3/zhangrongzhou/world-model/demoprop/restrict-v1
```

Independent adaptation of [Algorithm 1, line 15](https://arxiv.org/pdf/2611.25347).
Retrieve the 100 nearest 30-action windows at stride two using Euclidean distance on raw
proprioceptive keys. Rank with the frozen model's goal cost, return the minimum and skip CEM.
Time includes retrieval, current encoding, scoring and CPU action transfer. Index construction
and goal encoding are outside the timer.

Push-T uses 893,345 training windows. Wall uses 19,200 windows. PointMaze extends the Push-T
position/velocity key to non-validation trajectories. Use 96 local episodes per combination.
PointMaze and Wall JEPA-WM are extensions. The 3-episode pilot used standardized keys and
must be kept separate. For Reach and Reach-Wall use the 42-family MetaWorld index (441,000
windows), 48 local episodes per model, seven planning calls per episode. Score up to six
action blocks and execute up to three per call. These closed-loop tasks differ from the
paper's open-loop windows. The local suite does not reproduce the paper's exact episode lists.
