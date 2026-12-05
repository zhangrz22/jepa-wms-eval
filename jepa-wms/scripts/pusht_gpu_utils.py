"""GPU preflight and shared local environment setup for Push-T."""
import csv
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path
BASE = Path(__file__).resolve().parents[2]


def setup_env():
    for k, v in {'JEPAWM_HOME': BASE, 'JEPAWM_DSET': BASE/'datasets',
                 'JEPAWM_LOGS': BASE/'logs', 'JEPAWM_CKPT': BASE/'checkpoints',
                 'DINOV2_LOCAL_REPO': BASE/'third_party/dinov2', 'SDL_VIDEODRIVER': 'dummy',
                 'SDL_AUDIODRIVER': 'dummy', 'MPLBACKEND': 'Agg', 'OMP_NUM_THREADS': '4'}.items():
        os.environ[k] = str(v)


def probe():
    gpu_text = subprocess.check_output([
        'nvidia-smi', '--query-gpu=index,uuid,name,memory.used,utilization.gpu',
        '--format=csv,noheader,nounits'], text=True)
    app_text = subprocess.check_output([
        'nvidia-smi', '--query-compute-apps=gpu_uuid,pid,process_name,used_gpu_memory',
        '--format=csv,noheader,nounits'], text=True)
    apps = list(csv.reader(app_text.splitlines(), skipinitialspace=True))
    busy = {r[0] for r in apps if r}
    gpus = []
    for r in csv.reader(gpu_text.splitlines(), skipinitialspace=True):
        gpu = dict(index=int(r[0]), uuid=r[1], name=r[2], memory_mib=int(r[3]), utilization=int(r[4]))
        # A few MiB from the display server is allowed; any compute process excludes the card.
        gpu['idle'] = gpu['uuid'] not in busy and gpu['memory_mib'] <= 256 and gpu['utilization'] == 0
        gpus.append(gpu)
    return dict(checked_at=datetime.now(timezone.utc).isoformat(), gpus=gpus, compute_processes=apps)


