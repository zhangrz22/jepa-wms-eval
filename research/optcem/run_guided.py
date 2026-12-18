from pathlib import Path
import os,sys,subprocess,fcntl
base=Path.home()/'world-model'
sys.path.insert(0,str(base/'jepa-wms-optcem/jepa-wms/scripts'))
from pusht_gpu_utils import probe
model = os.environ.get('GUIDED_MODEL', 'jepa-wm')
if model not in ('jepa-wm', 'dino-wm'):
    raise ValueError(model)
root = Path('/data3/zhangrongzhou/world-model') / (
    'reach-guide-dino-v1' if model == 'dino-wm' else 'reach-guide-v1'
)
jobs=[]
for method in (sys.argv[1:] or ['icem','optcem','optcem-spectral','mppi','gradcem']):
    folder=root/"spar5" if method == "fixed-hybrid" else root/(method+"-retry" if sys.argv[1:] and method not in ("original-cem", "fixed-hybrid", "spectral-short") else method)
    folder.mkdir(parents=True)
    for card in probe()['gpus']:
        gpu=str(card['index'])
        if method in ("fixed-hybrid", "spectral-short") and int(gpu) not in range(6, 10):
            continue
        if not card['idle'] or not card['name'].endswith('RTX 3090') or gpu in [j[0] for j in jobs]:
            continue
        lease=(Path.home()/'.cache/jepa-wms-gpu-locks'/card['uuid']).open('a')
        try:
            fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            continue
        break
    else:
        raise RuntimeError('no free card')
    ic=method=='icem'
    repo=base/('jepa-wms-icem' if ic else 'jepa-wms-optcem')
    cmd=['bash','research/icem/run.sh' if ic else 'research/optcem/benchmark.sh','metaworld',model,'--variant','reach-wall','--planner',method]
    if ic:
        cmd+=['--icem-profile','balanced']
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu,MUJOCO_EGL_DEVICE_ID=gpu,JEPA_REACH_GUIDE='1',JEPAWM_LOGS=str(folder),NVIDIA_TF32_OVERRIDE='0',TORCHINDUCTOR_CACHE_DIR=str(root/'cache'),TRITON_CACHE_DIR=str(root/'triton'),TORCHINDUCTOR_COMPILE_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    with (folder/'run.log').open('w') as out:
        p=subprocess.Popen(cmd,cwd=repo,env=env,stdout=out,stderr=subprocess.STDOUT,pass_fds=(lease.fileno(),))
    jobs.append((gpu,p,lease,folder))
    print(method,gpu,p.pid,flush=True)
for gpu,p,lease,folder in jobs:
    (folder/'exit').write_text(str(p.wait()))
    lease.close()
