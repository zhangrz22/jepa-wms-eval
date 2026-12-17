from pathlib import Path
import os,sys,subprocess,fcntl
base=Path.home()/'world-model'
sys.path.insert(0,str(base/'jepa-wms-icem/jepa-wms/scripts'))
from pusht_gpu_utils import probe
root=Path('/data3/zhangrongzhou/world-model/reach-icem150-v1')
jobs=[]
for model in ('dino-wm', 'jepa-wm'):
    folder=root/model
    folder.mkdir(parents=True)
    for card in probe()['gpus']:
        gpu=str(card['index'])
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
    repo=base/'jepa-wms-icem'
    cmd=['bash','research/icem/run.sh','metaworld',model,'--variant','reach-wall','--planner','icem','--icem-profile','initial150']
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu,MUJOCO_EGL_DEVICE_ID=gpu,JEPA_REACH_GUIDE='1',JEPAWM_LOGS=str(folder),NVIDIA_TF32_OVERRIDE='0',TORCHINDUCTOR_CACHE_DIR=str(root/'cache'),TRITON_CACHE_DIR=str(root/'triton'),TORCHINDUCTOR_COMPILE_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    with (folder/'run.log').open('w') as out:
        p=subprocess.Popen(cmd,cwd=repo,env=env,stdout=out,stderr=subprocess.STDOUT,pass_fds=(lease.fileno(),))
    jobs.append((gpu,p,lease,folder))
    print(model,gpu,p.pid,flush=True)
failed = False
for gpu,p,lease,folder in jobs:
    (folder/'exit').write_text(str(p.wait()))
    failed |= p.returncode != 0
    lease.close()

sys.exit(int(failed))
