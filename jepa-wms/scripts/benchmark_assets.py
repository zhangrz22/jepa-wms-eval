"""Report published Hub file sizes, or download the planning benchmark assets."""
import argparse
import fcntl
import os
import shutil
import subprocess
import sys
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

from benchmark import ROOT, configure_paths

sys.path.insert(0, str(ROOT))
from hubconf import IMAGE_DECODER_URLS, MODEL_URLS
from src.scripts.download_data import DATASETS, REPO_ID, download_dataset


def inventory(api, repo_type):
    print(f"正在查询 {api.endpoint} 的 {repo_type} 文件清单……", flush=True)
    info = api.repo_info(REPO_ID, repo_type=repo_type, files_metadata=True, timeout=30)
    return info.sha, {s.rfilename: s.size for s in info.siblings}


def require_space(path, size):
    path.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(path).free
    if free < size:
        raise SystemExit(f"{path} has {free / 1e9:.2f} GB free, needs at least {size / 1e9:.2f} GB")


def download_meta_weights(include_decoders):
    directory = Path(os.environ["JEPAWM_CKPT"])
    directory.mkdir(parents=True, exist_ok=True)
    urls = dict(MODEL_URLS)
    if include_decoders:
        urls.update(IMAGE_DECODER_URLS)
    with (directory / ".meta-download.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for name, url in urls.items():
            target = directory / f"{name}.pth.tar"
            if target.is_file() and target.stat().st_size:
                print(f"Using existing {target.name}", flush=True)
                continue
            partial = target.with_suffix(".tar.part")
            subprocess.run(["wget", "-c", "--timeout=30", "--tries=3", "-O", str(partial), url], check=True)
            if partial.stat().st_size == 0:
                raise SystemExit(f"Empty download: {url}")
            partial.replace(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="default is a read-only size report")
    parser.add_argument("--decoders", action="store_true", help="also download visualization heads")
    parser.add_argument("--meta-weights", action="store_true",
                        help="download planning weights from Meta direct URLs without contacting Hugging Face")
    args = parser.parse_args()
    if args.meta_weights and args.download:
        parser.error("choose --meta-weights or --download")
    configure_paths()
    if args.meta_weights:
        download_meta_weights(args.decoders)
        return
    api = HfApi()
    rev, weights = inventory(api, "model")
    _, datasets = inventory(api, "dataset")
    groups = {}
    for name, cfg in DATASETS.items():
        prefix = cfg["pattern"].split("*")[0]
        files = [v for k, v in datasets.items() if k.startswith(prefix)]
        if not files or None in files:
            raise SystemExit(f"Incomplete file metadata for {name}")
        groups[name] = sum(files)
    models = {f"{key}.pth.tar": weights[f"{key}.pth.tar"] for key in MODEL_URLS}
    heads = {f"{key}.pth.tar": weights[f"{key}.pth.tar"] for key in IMAGE_DECODER_URLS}
    totals = dict(groups, planning_weights=sum(models.values()), decoder_heads=sum(heads.values()))
    for key, size in totals.items():
        print(f"{key:20} {size / 1e9:10.2f} GB")
    print(f"Planning datasets + models (no raw DROID or decoders): {(sum(groups.values()) + sum(models.values())) / 1e9:.2f} GB")
    for filename, size in models.items():
        print(f"  {filename:34} {size / 1e9:8.3f} GB")
    print(f"Hub total: {sum(totals.values()) / 1e9:.2f} GB (before extraction; excludes external assets)")
    if not args.download:
        return
    weights_dir = Path(os.environ["JEPAWM_CKPT"])
    data_dir = Path(os.environ["JEPAWM_DSET"])
    for filename, size in (models | (heads if args.decoders else {})).items():
        path = weights_dir / filename
        if path.is_file() and path.stat().st_size == size:
            continue
        require_space(weights_dir, size)
        print(f"正在下载 {filename} ({size / 1e9:.2f} GB)", flush=True)
        hf_hub_download(REPO_ID, filename, revision=rev, local_dir=weights_dir)
    for name, cfg in DATASETS.items():
        target = cfg.get("rename_to", cfg.get("extract_to", cfg["pattern"].split("/")[0]))
        if (data_dir / target).exists():
            print(f"Using existing dataset directory {data_dir / target}")
            continue
        require_space(data_dir, groups[name])
        stage = data_dir / ".benchmark-downloads" / name
        stage.mkdir(parents=True, exist_ok=True)
        if not download_dataset(name, stage, force=True):
            raise SystemExit(f"Download failed for {name}")
        (stage / target).rename(data_dir / target)
        shutil.rmtree(stage)


if __name__ == "__main__":
    main()
