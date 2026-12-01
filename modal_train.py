# modal_train.py
# Run from the miniple-challenge repository root:
#   modal run --detach modal_train.py
#
# The image follows scripts/install.sh: Python 3.12, torch 2.8.0 cu128,
# FlashAttention 2.8.3.post1, Liger 0.8.4, and the repo requirements.

import os
import shutil
import subprocess
import sys
import threading
from pathlib import Path

import modal

APP_NAME = os.environ.get("MODAL_APP_NAME", "miniple-swiglu")
REPO = "/root/miniple-challenge"
STORE = "/mnt/miniple"
VOLUME_NAME = "miniple-store"
LOCAL_DATA = Path("/tmp/miniple-data/ultrafineweb_3b")

app = modal.App(APP_NAME)

# Use a v2 volume for reliable rename/metadata semantics and higher limits.
# The corpus is downloaded to local disk because disk_usage() is unreliable
# on mounted volumes; it is then copied into the volume with metadata last.
store = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install(
        "git",
        "build-essential",
        "ninja-build",
        "wget",
        "curl",
        "ca-certificates",
        "libgomp1",  # PyTorch OpenMP runtime
        "util-linux",  # flock for scripts/train.sh
    )
    .add_local_dir(
        ".",
        remote_path=REPO,
        copy=True,
        ignore=[
            ".git",
            ".venv",
            "data",
            "runs",
            "__pycache__",
            "*.pyc",
            "*.pyo",
        ],
    )
    .run_commands(
        f"cd {REPO} && python -m pip install --upgrade pip",
        f"cd {REPO} && python -m pip install torch==2.8.0 "
        "--index-url https://download.pytorch.org/whl/cu128",
        f"cd {REPO} && python -m pip install -r requirements.txt "
        "packaging ninja psutil einops==0.8.2",
        f"cd {REPO} && python -m pip install --no-deps liger-kernel==0.8.4",
        f"cd {REPO} && python -m pip install --no-deps "
        "'https://github.com/Dao-AILab/flash-attention/releases/download/"
        "v2.8.3.post1/"
        "flash_attn-2.8.3.post1%2Bcu12torch2.8cxx11abiTRUE-cp312-cp312-linux_x86_64.whl'",
        f"cd {REPO} && python -c 'import torch; print(torch.__version__)'",
    )
)

# Optional evaluation image: adds lm-evaluation-harness for the zero-shot suite.
eval_image = image.run_commands(
    f"cd {REPO} && python -m pip install -r requirements-eval.txt",
)


def commit_loop(stop: threading.Event, volume: modal.Volume, interval: int = 120):
    """Persist checkpoints while training runs, so preemption loses little work."""
    while not stop.wait(interval):
        try:
            volume.commit()
            print("volume commit ok", flush=True)
        except Exception as exc:  # keep training alive even if a commit hiccups
            print(f"volume commit failed: {exc}", flush=True)


def install_data_to_volume(source: Path, target: Path, volume: modal.Volume):
    """Copy a verified local corpus to the volume, publishing metadata last."""
    target.mkdir(parents=True, exist_ok=True)
    names = sorted(
        path.name
        for path in source.iterdir()
        if path.is_file() and path.name != "metadata.json"
    )
    for name in names:
        destination = target / name
        if destination.exists():
            destination.unlink()
        shutil.copy2(source / name, destination)
    temporary = target / ".metadata.json.tmp"
    shutil.copy2(source / "metadata.json", temporary)
    os.replace(temporary, target / "metadata.json")
    volume.commit()


@app.function(
    image=image,
    gpu="A100-40GB",
    cpu=8,
    memory=32768,
    timeout=24 * 60 * 60,
    retries=modal.Retries(
        max_retries=10,
        initial_delay=0.0,
        backoff_coefficient=1.0,
    ),
    volumes={STORE: store},
    single_use_containers=True,
    max_containers=1,
)
def train(config: dict):
    store.reload()

    data_dir = Path(STORE) / "data/ultrafineweb_3b"
    out_dir = Path(STORE) / config["out_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    if not (data_dir / "metadata.json").exists():
        if not (LOCAL_DATA / "metadata.json").exists():
            print("downloading prepared 3B corpus to local container disk", flush=True)
            LOCAL_DATA.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                [sys.executable, "scripts/download_data.py", "--data-dir", str(LOCAL_DATA)],
                cwd=REPO,
                check=True,
            )
        print("installing verified corpus into volume", flush=True)
        install_data_to_volume(LOCAL_DATA, data_dir, store)

    print("validating prepared data and frozen references", flush=True)
    subprocess.run(
        [sys.executable, "train.py", "--data-dir", str(data_dir), "--validate-data-only"],
        cwd=REPO,
        check=True,
    )

    if (out_dir / "final_l3_mix.pt").exists():
        print(f"final checkpoint already exists in {out_dir}; nothing to do", flush=True)
        return

    latest = out_dir / "latest.pt"
    if (out_dir / "metrics.jsonl").exists() and not latest.exists():
        raise RuntimeError(
            "metrics.jsonl exists but latest.pt is missing; inspect the volume "
            "before relaunching so this does not restart from scratch."
        )

    env = dict(os.environ)
    env.update(
        {
            "PYTHON": sys.executable,
            "DATA_DIR": str(data_dir),
            "OUT_DIR": str(out_dir),
            "MLP_TYPE": config["mlp_type"],
            "D_FF": config["d_ff"],
            "SAMPLED_SOFTMAX": config["sampled_softmax"],
            "GPU_ID": "0",
        }
    )

    command = ["bash", "scripts/train.sh"]
    if latest.exists():
        command += ["--resume", str(latest)]
    print("launching:", " ".join(command), flush=True)

    stop = threading.Event()
    thread = threading.Thread(target=commit_loop, args=(stop, store), daemon=True)
    thread.start()
    try:
        subprocess.run(command, cwd=REPO, env=env, check=True)
    finally:
        stop.set()
        thread.join(timeout=60)
        store.commit()
        print("final volume commit complete", flush=True)


@app.function(
    image=image,
    gpu="A100-40GB",
    cpu=4,
    memory=8192,
    timeout=15 * 60,
)
def check():
    """Cheap A100 smoke test: full unit suite plus CUDA/Flash/Liger imports."""
    subprocess.run(
        [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"],
        cwd=REPO,
        check=True,
    )
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import torch, flash_attn; "
            "from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss; "
            "print(torch.__version__, flash_attn.__version__, "
            "torch.cuda.get_device_name(0))",
        ],
        cwd=REPO,
        check=True,
    )


@app.function(
    image=eval_image,
    gpu="A100-40GB",
    cpu=8,
    memory=32768,
    timeout=6 * 60 * 60,
    volumes={STORE: store},
    single_use_containers=True,
    max_containers=1,
)
def evaluate(out_dir: str = "runs/swiglu_3b"):
    """Run the frozen loss protocol and the four zero-shot benchmarks."""
    store.reload()
    out_dir = Path(STORE) / out_dir
    checkpoint = out_dir / "final_l3_mix.pt"
    if not checkpoint.exists():
        raise FileNotFoundError(f"missing {checkpoint}")

    subprocess.run(
        [
            sys.executable,
            "scripts/evaluate_loss.py",
            "--checkpoint",
            str(checkpoint),
            "--data-dir",
            "baselines/validation",
            "--batch-size",
            "20",
            "--out",
            str(out_dir / "validation.json"),
        ],
        cwd=REPO,
        check=True,
    )
    subprocess.run(
        [
            sys.executable,
            "scripts/evaluate.py",
            "--checkpoint",
            str(checkpoint),
            "--data-dir",
            "baselines/validation",
            "--batch-size",
            "8",
            "--out",
            str(out_dir / "evaluation.json"),
        ],
        cwd=REPO,
        check=True,
    )
    store.commit()
    print("evaluation written to volume", flush=True)


@app.local_entrypoint()
def main():
    config = {
        "out_dir": os.environ.get("OUT_DIR", "runs/swiglu_3b"),
        "mlp_type": os.environ.get("MLP_TYPE", "swiglu"),
        "d_ff": os.environ.get("D_FF", ""),
        "sampled_softmax": os.environ.get("SAMPLED_SOFTMAX", "pr360"),
    }
    print("launch config:", config, flush=True)
    train.spawn(config).get()
