"""Pre-run diagnostic (Phase A). Run before EVERY training job; GPU assignment changes between sessions.

    python -m arcana.envcheck --out /content/drive/MyDrive/ASTARON_NEXUS/17_LOGS
"""
from __future__ import annotations

import argparse
import json
import platform
import shutil
import subprocess
import time
from pathlib import Path


def estimate_memory_gb(params_b: float, method: str, seq: int = 2048, batch: int = 1) -> float:
    """Rough VRAM estimate (GB). Real usage must be measured; this only decides if a run is plausible."""
    act = 0.0006 * params_b * seq * batch / 1024 * 8  # with gradient checkpointing, coarse
    if method == "qlora":
        return round(params_b * 0.55 + 1.0 + act, 1)   # 4-bit weights + LoRA/optimizer + overhead
    if method == "lora_bf16":
        return round(params_b * 2.0 + 1.5 + act, 1)
    if method == "full_bf16_adamw":
        return round(params_b * 16.0 + act, 1)          # weights2+grads2+adam fp32 states 8+master 4
    if method == "full_bf16_adam8bit":
        return round(params_b * 8.0 + act, 1)
    raise ValueError(method)


def collect() -> dict:
    info = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "python": platform.python_version(),
            "platform": platform.platform()}
    try:
        import psutil
        info["ram_gb"] = round(psutil.virtual_memory().total / 1024 ** 3, 2)
        info["cpus"] = psutil.cpu_count()
    except ImportError:
        pass
    du = shutil.disk_usage("/")
    info["disk_free_gb"] = round(du.free / 1024 ** 3, 1)
    try:
        import torch
        info["torch"] = torch.__version__
        info["cuda"] = torch.version.cuda
        info["gpu_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            info["gpu"] = torch.cuda.get_device_name(0)
            info["vram_gb"] = round(p.total_memory / 1024 ** 3, 2)
            info["compute_capability"] = f"{p.major}.{p.minor}"
            info["bf16"] = torch.cuda.is_bf16_supported()
    except ImportError:
        info["torch"] = None
    for lib in ("transformers", "peft", "trl", "unsloth", "bitsandbytes", "datasets", "accelerate"):
        try:
            info[lib] = __import__(lib).__version__
        except Exception:  # noqa: BLE001
            info[lib] = None
    try:
        info["nvidia_smi"] = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=20).stdout
    except Exception:  # noqa: BLE001
        info["nvidia_smi"] = None
    vram = info.get("vram_gb") or 0
    info["feasibility_qwen3_8b"] = {
        m: {"est_gb": estimate_memory_gb(8.2, m), "fits": estimate_memory_gb(8.2, m) < vram * 0.92}
        for m in ("qlora", "lora_bf16", "full_bf16_adam8bit", "full_bf16_adamw")}
    return info


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="logs")
    a = ap.parse_args(argv)
    info = collect()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"envcheck_{time.strftime('%Y%m%d_%H%M%S')}.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in info.items() if k != "nvidia_smi"}, indent=1))
    print(info.get("nvidia_smi") or "nvidia-smi unavailable")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
