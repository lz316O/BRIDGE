import os
from pathlib import Path
import random
from tempfile import NamedTemporaryFile
import numpy as np
import torch


def save_training_checkpoint(path, trainer, completed_epoch: int, global_step: int):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cuda_rng = torch.cuda.get_rng_state(trainer.device) if trainer.device.type == "cuda" else None
    payload = {
        "model": trainer.model.state_dict(),
        "criterion": trainer.criterion.state_dict(),
        "optimizer": trainer.optimizer.state_dict(),
        "scheduler": trainer.scheduler.state_dict(),
        "scaler": trainer.scaler.state_dict(),
        "completed_epoch": int(completed_epoch),
        "global_step": int(global_step),
        "rng": {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch_cpu": torch.get_rng_state(),
            "torch_cuda": cuda_rng,
        },
    }
    temporary = NamedTemporaryFile(dir=path.parent, prefix=path.name + ".", delete=False)
    temporary_path = Path(temporary.name)
    try:
        with temporary:
            torch.save(payload, temporary)
            temporary.flush()
            os.fsync(temporary.fileno())
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)
    return path


def load_training_checkpoint(path, trainer):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    required = {"model", "criterion", "optimizer", "scheduler", "scaler", "completed_epoch", "global_step", "rng"}
    if not required.issubset(payload):
        raise ValueError("Training checkpoint is incomplete")
    trainer.model.load_state_dict(payload["model"], strict=True)
    trainer.criterion.load_state_dict(payload["criterion"], strict=True)
    trainer.optimizer.load_state_dict(payload["optimizer"])
    trainer.scheduler.load_state_dict(payload["scheduler"])
    trainer.scaler.load_state_dict(payload["scaler"])
    random.setstate(payload["rng"]["python"])
    np.random.set_state(payload["rng"]["numpy"])
    torch.set_rng_state(payload["rng"]["torch_cpu"])
    if trainer.device.type == "cuda" and payload["rng"]["torch_cuda"] is not None:
        torch.cuda.set_rng_state(payload["rng"]["torch_cuda"], trainer.device)
    return payload["completed_epoch"] + 1, payload["global_step"]
