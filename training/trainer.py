from contextlib import nullcontext
import random
from typing import Dict, Iterable, Optional
import numpy as np
import torch

from ..models.dual_tower import DualTowerModel
from .batch import move_prepared_batch, prepare_training_batch, training_categories
from .checkpoint import save_training_checkpoint
from .contrastive_loss import ContrastiveLoss
from .optimizer import create_optimizer, create_scheduler


class Trainer:
    def __init__(self, model, config: Dict, device: torch.device, num_steps_per_epoch: int):
        self.model = model
        self.device = torch.device(device)
        self.num_steps_per_epoch = num_steps_per_epoch
        self.criterion = ContrastiveLoss(config).to(self.device)
        self.use_amp = config["training"].get("use_amp", False) and self.device.type == "cuda"
        self.amp_dtype = (
            torch.bfloat16
            if self.use_amp and torch.cuda.is_bf16_supported()
            else torch.float16
        )
        self.scaler = torch.amp.GradScaler(
            "cuda",
            enabled=self.use_amp and self.amp_dtype == torch.float16,
        )
        self.optimizer = create_optimizer(model, self.criterion, config)
        self.scheduler = create_scheduler(
            self.optimizer,
            config["training"],
            num_steps_per_epoch,
        )

    def train_step(self, batch):
        categories = training_categories(batch)
        stats = batch.get("training_stats", {})
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        context = (
            torch.amp.autocast("cuda", dtype=self.amp_dtype)
            if self.use_amp
            else nullcontext()
        )
        with context:
            outputs = self.model(
                batch["prg_data"],
                batch["texts"],
                aeg_data=batch.get("aeg_data"),
                has_aeg=batch.get("has_aeg"),
            )
            loss_dict = self.criterion(
                z_g=outputs["z_g"],
                z_t=outputs["z_t"],
                texts=batch["texts"],
                asns=batch.get("asns"),
                text_categories=categories,
            )
            loss = loss_dict["loss"]
        loss_dict.update(self.criterion.last_stats)
        if not torch.isfinite(loss):
            return {
                key: value.item() if isinstance(value, torch.Tensor) else value
                for key, value in loss_dict.items()
            } | {"skipped_step": 1.0, "nan_inf": 1.0}
        self.scaler.scale(loss).backward()
        has_gradient = any(
            parameter.grad is not None
            for group in self.optimizer.param_groups
            for parameter in group["params"]
        )
        if not has_gradient:
            return {
                key: value.item() if isinstance(value, torch.Tensor) else value
                for key, value in loss_dict.items()
            } | {"skipped_step": 1.0, "no_grad": 1.0}
        self.scaler.unscale_(self.optimizer)
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
        previous_scale = self.scaler.get_scale()
        self.scaler.step(self.optimizer)
        self.scaler.update()
        if self.scaler.get_scale() < previous_scale:
            loss_dict["skipped_step"] = 1.0
        else:
            self.scheduler.step()
        loss_dict = {**stats, **loss_dict}
        return {
            key: value.item() if isinstance(value, torch.Tensor) else value
            for key, value in loss_dict.items()
        }

    def get_scheduler(self):
        return self.scheduler


def build_trainer(
    config: Dict,
    num_steps_per_epoch: Optional[int] = None,
    device: Optional[torch.device] = None,
) -> Trainer:
    if device is None:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device)
    training = config["training"]
    if num_steps_per_epoch is None:
        num_steps_per_epoch = training["batches_per_epoch"]
    if device.type == "cuda":
        index = 0 if device.index is None else device.index
        torch.cuda.set_device(index)
        device = torch.device("cuda", index)
    seed = training.get("seed")
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
    model = DualTowerModel(config).to(device)
    return Trainer(model, config, device, num_steps_per_epoch)


def train_epochs(
    trainer: Trainer,
    train_loader: Iterable,
    num_epochs: int,
    start_epoch: int = 1,
    global_step: int = 0,
    checkpoint_path=None,
    save_every: int = 1,
    batch_sampler=None,
):
    if batch_sampler is None:
        batch_sampler = getattr(train_loader, "batch_sampler", None)
    for epoch in range(start_epoch, num_epochs + 1):
        if hasattr(batch_sampler, "set_epoch"):
            batch_sampler.set_epoch(epoch)
        loss_sum = 0.0
        updated_steps = 0
        num_batches = 0
        skipped_steps = 0
        for collated in train_loader:
            batch = move_prepared_batch(prepare_training_batch(collated), trainer.device)
            metrics = trainer.train_step(batch)
            num_batches += 1
            if metrics.get("skipped_step", 0.0):
                skipped_steps += 1
                continue
            loss_sum += metrics["loss"]
            updated_steps += 1
        global_step += updated_steps
        if checkpoint_path is not None and save_every > 0 and epoch % save_every == 0:
            save_training_checkpoint(checkpoint_path, trainer, epoch, global_step)
        yield {
            "epoch": epoch,
            "mean_training_loss": loss_sum / updated_steps if updated_steps else float("nan"),
            "batches": num_batches,
            "updated_steps": updated_steps,
            "skipped_steps": skipped_steps,
            "global_step": global_step,
        }
