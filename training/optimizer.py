from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR


def create_optimizer(model, criterion, config):
    training = config["training"]
    optimizer_config = training["optimizer"]
    base_lr = optimizer_config["lr"]
    fusion_lr_ratio = float(config.get("model", {}).get("dual_view", {}).get("fusion_lr_ratio", 1.0))
    fusion_lr = base_lr * fusion_lr_ratio
    text_lr = optimizer_config.get("text_lr", 2e-5)
    groups = {
        "base_wd": [],
        "base_no_wd": [],
        "fusion_wd": [],
        "fusion_no_wd": [],
        "text_wd": [],
        "text_no_wd": [],
    }
    trainable_count = 0
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        trainable_count += 1
        is_fusion = "fusion" in name
        is_text_encoder = "text_encoder" in name and "backbone" in name
        no_weight_decay = "bias" in name or "LayerNorm" in name or "embedding" in name.lower()
        if is_text_encoder:
            key = "text_no_wd" if no_weight_decay else "text_wd"
        elif is_fusion:
            key = "fusion_no_wd" if no_weight_decay else "fusion_wd"
        else:
            key = "base_no_wd" if no_weight_decay else "base_wd"
        groups[key].append(parameter)
    for parameter in criterion.parameters():
        if parameter.requires_grad:
            groups["base_no_wd"].append(parameter)
            trainable_count += 1
    if trainable_count == 0:
        raise RuntimeError("No trainable parameters found")
    param_groups = [
        {"params": groups["base_wd"], "weight_decay": optimizer_config["weight_decay"], "lr": base_lr},
        {"params": groups["base_no_wd"], "weight_decay": 0.0, "lr": base_lr},
    ]
    if groups["fusion_wd"]:
        param_groups.append(
            {
                "params": groups["fusion_wd"],
                "weight_decay": optimizer_config["weight_decay"],
                "lr": fusion_lr,
            }
        )
    if groups["fusion_no_wd"]:
        param_groups.append(
            {
                "params": groups["fusion_no_wd"],
                "weight_decay": 0.0,
                "lr": fusion_lr,
            }
        )
    if groups["text_wd"]:
        param_groups.append(
            {
                "params": groups["text_wd"],
                "weight_decay": optimizer_config["weight_decay"],
                "lr": text_lr,
            }
        )
    if groups["text_no_wd"]:
        param_groups.append(
            {
                "params": groups["text_no_wd"],
                "weight_decay": 0.0,
                "lr": text_lr,
            }
        )
    return AdamW(
        param_groups,
        lr=base_lr,
        betas=optimizer_config["betas"],
        eps=float(optimizer_config["eps"]),
    )


def create_scheduler(optimizer, training_config, num_steps_per_epoch: int):
    config = training_config["scheduler"]
    total_steps = training_config["num_epochs"] * num_steps_per_epoch
    warmup_steps = int(total_steps * config["warmup_steps_ratio"])
    eta_min = training_config["optimizer"]["lr"] * config["min_lr_ratio"]
    if warmup_steps <= 0:
        return CosineAnnealingLR(optimizer, T_max=max(total_steps, 1), eta_min=eta_min)
    warmup = LinearLR(
        optimizer,
        start_factor=0.01,
        end_factor=1.0,
        total_iters=warmup_steps,
    )
    cosine = CosineAnnealingLR(
        optimizer,
        T_max=max(total_steps - warmup_steps, 1),
        eta_min=eta_min,
    )
    return SequentialLR(optimizer, [warmup, cosine], milestones=[warmup_steps])
