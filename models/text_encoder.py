from pathlib import Path
from typing import Dict, Optional
import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer


class TextEncoder(nn.Module):
    def __init__(self, config: Dict):
        super().__init__()
        model_config = config["model"]["text"]
        self.backbone_name = model_config["backbone"]
        self.freeze_backbone = model_config["freeze_backbone"]
        self.unfreeze_last_n_layers = model_config.get("unfreeze_last_n_layers", 0)
        local_files_only = bool(model_config.get("local_files_only", True))
        model_path = Path(self.backbone_name)
        external_models_path = config.get("paths", {}).get("external_models")
        if not model_path.is_absolute() and external_models_path:
            model_path = Path(external_models_path) / model_path
        if local_files_only and not model_path.exists():
            raise FileNotFoundError("The configured text encoder path is unavailable")
        model_source = model_path if model_path.exists() else self.backbone_name
        self.tokenizer_options = dict(model_config["tokenizer_options"])
        self.tokenizer_options["return_tensors"] = "pt"
        self.tokenizer = AutoTokenizer.from_pretrained(model_source, local_files_only=local_files_only)
        self.backbone = AutoModel.from_pretrained(model_source, local_files_only=local_files_only)
        if self.freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False
            if self.unfreeze_last_n_layers > 0:
                layers = self.backbone.encoder.layer
                for layer in layers[-self.unfreeze_last_n_layers:]:
                    for param in layer.parameters():
                        param.requires_grad = True

    def forward(self, texts: list, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        encoded = self.tokenizer(texts, **self.tokenizer_options)
        device = next(self.backbone.parameters()).device
        input_ids = encoded["input_ids"].to(device)
        attention_mask_tensor = encoded["attention_mask"].to(device)
        use_grad = self.training and self.unfreeze_last_n_layers > 0
        with torch.enable_grad() if use_grad else torch.no_grad():
            model_output = self.backbone(input_ids=input_ids, attention_mask=attention_mask_tensor)
            token_embeddings = model_output.last_hidden_state
        mask = attention_mask_tensor.unsqueeze(-1).float()
        sum_embeddings = (token_embeddings * mask).sum(dim=1)
        sum_mask = mask.sum(dim=1)
        return sum_embeddings / (sum_mask + 1e-9)
