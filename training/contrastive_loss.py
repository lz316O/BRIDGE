import math
from typing import Dict, List, Optional
import torch
import torch.nn.functional as F
from torch import nn


class ContrastiveLoss(nn.Module):
    def __init__(self, config: Dict):
        super().__init__()
        loss_config = config["training"]["loss"]
        self.temperature_min = float(loss_config["temperature_min"])
        self.temperature_max = float(loss_config["temperature_max"])
        self.temperature_init = float(loss_config["temperature_init"])
        self.use_hard_negatives = bool(loss_config["use_hard_negatives"])
        self.hard_negative_weight = float(loss_config.get("hard_negative_weight", 1.0))
        self.same_family_weight_ratio = float(loss_config.get("same_family_weight_ratio", 0.3))
        self.use_category_reweight = bool(loss_config.get("use_category_reweight", True))
        self.category_families = dict(loss_config.get("category_families", {}))
        self.use_false_negative_masking = bool(loss_config["use_false_negative_masking"])
        self.false_negative_threshold = float(loss_config["false_negative_threshold"])
        self.focal_gamma = float(loss_config.get("focal_gamma", 0.0))
        ratio = (self.temperature_init - self.temperature_min) / (
            self.temperature_max - self.temperature_min + 1e-8
        )
        ratio = max(1e-6, min(ratio, 1.0 - 1e-6))
        self.tau_theta = nn.Parameter(torch.tensor(math.log(ratio / (1.0 - ratio))))
        self.register_buffer("_frozen_vectors", None, persistent=False)
        self._text_rows: Dict[str, int] = {}
        if self.use_false_negative_masking:
            vectors = loss_config.get("frozen_text_embeddings")
            if not vectors:
                raise ValueError("False-negative masking requires frozen_text_embeddings")
            rows = list(vectors)
            self._text_rows = {text: i for i, text in enumerate(rows)}
            self._frozen_vectors = torch.stack([vectors[t].detach() for t in rows])
        self.last_stats: Dict[str, float] = {}

    @property
    def temperature(self) -> torch.Tensor:
        sigmoid_theta = torch.sigmoid(self.tau_theta)
        return self.temperature_min + (self.temperature_max - self.temperature_min) * sigmoid_theta

    def _frozen_text_embeddings(self, texts: List[str]) -> torch.Tensor:
        rows = torch.tensor([self._text_rows[text] for text in texts], device=self._frozen_vectors.device)
        return self._frozen_vectors[rows]

    def compute_false_negative_mask(self, texts: List[str]) -> Optional[torch.Tensor]:
        if self._frozen_vectors is None:
            return None
        with torch.no_grad():
            embeddings = self._frozen_text_embeddings(texts)
            similarity = F.cosine_similarity(embeddings.unsqueeze(1), embeddings.unsqueeze(0), dim=-1)
        mask = (similarity > self.false_negative_threshold).float()
        mask.fill_diagonal_(0.0)
        return mask

    def forward(
        self,
        z_g: torch.Tensor,
        z_t: torch.Tensor,
        texts: Optional[List[str]] = None,
        asns: Optional[List[int]] = None,
        text_categories: Optional[List[int]] = None,
    ) -> Dict[str, torch.Tensor]:
        batch_size = z_g.size(0)
        tau = torch.clamp(self.temperature, min=0.01)
        with torch.amp.autocast("cuda", enabled=False):
            z_g_float = z_g.float()
            z_t_float = z_t.float()
            logits_g2t = z_g_float @ z_t_float.T / tau
            logits_t2g = z_t_float @ z_g_float.T / tau
            intra_as_penalty = 0.0
            hash_match = None
            fn_mask = None
            if texts is not None:
                hashes = [hash(text) for text in texts]
                hash_tensor = torch.tensor(hashes, device=z_g.device)
                hash_match = (hash_tensor.unsqueeze(1) == hash_tensor.unsqueeze(0)).float()
            if self.use_false_negative_masking and texts is not None:
                fn_mask = self.compute_false_negative_mask(texts)
            if self.use_hard_negatives and asns is not None:
                asns_tensor = torch.tensor(asns, device=z_g.device)
                valid_group_mask = (asns_tensor >= 0).float()
                valid_matrix = valid_group_mask.unsqueeze(1) * valid_group_mask.unsqueeze(0)
                as_mask = (asns_tensor.unsqueeze(1) == asns_tensor.unsqueeze(0)).float()
                as_mask.fill_diagonal_(0.0)
                as_mask = as_mask * valid_matrix
                if fn_mask is not None:
                    as_mask = as_mask * (1.0 - fn_mask)
                self.last_stats["hard_negative_pairs_per_batch"] = (as_mask > 0).sum().item()
                if text_categories is not None:
                    family = torch.tensor(
                        [self.category_families[c] for c in text_categories], device=z_g.device
                    )
                    same_family = (family.unsqueeze(1) == family.unsqueeze(0)).float()
                    same_family.fill_diagonal_(0.0)
                    weight_matrix = torch.where(
                        (as_mask > 0) & (same_family > 0),
                        torch.tensor(
                            self.hard_negative_weight * self.same_family_weight_ratio, device=z_g.device
                        ),
                        torch.tensor(self.hard_negative_weight, device=z_g.device),
                    )
                    intra_as_penalty = as_mask * weight_matrix
                else:
                    intra_as_penalty = as_mask * self.hard_negative_weight
            logits_g2t = logits_g2t + intra_as_penalty
            logits_t2g = logits_t2g + intra_as_penalty
            pos_mask = torch.eye(batch_size, device=z_g.device)
            ignore_mask = fn_mask if fn_mask is not None else torch.zeros(batch_size, batch_size, device=z_g.device)
            ignore_mask_bool = ignore_mask.bool()
            logits_g2t.masked_fill_(ignore_mask_bool, float("-inf"))
            logits_t2g.masked_fill_(ignore_mask_bool, float("-inf"))
            total_pairs = batch_size * (batch_size - 1)
            self.last_stats["ignored_ratio"] = ignore_mask.sum().item() / total_pairs if total_pairs else 0.0
            log_prob_g2t = F.log_softmax(logits_g2t, dim=1)
            log_prob_t2g = F.log_softmax(logits_t2g, dim=1)
            pos_count = torch.clamp(pos_mask.sum(1), min=1.0)
            mean_log_prob_pos_g2t = (
                torch.where(pos_mask.bool(), log_prob_g2t, torch.zeros_like(log_prob_g2t)).sum(1) / pos_count
            )
            mean_log_prob_pos_t2g = (
                torch.where(pos_mask.bool(), log_prob_t2g, torch.zeros_like(log_prob_t2g)).sum(1) / pos_count
            )
            if hash_match is not None:
                text_freq = hash_match.sum(dim=1)
                sample_weights = 1.0 / torch.sqrt(text_freq.clamp(min=1.0))
            else:
                sample_weights = torch.ones(batch_size, device=z_g.device)
            if text_categories is not None and self.use_category_reweight:
                cat_tensor = torch.tensor(text_categories, device=z_g.device)
                valid_cats = cat_tensor >= 0
                if valid_cats.any():
                    unique_cats, cat_counts_t = torch.unique(cat_tensor[valid_cats], return_counts=True)
                    cat_freq_map = {c.item(): n.item() for c, n in zip(unique_cats, cat_counts_t)}
                    cat_freq = torch.tensor(
                        [
                            cat_freq_map.get(c.item(), batch_size) if c.item() >= 0 else batch_size
                            for c in cat_tensor
                        ],
                        device=z_g.device,
                        dtype=torch.float32,
                    )
                    inv_freq = 1.0 / torch.sqrt(cat_freq.clamp(min=1.0))
                    sample_weights = sample_weights * inv_freq
            if self.focal_gamma > 0:
                with torch.no_grad():
                    p_pos_g2t = torch.exp(mean_log_prob_pos_g2t).clamp(min=1e-6, max=1.0)
                    p_pos_t2g = torch.exp(mean_log_prob_pos_t2g).clamp(min=1e-6, max=1.0)
                    focal_w_g2t = ((1.0 - p_pos_g2t) ** self.focal_gamma).clamp(min=0.01)
                    focal_w_t2g = ((1.0 - p_pos_t2g) ** self.focal_gamma).clamp(min=0.01)
                sample_weights_g2t = sample_weights * focal_w_g2t
                sample_weights_t2g = sample_weights * focal_w_t2g
            else:
                sample_weights_g2t = sample_weights
                sample_weights_t2g = sample_weights
            loss_g2t = -(mean_log_prob_pos_g2t * sample_weights_g2t).mean()
            loss_t2g = -(mean_log_prob_pos_t2g * sample_weights_t2g).mean()
            loss = (loss_g2t + loss_t2g) / 2.0
        loss_is_finite = torch.isfinite(loss).detach()
        with torch.no_grad():
            cos_sim = z_g.float() @ z_t.float().T
            pos_sim = cos_sim.diag().mean().item()
            neg_mask_diag = ~torch.eye(batch_size, dtype=torch.bool, device=z_g.device)
            neg_sim = cos_sim[neg_mask_diag].mean().item() if batch_size > 1 else 0.0
            zg_sim = z_g.float() @ z_g.float().T
            zg_self_sim = zg_sim[neg_mask_diag].mean().item() if batch_size > 1 else 0.0
        return {
            "loss": loss,
            "loss_g2t": loss_g2t,
            "loss_t2g": loss_t2g,
            "temperature": tau.item(),
            "loss_is_finite": loss_is_finite,
            "num_hard_negatives": (intra_as_penalty > 0).sum().item()
            if isinstance(intra_as_penalty, torch.Tensor)
            else 0,
            "pos_sim": pos_sim,
            "neg_sim": neg_sim,
            "sim_gap": pos_sim - neg_sim,
            "zg_self_sim": zg_self_sim,
        }
