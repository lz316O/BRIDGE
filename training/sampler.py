from collections import defaultdict, deque
from typing import Dict, Iterator, List
import numpy as np
import pandas as pd


class StratifiedSampler:
    def __init__(self, config: Dict, sample_index: pd.DataFrame):
        self.sample_index = sample_index[["defining_asn"]].copy()
        training = config["training"]
        self.seed = int(training.get("seed", 42))
        self.batch_size = training["batch_size"]
        self.num_epochs = training.get("num_epochs")
        strat_config = training["stratified_sampling"]
        self.cycle_across_batches = bool(strat_config.get("cycle_across_batches", False))
        self.heavy_threshold = strat_config["heavy_threshold"]
        self.medium_threshold = strat_config["medium_threshold"]
        self.heavy_ratio = strat_config["heavy_ratio"]
        self.medium_ratio = strat_config["medium_ratio"]
        self.light_ratio = strat_config["light_ratio"]
        self.max_batches_per_asn = strat_config.get("max_batches_per_asn_per_epoch")
        self.replace_within_tier = bool(strat_config.get("replace_within_tier", True))
        self._bucket_samples()

    def _bucket_samples(self):
        asn_counts = self.sample_index.groupby("defining_asn").size()
        self.heavy_samples = []
        self.medium_samples = []
        self.light_samples = []
        for asn, count in asn_counts.items():
            samples = self.sample_index[self.sample_index["defining_asn"] == asn]
            if count >= self.heavy_threshold:
                self.heavy_samples.extend(samples.index.tolist())
            elif count >= self.medium_threshold:
                self.medium_samples.extend(samples.index.tolist())
            else:
                self.light_samples.extend(samples.index.tolist())
        if self.max_batches_per_asn is not None and self.max_batches_per_asn > 0:
            max_samples_per_asn = self.batch_size * self.max_batches_per_asn
            rng = np.random.RandomState(self.seed)
            heavy_by_asn = defaultdict(list)
            for idx in self.heavy_samples:
                asn = self.sample_index.loc[idx, "defining_asn"]
                heavy_by_asn[asn].append(idx)
            self.heavy_samples = []
            for indices in heavy_by_asn.values():
                if len(indices) > max_samples_per_asn:
                    indices = rng.choice(indices, max_samples_per_asn, replace=False).tolist()
                self.heavy_samples.extend(indices)

    def sample_batch(self, batch_size: int) -> List[int]:
        n_heavy = int(batch_size * self.heavy_ratio)
        n_medium = int(batch_size * self.medium_ratio)
        n_light = batch_size - n_heavy - n_medium
        if not self.replace_within_tier:
            pools = (self.heavy_samples, self.medium_samples, self.light_samples)
            quotas = (n_heavy, n_medium, n_light)
            if any(quota > len(pool) for pool, quota in zip(pools, quotas, strict=True)):
                raise ValueError("Each AS tier needs enough distinct pairs for its batch quota")
        batch = []
        if len(self.heavy_samples) > 0:
            heavy_idx = np.random.choice(len(self.heavy_samples), n_heavy, replace=self.replace_within_tier)
            batch.extend([self.heavy_samples[i] for i in heavy_idx])
        else:
            n_medium += n_heavy // 2
            n_light += n_heavy - n_heavy // 2
        if len(self.medium_samples) > 0:
            medium_idx = np.random.choice(
                len(self.medium_samples), n_medium, replace=self.replace_within_tier
            )
            batch.extend([self.medium_samples[i] for i in medium_idx])
        else:
            n_light += n_medium
        if len(self.light_samples) > 0:
            light_idx = np.random.choice(len(self.light_samples), n_light, replace=self.replace_within_tier)
            batch.extend([self.light_samples[i] for i in light_idx])
        else:
            remaining = batch_size - len(batch)
            if remaining > 0 and len(self.heavy_samples) > 0:
                extra_idx = np.random.choice(len(self.heavy_samples), remaining, replace=True)
                batch.extend([self.heavy_samples[i] for i in extra_idx])
        if len(batch) == 0:
            raise ValueError("All sampling buckets are empty")
        np.random.shuffle(batch)
        return batch

    def get_bucket_stats(self) -> Dict[str, int]:
        return {
            "heavy": len(self.heavy_samples),
            "medium": len(self.medium_samples),
            "light": len(self.light_samples),
            "total": len(self.heavy_samples) + len(self.medium_samples) + len(self.light_samples),
        }


def build_tier_cycle_batches(pools, quotas, num_batches: int, seed: int) -> np.ndarray:
    if any(q <= 0 or len(pool) < q for pool, q in zip(pools, quotas, strict=True)):
        raise ValueError("Each tier must contain its distinct batch quota")
    rng = np.random.default_rng(seed)
    shuffle = np.random.default_rng(seed ^ 0x4359434C)
    queues = [deque() for _ in pools]
    schedule = np.empty((num_batches, sum(quotas)), dtype=np.int64)
    for step in range(num_batches):
        batch = []
        for pool, quota, queue in zip(pools, quotas, queues, strict=True):
            selected = []
            while len(selected) < quota:
                if not queue:
                    blocked = set(selected)
                    order = rng.permutation(pool).tolist()
                    queue.extend(i for i in order if i not in blocked)
                    queue.extend(i for i in order if i in blocked)
                selected.append(queue.popleft())
            batch.extend(selected)
        schedule[step] = shuffle.permutation(batch)
    return schedule


class StratifiedBatchSampler:
    def __init__(self, stratified_sampler: StratifiedSampler, batch_size: int, batches_per_epoch: int):
        self.stratified_sampler = stratified_sampler
        self.batch_size = batch_size
        self.batches_per_epoch = batches_per_epoch
        self.epoch = 1
        self._schedule = None
        if stratified_sampler.cycle_across_batches:
            heavy = int(batch_size * stratified_sampler.heavy_ratio)
            medium = int(batch_size * stratified_sampler.medium_ratio)
            quotas = (heavy, medium, batch_size - heavy - medium)
            pools = (
                stratified_sampler.heavy_samples,
                stratified_sampler.medium_samples,
                stratified_sampler.light_samples,
            )
            self._schedule = build_tier_cycle_batches(
                pools,
                quotas,
                stratified_sampler.num_epochs * batches_per_epoch,
                stratified_sampler.seed,
            )

    @classmethod
    def from_training_samples(cls, config: Dict, samples, train_indices):
        indices = list(train_indices)
        owners = [samples[i].get("defining_asn") for i in indices]
        sample_index = pd.DataFrame({"defining_asn": owners}, index=indices)
        training = config["training"]
        size = training["batch_size"]
        steps = training.get("batches_per_epoch", len(indices) // size)
        return cls(StratifiedSampler(config, sample_index), size, steps)

    def set_epoch(self, epoch: int):
        self.epoch = epoch

    def __iter__(self) -> Iterator[List[int]]:
        if self._schedule is not None:
            end = self.epoch * self.batches_per_epoch
            yield from self._schedule[end - self.batches_per_epoch : end].tolist()
            return
        for _ in range(self.batches_per_epoch):
            yield self.stratified_sampler.sample_batch(self.batch_size)

    def __len__(self) -> int:
        return self.batches_per_epoch
