import torch

from torch.utils.data import Sampler


class BatchAwareSampler(Sampler):

    """Shuffle dataset indices while preserving cache locality."""
    def __init__(self, dataset, seed=42):

        self.dataset = dataset
        self.seed = seed
        self.epoch = 0
        self.galaxy_count = len(dataset)
        self.batch_size = dataset.batch_size
        self.batch_count = dataset.batch_count

    def __len__(self):
        return self.galaxy_count

    def set_epoch(self, epoch):
        """Set the epoch for reproducible shuffling."""
        self.epoch = epoch

    def __iter__(self):

        generator = torch.Generator()
        generator.manual_seed(self.seed + self.epoch)

        # Cache-batch-ek sorrendjének keverése
        batch_order = torch.randperm(
            self.batch_count, generator=generator
        ).tolist()

        for batch_id in batch_order:
            start = batch_id * self.batch_size
            end = min(
                start + self.batch_size, self.galaxy_count
            )
            # Batch-en belüli indexek keverése
            local_order = torch.randperm(
                end - start, generator=generator
            ).tolist()
            for local_index in local_order:
                yield start + local_index