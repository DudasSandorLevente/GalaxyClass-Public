from itertools import groupby

from Source.BatchAwareSampler import BatchAwareSampler


class Layout:
    batch_size = 3
    batch_count = 4

    def __len__(self):
        return 10

    def __getitem__(self, index):
        raise AssertionError("Sampler read a graph")


def test_sampler_is_reproducible_local_and_complete_across_epochs():
    sampler = BatchAwareSampler(Layout(), seed=42)
    second = BatchAwareSampler(Layout(), seed=42)
    orders = []
    for epoch in range(5):
        sampler.set_epoch(epoch)
        second.set_epoch(epoch)
        order = list(sampler)
        assert order == list(sampler) == list(second)
        assert len(sampler) == 10 and sorted(order) == list(range(10))
        groups = {key: len(list(group)) for key, group in groupby(order, lambda index: index // 3)}
        assert groups == {0: 3, 1: 3, 2: 3, 3: 1}
        orders.append(tuple(order))
    assert len(set(orders)) > 1
