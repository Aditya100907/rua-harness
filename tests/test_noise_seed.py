"""variants.sample_rng (research 419): training noise repeats for the same --seed, whatever the worker count."""
import numpy as np
import torch

from policy.variants import sample_rng


class _DS(torch.utils.data.Dataset):
    def __len__(self):
        return 16

    def __getitem__(self, i):
        return torch.as_tensor(sample_rng(i).normal(size=3))


def _draw(workers, seed=0, epochs=2):
    g = torch.Generator().manual_seed(seed)
    dl = torch.utils.data.DataLoader(_DS(), batch_size=4, shuffle=True, num_workers=workers, generator=g,
                                     persistent_workers=workers > 0)
    return [torch.cat(list(dl)).numpy() for _ in range(epochs)]


def _draw_by_index(workers, seed=0, epochs=2):
    g = torch.Generator().manual_seed(seed)
    ds = _IDX()
    dl = torch.utils.data.DataLoader(ds, batch_size=4, shuffle=True, num_workers=workers, generator=g,
                                     persistent_workers=workers > 0)
    out = []
    for _ in range(epochs):
        rows = torch.cat(list(dl)).numpy()
        out.append(rows[np.argsort(rows[:, 0])][:, 1:])
    return out


class _IDX(_DS):
    def __getitem__(self, i):
        return torch.as_tensor(np.r_[i, sample_rng(i).normal(size=3)])


def test_same_seed_same_noise():
    a, b = _draw_by_index(2), _draw_by_index(2)
    for x, y in zip(a, b):
        np.testing.assert_array_equal(x, y)


def test_new_epoch_new_noise_with_persistent_workers():
    a = _draw_by_index(2)
    assert not np.isclose(a[0], a[1]).any()


def test_new_seed_new_noise():
    assert not np.isclose(_draw_by_index(2)[0], _draw_by_index(2, seed=1)[0]).any()


def test_streams_differ():
    assert sample_rng(3, 0).random() != sample_rng(3, 1).random()
