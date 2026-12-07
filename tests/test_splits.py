import pandas as pd

from predictive_maintenance.splits import split_dataset


def _data(rows=1000, rate=0.05):
    x = pd.DataFrame({"a": range(rows)})
    y = pd.Series([1 if i < int(rows * rate) else 0 for i in range(rows)])
    return x, y


def test_partitions_are_disjoint_and_complete():
    x, y = _data()
    tx, vx, sx, *_ = split_dataset(x, y)
    parts = [set(tx.index), set(vx.index), set(sx.index)]
    assert parts[0].isdisjoint(parts[1]) and parts[0].isdisjoint(parts[2]) and parts[1].isdisjoint(parts[2])
    assert set.union(*parts) == set(x.index)


def test_split_is_stratified_and_reproducible():
    x, y = _data()
    first = split_dataset(x, y)
    second = split_dataset(x, y)
    assert first[0].index.equals(second[0].index)
    for target in first[3:]:
        assert abs(target.mean() - y.mean()) < 0.005
