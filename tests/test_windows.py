from driftradar.windows import CategoricalWindow, NumericWindow


def test_numeric_window_evicts_oldest():
    w = NumericWindow(maxlen=3)
    w.extend([1, 2, 3, 4])
    assert w.to_list() == [2.0, 3.0, 4.0]
    assert len(w) == 3


def test_numeric_window_values_dtype():
    w = NumericWindow(maxlen=5)
    w.extend([1.5, 2.5])
    vals = w.values()
    assert vals.dtype.kind == "f"
    assert vals.tolist() == [1.5, 2.5]


def test_categorical_window_counts_track_eviction():
    w = CategoricalWindow(maxlen=3)
    for v in ["a", "a", "b", "c"]:
        w.add(v)
    # first "a" evicted
    assert w.counts() == {"a": 1, "b": 1, "c": 1}
    w.add("d")
    w.add("d")
    assert w.counts() == {"c": 1, "d": 2}
    assert len(w) == 3


def test_categorical_window_removes_zero_count_keys():
    w = CategoricalWindow(maxlen=1)
    w.add("x")
    w.add("y")
    assert "x" not in w.counts()
