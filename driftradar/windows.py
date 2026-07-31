"""Sliding windows over production streams.

NumericWindow keeps the most recent N float values. CategoricalWindow keeps
the most recent N labels with an incrementally maintained count table, so
reading counts is O(categories), not O(window).
"""

from __future__ import annotations

from collections import Counter, deque

import numpy as np


class NumericWindow:
    def __init__(self, maxlen: int):
        self._values: deque[float] = deque(maxlen=maxlen)

    def add(self, value: float) -> None:
        self._values.append(float(value))

    def extend(self, values) -> None:
        for v in values:
            self._values.append(float(v))

    def __len__(self) -> int:
        return len(self._values)

    def values(self) -> np.ndarray:
        return np.fromiter(self._values, dtype=np.float64, count=len(self._values))

    def to_list(self) -> list[float]:
        return list(self._values)


class CategoricalWindow:
    def __init__(self, maxlen: int):
        self._maxlen = maxlen
        self._values: deque[str] = deque()
        self._counts: Counter[str] = Counter()

    def add(self, value: str) -> None:
        value = str(value)
        self._values.append(value)
        self._counts[value] += 1
        if len(self._values) > self._maxlen:
            evicted = self._values.popleft()
            self._counts[evicted] -= 1
            if self._counts[evicted] <= 0:
                del self._counts[evicted]

    def __len__(self) -> int:
        return len(self._values)

    def counts(self) -> dict[str, int]:
        return dict(self._counts)

    def to_list(self) -> list[str]:
        return list(self._values)
