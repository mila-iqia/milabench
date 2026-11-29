"""TimedIterator with overlapping epoch iterators (lightning creates the next one first)."""

from benchmate.metrics import TimedIterator


class _Event:
    """CPU stand-in for a device event"""

    def __init__(self, enable_timing=True):
        self.t = 0.0

    def record(self):
        import time

        self.t = time.time()

    def synchronize(self):
        pass

    def elapsed_time(self, end):
        return (end.t - self.t) * 1000


def _timed(loader):
    return TimedIterator(
        loader, event_fn=_Event, push=lambda *args, **kwargs: None, device="cpu", earlystop=10_000
    )


def test_next_epoch_created_before_previous_closed():
    loader = [([1, 2],), ([3, 4],), ([5, 6],)]
    timed = _timed(loader)

    epoch1 = iter(timed)
    assert next(epoch1) == ([1, 2],)

    # the next epoch's iterator is created while the previous one is still open
    epoch2 = iter(timed)
    epoch1.close()

    # closing the old one must not stop the new one
    assert list(epoch2) == loader


def test_stale_iterator_stops():
    loader = [([1, 2],), ([3, 4],), ([5, 6],)]
    timed = _timed(loader)

    epoch1 = iter(timed)
    assert next(epoch1) == ([1, 2],)
    epoch2 = iter(timed)

    # the old one stops instead of failing, the new one keeps going
    assert list(epoch1) == []
    assert list(epoch2) == loader
