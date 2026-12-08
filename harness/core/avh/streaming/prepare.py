"""One CPU producer for fixed-rate replay; at most one completed input retained."""
import threading

from avh_sdk import clock


class ArrivalPreparer:
    def __init__(self, build):
        self.build = build
        self.condition = threading.Condition()
        self.build_lock = threading.Lock()
        self.stop = threading.Event()
        self.cache = None
        self.error = None
        self.produced = self.overwritten = self.fallbacks = 0
        self.thread = None

    def start(self, *, epoch_ns, period_ns, count, policy, stride, phase):
        if self.thread is not None:
            return

        def produce():
            try:
                index = phase if policy == 'periodic' else 0
                step = stride if policy == 'periodic' else 1
                while index < count and not self.stop.is_set():
                    release = epoch_ns + index * period_ns
                    if self.stop.wait(max(0, (release-clock.now_ns()) / 1e9)):
                        break
                    # If CPU fell behind, skip to the latest released eligible input.
                    latest = min(count-1, (clock.now_ns()-epoch_ns) // period_ns)
                    if policy == 'periodic':
                        latest -= (latest-phase) % stride
                    index = max(index, latest)
                    value = self.compute(index)
                    self._publish(index, value)
                    index += step
            except BaseException as exc:
                with self.condition:
                    self.error = exc
                    self.condition.notify_all()

        self.thread = threading.Thread(target=produce, name='streaming-cpu-prepare')
        self.thread.start()

    def _publish(self, index, value):
        with self.condition:
            self.overwritten += self.cache is not None
            self.cache = (index, value)
            self.produced += 1
            self.condition.notify_all()

    def compute(self, index):
        # Dataset/tokenizer state must not race with a replaced-input fallback.
        with self.build_lock:
            start = clock.now_ns()
            value = self.build(index)
            return value, start, clock.now_ns()

    def take(self, index):
        with self.condition:
            while self.cache is None or self.cache[0] < index:
                if self.error is not None:
                    raise self.error
                if self.stop.is_set():
                    raise RuntimeError('CPU preparer stopped before input was ready')
                self.condition.wait(.05)
            if self.cache[0] == index:
                _, value = self.cache
                self.cache = None
                return value
            # Keep the requested frame identity even if its prepared copy was replaced.
            self.fallbacks += 1
        return self.compute(index)

    def close(self):
        self.stop.set()
        with self.condition:
            self.condition.notify_all()
        if self.thread is not None:
            self.thread.join()
        self.cache = None
