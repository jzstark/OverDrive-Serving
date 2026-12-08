"""One active request and one pending frame; no model or timing predictions."""


class Pending:
    def __init__(self, *, policy, stride=1, phase=0, window_ns=0, wait_ns=0):
        if policy not in ("latest", "latest_wait", "periodic"):
            raise ValueError("unknown policy")
        if stride < 1 or not 0 <= phase < stride or window_ns < 0 or wait_ns < 0:
            raise ValueError("invalid periodic selection")
        self.policy, self.stride, self.phase = policy, stride, phase
        self.window_ns = window_ns
        self.wait_ns = wait_ns
        self.item = None

    def offer(self, index, release_ns):
        dropped = []
        if self.policy == "periodic" and index % self.stride != self.phase:
            return [(index, "periodic_not_selected")]
        if self.item is not None:
            reason = ('missed_start_window' if self.policy == 'periodic'
                      and release_ns > self.item[1] + self.window_ns else 'superseded_before_start')
            dropped.append((self.item[0], reason))
        self.item = (index, release_ns)
        return dropped

    def take(self, now_ns, *, busy, next_release_ns=None):
        if self.item is None:
            return None, []
        index, release = self.item
        if self.policy == "periodic" and now_ns > release + self.window_ns:
            self.item = None
            return None, [(index, "missed_start_window")]
        if busy or now_ns < release:
            return None, []
        if (self.policy == 'latest_wait' and next_release_ns is not None
                and 0 < next_release_ns-now_ns <= self.wait_ns):
            return None, []
        self.item = None
        return index, []
