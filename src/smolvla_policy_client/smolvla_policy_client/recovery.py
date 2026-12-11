"""Simulation session ownership and stale-result fence across sensor pauses."""

import time


class SessionWorker:
    """Let each controller finish without closing the session-owned worker."""

    def __init__(self, worker, after_ns, logger=None):
        self.worker = worker
        self.after_ns = after_ns
        self.logger = logger

    @property
    def rtc_support(self):
        return self.worker.rtc_support

    def raise_if_failed(self, timeout_s):
        return self.worker.raise_if_failed(timeout_s)

    def submit(self, request):
        accepted = self.worker.submit(request)
        if self.logger is not None and accepted is False:
            self.logger.warn(
                f"inference submit rejected: request_id={request.request_id}; observation mailbox busy")
        return accepted

    def take_result(self):
        result = self.worker.take_result()
        if result is not None and self.logger is not None:
            now_ns = time.monotonic_ns()
            age_ms = (now_ns - result.observed_ns) / 1_000_000
            if age_ms >= 250:
                finished_ns = getattr(result, "finished_ns", now_ns)
                self.logger.warn(
                    f"slow inference result: request_id={result.request_id} "
                    f"observation_to_finish_ms={(finished_ns - result.observed_ns) / 1_000_000:.1f} "
                    f"finish_to_read_ms={(now_ns - finished_ns) / 1_000_000:.1f} "
                    f"total_ms={age_ms:.1f}")
        if result is not None and result.observed_ns <= self.after_ns:
            return None
        return result

    def close(self):
        # The outer session closes the real worker exactly once.
        return None
