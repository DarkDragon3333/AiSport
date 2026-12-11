"""Optional time series using the existing stage 1 resource sampler."""

from eval_2.stage_1.stage1 import LoadSampler
from eval_2.stage_3.telemetry import append_event, utc_now


class HardwareSampler(LoadSampler):
    def __init__(self, tag, mode, interval, path, redact, run_id):
        super().__init__(model_name=tag)
        self.mode = mode
        self.interval = interval
        self.path = path
        self.redact = redact
        self.run_id = run_id

    def _loop(self):
        while not self._stop.wait(self.interval):
            self._take()

    def _take(self):
        series = {
            "cpu_pct": self.cpu, "ram_pct": self.ram_pct, "ram_used_bytes": self.ram_used,
            "gpu_pct": self.gpu_pct, "vram_used_mib": self.vram_used,
        }
        counts = {key: len(values) for key, values in series.items()}
        started = utc_now()
        super()._take()
        append_event(self.path, {
            "event": "hardware_sample", "run_id": self.run_id, "tag": self.model_name, "mode": self.mode,
            "timestamp": started, "sample_finished_at": utc_now(), "scope": "host",
            **{key: values[-1] if len(values) > counts[key] else None for key, values in series.items()},
            "ram_total_bytes": self.ram_total, "vram_total_mib": self.vram_total,
        }, self.redact)
