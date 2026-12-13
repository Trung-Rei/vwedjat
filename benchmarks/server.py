"""What the server did during a level: vwedjat's Prometheus counters (GET /metrics, with
`vwedjat serve --enable-metrics`) before and after it, and the GPU sampled meanwhile
(NVIDIA, when pynvml is installed). Other servers simply report none of this."""

from __future__ import annotations

import re
import threading
import time
import urllib.request
from collections import defaultdict

_LINE = re.compile(r'^(\w+)(?:\{([^}]*)\})?\s+(\S+)$')
_LABEL = re.compile(r'(\w+)="([^"]*)"')


def scrape(base_url: str) -> dict | None:
    """{(name, frozenset(labels)): value}, or None without /metrics."""
    try:
        with urllib.request.urlopen(base_url.rstrip("/") + "/metrics", timeout=5) as r:
            text = r.read().decode()
    except Exception:  # noqa: BLE001 - not every server has it
        return None
    return parse(text)


def parse(text: str) -> dict:
    """Prometheus text format -> {(name, frozenset(labels)): value}."""
    out = {}
    for line in text.splitlines():
        m = _LINE.match(line)
        if m and not line.startswith("#"):
            out[(m[1], frozenset(_LABEL.findall(m[2] or "")))] = float(m[3])
    return out


def models(base_url: str) -> dict | None:
    import json

    try:
        with urllib.request.urlopen(base_url.rstrip("/") + "/v1/models", timeout=5) as r:
            return json.loads(r.read())
    except Exception:  # noqa: BLE001
        return None


def delta(before: dict | None, after: dict | None, wall_s: float) -> dict | None:
    """Per stage: batches, mean batch size and latency, busy share of the level; per model
    span: count and mean. The stages of one pipeline overlap, so busy shares add past 1."""
    if not before or not after or wall_s <= 0:
        return None

    def d(name, labels):
        return after.get((name, labels), 0.0) - before.get((name, labels), 0.0)

    stages, spans = defaultdict(dict), {}
    for (name, labels), _ in after.items():
        lab = dict(labels)
        if name == "vwedjat_stage_batch_size_count":
            n = d(name, labels)
            if n:
                s = stages[lab["stage"]]
                s["batches"] = int(n)
                s["batch_size_mean"] = d("vwedjat_stage_batch_size_sum", labels) / n
                s["batch_ms_mean"] = 1e3 * d("vwedjat_stage_batch_latency_seconds_sum", labels) / n
        elif name == "vwedjat_stage_busy_seconds_total":
            stages[lab["stage"]]["busy"] = d(name, labels) / wall_s
        elif name == "vwedjat_model_span_seconds_count":
            n = d(name, labels)
            if n:
                spans[f"{lab.get('stage', '')}/{lab['span']}"] = dict(
                    n=int(n), ms_mean=1e3 * d("vwedjat_model_span_seconds_sum", labels) / n,
                    busy=d("vwedjat_model_span_seconds_sum", labels) / wall_s)
    return dict(stages=dict(stages), spans=spans)


class GpuMonitor:
    """GPU utilization and memory every 0.5 s on the first NVIDIA GPU; empty elsewhere."""

    def __init__(self):
        self.rows: list[tuple[float, float, float]] = []  # perf_counter, util %, used MiB
        self._stop = threading.Event()
        try:
            import pynvml

            pynvml.nvmlInit()
            self._nvml, self._h = pynvml, pynvml.nvmlDeviceGetHandleByIndex(0)
        except Exception:  # noqa: BLE001 - no NVIDIA GPU or no pynvml
            self._nvml = None

    def __enter__(self):
        if self._nvml:
            threading.Thread(target=self._run, daemon=True).start()
        return self

    def __exit__(self, *exc):
        self._stop.set()

    def _run(self):
        while not self._stop.wait(0.5):
            u = self._nvml.nvmlDeviceGetUtilizationRates(self._h)
            m = self._nvml.nvmlDeviceGetMemoryInfo(self._h)
            self.rows.append((time.perf_counter(), float(u.gpu), m.used / 2**20))

    def between(self, t0: float, t1: float) -> dict | None:
        xs = [r for r in self.rows if t0 <= r[0] <= t1]
        if not xs:
            return None
        return dict(util_mean=sum(r[1] for r in xs) / len(xs), mem_max_mib=max(r[2] for r in xs))
