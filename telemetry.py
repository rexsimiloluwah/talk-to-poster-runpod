"""Live telemetry behind the Runpod Live tab: GPU, usage and pod economics.

Three collectors feed the dashboard, and each is safe to call from any
thread:

- GpuSampler polls nvidia-smi in a background thread and keeps a rolling
  window of samples. In mock mode it makes up plausible numbers that spike
  while a request is running, so the dashboard renders on a laptop.
- UsageMetrics counts visitors, posters, questions, languages, grounding
  hits, per-model latency, GPU busy time and Qwen tokens.
- PodWatcher asks the Runpod API what this pod costs per hour, and how the
  optional Serverless endpoint's workers and queue look.
"""

import math
import os
import random
import shutil
import subprocess
import threading
import time
from collections import Counter, deque
from contextlib import contextmanager
from typing import Callable, Iterator

import runpod_utils

# One nvidia-smi call returns every number the GPU tiles need
GPU_FIELDS = [
    "name",
    "utilization.gpu",
    "memory.used",
    "memory.total",
    "power.draw",
    "power.limit",
    "temperature.gpu",
]

# What the simulated GPU looks like in mock mode (an idle and a busy L40S)
SIMULATED_GPU = {
    "name": "NVIDIA L40S (simulated)",
    "mem_total_gb": 45.0,
    "mem_idle_gb": 21.4,
    "mem_busy_gb": 23.1,
    "power_limit_w": 350.0,
    "power_idle_w": 78.0,
    "power_busy_w": 286.0,
    "temp_idle_c": 39.0,
    "temp_busy_c": 64.0,
}


def to_number(text: str) -> float | None:
    """Read one nvidia-smi field, which may be "[N/A]" on some GPUs.

    Args:
        text: Field as printed by nvidia-smi with nounits.

    Returns:
        The value, or None if the GPU does not report it.
    """
    try:
        return float(text)
    except ValueError:
        return None


def read_nvidia_smi(timeout: float = 5) -> dict:
    """Take one reading of the first GPU with nvidia-smi.

    Args:
        timeout: Seconds to wait for nvidia-smi.

    Returns:
        A sample: time, name, util (%), mem_used_gb, mem_total_gb, power_w,
        power_limit_w and temp_c. Missing numbers are None.
    """
    output = subprocess.run(
        [
            "nvidia-smi",
            f"--query-gpu={','.join(GPU_FIELDS)}",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        timeout=timeout,
        check=True,
    ).stdout
    fields = [field.strip() for field in output.splitlines()[0].split(",")]
    name, util, used, total, power, limit, temp = fields

    # nvidia-smi reports memory in MiB
    used_mib, total_mib = to_number(used), to_number(total)
    return {
        "time": time.time(),
        "name": name,
        "util": to_number(util),
        "mem_used_gb": used_mib / 1024 if used_mib is not None else None,
        "mem_total_gb": total_mib / 1024 if total_mib is not None else None,
        "power_w": to_number(power),
        "power_limit_w": to_number(limit),
        "temp_c": to_number(temp),
    }


def percentile(values: list[float], q: float) -> float | None:
    """Compute a percentile with linear interpolation between ranks.

    Args:
        values: Sample values, in any order.
        q: Percentile between 0 and 100.

    Returns:
        The percentile, or None when there are no values.
    """
    ordered = sorted(values)
    if not ordered:
        return None
    position = (len(ordered) - 1) * q / 100
    low, high = math.floor(position), math.ceil(position)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def economics(
    cost_per_hr: float,
    uptime_s: float,
    busy_s: float,
    answers: int,
) -> dict:
    """Work out what the booth costs, overall and per answer.

    Cost per answer charges each answer for the GPU-seconds it actually
    used, so it is what an answer costs on a GPU kept busy.

    Args:
        cost_per_hr: Pod price in US dollars per hour.
        uptime_s: Seconds the app has been up.
        busy_s: Seconds the models spent working.
        answers: Posters explained plus questions answered.

    Returns:
        spent (dollars so far), per_answer and answers_per_dollar (None
        before the first answer), capacity_per_hr (answers an hour at full
        load, None before the first answer) and busy_share (0 to 1).
    """
    per_answer = None
    if answers and busy_s:
        per_answer = cost_per_hr * busy_s / 3600 / answers
    return {
        "spent": cost_per_hr * uptime_s / 3600,
        "per_answer": per_answer,
        "answers_per_dollar": 1 / per_answer if per_answer else None,
        "capacity_per_hr": 3600 * answers / busy_s if busy_s else None,
        "busy_share": min(1.0, busy_s / uptime_s) if uptime_s else 0.0,
    }


class GpuSampler:
    """Sample GPU load, memory, power and temperature in the background."""

    def __init__(
        self,
        sample_seconds: float,
        window_seconds: float,
        simulate: bool,
        is_busy: Callable[[], bool],
    ) -> None:
        """Set up an empty rolling window; call start() to begin sampling.

        Args:
            sample_seconds: Seconds between readings.
            window_seconds: How much history to keep for the chart.
            simulate: Make up numbers instead of calling nvidia-smi.
            is_busy: Tells whether a request is running, which drives the
                simulated numbers.
        """
        self.sample_seconds = sample_seconds
        self.simulate = simulate
        self.is_busy = is_busy
        size = max(2, int(window_seconds / sample_seconds))
        self.samples = deque(maxlen=size)
        self.error = None
        self.lock = threading.Lock()
        self.temp_c = SIMULATED_GPU["temp_idle_c"]

    def start(self) -> "GpuSampler":
        """Start the sampling thread.

        Returns:
            This sampler, for chaining.
        """
        if not self.simulate and shutil.which("nvidia-smi") is None:
            self.error = "nvidia-smi not found"
            return self
        threading.Thread(
            target=self.run,
            name="gpu-sampler",
            daemon=True,
        ).start()
        return self

    def run(self) -> None:
        """Take a reading every sample_seconds, forever."""
        while True:
            try:
                if self.simulate:
                    sample = self.simulated_sample()
                else:
                    sample = read_nvidia_smi()
                with self.lock:
                    self.samples.append(sample)
                    self.error = None
            except Exception as error:
                with self.lock:
                    self.error = f"{type(error).__name__}: {error}"
            time.sleep(self.sample_seconds)

    def simulated_sample(self) -> dict:
        """Make up a reading that looks like an L40S serving the app.

        Returns:
            A sample in the same format as read_nvidia_smi.
        """
        gpu = SIMULATED_GPU
        busy = self.is_busy()
        jitter = random.uniform(-1, 1)

        # Temperature drifts toward its busy or idle level
        target = gpu["temp_busy_c"] if busy else gpu["temp_idle_c"]
        self.temp_c += (target - self.temp_c) * 0.08

        return {
            "time": time.time(),
            "name": gpu["name"],
            "util": random.uniform(86, 99) if busy else random.uniform(0, 4),
            "mem_used_gb": (
                gpu["mem_busy_gb"] if busy else gpu["mem_idle_gb"]
            ) + 0.05 * jitter,
            "mem_total_gb": gpu["mem_total_gb"],
            "power_w": (
                gpu["power_busy_w"] if busy else gpu["power_idle_w"]
            ) + 6 * jitter,
            "power_limit_w": gpu["power_limit_w"],
            "temp_c": self.temp_c + 0.3 * jitter,
        }

    def snapshot(self) -> dict:
        """Copy the latest reading and the history for the dashboard.

        Returns:
            latest (a sample or None), history (oldest first), error (None
            or a message) and simulated (bool).
        """
        with self.lock:
            return {
                "latest": self.samples[-1] if self.samples else None,
                "history": list(self.samples),
                "error": self.error,
                "simulated": self.simulate,
            }


class UsageMetrics:
    """Thread-safe counters for everything visitors do with the app."""

    def __init__(self, feed_size: int = 8, window: int = 500) -> None:
        """Start every counter at zero.

        Args:
            feed_size: How many recent events the live feed keeps.
            window: How many recent timings each latency keeps.
        """
        self.lock = threading.Lock()
        self.window = window
        self.started = time.time()
        self.visitors = set()
        self.active_visitors = set()
        self.posters = 0
        self.questions = Counter()
        self.languages = Counter()
        self.grounding = Counter()
        self.latency = {}
        self.voice_to_voice = deque(maxlen=window)
        self.busy_seconds = 0.0
        self.in_flight = 0
        self.tokens = 0
        self.generation_seconds = 0.0
        self.backends = Counter()
        self.feed = deque(maxlen=feed_size)
        self.trace = None

    def is_busy(self) -> bool:
        """Tell whether a model is working right now.

        Returns:
            True while any timed step is running.
        """
        with self.lock:
            return self.in_flight > 0

    @contextmanager
    def busy(self) -> Iterator[None]:
        """Mark the GPU as busy for the duration of a block."""
        with self.lock:
            self.in_flight += 1
        try:
            yield
        finally:
            with self.lock:
                self.in_flight -= 1

    def record_visit(self, session: str | None) -> None:
        """Count a page visit.

        Args:
            session: Gradio session hash of the visitor.
        """
        with self.lock:
            self.visitors.add(session or "anonymous")

    def record_step(self, name: str, seconds: float) -> None:
        """Record how long one model step took.

        Args:
            name: Step name, such as "Whisper" or "Qwen2.5-VL".
            seconds: Wall-clock time of the step.
        """
        with self.lock:
            timings = self.latency.setdefault(name, deque(maxlen=self.window))
            timings.append(seconds)
            self.busy_seconds += seconds

    def record_generation(
        self,
        tokens: int,
        seconds: float,
        backend: str,
    ) -> None:
        """Record one call to the vision model.

        Args:
            tokens: Tokens it generated.
            seconds: Wall-clock time, image prefill included.
            backend: Where it ran, such as "pod GPU" or "Runpod Serverless".
        """
        with self.lock:
            self.tokens += tokens
            self.generation_seconds += seconds
            self.backends[backend] += 1

    def record_answer(
        self,
        session: str | None,
        language: str,
        kind: str,
        text: str,
        seconds: float,
    ) -> None:
        """Count a spoken poster summary or answer, and add it to the feed.

        Args:
            session: Gradio session hash of the visitor.
            language: Visitor's language.
            kind: "poster", "voice" or "typed".
            text: Poster summary, or the visitor's question.
            seconds: Time from the request to the voice being ready.
        """
        with self.lock:
            self.visitors.add(session or "anonymous")
            self.active_visitors.add(session or "anonymous")
            self.languages[language] += 1
            self.voice_to_voice.append(seconds)
            if kind == "poster":
                self.posters += 1
            else:
                self.questions[kind] += 1
            self.feed.appendleft(
                {
                    "time": time.time(),
                    "kind": kind,
                    "language": language,
                    "text": text,
                    "seconds": seconds,
                }
            )

    def record_grounding(self, label: str | None, seconds: float) -> None:
        """Count a visual citation, and add it to the feed.

        Args:
            label: Name of the region found, or None if none was found.
            seconds: Time the grounding step took.
        """
        with self.lock:
            self.grounding["hit" if label else "miss"] += 1
            self.feed.appendleft(
                {
                    "time": time.time(),
                    "kind": "grounding",
                    "language": None,
                    "text": label or "",
                    "seconds": seconds,
                }
            )

    def record_trace(
        self,
        session: str | None,
        kind: str | None,
        timings: dict,
    ) -> None:
        """Keep the step timings of the latest request for the waterfall.

        Args:
            session: Gradio session hash of the visitor.
            kind: "poster", "voice" or "typed", or None to keep the kind
                of this session's previous trace (used by grounding).
            timings: Seconds per step, in the order the steps ran.
        """
        with self.lock:
            previous = self.trace or {}
            if kind is None:
                same = previous.get("session") == session
                kind = previous.get("kind") if same else "answer"
            self.trace = {
                "session": session,
                "kind": kind,
                "steps": list(timings.items()),
                "time": time.time(),
            }

    def snapshot(self) -> dict:
        """Summarise every counter for the dashboard.

        Returns:
            A plain dict of counts, latency percentiles, tokens per second,
            busy time, the feed and the latest trace.
        """
        with self.lock:
            latency = {
                name: {
                    "p50": percentile(list(values), 50),
                    "p95": percentile(list(values), 95),
                    "count": len(values),
                }
                for name, values in self.latency.items()
            }
            if self.voice_to_voice:
                latency["Request → voice"] = {
                    "p50": percentile(list(self.voice_to_voice), 50),
                    "p95": percentile(list(self.voice_to_voice), 95),
                    "count": len(self.voice_to_voice),
                }
            tokens_per_s = None
            if self.generation_seconds:
                tokens_per_s = self.tokens / self.generation_seconds
            questions = sum(self.questions.values())
            return {
                "uptime_s": time.time() - self.started,
                "visitors": len(self.visitors),
                "active_visitors": len(self.active_visitors),
                "posters": self.posters,
                "questions": questions,
                "voice_questions": self.questions["voice"],
                "typed_questions": self.questions["typed"],
                "answers": self.posters + questions,
                "languages": self.languages.most_common(),
                "grounding_hits": self.grounding["hit"],
                "grounding_total": sum(self.grounding.values()),
                "latency": latency,
                "busy_seconds": self.busy_seconds,
                "busy_now": self.in_flight > 0,
                "tokens": self.tokens,
                "tokens_per_s": tokens_per_s,
                "backends": dict(self.backends),
                "feed": list(self.feed),
                "trace": dict(self.trace) if self.trace else None,
            }


class PodWatcher:
    """Track this pod's price and the Serverless endpoint's health."""

    def __init__(
        self,
        fallback_cost_per_hr: float,
        cost_refresh_seconds: float,
        serverless_refresh_seconds: float,
        endpoint_id: str = "",
        api_key: str = "",
    ) -> None:
        """Read what Runpod tells the pod about itself through env vars.

        Args:
            fallback_cost_per_hr: Price to show when the API can't say.
            cost_refresh_seconds: Seconds between price lookups.
            serverless_refresh_seconds: Seconds between health checks.
            endpoint_id: Serverless endpoint ID, or "" if there is none.
            api_key: Runpod API key; inside a pod Runpod injects one.
        """
        self.pod_id = os.environ.get("RUNPOD_POD_ID", "")
        self.datacenter = os.environ.get("RUNPOD_DC_ID", "")
        self.public_ip = os.environ.get("RUNPOD_PUBLIC_IP", "")
        self.endpoint_id = endpoint_id
        self.api_key = api_key
        self.cost_refresh_seconds = cost_refresh_seconds
        self.serverless_refresh_seconds = serverless_refresh_seconds
        self.lock = threading.Lock()
        self.cost_per_hr = fallback_cost_per_hr
        self.cost_source = "estimate from config.yaml"
        self.cost_error = None
        self.serverless = None
        self.serverless_error = None

    def start(self) -> "PodWatcher":
        """Start polling the Runpod API, if there is anything to ask.

        Returns:
            This watcher, for chaining.
        """
        if self.api_key and (self.pod_id or self.endpoint_id):
            threading.Thread(
                target=self.run,
                name="pod-watcher",
                daemon=True,
            ).start()
        return self

    def run(self) -> None:
        """Refresh the price and the endpoint health on their own clocks."""
        next_cost, next_health = 0.0, 0.0
        while True:
            now = time.time()
            if self.pod_id and now >= next_cost:
                self.refresh_cost()
                next_cost = now + self.cost_refresh_seconds
            if self.endpoint_id and now >= next_health:
                self.refresh_serverless()
                next_health = now + self.serverless_refresh_seconds
            time.sleep(1)

    def refresh_cost(self) -> None:
        """Ask the Runpod API for this pod's price per hour."""
        try:
            cost = runpod_utils.pod_cost_per_hr(self.pod_id, self.api_key)
        except Exception as error:
            with self.lock:
                self.cost_error = str(error)
            print(f"Pod price lookup failed, keeping the estimate: {error}")
            return
        with self.lock:
            self.cost_per_hr = cost
            self.cost_source = "live from the Runpod API"
            self.cost_error = None

    def refresh_serverless(self) -> None:
        """Ask the Serverless endpoint for its workers and queue."""
        try:
            health = runpod_utils.endpoint_health(
                self.endpoint_id,
                self.api_key,
            )
        except Exception as error:
            with self.lock:
                self.serverless_error = f"{type(error).__name__}"
            return
        with self.lock:
            self.serverless = health
            self.serverless_error = None

    def snapshot(self) -> dict:
        """Copy what we know about the pod for the dashboard.

        Returns:
            pod_id, datacenter, cost_per_hr, cost_source, endpoint_id,
            serverless (health report or None) and serverless_error.
        """
        with self.lock:
            return {
                "pod_id": self.pod_id,
                "datacenter": self.datacenter,
                "cost_per_hr": self.cost_per_hr,
                "cost_source": self.cost_source,
                "endpoint_id": self.endpoint_id,
                "serverless": self.serverless,
                "serverless_error": self.serverless_error,
            }
