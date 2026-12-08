"""HTML for the Runpod Live tab, and the phone's one-line live stat.

Every function here is pure: it takes snapshots from telemetry.py and
returns HTML (or a DataFrame for the chart), so the dashboard can be
redrawn every couple of seconds without touching any model.
"""

import functools
import html
import time

import pandas as pd

import telemetry

# Colours: Runpod violet for the GPU, one hue per model in the waterfall
ACCENT = "#7c3aed"
STEP_COLORS = {
    "Whisper": "#0ea5e9",
    "Qwen2.5-VL": "#7c3aed",
    "Kokoro": "#f59e0b",
    "Grounding": "#10b981",
}
STEP_ORDER = ["Whisper", "Qwen2.5-VL", "Kokoro", "Grounding", "Request → voice"]
CHART_COLORS = {
    "GPU utilization": "#7c3aed",
    "VRAM used": "#0ea5e9",
    "Power draw": "#f59e0b",
}
KIND_ICONS = {"poster": "📸", "voice": "🎙️", "typed": "⌨️", "grounding": "🔍"}
KIND_NAMES = {
    "poster": "Poster explained",
    "voice": "Voice question",
    "typed": "Typed question",
    "answer": "Answer",
}

CSS = """
.rp-wrap { font-variant-numeric: tabular-nums; }
.rp-header {
  display: flex; flex-wrap: wrap; gap: 18px; align-items: center;
  justify-content: space-between; padding: 20px 24px; border-radius: 18px;
  color: #fff;
  background: linear-gradient(120deg, #4c1d95 0%, #7c3aed 50%, #4f46e5 100%);
}
.rp-header h2 { margin: 0; font-size: 1.7rem; color: #fff; }
.rp-header p { margin: 4px 0 0; opacity: .88; color: #fff; }
.rp-pills { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 12px; }
.rp-pill {
  background: rgba(255,255,255,.16); border: 1px solid rgba(255,255,255,.28);
  border-radius: 999px; padding: 3px 11px; font-size: .85rem; color: #fff;
}
.rp-dot {
  display: inline-block; width: 9px; height: 9px; border-radius: 50%;
  background: #22c55e; margin-right: 6px; animation: rp-pulse 1.6s infinite;
}
.rp-dot.rp-idle { background: #a5b4fc; animation: none; }
@keyframes rp-pulse {
  0% { box-shadow: 0 0 0 0 rgba(34,197,94,.7); }
  70% { box-shadow: 0 0 0 9px rgba(34,197,94,0); }
  100% { box-shadow: 0 0 0 0 rgba(34,197,94,0); }
}
.rp-sim {
  background: #fbbf24; color: #1f2937; border-radius: 6px;
  padding: 2px 8px; font-weight: 700; font-size: .75rem;
}
.rp-qr {
  background: #fff; color: #111827; border-radius: 14px; padding: 10px;
  text-align: center; font-size: .78rem; font-weight: 600;
}
.rp-qr svg { width: 124px; height: 124px; display: block; margin: 0 auto 4px; }
.rp-section {
  margin: 20px 0 10px; font-size: .8rem; font-weight: 700;
  letter-spacing: .08em; text-transform: uppercase;
  color: var(--body-text-color-subdued);
}
.rp-grid {
  display: grid; gap: 12px;
  grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
}
.rp-grid.rp-three {
  grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
}
.rp-cols {
  display: grid; gap: 12px;
  grid-template-columns: repeat(auto-fit, minmax(340px, 1fr));
}
.rp-tile, .rp-card {
  position: relative; padding: 14px 16px; border-radius: 14px;
  background: var(--block-background-fill);
  border: 1px solid var(--block-border-color); overflow: hidden;
}
.rp-tile::before {
  content: ""; position: absolute; left: 0; top: 0; bottom: 0; width: 4px;
  background: var(--rp-accent, #7c3aed);
}
.rp-card h3 { margin: 0 0 10px; font-size: 1rem; }
.rp-label {
  font-size: .76rem; text-transform: uppercase; letter-spacing: .05em;
  color: var(--body-text-color-subdued);
}
.rp-value {
  font-size: 1.95rem; font-weight: 750; line-height: 1.15; margin-top: 4px;
}
.rp-value small {
  font-size: .95rem; font-weight: 500; margin-left: 2px;
  color: var(--body-text-color-subdued);
}
.rp-sub {
  font-size: .83rem; margin-top: 4px; color: var(--body-text-color-subdued);
}
.rp-meter {
  height: 6px; border-radius: 999px; margin-top: 10px; overflow: hidden;
  background: var(--border-color-primary);
}
.rp-meter span {
  display: block; height: 100%; border-radius: 999px;
  background: var(--rp-accent, #7c3aed); transition: width .8s ease;
}
.rp-wrap .rp-table {
  width: 100%; border-collapse: collapse; font-size: .93rem;
  border: none !important;
}
.rp-wrap .rp-table th, .rp-wrap .rp-table td {
  border: none !important; padding: 7px 6px; text-align: left;
  border-bottom: 1px solid var(--border-color-primary) !important;
}
.rp-wrap .rp-table th {
  font-weight: 600; font-size: .74rem; padding: 4px 6px;
  text-transform: uppercase; letter-spacing: .05em;
  color: var(--body-text-color-subdued);
}
.rp-wrap .rp-table tr:last-child td { border-bottom: none !important; }
.rp-swatch {
  display: inline-block; width: 10px; height: 10px; border-radius: 3px;
  margin-right: 8px; vertical-align: middle;
}
.rp-trace {
  display: flex; height: 36px; border-radius: 10px; overflow: hidden;
  margin: 12px 0 8px;
}
.rp-trace div {
  display: flex; align-items: center; justify-content: center; color: #fff;
  font-size: .8rem; font-weight: 600; white-space: nowrap; overflow: hidden;
  min-width: 3px;
}
.rp-feed { list-style: none; margin: 0; padding: 0; }
.rp-feed li {
  display: flex; gap: 10px; align-items: baseline; padding: 7px 0;
  font-size: .93rem; border-bottom: 1px solid var(--border-color-primary);
}
.rp-feed li:last-child { border-bottom: none; }
.rp-when {
  margin-left: auto; white-space: nowrap; font-size: .8rem;
  color: var(--body-text-color-subdued);
}
.rp-chips { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 8px; }
.rp-chip {
  border: 1px solid var(--border-color-primary); border-radius: 999px;
  padding: 1px 9px; font-size: .82rem;
}
.rp-kv {
  display: grid; grid-template-columns: max-content 1fr; gap: 7px 16px;
  margin: 0; font-size: .93rem;
}
.rp-kv dt { color: var(--body-text-color-subdued); }
.rp-kv dd { margin: 0; font-weight: 600; }
.rp-empty {
  font-size: .9rem; padding: 6px 0; color: var(--body-text-color-subdued);
}
#live-line { text-align: center; font-size: .85em; opacity: .9; }
"""


def esc(value: object) -> str:
    """Escape any value for safe use inside HTML.

    Args:
        value: Text or number to show.

    Returns:
        The HTML-escaped string.
    """
    return html.escape(str(value))


def fmt_int(number: float) -> str:
    """Format a count with thousands separators.

    Args:
        number: Count to show.

    Returns:
        The count, such as "2,500".
    """
    return f"{round(number):,}"


def fmt_money(dollars: float | None) -> str:
    """Format dollars with enough decimals to show tiny amounts.

    Args:
        dollars: Amount in US dollars, or None.

    Returns:
        The amount, such as "$0.86", "$0.012", "$0.0041" or "$0.00042",
        or "–" for None.
    """
    if dollars is None:
        return "–"
    if dollars >= 0.1:
        return f"${dollars:,.2f}"
    if dollars >= 0.01:
        return f"${dollars:.3f}"
    if dollars >= 0.001:
        return f"${dollars:.4f}"
    return f"${dollars:.5f}"


def fmt_seconds(seconds: float | None) -> str:
    """Format a latency in milliseconds or seconds.

    Args:
        seconds: Duration in seconds, or None.

    Returns:
        The duration, such as "420 ms" or "1.8 s", or "–".
    """
    if seconds is None:
        return "–"
    if seconds < 1:
        return f"{seconds * 1000:.0f} ms"
    return f"{seconds:.1f} s"


def fmt_duration(seconds: float) -> str:
    """Format an uptime in hours, minutes and seconds.

    Args:
        seconds: Duration in seconds.

    Returns:
        The duration, such as "1h 12m", "4m 03s" or "12s".
    """
    seconds = int(seconds)
    hours, rest = divmod(seconds, 3600)
    minutes, seconds = divmod(rest, 60)
    if hours:
        return f"{hours}h {minutes:02d}m"
    if minutes:
        return f"{minutes}m {seconds:02d}s"
    return f"{seconds}s"


def fmt_ago(timestamp: float) -> str:
    """Say how long ago something happened.

    Args:
        timestamp: Unix time of the event.

    Returns:
        A short phrase such as "just now" or "3 min ago".
    """
    seconds = time.time() - timestamp
    if seconds < 5:
        return "just now"
    if seconds < 60:
        return f"{seconds:.0f} s ago"
    if seconds < 3600:
        return f"{seconds / 60:.0f} min ago"
    return f"{seconds / 3600:.0f} h ago"


def first_sentence(text: str, limit: int = 70) -> str:
    """Shorten text to its first sentence, within a length limit.

    Args:
        text: Text to shorten.
        limit: Longest result, in characters.

    Returns:
        The first sentence, cut with an ellipsis if still too long.
    """
    sentence = text.split(". ")[0].strip()
    if len(sentence) > limit:
        sentence = sentence[: limit - 1].rstrip() + "…"
    return sentence


@functools.lru_cache(maxsize=4)
def qr_svg(url: str) -> str:
    """Draw a QR code for a URL as inline SVG.

    Args:
        url: Link the code should open.

    Returns:
        The SVG markup, or "" if the qrcode package is not installed.
    """
    try:
        import qrcode
        import qrcode.image.svg
    except ImportError:
        return ""
    image = qrcode.make(
        url,
        image_factory=qrcode.image.svg.SvgPathImage,
        border=1,
    )
    return image.to_string(encoding="unicode")


def tile(
    label: str,
    value: str,
    sub: str = "",
    meter: float | None = None,
    accent: str = ACCENT,
) -> str:
    """Draw one stat tile.

    Args:
        label: Small caption above the number.
        value: The big number, as HTML (may hold a <small> unit).
        sub: Line of context under the number, as HTML.
        meter: Fill of the bar under the number, 0 to 1, or None for none.
        accent: Colour of the tile's edge and bar.

    Returns:
        The tile's HTML.
    """
    bar = ""
    if meter is not None:
        width = max(0.0, min(1.0, meter)) * 100
        bar = (
            '<div class="rp-meter">'
            f'<span style="width:{width:.1f}%"></span></div>'
        )
    return (
        f'<div class="rp-tile" style="--rp-accent:{accent}">'
        f'<div class="rp-label">{esc(label)}</div>'
        f'<div class="rp-value">{value}</div>'
        f"{bar}"
        f'<div class="rp-sub">{sub}</div>'
        "</div>"
    )


def section(title: str) -> str:
    """Draw a section heading.

    Args:
        title: Heading text.

    Returns:
        The heading's HTML.
    """
    return f'<div class="rp-section">{esc(title)}</div>'


def render_header(gpu: dict, usage: dict, pod: dict, public_url: str) -> str:
    """Draw the violet banner: what runs where, uptime, and a QR to try it.

    Args:
        gpu: GpuSampler snapshot.
        usage: UsageMetrics snapshot.
        pod: PodWatcher snapshot.
        public_url: Link for the QR code, or "" to leave it out.

    Returns:
        The banner's HTML.
    """
    latest = gpu["latest"] or {}

    # Status pills: live dot, hardware, place, uptime
    if usage["busy_now"]:
        state = '<span class="rp-dot"></span>Generating now'
    else:
        state = '<span class="rp-dot rp-idle"></span>Idle, ready for a visitor'
    pills = [state]
    if latest.get("name"):
        pills.append(f"🖥️ {esc(latest['name'])}")
    if pod["pod_id"]:
        pills.append(f"Pod {esc(pod['pod_id'])}")
    if pod["datacenter"]:
        pills.append(f"📍 {esc(pod['datacenter'])}")
    pills.append(f"⏱️ Up {fmt_duration(usage['uptime_s'])}")
    if gpu["simulated"]:
        pills.append('<span class="rp-sim">MOCK MODE · SIMULATED GPU</span>')
    pill_html = "".join(
        f'<span class="rp-pill">{pill}</span>' for pill in pills
    )

    # QR code so passers-by can try it from the booth screen
    qr = ""
    svg = qr_svg(public_url) if public_url else ""
    if svg:
        qr = f'<div class="rp-qr">{svg}Scan to talk to a poster</div>'

    return (
        '<div class="rp-header"><div>'
        "<h2>📡 Runpod Live</h2>"
        "<p>Three open models answering visitors on one Runpod GPU. Every "
        "number on this screen is measured live.</p>"
        f'<div class="rp-pills">{pill_html}</div>'
        f"</div>{qr}</div>"
    )


def render_gpu(gpu: dict) -> str:
    """Draw the four GPU tiles: utilization, VRAM, power and temperature.

    Args:
        gpu: GpuSampler snapshot.

    Returns:
        The tiles' HTML, or a note if there are no readings.
    """
    latest = gpu["latest"]
    if not latest:
        reason = gpu["error"] or "waiting for the first reading"
        return (
            section("GPU right now")
            + f'<div class="rp-card rp-empty">GPU telemetry unavailable '
            f"({esc(reason)}).</div>"
        )

    # Utilization
    util = latest["util"] or 0
    if gpu["simulated"]:
        source = "simulated in mock mode"
    else:
        source = "read from nvidia-smi every second"
    tiles = [
        tile(
            "GPU utilization",
            f"{util:.0f}<small>%</small>",
            source,
            meter=util / 100,
        )
    ]

    # Memory: all three models stay resident
    used, total = latest["mem_used_gb"], latest["mem_total_gb"]
    if used is not None and total:
        tiles.append(
            tile(
                "VRAM in use",
                f"{used:.1f}<small> / {total:.0f} GB</small>",
                f"{used / total:.0%} · Qwen2.5-VL, Whisper and Kokoro resident",
                meter=used / total,
                accent=CHART_COLORS["VRAM used"],
            )
        )

    # Power against the card's limit
    power, limit = latest["power_w"], latest["power_limit_w"]
    if power is not None:
        sub = f"of {limit:.0f} W limit" if limit else "board power"
        tiles.append(
            tile(
                "Power draw",
                f"{power:.0f}<small> W</small>",
                sub,
                meter=power / limit if limit else None,
                accent=CHART_COLORS["Power draw"],
            )
        )

    # Temperature
    if latest["temp_c"] is not None:
        tiles.append(
            tile(
                "Temperature",
                f"{latest['temp_c']:.0f}<small> °C</small>",
                "GPU core",
                meter=latest["temp_c"] / 90,
                accent="#ef4444",
            )
        )
    grid = f'<div class="rp-grid">{"".join(tiles)}</div>'
    return section("GPU right now") + grid


def gpu_frame(gpu: dict) -> pd.DataFrame:
    """Turn the sample history into long-format rows for the line chart.

    Args:
        gpu: GpuSampler snapshot.

    Returns:
        Columns seconds (negative, 0 is now), percent and metric.
    """
    now = time.time()
    rows = []
    for sample in gpu["history"]:
        seconds = round(sample["time"] - now, 1)
        values = {"GPU utilization": sample["util"]}
        if sample["mem_used_gb"] is not None and sample["mem_total_gb"]:
            ratio = sample["mem_used_gb"] / sample["mem_total_gb"]
            values["VRAM used"] = 100 * ratio
        if sample["power_w"] is not None and sample["power_limit_w"]:
            ratio = sample["power_w"] / sample["power_limit_w"]
            values["Power draw"] = 100 * ratio
        for metric, percent in values.items():
            if percent is not None:
                rows.append(
                    {"seconds": seconds, "percent": percent, "metric": metric}
                )
    return pd.DataFrame(rows, columns=["seconds", "percent", "metric"])


def render_economics(usage: dict, pod: dict) -> str:
    """Draw the cost tiles: price, spend, cost per answer and headroom.

    Args:
        usage: UsageMetrics snapshot.
        pod: PodWatcher snapshot.

    Returns:
        The tiles' HTML.
    """
    money = telemetry.economics(
        pod["cost_per_hr"],
        usage["uptime_s"],
        usage["busy_seconds"],
        usage["answers"],
    )

    # Cost per answer, and how many answers a dollar buys
    if money["per_answer"]:
        per_dollar = fmt_int(money["answers_per_dollar"])
        answer_sub = f"{per_dollar} answers per $1 · GPU-seconds × price"
    else:
        answer_sub = "appears after the first answer"

    # Headroom: answers an hour this one GPU could serve flat out
    if money["capacity_per_hr"]:
        capacity = fmt_int(money["capacity_per_hr"])
        busy_sub = f"of uptime · room for ≈{capacity} answers/hr"
    else:
        busy_sub = "of uptime spent running models"

    tiles = [
        tile(
            "Pod price",
            f"{fmt_money(pod['cost_per_hr'])}<small>/hr</small>",
            esc(pod["cost_source"]),
            accent="#22c55e",
        ),
        tile(
            "Spent so far",
            fmt_money(money["spent"]),
            f"in {fmt_duration(usage['uptime_s'])} of uptime",
            accent="#22c55e",
        ),
        tile(
            "Cost per answer",
            fmt_money(money["per_answer"]),
            answer_sub,
            accent="#22c55e",
        ),
        tile(
            "GPU busy",
            f"{money['busy_share']:.0%}",
            busy_sub,
            meter=money["busy_share"],
            accent="#22c55e",
        ),
    ]
    return (
        section("What it costs on Runpod")
        + f'<div class="rp-grid">{"".join(tiles)}</div>'
    )


def render_usage(usage: dict, flags: dict[str, str]) -> str:
    """Draw the usage tiles: visitors, posters, questions and more.

    Args:
        usage: UsageMetrics snapshot.
        flags: Flag emoji for each language name.

    Returns:
        The tiles' HTML.
    """
    # Languages as chips, most used first
    chips = "".join(
        f'<span class="rp-chip">{flags.get(name, "")} {esc(name)} · '
        f"{count}</span>"
        for name, count in usage["languages"][:4]
    )
    languages_sub = "none yet"
    if chips:
        languages_sub = f'<div class="rp-chips">{chips}</div>'

    # Grounding hit rate
    total = usage["grounding_total"]
    if total:
        hit_rate = f"{usage['grounding_hits'] / total:.0%}"
        hits = usage["grounding_hits"]
        hit_sub = f"{hits} of {total} answers pinned to a region"
    else:
        hit_rate, hit_sub = "–", "answers pinned to a poster region"

    # Qwen speed
    speed = usage["tokens_per_s"]
    speed_value = f"{speed:.0f}<small> tok/s</small>" if speed else "–"
    speed_sub = (
        f"{fmt_int(usage['tokens'])} tokens from Qwen2.5-VL, "
        "image prefill included"
    )

    tiles = [
        tile(
            "Visitors",
            fmt_int(usage["visitors"]),
            f"{usage['active_visitors']} snapped a poster or asked",
            accent="#0ea5e9",
        ),
        tile(
            "Posters explained",
            fmt_int(usage["posters"]),
            "summaries spoken aloud",
            accent="#0ea5e9",
        ),
        tile(
            "Questions answered",
            fmt_int(usage["questions"]),
            f"🎙️ {usage['voice_questions']} by voice · "
            f"⌨️ {usage['typed_questions']} typed",
            accent="#0ea5e9",
        ),
        tile(
            "Languages",
            fmt_int(len(usage["languages"])),
            languages_sub,
            accent="#0ea5e9",
        ),
        tile("Visual citations", hit_rate, hit_sub, accent="#10b981"),
        tile("Qwen2.5-VL speed", speed_value, speed_sub, accent=ACCENT),
    ]
    return (
        section("Who is using it")
        + f'<div class="rp-grid rp-three">{"".join(tiles)}</div>'
    )


def render_latency(usage: dict) -> str:
    """Draw the per-model latency table (p50 and p95).

    Args:
        usage: UsageMetrics snapshot.

    Returns:
        The table's HTML inside a card.
    """
    latency = usage["latency"]
    names = [name for name in STEP_ORDER if name in latency]
    names += [name for name in latency if name not in STEP_ORDER]
    if not names:
        body = '<div class="rp-empty">No requests yet. Snap a poster!</div>'
    else:
        rows = []
        for name in names:
            stats = latency[name]
            color = STEP_COLORS.get(name, "#64748b")
            rows.append(
                "<tr>"
                f'<td><span class="rp-swatch" style="background:{color}">'
                "</span>"
                f"{esc(name)}</td>"
                f"<td>{fmt_seconds(stats['p50'])}</td>"
                f"<td>{fmt_seconds(stats['p95'])}</td>"
                f"<td>{stats['count']}</td>"
                "</tr>"
            )
        body = (
            '<table class="rp-table"><tr><th>Step</th><th>p50</th>'
            f"<th>p95</th><th>Calls</th></tr>{''.join(rows)}</table>"
        )
    return f'<div class="rp-card"><h3>⚡ Latency per model</h3>{body}</div>'


def render_trace(usage: dict) -> str:
    """Draw the latest request as a waterfall of model steps.

    Args:
        usage: UsageMetrics snapshot.

    Returns:
        The waterfall's HTML inside a card.
    """
    trace = usage["trace"]
    if not trace or not trace["steps"]:
        body = '<div class="rp-empty">The next request will appear here.</div>'
        return f'<div class="rp-card"><h3>🧵 Latest request</h3>{body}</div>'

    # One coloured segment per step, as wide as its share of the time
    total = sum(seconds for _, seconds in trace["steps"]) or 1
    segments = "".join(
        f'<div style="flex:{seconds / total:.4f};'
        f'background:{STEP_COLORS.get(name, "#64748b")}" '
        f'title="{esc(name)} {fmt_seconds(seconds)}">'
        f"{esc(name) if seconds / total > 0.14 else ''}</div>"
        for name, seconds in trace["steps"]
    )
    legend = " · ".join(
        f'<span class="rp-swatch" style="background:'
        f'{STEP_COLORS.get(name, "#64748b")}"></span>'
        f"{esc(name)} {fmt_seconds(seconds)}"
        for name, seconds in trace["steps"]
    )
    kind = KIND_NAMES.get(trace["kind"], "Request")
    return (
        '<div class="rp-card"><h3>🧵 Latest request</h3>'
        f'<div class="rp-sub">{esc(kind)} · {fmt_seconds(total)} of GPU work · '
        f"{fmt_ago(trace['time'])}</div>"
        f'<div class="rp-trace">{segments}</div>'
        f'<div class="rp-sub">{legend}</div></div>'
    )


def render_where(gpu: dict, usage: dict, pod: dict) -> str:
    """Draw where the app runs: GPU, pod, datacenter and Serverless.

    Args:
        gpu: GpuSampler snapshot.
        usage: UsageMetrics snapshot.
        pod: PodWatcher snapshot.

    Returns:
        The details' HTML inside a card.
    """
    latest = gpu["latest"] or {}
    rows = {
        "GPU": latest.get("name") or "unknown",
        "Pod": pod["pod_id"] or "local (not on Runpod)",
        "Datacenter": pod["datacenter"] or "–",
    }

    # Which backend answered the vision calls
    backends = usage["backends"]
    if backends:
        rows["Vision calls"] = " · ".join(
            f"{name} {count}" for name, count in backends.items()
        )

    # Serverless endpoint health, when one is configured
    if pod["endpoint_id"]:
        health = pod["serverless"]
        if health:
            workers = health.get("workers") or {}
            jobs = health.get("jobs") or {}
            rows["Serverless"] = (
                f"{workers.get('idle', 0)} idle · "
                f"{workers.get('running', 0)} running · "
                f"{jobs.get('inQueue', 0)} queued · "
                f"{jobs.get('completed', 0)} done"
            )
        else:
            rows["Serverless"] = pod["serverless_error"] or "checking…"
    else:
        rows["Serverless"] = "off (vision runs on this pod)"

    items = "".join(
        f"<dt>{esc(key)}</dt><dd>{esc(value)}</dd>"
        for key, value in rows.items()
    )
    return (
        '<div class="rp-card"><h3>🖥️ Where it runs</h3>'
        f'<dl class="rp-kv">{items}</dl></div>'
    )


def render_feed(
    usage: dict,
    flags: dict[str, str],
    show_questions: bool,
) -> str:
    """Draw the live feed of the latest posters, questions and citations.

    Args:
        usage: UsageMetrics snapshot.
        flags: Flag emoji for each language name.
        show_questions: Print visitors' questions, not just their kind.

    Returns:
        The feed's HTML inside a card.
    """
    items = []
    for event in usage["feed"]:
        kind = event["kind"]
        icon = KIND_ICONS.get(kind, "•")
        where = ""
        if event["language"]:
            flag = flags.get(event["language"], "")
            where = f" · {flag} {esc(event['language'])}"

        # Say what happened, in a few words
        if kind == "grounding" and event["text"]:
            what = f"Pointed at <b>{esc(event['text'])}</b>"
        elif kind == "grounding":
            what = "No single region found"
        elif kind == "poster":
            title = first_sentence(event["text"])
            what = f"Poster explained: “{esc(title)}”"
        elif show_questions:
            what = f"“{esc(first_sentence(event['text'], 80))}”"
        else:
            what = esc(KIND_NAMES[kind])

        items.append(
            f"<li><span>{icon}</span><span>{what}{where} · "
            f"{fmt_seconds(event['seconds'])}</span>"
            f'<span class="rp-when">{fmt_ago(event["time"])}</span></li>'
        )
    if items:
        body = f'<ul class="rp-feed">{"".join(items)}</ul>'
    else:
        body = '<div class="rp-empty">Waiting for the first visitor…</div>'
    return f'<div class="rp-card"><h3>📰 Live feed</h3>{body}</div>'


def render_live(
    gpu: dict,
    usage: dict,
    pod: dict,
    flags: dict[str, str],
    show_questions: bool,
    public_url: str,
) -> tuple[str, pd.DataFrame, str]:
    """Draw the whole Runpod Live tab.

    Args:
        gpu: GpuSampler snapshot.
        usage: UsageMetrics snapshot.
        pod: PodWatcher snapshot.
        flags: Flag emoji for each language name.
        show_questions: Print visitors' questions in the feed.
        public_url: Link for the QR code, or "" to leave it out.

    Returns:
        The HTML above the chart, the chart's rows, and the HTML below it.
    """
    top = (
        render_header(gpu, usage, pod, public_url)
        + render_gpu(gpu)
        + section("GPU over the last few minutes")
    )
    bottom = (
        render_economics(usage, pod)
        + render_usage(usage, flags)
        + section("Speed and activity")
        + '<div class="rp-cols">'
        + render_latency(usage)
        + render_trace(usage)
        + render_where(gpu, usage, pod)
        + render_feed(usage, flags, show_questions)
        + "</div>"
    )
    return (
        f'<div class="rp-wrap">{top}</div>',
        gpu_frame(gpu),
        f'<div class="rp-wrap">{bottom}</div>',
    )


def stat_line(gpu: dict, usage: dict, pod: dict) -> str:
    """Write the single live stat shown on the phone page.

    Args:
        gpu: GpuSampler snapshot.
        usage: UsageMetrics snapshot.
        pod: PodWatcher snapshot.

    Returns:
        One line of Markdown, such as "🟢 Live on Runpod · NVIDIA L40S ·
        37 posters explained · $0.0004 per answer".
    """
    latest = gpu["latest"] or {}
    if gpu["simulated"]:
        parts = ["🧪 Mock mode"]
    else:
        parts = ["🟢 Live on Runpod"]
    if latest.get("name"):
        parts.append(latest["name"])

    # Show traction once there is some, otherwise invite the visitor
    if usage["answers"]:
        posters = usage["posters"]
        parts.append(f"{posters} poster{'s' if posters != 1 else ''} explained")
        money = telemetry.economics(
            pod["cost_per_hr"],
            usage["uptime_s"],
            usage["busy_seconds"],
            usage["answers"],
        )
        if money["per_answer"]:
            parts.append(f"{fmt_money(money['per_answer'])} per answer")
    else:
        parts.append("ready for your poster")
    return " · ".join(parts)
