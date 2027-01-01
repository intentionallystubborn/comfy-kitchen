"""Pure-stdlib JSON serialization, formatting, and diffing for benchmark runs."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any


def save_run(path: str | Path, data: dict[str, Any]) -> Path:
    """Write benchmark run JSON, creating parent directories if needed."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, sort_keys=False)
        f.write("\n")
    return out_path


def load_run(path: str | Path) -> dict[str, Any]:
    """Load a benchmark run JSON file."""
    in_path = Path(path)
    with in_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict) or "results" not in data:
        raise ValueError(f"Invalid benchmark file (missing 'results'): {in_path}")
    return data


def _fmt_us(value: float | None) -> str:
    if value is None:
        return "-"
    if value >= 1000.0:
        return f"{value:.1f}"
    if value >= 10.0:
        return f"{value:.2f}"
    return f"{value:.3f}"


def _fmt_pct(value: float | None) -> str:
    if value is None:
        return "-"
    return f"{value:+.1f}%"


def _fmt_speedup(value: float | None) -> str:
    if value is None:
        return "-"
    return f"{value:.2f}x"


def _fmt_throughput(row: dict[str, Any], ceilings: dict[str, Any]) -> str:
    gbps = row.get("gbps")
    tflops = row.get("tflops")
    dram = ceilings.get("dram_gbps")
    if gbps is not None:
        if dram and dram > 0:
            pct = gbps / dram * 100.0
            return f"{gbps:.0f} GB/s ({pct:.0f}%)"
        return f"{gbps:.0f} GB/s"
    if tflops is not None:
        return f"{tflops:.1f} TF"
    return "-"


def _render_table(headers: list[str], rows: list[list[str]], align_right: set[int]) -> str:
    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            if len(cell) > widths[i]:
                widths[i] = len(cell)

    def fmt_row(cells: list[str]) -> str:
        parts = []
        for i, cell in enumerate(cells):
            if i in align_right:
                parts.append(cell.rjust(widths[i]))
            else:
                parts.append(cell.ljust(widths[i]))
        return " | ".join(parts)

    sep = "-+-".join("-" * w for w in widths)
    lines = [fmt_row(headers), sep]
    for row in rows:
        lines.append(fmt_row(row))
    return "\n".join(lines)


def format_results_table(run: dict[str, Any]) -> str:
    """Format a single benchmark run as a pure-ASCII aligned table."""
    meta = run.get("meta", {})
    ceilings = meta.get("ceilings") or {}

    device_name = meta.get("device_name", "unknown")
    arch = meta.get("arch", "unknown")
    l2_mode = meta.get("l2_mode", "unknown")
    backend = meta.get("backend_override") or "auto"
    git_commit = meta.get("git_commit") or "unknown"
    if meta.get("git_dirty"):
        git_commit = f"{git_commit}-dirty"

    header_parts = [
        f"device={device_name} ({arch})",
        f"l2={l2_mode}",
        f"backend={backend}",
        f"git={git_commit}",
    ]
    lines = [" | ".join(header_parts)]

    ceiling_parts = []
    if ceilings.get("dram_gbps"):
        ceiling_parts.append(f"DRAM={ceilings['dram_gbps']:.1f} GB/s")
    if ceilings.get("gemm_tflops_bf16"):
        dtype_label = ceilings.get("gemm_dtype", "bf16")
        ceiling_parts.append(f"GEMM({dtype_label})={ceilings['gemm_tflops_bf16']:.1f} TF")
    if meta.get("l2_mib"):
        ceiling_parts.append(f"L2={meta['l2_mib']:.1f} MiB")
    if ceiling_parts:
        lines.append("ceilings: " + ", ".join(ceiling_parts))

    headers = ["case", "wall_us", "host_us", "device_us", "host%", "throughput", "notes"]
    table_rows: list[list[str]] = []
    for row in run.get("results", []):
        name = row.get("name", "?")
        if row.get("status") != "ok":
            reason = row.get("reason", "skipped")
            table_rows.append([name, "-", "-", "-", "-", "-", f"SKIP: {reason}"])
            continue

        wall = row.get("wall") or {}
        host = row.get("host") or {}
        dev = row.get("device") or {}
        host_share = row.get("host_share")
        host_pct = f"{host_share * 100.0:.0f}%" if host_share is not None else "-"
        graphed = row.get("graphed")
        if dev:
            notes = "graph" if graphed else "no-graph"
        else:
            notes = "cpu"
        table_rows.append(
            [
                name,
                _fmt_us(wall.get("median_us")),
                _fmt_us(host.get("median_us")),
                _fmt_us(dev.get("median_us")),
                host_pct,
                _fmt_throughput(row, ceilings),
                notes,
            ]
        )

    lines.append("")
    lines.append(_render_table(headers, table_rows, align_right={1, 2, 3, 4, 5}))
    return "\n".join(lines)


def _metric_diff(old_stat: dict[str, Any] | None, new_stat: dict[str, Any] | None) -> dict[str, Any] | None:
    if not old_stat or not new_stat:
        return None
    old_med = old_stat.get("median_us")
    new_med = new_stat.get("median_us")
    if old_med is None or new_med is None or old_med <= 0 or new_med <= 0:
        return None
    return {
        "old_us": old_med,
        "new_us": new_med,
        "old_iqr_us": old_stat.get("iqr_us", 0.0) or 0.0,
        "new_iqr_us": new_stat.get("iqr_us", 0.0) or 0.0,
        "delta_pct": (new_med - old_med) / old_med * 100.0,
        "speedup": old_med / new_med,
    }


def _geomean(values: list[float]) -> float | None:
    positive = [v for v in values if v is not None and v > 0]
    if not positive:
        return None
    return math.exp(sum(math.log(v) for v in positive) / len(positive))


def compare_runs(
    base: dict[str, Any],
    curr: dict[str, Any],
    noise_floor: float = 0.02,
) -> dict[str, Any]:
    """Compare two benchmark runs and return noise-aware diff metrics."""
    base_meta = base.get("meta", {})
    curr_meta = curr.get("meta", {})

    warnings: list[str] = []
    for key, label in (
        ("device_name", "device"),
        ("arch", "arch"),
        ("l2_mode", "l2_mode"),
        ("backend_override", "backend"),
    ):
        b_val = base_meta.get(key)
        c_val = curr_meta.get(key)
        if b_val != c_val:
            warnings.append(f"{label} mismatch: base={b_val!r} vs curr={c_val!r}")

    base_map = {r["name"]: r for r in base.get("results", []) if "name" in r}
    curr_map = {r["name"]: r for r in curr.get("results", []) if "name" in r}

    is_cuda = base_meta.get("arch") != "cpu" and curr_meta.get("arch") != "cpu"
    primary_key = "wall" if is_cuda else "host"

    rows: list[dict[str, Any]] = []
    skipped_or_missing: list[str] = []
    wall_speedups: list[float] = []
    host_speedups: list[float] = []
    dev_speedups: list[float] = []

    seen: set[str] = set()
    ordered_names = [r["name"] for r in curr.get("results", []) if "name" in r]
    for r in base.get("results", []):
        name = r.get("name")
        if name and name not in curr_map:
            ordered_names.append(name)

    for name in ordered_names:
        if name in seen:
            continue
        seen.add(name)

        b_row = base_map.get(name)
        c_row = curr_map.get(name)
        if b_row is None or c_row is None:
            which = "curr" if c_row is None else "base"
            skipped_or_missing.append(f"{name} (missing in {which})")
            continue
        if b_row.get("status") != "ok" or c_row.get("status") != "ok":
            skipped_or_missing.append(f"{name} (skipped)")
            continue

        wall = _metric_diff(b_row.get("wall"), c_row.get("wall"))
        host = _metric_diff(b_row.get("host"), c_row.get("host"))
        dev = _metric_diff(b_row.get("device"), c_row.get("device"))

        if wall:
            wall_speedups.append(wall["speedup"])
        if host:
            host_speedups.append(host["speedup"])
        if dev:
            dev_speedups.append(dev["speedup"])

        primary = {"wall": wall, "host": host, "device": dev}.get(primary_key) or wall or host
        if primary is None:
            status = "~same"
        else:
            threshold = max(
                primary["old_iqr_us"],
                primary["new_iqr_us"],
                noise_floor * primary["old_us"],
            )
            diff = primary["new_us"] - primary["old_us"]
            if abs(diff) <= threshold:
                status = "~same"
            elif diff < 0:
                status = "FASTER"
            else:
                status = "SLOWER"

        rows.append(
            {
                "name": name,
                "wall": wall,
                "host": host,
                "device": dev,
                "status": status,
                "primary": primary_key,
            }
        )

    return {
        "warnings": warnings,
        "primary": primary_key,
        "rows": rows,
        "skipped_or_missing": skipped_or_missing,
        "geomean": {
            "wall": _geomean(wall_speedups),
            "host": _geomean(host_speedups),
            "device": _geomean(dev_speedups),
        },
    }


def format_diff_table(
    base: dict[str, Any],
    curr: dict[str, Any],
    noise_floor: float = 0.02,
) -> str:
    """Format a side-by-side comparison of two benchmark runs in pure ASCII."""
    diff = compare_runs(base, curr, noise_floor=noise_floor)
    lines: list[str] = []

    for w in diff["warnings"]:
        lines.append(f"WARNING: {w}")
    if diff["warnings"]:
        lines.append("")

    base_meta = base.get("meta", {})
    curr_meta = curr.get("meta", {})
    lines.append(
        f"compare: base={base_meta.get('git_commit', '?')} -> curr={curr_meta.get('git_commit', '?')} "
        f"(primary={diff['primary']}, noise_floor={noise_floor * 100.0:.1f}%)"
    )

    headers = ["case", "wall (base->new, d%, x)", "host (d%)", "dev (d%)", "status"]
    table_rows: list[list[str]] = []
    for row in diff["rows"]:
        wall = row["wall"]
        host = row["host"]
        dev = row["device"]
        if wall:
            wall_cell = (
                f"{_fmt_us(wall['old_us'])}->{_fmt_us(wall['new_us'])} "
                f"({_fmt_pct(wall['delta_pct'])}, {_fmt_speedup(wall['speedup'])})"
            )
        else:
            wall_cell = "-"
        host_cell = _fmt_pct(host["delta_pct"]) if host else "-"
        dev_cell = _fmt_pct(dev["delta_pct"]) if dev else "-"
        table_rows.append([row["name"], wall_cell, host_cell, dev_cell, row["status"]])

    lines.append("")
    if table_rows:
        lines.append(_render_table(headers, table_rows, align_right={1, 2, 3}))
    else:
        lines.append("No matched OK cases to compare.")

    gm = diff["geomean"]
    gm_parts = []
    if gm["wall"] is not None:
        gm_parts.append(f"wall={_fmt_speedup(gm['wall'])}")
    if gm["host"] is not None:
        gm_parts.append(f"host={_fmt_speedup(gm['host'])}")
    if gm["device"] is not None:
        gm_parts.append(f"device={_fmt_speedup(gm['device'])}")
    if gm_parts:
        lines.append("")
        lines.append(f"geomean speedup ({len(diff['rows'])} cases): " + ", ".join(gm_parts))

    if diff["skipped_or_missing"]:
        lines.append(f"unmatched/skipped ({len(diff['skipped_or_missing'])}): " + ", ".join(diff["skipped_or_missing"]))

    return "\n".join(lines)
