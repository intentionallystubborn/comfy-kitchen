"""Pure-Python unit tests for benchmarks.report and benchmarks.bench CLI."""

from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from benchmarks.report import (
    compare_runs,
    format_diff_table,
    format_results_table,
    load_run,
    save_run,
)


def _sample_run(
    *,
    commit: str = "abc1234",
    device_name: str = "TestGPU",
    arch: str = "sm_86",
    l2_mode: str = "cold",
    backend_override: str | None = None,
    wall_a: float = 100.0,
    wall_b: float = 200.0,
    iqr_a: float = 1.0,
    iqr_b: float = 2.0,
    host_a: float = 20.0,
    dev_a: float = 80.0,
    include_skipped: bool = True,
) -> dict:
    results = [
        {
            "name": "norm/a",
            "group": "norm",
            "status": "ok",
            "wall": {"median_us": wall_a, "iqr_us": iqr_a, "min_us": wall_a - 1.0, "samples": 5},
            "host": {"median_us": host_a, "iqr_us": 0.5, "min_us": host_a - 0.5, "samples": 5},
            "device": {"median_us": dev_a, "iqr_us": 0.5, "min_us": dev_a - 0.5, "samples": 5},
            "graphed": True,
            "host_share": host_a / wall_a,
            "gbps": 600.0,
            "tflops": None,
        },
        {
            "name": "quant/b",
            "group": "quant",
            "status": "ok",
            "wall": {"median_us": wall_b, "iqr_us": iqr_b, "min_us": wall_b - 2.0, "samples": 5},
            "host": {"median_us": 10.0, "iqr_us": 0.2, "min_us": 9.8, "samples": 5},
            "device": {"median_us": 190.0, "iqr_us": 1.0, "min_us": 189.0, "samples": 5},
            "graphed": False,
            "host_share": 10.0 / wall_b,
            "gbps": 400.0,
            "tflops": None,
        },
    ]
    if include_skipped:
        results.append(
            {
                "name": "gemm/skip",
                "group": "gemm",
                "status": "skipped",
                "reason": "unsupported SM",
            }
        )
    return {
        "meta": {
            "git_commit": commit,
            "git_dirty": False,
            "device_name": device_name,
            "arch": arch,
            "l2_mode": l2_mode,
            "backend_override": backend_override,
            "l2_mib": 6.0,
            "ceilings": {"dram_gbps": 800.0, "gemm_tflops_bf16": 120.0, "gemm_dtype": "bf16"},
        },
        "results": results,
    }


class TestBenchReport(unittest.TestCase):
    def test_save_and_load_roundtrip(self):
        run = _sample_run()
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "nested" / "run.json"
            save_run(path, run)
            loaded = load_run(path)
        self.assertEqual(loaded, run)

    def test_load_invalid_raises(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "bad.json"
            path.write_text('{"foo": 1}', encoding="utf-8")
            with self.assertRaises(ValueError):
                load_run(path)

    def test_compare_speedup_noise_and_geomean(self):
        base = _sample_run(wall_a=100.0, wall_b=200.0, iqr_a=1.0, iqr_b=2.0)
        # norm/a is 2x faster; quant/b changed by +0.5% (within 2% noise floor)
        curr = _sample_run(commit="def5678", wall_a=50.0, wall_b=201.0, iqr_a=0.5, iqr_b=2.0)
        diff = compare_runs(base, curr, noise_floor=0.02)

        self.assertEqual(diff["warnings"], [])
        self.assertEqual(diff["primary"], "wall")
        self.assertEqual(len(diff["rows"]), 2)
        self.assertEqual(len(diff["skipped_or_missing"]), 1)

        by_name = {r["name"]: r for r in diff["rows"]}
        self.assertEqual(by_name["norm/a"]["status"], "FASTER")
        self.assertAlmostEqual(by_name["norm/a"]["wall"]["speedup"], 2.0, places=4)
        self.assertAlmostEqual(by_name["norm/a"]["wall"]["delta_pct"], -50.0, places=4)
        self.assertEqual(by_name["quant/b"]["status"], "~same")

        expected_gm = (2.0 * (200.0 / 201.0)) ** 0.5
        self.assertAlmostEqual(diff["geomean"]["wall"], expected_gm, places=4)

    def test_compare_slower_and_metadata_warnings(self):
        base = _sample_run(device_name="GPU-A", arch="sm_86", l2_mode="cold", wall_a=100.0, wall_b=200.0)
        curr = _sample_run(device_name="GPU-B", arch="sm_89", l2_mode="warm", wall_a=150.0, wall_b=200.0)
        diff = compare_runs(base, curr)

        self.assertEqual(len(diff["warnings"]), 3)
        by_name = {r["name"]: r for r in diff["rows"]}
        self.assertEqual(by_name["norm/a"]["status"], "SLOWER")

    def test_compare_cpu_uses_host_primary(self):
        base = _sample_run(device_name="CPU", arch="cpu", host_a=20.0, wall_a=20.0, wall_b=10.0)
        curr = _sample_run(device_name="CPU", arch="cpu", host_a=10.0, wall_a=20.0, wall_b=10.0)
        diff = compare_runs(base, curr)
        self.assertEqual(diff["primary"], "host")
        by_name = {r["name"]: r for r in diff["rows"]}
        self.assertEqual(by_name["norm/a"]["status"], "FASTER")

    def test_format_tables_ascii_only(self):
        base = _sample_run(wall_a=100.0)
        curr = _sample_run(commit="def5678", wall_a=80.0, device_name="OtherGPU")
        res_text = format_results_table(base)
        diff_text = format_diff_table(base, curr)
        self.assertTrue(res_text.isascii())
        self.assertTrue(diff_text.isascii())
        self.assertIn("600 GB/s (75%)", res_text)
        self.assertIn("SKIP: unsupported SM", res_text)
        self.assertIn("WARNING:", diff_text)
        self.assertIn("geomean speedup", diff_text)

    def test_cli_list_and_diff(self):
        proc = subprocess.run(
            [sys.executable, "-m", "benchmarks.bench", "--list", "--group", "dispatch"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("dispatch/registry_hit_int8", proc.stdout)
        self.assertNotIn("norm/adaln_4096x3072_bf16", proc.stdout)

        with tempfile.TemporaryDirectory() as td:
            p_base = Path(td) / "base.json"
            p_curr = Path(td) / "curr.json"
            save_run(p_base, _sample_run(wall_a=100.0))
            save_run(p_curr, _sample_run(commit="def5678", wall_a=50.0))
            proc_diff = subprocess.run(
                [sys.executable, "-m", "benchmarks.bench", "--diff", str(p_base), str(p_curr)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc_diff.returncode, 0, proc_diff.stderr)
            self.assertIn("FASTER", proc_diff.stdout)
            self.assertIn("2.00x", proc_diff.stdout)


if __name__ == "__main__":
    unittest.main()
