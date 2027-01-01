"""CLI entry point for the comfy-kitchen bench -> edit -> bench runner.

Examples:
    python -m benchmarks.bench --list
    python -m benchmarks.bench --group dispatch,norm,quant --save benchmarks/out/base.json
    python -m benchmarks.bench --group norm --compare benchmarks/out/base.json
    python -m benchmarks.bench --diff benchmarks/out/base.json benchmarks/out/curr.json
"""

from __future__ import annotations

import argparse
import sys

from benchmarks.cases import select_cases
from benchmarks.report import format_diff_table, format_results_table, load_run, save_run


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="comfy-kitchen bench -> edit -> bench runner")
    p.add_argument("-g", "--group", action="append", help="Case group(s), comma-separated or repeatable")
    p.add_argument("-k", "--filter", dest="pattern", help="Regex or substring filter on case name/description")
    p.add_argument("--list", action="store_true", help="List matching benchmark cases and exit")
    p.add_argument("--save", metavar="PATH", help="Save run results as JSON")
    p.add_argument("--compare", metavar="BASE_JSON", help="Compare run against a saved baseline JSON")
    p.add_argument("--diff", nargs=2, metavar=("BASE_JSON", "CURR_JSON"), help="Diff two saved JSON files and exit")
    p.add_argument("--l2", choices=("cold", "warm"), default="cold", help="L2 cache mode for CUDA timings")
    p.add_argument(
        "--backend",
        choices=("auto", "cuda", "triton", "eager", "hip"),
        default="auto",
        help="Backend override (default: auto)",
    )
    p.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto", help="Target device")
    p.add_argument("--warmup", type=int, default=3, help="Warmup iterations per case")
    p.add_argument("--iters", type=int, default=15, help="Timed iterations per case")
    p.add_argument("--quick", action="store_true", help="Fast mode: --warmup 2 --iters 5 --no-ceilings")
    p.add_argument("--no-ceilings", action="store_true", help="Skip DRAM/GEMM ceiling measurement")
    p.add_argument("--noise-floor", type=float, default=0.02, help="Relative noise floor for diff (default: 0.02)")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)

    # Pure-stdlib fast paths (no torch import required)
    if args.diff:
        try:
            base = load_run(args.diff[0])
            curr = load_run(args.diff[1])
        except (OSError, ValueError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        print(format_diff_table(base, curr, noise_floor=args.noise_floor))
        return 0

    cases = select_cases(args.group, args.pattern)
    if args.list:
        if not cases:
            print("No matching cases.")
            return 1
        for c in cases:
            print(f"{c.name:<48} [{c.group}, {c.device_req}]  {c.description}")
        print(f"\nTotal: {len(cases)} cases")
        return 0

    if not cases:
        print("error: no benchmark cases matched the given filters", file=sys.stderr)
        return 1

    baseline = None
    if args.compare:
        try:
            baseline = load_run(args.compare)
        except (OSError, ValueError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2

    import torch

    from benchmarks.core import collect_meta, run_case

    if args.device == "cuda":
        if not torch.cuda.is_available():
            print("error: --device cuda requested, but CUDA is not available", file=sys.stderr)
            return 2
        device = torch.device("cuda", torch.cuda.current_device())
    elif args.device == "cpu":
        device = torch.device("cpu")
    else:
        device = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")

    warmup = 2 if args.quick else args.warmup
    iters = 5 if args.quick else args.iters
    run_ceilings = not (args.quick or args.no_ceilings)
    backend_override = None if args.backend == "auto" else args.backend
    l2_cold = args.l2 == "cold"

    meta = collect_meta(device, args.l2, backend_override, run_ceilings)
    results = []
    for case in cases:
        results.append(
            run_case(
                case,
                device,
                l2_cold=l2_cold,
                warmup=warmup,
                iters=iters,
                backend_override=backend_override,
            )
        )

    run = {"meta": meta, "results": results}
    print(format_results_table(run))

    if args.save:
        out_path = save_run(args.save, run)
        print(f"\nsaved: {out_path}")

    if baseline is not None:
        print("")
        print(format_diff_table(baseline, run, noise_floor=args.noise_floor))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
