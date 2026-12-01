# SPDX-License-Identifier: Apache-2.0
"""Run the independent stuck-at simulation over a BENCH and a pattern set.

This is the driver around `faults.py`: it reads the cut-port-order patterns that
`quaigh atpg` wrote and the golden outputs `quaigh sim` wrote, turns them into
pattern-parallel words, and reports how many of the netlist's stuck-at faults the
pattern set actually detects.

It also checks itself: the good-circuit values it computes must reproduce the
golden outputs for every pattern. If they do not, the netlist, the pattern order
or the bit order is not what this module assumes, and the coverage number below
would be meaningless -- so that mismatch is reported as an error instead of a
percentage.

Runs on the standard library alone, so it can be used and tested without the
plugin's environment.
"""

import argparse
import json
import re
import sys

import faults as engine

ROW_RX = re.compile(r"^\s*(?P<index>\d+)\s*:\s*(?P<bits>[01]+)\s*$")


def read_rows(text):
    """The patterns in a Quaigh/Atalanta pattern file, as bit strings."""

    rows = []
    for line in text.splitlines():
        line = line.split("*")[0]
        if not line.strip():
            continue
        match = ROW_RX.match(line)
        if match is None:
            raise engine.BenchError(f"not a pattern line: {line!r}")
        rows.append(match["bits"])
    return rows


def columns(rows, width, what):
    """Transpose pattern rows into one word per position, bit *i* = row *i*."""

    if not rows:
        raise engine.BenchError(f"no {what} at all")
    for number, row in enumerate(rows, start=1):
        if len(row) != width:
            raise engine.BenchError(
                f"{what} {number} has {len(row)} bits, the netlist has {width}: the "
                "patterns and the netlist are from different runs"
            )
    return [int("".join(row[position] for row in rows)[::-1], 2)
            for position in range(width)]


def coverage(bench, patterns, golden=None, *, max_faults=None,
             undetected_limit=0):
    """Simulate every stuck-at fault against a pattern set.

    ``patterns`` and ``golden`` are lists of bit strings; ``golden`` may be
    ``None``, in which case the self-check is skipped and the summary says so.
    """

    bits = len(patterns)
    assignment = dict(zip(bench.inputs, columns(patterns, len(bench.inputs),
                                                "pattern"), strict=True))
    good = bench.evaluate(assignment, bits)

    checked = None
    if golden is not None:
        expected = columns(golden, len(bench.outputs), "golden output")
        mismatched = [
            name for name, column in zip(bench.outputs, expected, strict=True)
            if good[name] != column
        ]
        checked = {"outputs": len(bench.outputs), "mismatched": len(mismatched),
                   "examples": mismatched[:8]}
        if mismatched:
            raise engine.BenchError(
                f"the netlist does not reproduce {len(mismatched)} of "
                f"{len(bench.outputs)} golden output columns (e.g. "
                f"{', '.join(mismatched[:4])}): the BENCH, the patterns and the "
                "golden file are not describing the same circuit, so no coverage "
                "number from this run would mean anything"
            )

    faults = engine.enumerate_faults(bench)
    if max_faults is not None and max_faults < len(faults):
        faults = faults[:max_faults]
    masks = [engine.simulate_fault(bench, good, fault, bits) for fault in faults]

    summary = engine.report(bench, faults, masks, bits,
                            uncovered_limit=undetected_limit)
    summary["golden_checked"] = checked
    summary["fault_list"] = "uncollapsed"
    if max_faults is not None and max_faults < len(engine.enumerate_faults(bench)):
        summary["capped_at"] = max_faults
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench", required=True)
    parser.add_argument("--tvs", required=True,
                        help="patterns in cutaway port order (raw_tvs)")
    parser.add_argument("--golden", help="golden outputs (raw_au); enables the "
                                         "self-check")
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-faults", type=int, default=None,
                        help="simulate only the first N faults (for a quick run)")
    parser.add_argument("--undetected-examples", type=int, default=0,
                        help="list this many undetected faults in the report")
    args = parser.parse_args(argv)

    bench = engine.Bench.parse(open(args.bench, encoding="utf8").read())
    patterns = read_rows(open(args.tvs, encoding="utf8").read())
    golden = None
    if args.golden:
        golden = read_rows(open(args.golden, encoding="utf8").read())
        if len(golden) != len(patterns):
            raise engine.BenchError(
                f"{len(patterns)} patterns but {len(golden)} golden outputs"
            )

    try:
        summary = coverage(bench, patterns, golden, max_faults=args.max_faults,
                           undetected_limit=args.undetected_examples)
    except engine.BenchError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    engine.write_report(args.output, summary)
    print(json.dumps({k: v for k, v in summary.items() if k != "undetected_examples"},
                     indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
