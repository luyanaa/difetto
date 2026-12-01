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
import pathlib
import re
import subprocess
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


class Equivalence:
    """Prove a fault redundant, or hand back a pattern that detects it.

    A fault is *redundant* exactly when the netlist with the fault in it is
    equivalent to the netlist without it: no input assignment tells them apart,
    so no pattern set ever will. That is a proof, not a simulation, and it is
    what lets an undetected fault leave the denominator of a coverage figure
    instead of just sitting there.

    When the two are *not* equivalent the checker prints a pattern that
    distinguishes them, which is a test for a fault the current pattern set
    misses. Quaigh prints that pattern with the leftmost character being the
    last input, so it is reversed here; the caller verifies it before believing
    it.
    """

    WITNESS_RX = re.compile(r"^[01]+$")

    def __init__(self, binary, bench_path, bench_text, workdir):
        self.binary = str(binary)
        self.bench_path = str(bench_path)
        self.bench_text = bench_text
        self.workdir = pathlib.Path(workdir)
        self.workdir.mkdir(parents=True, exist_ok=True)
        self.calls = 0

    def prove(self, fault):
        self.calls += 1
        path = self.workdir / "faulty.bench"
        path.write_text(engine.faulty_bench(self.bench_text, fault), encoding="utf8")
        result = subprocess.run(
            [self.binary, "check-equivalence", self.bench_path, str(path)],
            capture_output=True, text=True,
        )
        if result.returncode == 0:
            return {"equivalent": True, "witness": None}
        if result.returncode != 1:
            raise engine.BenchError(
                f"{self.binary} check-equivalence failed on {fault}: "
                f"{result.stderr.strip()[:300]}"
            )
        witness = None
        for line in result.stdout.splitlines():
            line = line.strip()
            if line and self.WITNESS_RX.match(line):
                witness = line[::-1]  # printed last-input-first
        return {"equivalent": False, "witness": witness}


def coverage(bench, patterns, golden=None, *, max_faults=None,
             undetected_limit=0, prover=None, collapse=True,
             witnesses=0):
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

    if not collapse:
        return summary

    classes, violations = engine.equivalence_classes(bench, faults, masks)
    redundant = missed = unverified = 0
    proofs = []
    if prover is not None:
        for cls in classes:
            if masks[cls[0]]:
                continue
            fault = faults[cls[0]]
            verdict = prover.prove(fault)
            if verdict["equivalent"]:
                redundant += 1
                continue
            witness = verdict["witness"]
            if witness is None:
                missed += 1
                proofs.append({"fault": str(fault), "witness": None,
                               "note": "not equivalent but no pattern printed"})
                continue
            if _witness_detects(bench, faults, cls, witness):
                missed += 1
                if len(proofs) < max(witnesses, 0):
                    proofs.append({"fault": str(fault), "witness": witness})
            else:
                unverified += 1
                proofs.append({"fault": str(fault), "witness": witness,
                               "note": "the printed pattern does not detect it "
                                       "when simulated"})

    summary["classes"] = engine.class_report(
        bench, faults, masks, classes, bits, redundant=redundant, missed=missed,
        witness_unverified=unverified)
    summary["classes"]["violations"] = violations
    if proofs:
        summary["classes"]["proofs"] = proofs
    return summary


def _witness_detects(bench, faults, cls, witness):
    """Does the pattern the checker printed really detect this fault?

    Simulating the witness in this module is what keeps the classification
    honest: a printed pattern that does not distinguish the two netlists is
    reported as unverified rather than counted as a covered fault.
    """

    if len(witness) != len(bench.inputs):
        return False
    assignment = {name: int(bit)
                  for name, bit in zip(bench.inputs, witness, strict=True)}
    good = bench.evaluate(assignment, 1)
    return bool(engine.simulate_fault(bench, good, faults[cls[0]], 1))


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
    parser.add_argument("--no-collapse", action="store_true",
                        help="report the raw fault list only, without "
                             "equivalence classes")
    parser.add_argument("--prove", action="store_true",
                        help="prove each undetected class redundant with an "
                             "equivalence check, or print a pattern that "
                             "detects it")
    parser.add_argument("--quaigh", default="quaigh",
                        help="the equivalence checker to use with --prove")
    parser.add_argument("--workdir",
                        help="where to write the mutated netlists (default: "
                             "next to --output)")
    parser.add_argument("--witnesses", type=int, default=0,
                        help="keep this many witness patterns in the report")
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

    prover = None
    if args.prove:
        workdir = args.workdir or pathlib.Path(args.output).parent / "faultsim"
        prover = Equivalence(args.quaigh, args.bench,
                             open(args.bench, encoding="utf8").read(), workdir)

    try:
        summary = coverage(bench, patterns, golden, max_faults=args.max_faults,
                           undetected_limit=args.undetected_examples,
                           prover=prover, collapse=not args.no_collapse,
                           witnesses=args.witnesses)
    except engine.BenchError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    if prover is not None:
        summary["equivalence_calls"] = prover.calls
    engine.write_report(args.output, summary)
    print(json.dumps({k: v for k, v in summary.items() if k != "undetected_examples"},
                     indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
