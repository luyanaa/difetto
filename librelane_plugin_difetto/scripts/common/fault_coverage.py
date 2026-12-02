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
import hashlib
import json
import pathlib
import re
import subprocess
import sys
from typing import List, Optional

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

    def prove(self, fault, bench=None):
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


def _ask(prover, fault):
    """One backend's verdict, with a failure treated as "unknown", not a crash.

    A prover is an external tool with a command line and a parser in front of it;
    anything it raises is a reason to keep the fault unknown, not a reason to
    lose the whole run's coverage number.
    """

    try:
        return prover.prove(fault)
    except engine.BenchError as error:
        return {"equivalent": None, "witness": None,
                "backend": getattr(prover, "NAME", "prover"),
                "note": f"the backend could not answer: {error}"}


def _reconcile(fault, primary, secondary, bench, faults, cls):
    """Combine two backends' verdicts on one undetected fault.

    One backend cannot be the only witness to its own claim, so a second opinion
    decides. The rule is: a proof of equivalence wins only if *no* backend offers
    a distinguishing input, and a witness wins only if this module simulates it
    and sees it detect the fault. Anything else -- the two disagreeing, or the
    second backend failing -- is reported as a disagreement instead of being
    resolved in the design's favour.

    The concrete case this exists for: `quaigh check-equivalence` calls a fault
    detectable and prints a pattern that detects nothing. Yosys' SAT solver, on
    the same fault, either proves equivalence (and the first verdict was wrong)
    or hands back a real witness (and the fault really is detectable).
    """

    witness = secondary.get("witness")
    if witness is not None:
        if _witness_detects(bench, faults, cls, witness):
            return {"equivalent": False, "witness": witness,
                    "backend": secondary.get("backend", "second")}
        return {"equivalent": None, "witness": None,
                "backend": secondary.get("backend", "second"),
                "note": (f"the second backend printed a pattern that does not detect "
                         f"{fault} either; the two backends agree the fault is "
                         "detectable and neither can produce a usable test")}

    if secondary.get("equivalent") is True:
        if primary.get("equivalent") is True:
            return {"equivalent": True, "witness": None,
                    "backend": secondary.get("backend", "second")}
        return {"equivalent": True, "witness": None,
                "backend": secondary.get("backend", "second"),
                "note": (f"the backends disagreed on {fault}: the first said "
                         f"{primary.get('equivalent')}, the second proves "
                         "equivalence, so the second is taken")}

    return {"equivalent": None, "witness": None,
            "backend": secondary.get("backend", "second"),
            "note": (f"the second backend could not decide {fault}: "
                     f"{secondary.get('note', 'no reason given')}")}


def coverage(bench, patterns, golden=None, *, max_faults=None,
             undetected_limit=0, prover=None, collapse=True,
             witnesses=0, random_tries=1024, exclusions_out=None,
             classes_out=None, bench_digest=None, second=None):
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
    redundant = missed = verified = unverified = unproven = 0
    # one status per class, in class order: the report needs to know *which*
    # classes are redundant or unproven, not just how many, or the dominance
    # denominator subtracts classes that collapsing already dropped
    statuses: List[Optional[str]] = [
        engine.DETECTED if masks[cls[0]] else None for cls in classes]
    class_witness: dict = {}
    proofs = []
    exclusions = []
    if prover is not None:
        for number, cls in enumerate(classes):
            if masks[cls[0]]:
                continue
            fault = faults[cls[0]]
            verdict = _ask(prover, fault)
            if second is not None:
                verdict = _reconcile(fault, verdict, _ask(second, fault),
                                     bench, faults, cls)
            if verdict["equivalent"]:
                redundant += 1
                statuses[number] = engine.REDUNDANT
                exclusions.append(str(fault))
                if verdict.get("note"):
                    proofs.append({"fault": str(fault), "witness": None,
                                   "redundant_because": verdict["note"]})
                continue
            # A "not equivalent" verdict is a claim that *some* pattern detects
            # the fault, but a claim is only as good as the pattern it comes
            # with: the checker has been observed to answer "not equivalent" for
            # a fault with no distinguishing input at all, and to print a
            # pattern that distinguishes nothing. So the verdict alone cannot
            # decide the status; a pattern that this module simulates and sees
            # detect it has to exist.
            entry = {"fault": str(fault), "witness": None}
            witness = verdict["witness"]
            if witness is not None and _witness_detects(bench, faults, cls, witness):
                verified += 1
                missed += 1
                statuses[number] = engine.MISSED
                class_witness[number] = witness
                entry["witness"] = witness
                entry["source"] = "equivalence checker"
            else:
                found = random_search(bench, fault, random_tries, seed=len(exclusions) + 1)
                if found is not None:
                    verified += 1
                    missed += 1
                    statuses[number] = engine.MISSED
                    class_witness[number] = found
                    entry["witness"] = found
                    entry["source"] = "random search"
                else:
                    # one more pass, four times bigger and with a different
                    # seed: an observable fault that a few thousand patterns
                    # miss is easy to mistake for an unobservable one
                    found = random_search(bench, fault, random_tries * 4,
                                          seed=1000 + len(exclusions))
                    if found is not None:
                        verified += 1
                        missed += 1
                        statuses[number] = engine.MISSED
                        class_witness[number] = found
                        entry["witness"] = found
                        entry["source"] = "random search (escalated)"
                    else:
                        unproven += 1
                        unverified += 1
                        statuses[number] = engine.UNPROVEN
                        entry["note"] = (
                            "something says the faulted netlist differs, but neither "
                            f"the pattern set, nor {random_tries} random patterns, nor "
                            f"{random_tries * 4} more, nor the printed pattern detects "
                            "it, so the fault is unproven: it counts as detectable in "
                            "the lower coverage bound and leaves only the upper one"
                        )
                        if verdict.get("note"):
                            entry["note"] += f" ({verdict['note']})"
            if len(proofs) < max(witnesses, 0) or entry["witness"] is None:
                proofs.append(entry)

    if prover is None:
        # nothing was proved, so every undetected class is simply undetected and
        # unknown; that is an unproven class, not a redundant one
        statuses = [status if status is not None else engine.UNPROVEN
                    for status in statuses]
        unproven = sum(1 for status in statuses if status == engine.UNPROVEN)

    dominance, dominance_violations = engine.dominance_collapse(
        bench, faults, masks, classes)
    if any(status is None for status in statuses):
        raise engine.BenchError("an undetected class was left without a status")
    summary["classes"] = engine.class_report(
        bench, faults, masks, classes, bits,
        witness_verified=verified, witness_unverified=unverified,
        dominance=dominance, statuses=statuses)

    # the classes themselves, for a per-fault report, an exclusion list or a
    # diagnosis: keeping them as objects is what makes those possible
    fault_classes = [
        engine.FaultClass(
            id=f"c{number}",
            representative=faults[cls[0]],
            members=tuple(faults[index] for index in cls),
            detection_mask=masks[cls[0]],
            status=statuses[number],
            witness=class_witness.get(number),
        )
        for number, cls in enumerate(classes)
    ]
    summary["classes"]["violations"] = violations
    summary["classes"]["dominance_violations"] = dominance_violations
    if exclusions:
        summary["classes"]["exclusions"] = {
            "reason": "proven redundant: the faulted netlist is equivalent to "
                      "the good one, so no pattern can detect it",
            "faults": exclusions,
        }
    if proofs:
        summary["classes"]["proofs"] = proofs
    if classes_out:
        pathlib.Path(classes_out).parent.mkdir(parents=True, exist_ok=True)
        pathlib.Path(classes_out).write_text(
            json.dumps({
                "schema": 1,
                "fault_model": "stuck-at",
                "bench_sha256": bench_digest,
                "by_status": summary["classes"]["by_status"],
                "classes": [
                    {
                        "id": item.id,
                        "status": item.status,
                        "representative": str(item.representative),
                        "members": [str(member) for member in item.members],
                        "witness": item.witness,
                        "dominated": int(item.id[1:]) in dominance,
                    }
                    for item in fault_classes
                    if item.status != engine.DETECTED
                ],
            }, indent=2, sort_keys=True) + "\n", encoding="utf8")
    if exclusions_out:
        pathlib.Path(exclusions_out).parent.mkdir(parents=True, exist_ok=True)
        pathlib.Path(exclusions_out).write_text(
            json.dumps({
                "schema": 1,
                "fault_model": "stuck-at",
                "fault_list": "equivalence-collapsed",
                "bench_sha256": bench_digest,
                "classes": len(classes),
                "faults": sorted(exclusions),
            }, indent=2, sort_keys=True) + "\n", encoding="utf8")
    return summary


def random_search(bench, fault, tries, seed=1):
    """Look for a pattern that detects ``fault``, with bit-parallel patterns.

    The pattern set comes from ATPG; this is the only other source of tests here.
    It is cheap (a few thousand patterns at once) and it turns "detectable but no
    usable pattern" into an actual test vector, which is worth having when an
    ATPG tool's own witness cannot be reproduced.
    """

    import random

    generator = random.Random(seed)
    assignment = {name: generator.getrandbits(tries) for name in bench.inputs}
    good = bench.evaluate(assignment, tries)
    mask = engine.simulate_fault(bench, good, fault, tries)
    if not mask:
        return None
    index = (mask & -mask).bit_length() - 1
    return "".join(str(assignment[name] >> index & 1) for name in bench.inputs)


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
    parser.add_argument("--random-tries", type=int, default=1024,
                        help="random patterns to try when neither the pattern "
                             "set nor the equivalence checker produced a test "
                             "for a fault that is provably detectable")
    parser.add_argument("--exclusions-out",
                        help="write the faults proven redundant to this file")
    parser.add_argument("--classes-out",
                        help="write every undetected class with its status to "
                             "this file (id, representative, members, witness)")
    parser.add_argument("--second", choices=("yosys",), default=None,
                        help="verify every undetected class with a second, "
                             "independent backend instead of trusting one: "
                             "`yosys` builds a miter over the fault's cone and "
                             "asks its SAT solver. Only one backend can be the "
                             "sole witness to its own claim")
    parser.add_argument("--yosys", default="yosys",
                        help="the yosys binary for --second")
    parser.add_argument("--yosys-timeout", type=float, default=300.0,
                        help="seconds per miter before the fault stays unknown")
    parser.add_argument("--allow-unsorted", action="store_true",
                        help="accept a BENCH that is not in topological order "
                             "(the file `quaigh optimize` writes is in hash "
                             "order); the gates are sorted before use. The "
                             "default stays strict, because a netlist that is "
                             "not sorted has to be a deliberate choice")
    args = parser.parse_args(argv)

    bench = engine.Bench.parse(open(args.bench, encoding="utf8").read(),
                               strict=not args.allow_unsorted)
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

    second = None
    if args.second == "yosys":
        import miter
        second = miter.YosysMiter(
            bench, binary=args.yosys,
            workdir=(pathlib.Path(args.output).parent /
                     f"{pathlib.Path(args.output).stem}-miter"),
            timeout=args.yosys_timeout)

    try:
        summary = coverage(bench, patterns, golden, max_faults=args.max_faults,
                           undetected_limit=args.undetected_examples,
                           prover=prover, collapse=not args.no_collapse,
                           witnesses=args.witnesses,
                           random_tries=args.random_tries,
                           exclusions_out=args.exclusions_out,
                           classes_out=args.classes_out,
                           second=second,
                           bench_digest=hashlib.sha256(
                               pathlib.Path(args.bench).read_bytes()).hexdigest())
    except engine.BenchError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    if prover is not None:
        summary["equivalence_calls"] = prover.calls
    if second is not None:
        summary["second_backend"] = {"name": second.NAME, "calls": second.calls,
                                     "binary": second.binary}
    engine.write_report(args.output, summary)
    print(json.dumps({k: v for k, v in summary.items() if k != "undetected_examples"},
                     indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
