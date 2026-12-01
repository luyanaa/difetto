# SPDX-License-Identifier: Apache-2.0
"""An independent stuck-at fault simulation over the cutaway BENCH.

Everything the flow reports about coverage comes from one place: the percentage
`quaigh atpg` prints. That number is the tool grading its own homework -- if its
netlist reader, its collapsing or its pattern writer is wrong, the number is
wrong in the same direction as the mistake and nothing downstream notices.
Fault's own flow answers this with an independent `Simulator` that reports
per-fault coverage (`CoverageMeta`: fault points plus the covered and uncovered
sets for Stuck-At-0 and Stuck-At-1). This module is that idea, sized for the
netlists difetto produces.

Three things make it cheap enough to run on every design:

* **bit parallelism over patterns.** A net's value is a Python integer whose bit
  *i* is that net's value under pattern *i*, so a whole pattern set costs the
  same number of operations as a single pattern.
* **fanout cones.** A stuck-at fault can only change the nets reachable from it,
  so only those gates are re-evaluated; everything else keeps the good values,
  computed once.
* **no collapsing of its own.** The fault list is the plain uncollapsed one, so a
  fault cannot vanish because of a collapsing rule nobody checked. Equivalence
  collapsing belongs on top of this list as a reduction, never instead of it.

Faults are named the way the netlist names them: a net (`_1234_`, or a port)
stuck at 0/1, or one input pin of one gate (`_5678_/A1`) stuck at 0/1.
"""

import json
import re
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

INPUT_RX = re.compile(r"^INPUT\((?P<name>.+)\)$")
OUTPUT_RX = re.compile(r"^OUTPUT\((?P<name>.+)\)$")
GATE_RX = re.compile(r"^(?P<name>\S+)\s*=\s*(?P<kind>[A-Z0-9_]+)\((?P<args>.*)\)$")

CONSTANTS = {"VDD": 1, "VCC": 1, "VSS": 0, "GND": 0, "TIEHI": 1, "TIELO": 0}


class BenchError(RuntimeError):
    """The BENCH is not something this module can simulate."""


@dataclass(frozen=True)
class Gate:
    name: str
    kind: str
    args: Tuple[str, ...]


def _apply(kind: str, args: Sequence[int], mask: int) -> int:
    """One gate's function, on pattern-parallel words.

    ``mask`` is the pattern-count mask: without it the bitwise NOT of a Python
    integer would sign-extend forever and every comparison would be wrong.
    """

    if kind in CONSTANTS:
        return mask if CONSTANTS[kind] else 0
    if kind in ("BUF", "BUFZ"):
        return args[0]
    if kind in ("NOT", "INV"):
        return ~args[0] & mask
    if kind in ("AND", "NAND"):
        out = args[0]
        for arg in args[1:]:
            out &= arg
        return out if kind == "AND" else ~out & mask
    if kind in ("OR", "NOR"):
        out = args[0]
        for arg in args[1:]:
            out |= arg
        return out if kind == "OR" else ~out & mask
    if kind in ("XOR", "XNOR"):
        out = args[0]
        for arg in args[1:]:
            out ^= arg
        return out if kind == "XOR" else ~out & mask
    raise BenchError(f"unknown gate function {kind}")


class Bench:
    """A BENCH netlist, indexed for the simulator."""

    def __init__(self, inputs: Sequence[str], outputs: Sequence[str], gates):
        self.inputs = tuple(inputs)
        self.outputs = tuple(outputs)
        self.gates: List[Gate] = list(gates)
        self.gate_index: Dict[str, int] = {}
        #: ``{net: [(gate index, argument position), ...]}``
        self.fanout: Dict[str, List[Tuple[int, int]]] = {}
        self._index()

    @classmethod
    def parse(cls, text: str) -> "Bench":
        inputs, outputs, gates = [], [], []
        for number, raw in enumerate(text.splitlines(), start=1):
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if match := INPUT_RX.match(line):
                inputs.append(match["name"])
                continue
            if match := OUTPUT_RX.match(line):
                outputs.append(match["name"])
                continue
            match = GATE_RX.match(line)
            if match is None:
                raise BenchError(f"line {number} is not BENCH: {line!r}")
            args = tuple(a.strip() for a in match["args"].split(",") if a.strip())
            gates.append(Gate(match["name"], match["kind"], args))
        if not gates:
            raise BenchError("the BENCH has no gates")
        return cls(inputs, outputs, gates)

    def _index(self):
        known = set(self.inputs)
        for index, gate in enumerate(self.gates):
            if gate.name in known:
                raise BenchError(
                    f"gate {gate.name}: the net is defined twice, so either the "
                    "file is not a netlist or it is not topologically sorted"
                )
            for position, arg in enumerate(gate.args):
                if arg not in known and arg not in CONSTANTS:
                    raise BenchError(
                        f"gate {gate.name} reads {arg}, which is defined later in "
                        "the file or not at all: the BENCH must be topologically "
                        "sorted"
                    )
                self.fanout.setdefault(arg, []).append((index, position))
            known.add(gate.name)
            self.gate_index[gate.name] = index
        for output in self.outputs:
            if output not in known and output not in CONSTANTS:
                raise BenchError(f"output {output} is not driven by anything")

    def evaluate(self, assignment: Dict[str, int], bits: int) -> Dict[str, int]:
        """Evaluate every gate; bit *i* is the value under pattern *i*.

        ``assignment`` maps primary inputs to their pattern-parallel words.  The
        returned dict is a full set of net values, which is what the fault
        simulation needs as its reference.
        """

        mask = (1 << bits) - 1
        values = dict(assignment)
        for gate in self.gates:
            values[gate.name] = _apply(
                gate.kind, [values[arg] for arg in gate.args], mask
            )
        return values


# -- faults -----------------------------------------------------------------

@dataclass(frozen=True)
class Fault:
    """One stuck-at fault, named the way the netlist names it."""

    #: The gate (or port) the fault belongs to: the net itself for an output
    #: fault, and the owning gate for an input-pin fault.
    net: str
    value: int
    #: ``None`` for a net fault, otherwise the argument position.
    pin: int = None

    @property
    def key(self) -> str:
        return f"{self.net}/A{self.pin}" if self.pin is not None else self.net

    def __str__(self):
        return f"{self.key} stuck-at {self.value}"


def enumerate_faults(bench: Bench) -> List[Fault]:
    """Every uncollapsed stuck-at fault in the netlist.

    Both polarities of every primary input and of every gate input pin, and both
    polarities of every gate output. A constant is listed once, with the only
    polarity that is a fault at all (a `VDD` stuck at 1 is the good circuit).
    """

    faults = []
    for name in bench.inputs:
        faults.append(Fault(name, 0))
        faults.append(Fault(name, 1))
    for gate in bench.gates:
        if gate.kind in CONSTANTS:
            faults.append(Fault(gate.name, 1 - CONSTANTS[gate.kind]))
            continue
        faults.append(Fault(gate.name, 0))
        faults.append(Fault(gate.name, 1))
        for position in range(len(gate.args)):
            faults.append(Fault(gate.name, 0, pin=position))
            faults.append(Fault(gate.name, 1, pin=position))
    return faults


def _cone(bench: Bench, fault: Fault) -> List[int]:
    """The gates a fault can reach, in topological order."""

    if fault.pin is None:
        pending = list(bench.fanout.get(fault.net, ()))
    else:
        pending = [(bench.gate_index[fault.net], fault.pin)]
    seen = set()
    while pending:
        index, _ = pending.pop()
        if index in seen:
            continue
        seen.add(index)
        pending.extend(bench.fanout.get(bench.gates[index].name, ()))
    return sorted(seen)


def simulate_fault(bench: Bench, good: Dict[str, int], fault: Fault,
                   bits: int) -> int:
    """The patterns that detect one fault, as a bit mask (0 means undetected).

    Only the fault's cone is re-evaluated, so a fault costs its fanout cone
    rather than the design. Detection is *any* differing primary output: a fault
    that changes an internal net but reaches no output is undetected by these
    patterns, which is what a tester would also find.
    """

    forced = (-1 & ((1 << bits) - 1)) if fault.value else 0
    mask = (1 << bits) - 1

    local: Dict[str, int] = {}
    for index in _cone(bench, fault):
        gate = bench.gates[index]
        args = []
        for position, arg in enumerate(gate.args):
            # the fault is injected where it is *observed*: at one pin of one
            # gate for a pin fault, at every consumer of the net for a net fault
            if (position == fault.pin and gate.name == fault.net) if fault.pin is not None \
                    else (arg == fault.net):
                args.append(forced)
            else:
                value = local.get(arg)
                args.append(good[arg] if value is None else value)
        local[gate.name] = _apply(gate.kind, args, mask)

    difference = 0
    for output in bench.outputs:
        value = local.get(output)
        if value is not None:
            difference |= good[output] ^ value
    if fault.pin is None and fault.net in bench.outputs:
        difference |= good[fault.net] ^ forced
    return difference


def detected_by(mask: int, patterns: int) -> int:
    """How many patterns detect a fault, from its detection mask."""

    if mask == 0:
        return 0
    return bin(mask & ((1 << patterns) - 1)).count("1")


# -- the report -------------------------------------------------------------

def report(bench: Bench, faults: Sequence[Fault], masks: Sequence[int],
           patterns: int, *, uncovered_limit: int = 0) -> dict:
    """A `CoverageMeta`-shaped summary of an independent simulation."""

    covered = {"sa0": 0, "sa1": 0}
    uncovered = {"sa0": 0, "sa1": 0}
    examples: List[str] = []
    for fault, mask in zip(faults, masks, strict=True):
        if mask:
            covered["sa0" if fault.value == 0 else "sa1"] += 1
        else:
            uncovered["sa0" if fault.value == 0 else "sa1"] += 1
            if uncovered_limit and len(examples) < uncovered_limit:
                examples.append(str(fault))

    detected = covered["sa0"] + covered["sa1"]
    total = detected + uncovered["sa0"] + uncovered["sa1"]
    summary = {
        "faults": total,
        "detected": detected,
        "undetected": total - detected,
        "ratio": (100.0 * detected / total) if total else 0.0,
        "covered": covered,
        "uncovered": uncovered,
        "patterns": patterns,
        "gates": len(bench.gates),
        "inputs": len(bench.inputs),
        "outputs": len(bench.outputs),
    }
    if uncovered_limit:
        summary["undetected_examples"] = examples
    return summary


def write_report(path, summary) -> None:
    with open(path, "w", encoding="utf8") as f:
        json.dump(summary, f, indent=2, sort_keys=True)
        f.write("\n")
