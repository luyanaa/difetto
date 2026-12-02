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
from typing import Dict, List, Optional, Sequence, Tuple

INPUT_RX = re.compile(r"^INPUT\((?P<name>.+)\)$")
OUTPUT_RX = re.compile(r"^OUTPUT\((?P<name>.+)\)$")
GATE_RX = re.compile(r"^(?P<name>\S+)\s*=\s*(?P<kind>[A-Z0-9_]+)\((?P<args>.*)\)$")

CONSTANTS = {"VDD": 1, "VCC": 1, "VSS": 0, "GND": 0, "TIEHI": 1, "TIELO": 0}

#: Net names that `quaigh optimize` leaves undefined for a constant output.
#:
#: It collapses an output that constant propagation reduced to a constant into
#: the bare net name `gnd` or `vdd` and writes no gate for it, so a BENCH reader
#: that insists on every net being driven rejects the file (`OUTPUT(gnd) is not
#: driven by anything`). These are filled in with the matching constant gate, and
#: which names had to be filled is recorded on the bench so a report can say so
#: instead of pretending the file was complete.
CONSTANT_ALIASES = {
    "gnd": "VSS", "GND": "VSS", "gnd!": "VSS", "vss": "VSS", "VSS!": "VSS",
    "vdd": "VDD", "VDD": "VDD", "vdd!": "VDD", "vcc": "VCC", "VCC!": "VCC",
}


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
    if kind in ("MUX", "MUX2"):
        # (select, then, else): the select last, as `quaigh` writes it
        if len(args) != 3:
            raise BenchError(f"MUX takes 3 arguments, got {len(args)}")
        return (args[0] & args[1]) | (~args[0] & args[2] & mask)
    raise BenchError(f"unknown gate function {kind}")


class Bench:
    """A BENCH netlist, indexed for the simulator."""

    def __init__(self, inputs: Sequence[str], outputs: Sequence[str], gates,
                 strict: bool = True):
        self.inputs = tuple(inputs)
        self.outputs = tuple(outputs)
        self.gates: List[Gate] = (
            list(gates) if strict else _sort_gates(list(gates), self.inputs)
        )
        self.gate_index: Dict[str, int] = {}
        #: ``{net: [(gate index, argument position), ...]}``
        self.fanout: Dict[str, List[Tuple[int, int]]] = {}
        #: outputs filled in from :data:`CONSTANT_ALIASES` rather than driven
        self.filled_constants: Tuple[str, ...] = ()
        #: the BENCH text this bench was parsed from, so a fault can be written
        #: back into file form (`miter.py` needs that to build its two sides)
        self.text: str = ""
        self._index()

    @classmethod
    def parse(cls, text: str, strict: bool = True) -> "Bench":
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
        filled = []
        defined = {gate.name for gate in gates}
        for output in outputs:
            if output in defined or output in inputs:
                continue
            kind = CONSTANT_ALIASES.get(output)
            if kind is None:
                continue
            gates.append(Gate(output, kind, ()))
            defined.add(output)
            filled.append(output)
        bench = cls(inputs, outputs, gates, strict=strict)
        bench.filled_constants = tuple(filled)
        bench.text = text
        return bench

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


def _sort_gates(gates: List[Gate], inputs: Sequence[str] = ()) -> List[Gate]:
    """Order gates so every net is defined before it is read.

    `nl2bench` already writes a sorted netlist and this module used to insist on
    one. `quaigh optimize` does not: it rebuilds the graph and writes it in
    hash order, so its output has to be sorted here before a fault's cone can be
    walked in index order.
    """

    defined = set(inputs)
    pending = list(gates)
    for gate in pending:
        if gate.kind in CONSTANTS:
            defined.add(gate.name)
    ordered: List[Gate] = []
    while pending:
        progressed = False
        remaining = []
        for gate in pending:
            if all(arg in defined or arg in CONSTANTS for arg in gate.args):
                ordered.append(gate)
                defined.add(gate.name)
                progressed = True
            else:
                remaining.append(gate)
        if not progressed:
            missing = ", ".join(
                f"{gate.name} reads {[a for a in gate.args if a not in defined]}"
                for gate in remaining[:3]
            )
            raise BenchError(
                "the BENCH is not a DAG: "
                f"{len(remaining)} gate(s) can never be scheduled ({missing})"
            )
        pending = remaining
    return ordered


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


def faulty_bench(text: str, fault: Fault) -> str:
    """The same netlist with one stuck-at fault written into it.

    This is what turns "these patterns do not detect it" into "no pattern can":
    hand the result to a SAT-based equivalence checker, and if the two netlists
    are equivalent the fault is redundant.

    The rewrite depends on what the fault sits on. A gate output becomes a
    constant gate (every consumer then sees it, because the driver changed); a
    primary input or a constant net cannot be given a driver, so its consumers
    read a constant instead; a pin fault changes exactly one argument of exactly
    one gate. Constant gates are referenced by name, reusing one the netlist
    already declares, because a BENCH argument has to be a net, not a call.
    """

    lines = text.splitlines()
    gate_names = set()
    output_names = set()
    first_gate = None
    for index, raw in enumerate(lines):
        line = raw.strip()
        if match := OUTPUT_RX.match(line):
            output_names.add(match["name"])
            continue
        match = GATE_RX.match(line)
        if match is None:
            continue
        if first_gate is None:
            first_gate = index
        gate_names.add(match["name"])
    if first_gate is None:
        raise BenchError("the BENCH has no gates")

    constant = "__fault_vdd__" if fault.value else "__fault_vss__"
    suffix = 0
    while constant in gate_names:
        suffix += 1
        constant = ("__fault_vdd__" if fault.value else "__fault_vss__") + f"_{suffix}"
    extra = f"{constant} = {'VDD' if fault.value else 'VSS'}()"

    replace_driver = fault.pin is None and fault.net in gate_names
    # A primary input can be listed as a primary output as well. Then the net is
    # observed directly, and rewriting its consumers changes nothing at that
    # observation point -- the mutant would look *less* detectable than the
    # fault is, which is the direction that quietly improves a design's numbers.
    # BENCH cannot give an input a driver, so the observation point is renamed
    # and driven by the constant instead. Output order is preserved, which is
    # what every comparison here uses.
    observed_input = (fault.pin is None and not replace_driver
                      and fault.net in output_names)
    renamed = f"{fault.net}__fault_obs"
    out = []
    for raw in lines:
        line = raw.strip()
        if observed_input and OUTPUT_RX.match(line) \
                and OUTPUT_RX.match(line)["name"] == fault.net:
            out.append(f"OUTPUT({renamed})")
            continue
        match = GATE_RX.match(line)
        if match is None:
            out.append(raw)
            continue
        name, kind = match["name"], match["kind"]
        args = [a.strip() for a in match["args"].split(",") if a.strip()]
        if replace_driver and name == fault.net:
            # BENCH has no alias gate: a stuck net is a buffer of a constant
            out.append(f"{name} = BUF({constant})")
            continue
        if fault.pin is not None and name == fault.net and fault.pin < len(args):
            args[fault.pin] = constant
        elif fault.pin is None and not replace_driver and fault.net in args:
            args = [constant if arg == fault.net else arg for arg in args]
        out.append(f"{name} = {kind}({', '.join(args)})")
    if observed_input:
        out.insert(first_gate, f"{renamed} = BUF({constant})")
    if extra is not None:
        out.insert(first_gate, extra)
    return "\n".join(out) + "\n"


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


#: Classic equivalence collapsing, as rules over *this* fault list. Each entry is
#: the set of faults one stuck-at site stands for: for a two-input AND, the
#: output stuck at 0 and either input stuck at 0 are indistinguishable, because
#: all three force the gate to 0.
def _collapse_rules(gate):
    n = range(len(gate.args))
    if gate.kind == "AND":
        return [[(gate.name, None, 0)] + [(gate.name, i, 0) for i in n]]
    if gate.kind == "NAND":
        # out stuck at 1 is the value any input stuck at 0 produces
        return [[(gate.name, None, 1)] + [(gate.name, i, 0) for i in n]]
    if gate.kind == "OR":
        return [[(gate.name, None, 1)] + [(gate.name, i, 1) for i in n]]
    if gate.kind == "NOR":
        return [[(gate.name, None, 0)] + [(gate.name, i, 1) for i in n]]
    if gate.kind == "BUF":
        return [[(gate.name, None, 0), (gate.name, 0, 0)],
                [(gate.name, None, 1), (gate.name, 0, 1)]]
    if gate.kind == "NOT":
        return [[(gate.name, None, 0), (gate.name, 0, 1)],
                [(gate.name, None, 1), (gate.name, 0, 0)]]
    return []  # XOR/XNOR and constants collapse with nothing


def equivalence_classes(bench: Bench, faults: Sequence[Fault],
                        masks: Sequence[int]):
    """Group the fault list into equivalence classes, and check the grouping.

    Every rule of :func:`_collapse_rules` is a claim that the members cannot be
    told apart by *any* input assignment -- which means, in particular, that this
    pattern set must give them identical detection masks. That is the check
    below: a rule whose members disagree is not applied, and is reported as a
    violation instead of quietly shrinking the fault list.

    Returns ``(classes, violations)``; ``classes`` holds indices into ``faults``.
    Faults no rule collects are their own class, so the classes always partition
    the list.
    """

    where = {(fault.net, fault.pin, fault.value): index
             for index, fault in enumerate(faults)}
    classes: List[List[int]] = []
    violations: List[str] = []
    grouped = set()
    for gate in bench.gates:
        for rule in _collapse_rules(gate):
            members = [where[key] for key in rule if key in where]
            if len(members) < 2:
                continue
            distinct = {masks[index] for index in members}
            if len(distinct) == 1:
                classes.append(members)
                grouped.update(members)
            else:
                # the rule says these are the same fault; the simulation says
                # they are not, so the rule (or the fault list) has to be
                # looked at rather than trusted
                violations.append(
                    f"{gate.name} ({gate.kind}): collapsing rules group "
                    + ", ".join(str(faults[index]) for index in members)
                    + f" but they have {len(distinct)} different detection masks"
                )
    for index in range(len(faults)):
        if index not in grouped:
            classes.append([index])
    return classes, violations


def _dominance_rules(gate):
    """``(dominator, dominated)`` pairs: a test for the second tests the first.

    Detecting an input stuck at 1 on an AND gate needs the other inputs at 1 and
    this one at 0, so the output is 0 while the faulted gate would be 1 -- which
    is exactly what the output stuck at 1 needs. So the output fault is
    *dominated* and need not be targeted: any pattern that catches the input
    fault catches it too. (For NAND/OR/NOR the same argument with the polarity
    that forces the gate's output to the opposite of its fault value.)

    Dropping a dominator is only sound when the dominated fault is kept, so the
    caller applies these pairs on the collapsed class list and checks them.
    """

    n = range(len(gate.args))
    if gate.kind == "AND":
        return [((gate.name, None, 1), (gate.name, i, 1)) for i in n]
    if gate.kind == "NAND":
        return [((gate.name, None, 0), (gate.name, i, 1)) for i in n]
    if gate.kind == "OR":
        return [((gate.name, None, 0), (gate.name, i, 0)) for i in n]
    if gate.kind == "NOR":
        return [((gate.name, None, 1), (gate.name, i, 0)) for i in n]
    return []


def dominance_collapse(bench: Bench, faults: Sequence[Fault],
                       masks: Sequence[int], classes: Sequence[Sequence[int]]):
    """Drop dominated classes, keeping the ones that imply them.

    Dominance is verified the same way equivalence is: a test for the dominated
    fault must also be a test for the dominator, so the dominator's mask has to
    contain the dominated one's. A pair that fails that check is reported, not
    applied -- dominance is a claim about *all* patterns, and this pattern set is
    the only witness we have to falsify it.
    """

    where = {(fault.net, fault.pin, fault.value): index
             for index, fault in enumerate(faults)}
    class_of = {}
    for number, cls in enumerate(classes):
        for index in cls:
            class_of[index] = number
    dropped = set()
    violations = []
    for gate in bench.gates:
        for dominator, dominated in _dominance_rules(gate):
            if dominator not in where or dominated not in where:
                continue
            big = class_of[where[dominator]]
            small = class_of[where[dominated]]
            if big == small:
                continue
            if masks[where[dominated]] & ~masks[where[dominator]]:
                violations.append(
                    f"{gate.name} ({gate.kind}): "
                    f"{faults[where[dominated]]} is not dominated by "
                    f"{faults[where[dominator]]} under these patterns"
                )
                continue
            dropped.add(big)
    return dropped, violations


#: The four things an undetected class can be. ``detected`` is the fifth state,
#: for the classes the pattern set covers.
DETECTED = "detected"
REDUNDANT = "redundant"
MISSED = "missed"
UNPROVEN = "unproven"

STATUSES = (DETECTED, REDUNDANT, MISSED, UNPROVEN)


@dataclass(frozen=True)
class FaultClass:
    """One equivalence class of stuck-at faults, with what is known about it.

    The status is the whole point. ``redundant`` means a checker proved the
    faulted netlist is equivalent to the good one, so no pattern can detect it.
    ``missed`` means the fault is detectable and this run has a pattern that
    does detect it, so the pattern set is what is short. ``unproven`` means
    something *claimed* detectability and no pattern could be produced, which is
    neither of those.

    Keeping the class as an object, instead of four running counters, is what
    lets the dominance denominator be computed over the classes that actually
    survived collapsing (see :func:`class_report`) and what a per-fault report,
    an exclusion list and a diagnosis all need anyway.
    """

    id: str
    representative: "Fault"
    members: Tuple["Fault", ...]
    detection_mask: int
    status: str = DETECTED
    witness: Optional[str] = None
    source: Optional[str] = None
    dominated_by: Tuple[str, ...] = ()
    note: Optional[str] = None

    @property
    def detected(self) -> bool:
        return bool(self.detection_mask)


def class_report(bench: Bench, faults: Sequence[Fault], masks: Sequence[int],
                 classes: Sequence[Sequence[int]], patterns: int,
                 *, redundant: int = 0, missed: int = 0, unproven: int = 0,
                 witness_verified: int = 0, witness_unverified: int = 0,
                 dominance: Sequence[int] = (),
                 statuses: Optional[Sequence[str]] = None) -> dict:
    """Coverage over equivalence classes, as a lower and an upper bound.

    Three kinds of undetected class are not the same thing, and the report has
    to keep them apart:

    ``redundant``
        proven equivalent to the good netlist, so no pattern can detect it. It
        leaves the denominator, and that is the *safe* direction only because
        the proof itself is checked elsewhere.
    ``missed``
        detectable, with a pattern in hand. It stays in the denominator: the
        pattern set is short, and that is the design's problem.
    ``unproven``
        something claimed detectability and no pattern could be produced.
        Nobody knows whether this fault can be detected.

    So the report gives two numbers rather than one:

    * ``coverage_lower = detected / (classes - redundant)`` -- every unproven
      class counted as if it were detectable, i.e. the pessimistic reading.
      This is the figure to sign off on.
    * ``coverage_upper = detected / (classes - redundant - unproven)`` -- what
      the coverage would be if every unproven class turned out to be redundant.
      It is a bound for analysis, never a signoff number.

    Dropping ``unproven`` from the only denominator (as an earlier revision did)
    reports the optimistic bound as if it were the coverage, which is the same
    mistake the checker makes in the other direction: it lets a tool's guess
    improve the design's number.

    ``statuses`` is the per-class status, in ``classes`` order; without it the
    counts are used, which is only meaningful when every undetected class has
    the same status (the unit tests use it that way).
    """

    total = len(classes)
    if statuses is not None:
        if len(statuses) != total:
            raise BenchError(
                f"{len(statuses)} statuses for {total} classes: the per-class "
                "report has to cover every class"
            )
        by_status = {
            name: [number for number, value in enumerate(statuses) if value == name]
            for name in STATUSES
        }
    else:
        by_status = {name: [] for name in STATUSES}

    detected_ids = {number for number in range(total) if masks[classes[number][0]]}
    detected = len(detected_ids)
    undetected = total - detected

    if statuses is None:
        # counters only: treat them as a block, which is what an older caller
        # means, and say so by leaving the ids of the classes unknown
        redundant_ids = set()
        missed_ids = set()
        unproven_ids = set()
        redundant = min(redundant, undetected)
        missed = min(missed, max(undetected - redundant, 0))
        unproven = min(unproven, max(undetected - redundant - missed, 0))
        redundant_count, missed_count, unproven_count = redundant, missed, unproven
    else:
        redundant_ids = set(by_status[REDUNDANT])
        missed_ids = set(by_status[MISSED])
        unproven_ids = set(by_status[UNPROVEN])
        redundant_count = len(redundant_ids)
        missed_count = len(missed_ids)
        unproven_count = len(unproven_ids)
        if redundant_count + missed_count + unproven_count != undetected:
            raise BenchError(
                f"{redundant_count} redundant + {missed_count} missed + "
                f"{unproven_count} unproven is not the {undetected} undetected "
                "classes: every undetected class needs a status"
            )

    testable_lower = total - redundant_count
    testable_upper = testable_lower - unproven_count
    if testable_upper < 0:
        raise BenchError("more unproven classes than testable ones")

    kept = {number for number in range(total)} - set(dominance)
    kept_detected = len(kept & detected_ids)
    # the redundant and unproven classes that survived dominance collapsing, by
    # id: subtracting the global counts would remove classes that collapsing
    # already dropped, and would make the denominator too small (that is, the
    # coverage too good)
    kept_redundant = len(kept & redundant_ids) if statuses is not None \
        else min(redundant_count, len(kept))
    kept_unproven = len(kept & unproven_ids) if statuses is not None \
        else min(unproven_count, len(kept) - kept_redundant)
    kept_lower = len(kept) - kept_redundant
    kept_upper = kept_lower - kept_unproven

    def ratio(numerator: int, denominator: int) -> float:
        return (100.0 * numerator / denominator) if denominator else 0.0

    return {
        "classes": total,
        "detected_classes": detected,
        "undetected_classes": undetected,
        "redundant": redundant_count,
        "missed": missed_count,
        "unproven": unproven_count,
        "witness_verified": witness_verified,
        "witness_unverified": witness_unverified,
        # the pessimistic reading is the one to trust; the other is a bound
        "testable_classes": testable_lower,
        "testable_coverage": ratio(detected, testable_lower),
        "coverage_lower": ratio(detected, testable_lower),
        "coverage_upper": ratio(detected, testable_upper),
        "testable_classes_upper": testable_upper,
        "dominance_dropped": len(dominance),
        "dominance_classes": len(kept),
        "dominance_coverage": ratio(kept_detected, kept_lower),
        "dominance_coverage_lower": ratio(kept_detected, kept_lower),
        "dominance_coverage_upper": ratio(kept_detected, kept_upper),
        "patterns": patterns,
        "by_status": {name: len(numbers) for name, numbers in by_status.items()}
                      if statuses is not None else None,
    }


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
