# SPDX-License-Identifier: Apache-2.0
"""Prove a stuck-at fault redundant with a miter, independently of the checker.

One of the three verdicts the independent fault simulation reports rests on a
proof: ``redundant`` means *no* input can tell the faulted netlist from the good
one. That proof used to come only from `quaigh check-equivalence`, which has been
observed to answer "not equivalent" for faults with no distinguishing input at
all (docs/dft_integration.md, section 14). A single backend cannot both make a
claim and be the only witness to it, so this module builds a miter and asks
Yosys' SAT solver:

    ``diff(x) = 1`` exactly when some affected output of the faulted netlist
    differs from the same output of the good one.

* SAT   -> there *is* such an input. The model Yosys prints is turned back into a
           pattern here, and the caller simulates it before believing it.
* UNSAT -> nothing distinguishes the two netlists, which is a redundancy proof.
* error or timeout -> ``equivalent`` is ``None``. Unknown stays unknown.

Only the fault's cone goes into the miter, and only the outputs that cone can
reach: a fault cannot change anything outside its fanout cone, so those outputs
are equal by construction and would only make the SAT problem bigger.

Needs the standard library and the `yosys` binary; no LibreLane, so it can be
used and tested on its own.
"""

import pathlib
import re
import subprocess

import faults as engine

#: two- and three-argument gates, as Verilog expressions over their arguments
_BINARY = {"AND": " & ", "OR": " | ", "XOR": " ^ ", "NAND": " & ", "NOR": " | ",
           "XNOR": " ^ "}
_NEGATED = {"NAND", "NOR", "XNOR"}


def expression(kind, arguments):
    """The Verilog right-hand side of one gate (positional arguments only)."""

    if kind in engine.CONSTANTS:
        return "1'b1" if engine.CONSTANTS[kind] else "1'b0"
    if kind in _BINARY:
        body = _BINARY[kind].join(arguments)
        return f"~({body})" if kind in _NEGATED else f"({body})"
    if kind in ("MUX", "MUX2"):
        if len(arguments) != 3:
            raise engine.BenchError(f"{kind} takes 3 arguments, got {len(arguments)}")
        return f"({arguments[0]} ? {arguments[1]} : {arguments[2]})"
    if kind == "NOT":
        return f"~({arguments[0]})"
    if kind == "BUF":
        return f"({arguments[0]})"
    raise engine.BenchError(f"cannot build a miter for a {kind} gate")


class _Copy:
    """One netlist side of the miter, as Verilog wires."""

    def __init__(self, bench, prefix):
        self.bench = bench
        self.prefix = prefix
        # both sides read the *same* input ports: a second set of input names
        # would be implicit wires on one side, silently tied to nothing
        self.inputs = {name: f"i{position}"
                       for position, name in enumerate(bench.inputs)}
        self.wires = {}
        self.lines = []

    def reference(self, name):
        if name in self.inputs:
            return self.inputs[name]
        if name in engine.CONSTANTS:
            return "1'b1" if engine.CONSTANTS[name] else "1'b0"
        index = self.bench.gate_index.get(name)
        if index is None:
            raise engine.BenchError(
                f"{name} is neither an input, a constant, nor a gate: the netlist "
                "cannot be turned into a miter")
        if name not in self.wires:
            gate = self.bench.gates[index]
            arguments = [self.reference(argument) for argument in gate.args]
            wire = f"{self.prefix}g{len(self.wires)}"
            self.wires[name] = wire
            self.lines.append(f"  wire {wire};")
            self.lines.append(f"  assign {wire} = {expression(gate.kind, arguments)};")
        return self.wires[name]


def _affected_outputs(bench, fault):
    """The outputs the fault can reach, in output order."""

    reachable = {bench.gates[index].name for index in engine._cone(bench, fault)}
    affected = []
    for name in bench.outputs:
        if name in reachable:
            affected.append(name)
            continue
        # an output that is a primary input is observed directly, so a fault on
        # that input reaches it even though no gate does
        if fault.pin is None and name == fault.net:
            affected.append(name)
    return affected


def miter_text(bench, fault):
    """The Verilog module comparing the fault's cone against the good netlist."""

    affected = _affected_outputs(bench, fault)
    if not affected:
        raise engine.BenchError(
            f"{fault}: the net reaches no output, so there is nothing to compare "
            "against; a fault nothing observes is not a redundancy question")

    faulted = engine.Bench.parse(engine.faulty_bench(bench.text, fault),
                                 strict=False)
    good, bad = _Copy(bench, "good_"), _Copy(faulted, "bad_")

    differences = []
    for position, name in enumerate(bench.outputs):
        if name not in affected:
            continue
        # outputs are compared by *position*: a fault on a net that is both a
        # primary input and a primary output renames the observation point in the
        # faulted netlist, and the position is what stays meaningful
        differences.append(f"({good.reference(name)} ^ "
                           f"{bad.reference(faulted.outputs[position])})")

    lines = ["module miter(" + ", ".join(
        f"i{position}" for position in range(len(bench.inputs))) + ", diff);"]
    for position in range(len(bench.inputs)):
        lines.append(f"  input i{position};")
    lines.append("  output diff;")
    lines += good.lines + bad.lines
    lines.append("  assign diff = " + " | ".join(differences) + ";")
    lines.append("endmodule")
    return "\n".join(lines) + "\n"


#: a row of the model table Yosys prints for `sat -show-inputs`:
#: ``  \good_i3      1         1             1``  (name, decimal, hex, binary)
ROW_RX = re.compile(r"^\\(?P<name>\S+)\s+\d+\s+[0-9a-fA-F]+\s+(?P<binary>[01]+)$")
SAT_RX = re.compile(r"model found")
UNSAT_RX = re.compile(r"no model found")


class YosysMiter:
    """A second opinion on "no pattern detects this fault".

    ``prove`` returns the same shape as ``Equivalence.prove``, so the two
    backends can be swapped or chained:
    ``{"equivalent": True | False | None, "witness": ..., "backend": "yosys-sat"}``.
    """

    NAME = "yosys-sat"

    def __init__(self, bench, binary="yosys", workdir=None, timeout=None):
        # the bench is bound here so this backend and `fault_coverage.Equivalence`
        # have the same `prove(fault)` interface and can be chained
        self.bench = bench
        self.binary = str(binary)
        self.workdir = pathlib.Path(workdir) if workdir else pathlib.Path(".")
        self.timeout = timeout
        self.calls = 0

    def prove(self, fault, bench=None):
        bench = bench or self.bench
        self.calls += 1
        # a fault whose net reaches no primary output cannot be observed at all,
        # so it is redundant by structure: no solver needed, and asking one would
        # only produce a miter with nothing to compare
        if not _affected_outputs(bench, fault):
            return {"equivalent": True, "witness": None, "backend": self.NAME,
                    "note": "the net reaches no primary output, so no pattern can "
                            "observe this fault"}
        self.workdir.mkdir(parents=True, exist_ok=True)
        path = self.workdir / "miter.v"
        path.write_text(miter_text(bench, fault), encoding="utf8")
        script = (f"read_verilog -sv {path}; hierarchy -top miter; proc; opt -fast; "
                  "sat -set diff 1 -show-inputs -max 1")
        try:
            # not `-q`: the model table goes through the log, and `-q` would
            # suppress the very thing this needs
            result = subprocess.run([self.binary, "-Q", "-T", "-p", script],
                                    capture_output=True, text=True,
                                    timeout=self.timeout)
        except subprocess.TimeoutExpired:
            return {"equivalent": None, "witness": None, "backend": self.NAME,
                    "note": f"yosys did not finish within {self.timeout}s"}
        if result.returncode != 0:
            return {"equivalent": None, "witness": None, "backend": self.NAME,
                    "note": "yosys failed: " + (result.stderr or result.stdout)
                    .strip().splitlines()[-1][:200] if (result.stderr or
                                                        result.stdout) else "yosys failed"}
        output = result.stdout
        models = []
        current = {}
        for line in output.splitlines():
            match = ROW_RX.match(line.strip())
            if match is None:
                if current:
                    models.append(current)
                    current = {}
                continue
            name = match["name"]
            if name.startswith("i") and name[1:].isdigit():
                current[int(name[1:])] = match["binary"]
        if current:
            models.append(current)

        if SAT_RX.search(output) and models:
            assignment = models[-1]
            if len(assignment) != len(bench.inputs):
                return {"equivalent": None, "witness": None, "backend": self.NAME,
                        "note": "yosys reported a model but not for every input"}
            witness = "".join(assignment[position]
                              for position in range(len(bench.inputs)))
            return {"equivalent": False, "witness": witness, "backend": self.NAME,
                    "note": "satisfiable: an input separates the two netlists"}
        if UNSAT_RX.search(output):
            return {"equivalent": True, "witness": None, "backend": self.NAME,
                    "note": "unsatisfiable: no input separates the two netlists"}
        return {"equivalent": None, "witness": None, "backend": self.NAME,
                "note": "yosys printed neither a model nor 'no model found'"}


def _text_of(bench):
    """The BENCH text for a parsed bench: ports first, then the gates."""

    lines = [f"INPUT({name})" for name in bench.inputs]
    lines += [f"OUTPUT({name})" for name in bench.outputs]
    lines += [f"{gate.name} = {gate.kind}({', '.join(gate.args)})"
              for gate in bench.gates]
    return "\n".join(lines) + "\n"


def prove(bench, fault, binary="yosys", workdir=None, timeout=None):
    """One-off: build a miter for ``fault`` and ask Yosys about it."""

    return YosysMiter(bench, binary=binary, workdir=workdir,
                      timeout=timeout).prove(fault)
