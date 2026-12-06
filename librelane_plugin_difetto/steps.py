# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 Mohamed Gaber
import os
import sys
import json
import math
import subprocess
from decimal import Decimal
from abc import abstractmethod
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, ClassVar, List, Literal, Optional, Set, Tuple

import yaml

from .scripts.common.atpg_report import AtpgReportError, check_pattern_count
from .scripts.common.scan_arch import Architecture, ArchError
from .scripts.common.atpg_report import parse as parse_atpg_report
from .scripts.common.patterns import read_patterns_bin, read_patterns_text

from librelane.steps import Step, StepException
from librelane.steps.tclstep import TclStep
from librelane.steps.pyosys import PyosysStep
from librelane.steps.openroad import OpenROADStep
from librelane.state import DesignFormat
from librelane.config import Variable
from librelane.common import Path, get_script_dir, process_list_file, mkdirp
from librelane.logging import warn


__file_dir__ = os.path.dirname(os.path.abspath(__file__))


@Step.factory.register()
class Synthesis(Step.factory.get("Yosys.Synthesis")):
    """
    This is a one-for-one copy of ``Yosys.Synthesis`` with one change:
    ``SYNTH_WRITE_NOATTR`` throws a step exception. That's it.
    """

    id = "Difetto.Synthesis"

    def run(self, *args, **kwargs):
        if self.config["SYNTH_WRITE_NOATTR"]:
            raise StepException(
                "'SYNTH_WRITE_NOATTR' is not compatible with DFT flows. Please set it to 'false'."
            )
        return super().run(*args, **kwargs)


@Step.factory.register()
class Synthesis(Step.factory.get("Yosys.VHDLSynthesis")):
    """
    This is a one-for-one copy of ``Yosys.VHDLSynthesis`` with one change:
    ``SYNTH_WRITE_NOATTR`` throws a step exception. That's it.
    """

    id = "Difetto.VHDLSynthesis"

    def run(self, *args, **kwargs):
        if self.config["SYNTH_WRITE_NOATTR"]:
            raise StepException(
                "'SYNTH_WRITE_NOATTR' is not compatible with DFT flows. Please set it to 'false'."
            )
        return super().run(*args, **kwargs)


@Step.factory.register()
class Resynthesis(Step.factory.get("Yosys.Resynthesis")):
    """
    This is a one-for-one copy of ``Yosys.Resynthesis`` with one change:
    ``SYNTH_WRITE_NOATTR`` throws a step exception. That's it.
    """

    id = "Difetto.Resynthesis"

    def run(self, *args, **kwargs):
        if self.config["SYNTH_WRITE_NOATTR"]:
            raise StepException(
                "'SYNTH_WRITE_NOATTR' is not compatible with DFT flows. Please set it to 'false'."
            )
        return super().run(*args, **kwargs)


dft_common_vars = [
    Variable(
        "DFT_TOP_MODULE",
        Optional[str],
        "An optional override for the top module for DFT, in case you would prefer only a submodule to have boundary scan and scannable flip-flops.",
    ),
    Variable(
        "DFT_JSON_MAPPING",
        Path,
        "A JSON file with the mapping from non-scannable flip-flops to scannable flip-flops.",
    ),
    Variable(
        "DFT_SCAN_EXCLUDE_CLOCKS",
        Optional[List[str]],
        "Clock nets whose sequential cells must not be scan-replaced. Cells are "
        "marked by their CLK connection so the exclusion survives synthesis "
        "renaming; test-access domains clocked by the tester belong here.",
        default=None,
    ),
]

dft_pin_vars = [
    Variable(
        "DFT_TEST_MODE_WIRE",
        str,
        "Name of the wire to be used as a test-mode select (distinct from the shift enable). Prefix with ! to invert.",
    ),
    Variable(
        "DFT_TEST_CLOCK_WIRE",
        str,
        "Name of the wire to use as a clock signal. Prefix with ! to invert.",
    ),
    Variable(
        "DFT_SCAN_ENABLE_PATTERN",
        str,
        "Formatting pattern for scan-enable signals to be found/created. Can either be the name of a top-level pin for the ENTIRE DESIGN (not necessarily the DFT top module) or an instance pin in the format instance/pin. You may include up to one set of braces {} which will be replaced with 0.",
    ),
    Variable(
        "DFT_SCAN_IN_PATTERN",
        str,
        "Formatting pattern for scan-in signals to be found/created. Can either be the name of a top-level pin for the ENTIRE DESIGN (not necessarily the DFT top module) or an instance pin in the format instance/pin. You may include up to one set of braces {} which will be replaced with the chain number, which is what `DFT_SCAN_CHAINS > 1` needs (for example `scan-in_{}`).",
    ),
    Variable(
        "DFT_SCAN_OUT_PATTERN",
        str,
        "Formatting pattern for scan-out signals to be found/created. Can either be the name of a top-level pin for the ENTIRE DESIGN (not necessarily the DFT top module) or an instance pin in the format instance/pin. You may include up to one set of braces {} which will be replaced with the chain number, which is what `DFT_SCAN_CHAINS > 1` needs (for example `scan-out_{}`).",
    ),
    Variable(
        "DFT_BSCAN_EXCLUDE_IO",
        Optional[List[str]],
        "Names of pins to exclude boundary scan registers for. You must explicitly list the test mode and scan pins. You can also specify macro pins in the format '<macro_instance_name>/<macro_pin_name>'",
    ),
    Variable(
        "DFT_MACRO_CUT_LIST",
        Optional[List[str]],
        "Instance names of hard macros (SRAM, analog islands) to cut away from the ATPG netlist and treat as a series of inputs and outputs, passed to `sdff_cut -macro`. Macro pin exclusions belong in DFT_BSCAN_EXCLUDE_IO as '<macro_instance_name>/<macro_pin_name>'.",
    ),
    Variable(
        "DFT_MACRO_TEST_PORTS",
        Optional[Dict[str, Dict[str, str]]],
        "Descriptive view of each cut macro's test access ports as {instance: {pin: electrical_class}}. Carried for reporting and for macro-bypass wrappers; `sdff_cut` itself only needs the instance list.",
    ),
]


class DFTCommon(PyosysStep):
    inputs = [DesignFormat.nl]
    outputs = [DesignFormat.nl]

    config_vars = PyosysStep.config_vars + dft_common_vars

    def get_command(self, state_in) -> List[str]:
        out_type = self.outputs[0]
        out_file = os.path.join(
            self.step_dir,
            f"{self.config['DESIGN_NAME']}.{out_type.extension}",
        )
        cmd = super().get_command(state_in)
        return cmd + ["--output", out_file, state_in[DesignFormat.nl]]

    def run(self, state_in, **kwargs):
        kwargs, env = self.extract_env(kwargs)
        env["PYTHONPATH"] = os.path.join(get_script_dir(), "pyosys")
        scl_lib_list = self.toolbox.filter_views(
            self.config, self.config["LIB"], self.config.get("SYNTH_CORNER")
        )
        excluded_cells: Set[str] = set(self.config["EXTRA_EXCLUDED_CELLS"] or [])
        excluded_cells.update(
            process_list_file(self.config["SYNTH_EXCLUDED_CELL_FILE"])
        )
        excluded_cells.update(process_list_file(self.config["PNR_EXCLUDED_CELL_FILE"]))
        libs_synth = self.toolbox.remove_cells_from_lib(
            frozenset([str(lib) for lib in scl_lib_list]),
            excluded_cells=frozenset(excluded_cells),
        )
        env["_libs_synth"] = TclStep.value_to_tcl(libs_synth)
        state_out, metrics = super().run(state_in, env=env, **kwargs)
        out_type = self.outputs[0]
        state_out[out_type] = Path(
            os.path.join(
                self.step_dir,
                f"{self.config['DESIGN_NAME']}.{out_type.extension}",
            )
        )
        return state_out, metrics


@Step.factory.register()
class BoundaryScan(DFTCommon):
    """
    Uses Yosys with the Difetto plugin to create boundary scan registers
    on all inputs and outputs (except excluded IOs.)

    These registers allow for controlling inputs and capturing outputs as part
    of the scan chain.
    """

    id = "Difetto.BoundaryScan"
    name = "Create Boundary Scan Flip-flops"

    config_vars = DFTCommon.config_vars + dft_pin_vars

    def get_script_path(self):
        return os.path.join(__file_dir__, "scripts", "pyosys", "boundary_scan.py")


DesignFormat(
    "chain_yml",
    "chain.yml",
    "Scan Chains (YAML format)",
).register()

DesignFormat(
    "scan_architecture",
    "scan-architecture.json",
    "Scan Architecture (schema 2)",
).register()


@Step.factory.register()
class TopologicalChain(DFTCommon):
    """
    Chains all flip-flops by declaration order,
    `Fault <https://github.com/AUCOHL/Fault>`_\\-style.

    For benchmarking.
    """

    id = "Difetto.TopologicalChain"

    outputs = DFTCommon.outputs + [DesignFormat.chain_yml]

    config_vars = DFTCommon.config_vars + dft_pin_vars

    def get_command(self, state_in) -> List[str]:
        out_type = self.outputs[-1]
        out_file = os.path.join(
            self.step_dir,
            f"{self.config['DESIGN_NAME']}.{out_type.extension}",
        )
        cmd = super().get_command(state_in)
        return cmd + ["--chain-out", out_file]

    def get_script_path(self):
        return os.path.join(__file_dir__, "scripts", "pyosys", "topological_chain.py")


@Step.factory.register()
class ScanReplace(DFTCommon):
    """
    Uses Yosys with the Difetto plugin to replace flip-flops in the desired
    module with scannable versions. The scan chain is not created yet.
    """

    id = "Difetto.ScanReplace"
    name = "Replace Flipflops with Scannable Flipflops"

    def get_script_path(self):
        return os.path.join(__file_dir__, "scripts", "pyosys", "scan_replace.py")


DesignFormat(
    "cut_nl",
    "cut_nl.v",
    "Netlist with Cutaway Scannable Elements",
).register()


@Step.factory.register()
class Cut(DFTCommon):
    """
    Uses Yosys with the Difetto plugin to create a combinational "cut-away"
    netlist that can be used with automatic test pattern generation (ATPG)
    tools.

    Excluded IOs are coerced to high (or low if prefixed with !.)
    """

    id = "Difetto.Cut"
    name = "Create Cutaway Netlist"

    inputs = [DesignFormat.nl]
    outputs = [DesignFormat.cut_nl]

    config_vars = DFTCommon.config_vars + dft_pin_vars

    def get_script_path(self):
        return os.path.join(__file_dir__, "scripts", "pyosys", "cut.py")


DesignFormat("bench", "bench", "DFT Bench Format").register()


def read_bench_ports(path: Path) -> Tuple[List[str], List[str]]:
    """The `INPUT(...)` and `OUTPUT(...)` names of a BENCH file, in file order."""

    inputs: List[str] = []
    outputs: List[str] = []
    with open(path, encoding="utf8") as f:
        for line in f:
            line = line.split("#", 1)[0].strip()
            if line.startswith("INPUT(") and line.endswith(")"):
                inputs.append(line[len("INPUT("):-1])
            elif line.startswith("OUTPUT(") and line.endswith(")"):
                outputs.append(line[len("OUTPUT("):-1])
    return inputs, outputs


@Step.factory.register()
class WriteBench(Step):
    """
    Converts cutaway combinational netlists into the BENCH format popular with
    academic ATPG utilities using a tool named nl2bench.
    """

    id = "Difetto.WriteBench"
    name = "Write Cutaway Netlist in BENCH format"

    inputs = [DesignFormat.cut_nl]
    outputs = [DesignFormat.bench]

    config_vars = Step.config_vars + [
        Variable(
            "DFT_ATPG_OPTIMIZE_BENCH",
            bool,
            "Simplify the BENCH with `quaigh optimize` before ATPG and "
            "simulation (`quaigh optimize --output ...`). Off by default: it "
            "renames every port to `iN`/`xN`, so fault names in a report stop "
            "naming the design, and it inserts MUX gates of its own. When it is "
            "on, the port order is checked and the mapping back to the netlist "
            "names is written next to the BENCH as "
            "`<design>.bench-port-map.json`.",
            default=False,
        ),
    ]

    def run(self, state_in, **kwargs):
        lib_list = self.toolbox.filter_views(self.config, self.config["LIB"])
        out_path = os.path.join(
            self.step_dir,
            f"{self.config['DESIGN_NAME']}.{DesignFormat.bench.extension}",
        )
        cmd = [
            "nl2bench",
            "--output",
            out_path,
            "--msb-first",
            str(state_in[DesignFormat.cut_nl]),
        ]
        for lib in lib_list:
            cmd.extend(["--lib-file", lib])
        self.run_subprocess(cmd)
        if self.config["DFT_ATPG_OPTIMIZE_BENCH"]:
            self.optimize(Path(out_path))
        return {DesignFormat.bench: Path(out_path)}, {}

    def optimize(self, bench: Path):
        """Replace the BENCH with its `quaigh optimize` form, keeping the port map.

        The optimization is worth measuring but not worth trusting blindly: it
        renames the ports, drops the topological order, writes MUX gates and
        leaves constant outputs (`OUTPUT(gnd)`) undefined. Everything downstream
        therefore has to be told the port order it is reading, and the pattern
        files ATPG writes stay in that order, so a mismatch here would silently
        relabel every pattern. The port counts are checked and the mapping is
        written out; anything else stops the step.
        """

        original = read_bench_ports(bench)
        optimized = bench.with_name(f"{bench.stem}.opt{bench.suffix}")
        self.run_subprocess(
            ["quaigh", "optimize", "--output", str(optimized), str(bench)]
        )
        rewritten = read_bench_ports(optimized)
        for what, before, after in (
            ("input", original[0], rewritten[0]),
            ("output", original[1], rewritten[1]),
        ):
            if len(before) != len(after):
                raise StepException(
                    f"`quaigh optimize` changed the number of {what}s from "
                    f"{len(before)} to {len(after)}: the pattern files downstream "
                    "are written in this port order, so the netlists and the "
                    "patterns would no longer describe the same circuit"
                )
        port_map = bench.with_name(f"{bench.name}-port-map.json")
        port_map.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "note": (
                        "quaigh optimize renames the ports; the order is kept, so "
                        "a name in the optimized netlist maps to the original "
                        "name at the same index"
                    ),
                    "inputs": list(original[0]),
                    "outputs": list(original[1]),
                    "optimized_inputs": list(rewritten[0]),
                    "optimized_outputs": list(rewritten[1]),
                },
                indent=2,
            )
            + "\n",
            encoding="utf8",
        )
        os.replace(optimized, bench)


DesignFormat(
    "raw_tvs",
    "raw_tvs.txt",
    "Test Vectors (Cut Netlist Port Order)",
).register()


class QuaighATPG(Step):
    """
    Performs analytic automatic test pattern generation using Quaigh to produce
    test vectors in the port order of inputs in cutaway netlists.
    """

    id = "Difetto.QuaighATPG"
    name = "ATPG with Quaigh"

    inputs = [DesignFormat.bench]
    outputs = [DesignFormat.raw_tvs]

    config_vars = Step.config_vars + [
        Variable(
            "DFT_ATPG_NUM_RANDOM",
            Optional[int],
            "How many random patterns Quaigh generates before its SAT-based "
            "generation starts (`quaigh atpg --num-random`). Unset leaves "
            "Quaigh's own default.",
        ),
        Variable(
            "DFT_ATPG_SEED",
            Optional[int],
            "Seed for Quaigh's random pattern generation (`--seed`). Unset leaves "
            "Quaigh's own default, which makes the pattern set reproducible only "
            "up to the tool version.",
        ),
        Variable(
            "DFT_ATPG_NUM_CYCLES",
            Optional[int],
            "Attempt sequential patterns for this many cycles (`--num-cycles`). "
            "Quaigh only does this for random patterns.",
        ),
        Variable(
            "DFT_ATPG_REDUNDANT_FAULTS",
            bool,
            "Keep redundant faults instead of removing them up front "
            "(`--with-redundant-faults`), so they can be reported as redundant "
            "rather than silently absent from the fault universe.",
            default=False,
        ),
    ]

    def get_command(self, state_in):
        cmd = [
            "quaigh",
            "atpg",
            "--output",
            os.path.join(
                self.step_dir,
                f"{self.config['DESIGN_NAME']}.{DesignFormat.raw_tvs.extension}",
            ),
        ]
        if (num_random := self.config["DFT_ATPG_NUM_RANDOM"]) is not None:
            cmd.extend(["--num-random", str(num_random)])
        if (seed := self.config["DFT_ATPG_SEED"]) is not None:
            cmd.extend(["--seed", str(seed)])
        if (num_cycles := self.config["DFT_ATPG_NUM_CYCLES"]) is not None:
            cmd.extend(["--num-cycles", str(num_cycles)])
        if self.config["DFT_ATPG_REDUNDANT_FAULTS"]:
            cmd.append("--with-redundant-faults")
        cmd.append(str(state_in[DesignFormat.bench]))
        return cmd

    def run(self, state_in, **kwargs):
        out_path = os.path.join(
            self.step_dir,
            f"{self.config['DESIGN_NAME']}.{DesignFormat.raw_tvs.extension}",
        )
        self.run_subprocess(self.get_command(state_in))

        try:
            with open(self.get_log_path(), encoding="utf8") as f:
                # the whole log: Quaigh prints one coverage line per stage, and
                # the first one is the random stage, not the patterns it writes
                report = parse_atpg_report(f.read())
        except AtpgReportError as error:
            raise StepException(f"ATPG coverage cannot be reported: {error}") from None

        with open(out_path, encoding="utf8") as f:
            written = sum(1 for _ in read_patterns_text(f))
        try:
            check_pattern_count(report, written)
        except AtpgReportError as error:
            raise StepException(str(error)) from None

        metric_updates = {
            "design__atpg__coverage": Decimal(str(report["coverage"])),
            "design__atpg__faults__unique": report["unique_faults"],
            "design__atpg__faults__detected": report["detected_faults"],
            "design__atpg__patterns": report["patterns"],
        }
        if "random_coverage" in report:
            metric_updates["design__atpg__coverage__random"] = Decimal(
                str(report["random_coverage"])
            )
        return {DesignFormat.raw_tvs: Path(out_path)}, metric_updates


DesignFormat(
    "raw_au",
    "raw_au.txt",
    "Test Vector Golden Output (Cut Netlist Port Order)",
).register()


class QuaighSim(Step):
    """
    Analytically simulates test patterns using Quaigh to generate expected
    "golden" outputs in the port order of inputs in cutaway netlists.
    """

    id = "Difetto.QuaighSim"

    name = "Simulation for Golden Outputs"
    long_name = "Simulation for Golden Outputs (with Quaigh)"

    inputs = [DesignFormat.bench, DesignFormat.raw_tvs]
    outputs = [DesignFormat.raw_au]

    def run(self, state_in, **kwargs):
        out_path = os.path.join(
            self.step_dir,
            f"{self.config['DESIGN_NAME']}.{DesignFormat.raw_au.extension}",
        )
        cmd = [
            "quaigh",
            "sim",
            "--output",
            out_path,
            "--input",
            str(state_in[DesignFormat.raw_tvs]),
            str(state_in[DesignFormat.bench]),
        ]
        self.run_subprocess(cmd)
        return {DesignFormat.raw_au: Path(out_path)}, {}


DesignFormat(
    "fault_coverage",
    "fault-coverage.json",
    "Independent Stuck-At Fault Coverage (Uncollapsed Fault List)",
).register()

DesignFormat(
    "fault_exclusions",
    "fault-exclusions.json",
    "Proven-Redundant Faults, for Downstream Fault Lists",
).register()


@Step.factory.register()
class FaultCoverage(Step):
    """Simulates every stuck-at fault against the ATPG patterns, independently.

    The coverage the flow reports otherwise comes from the same tool that wrote
    the patterns, so a mistake in that tool would be reported as a good number.
    This step re-simulates the cutaway netlist directly: uncollapsed fault list,
    pattern-parallel simulation, detection judged against the golden outputs.
    Before it believes any of it, it checks itself by reproducing those golden
    outputs from the netlist (``golden_checked``).

    The result is a *different* fault universe from Quaigh's -- uncollapsed, and
    without removing redundant faults -- so the two ratios are recorded side by
    side rather than compared by equality. What the pair says is whether the
    patterns detect what the tool claims they detect.
    """

    id = "Difetto.FaultCoverage"
    name = "Independent Fault Coverage"

    inputs = [DesignFormat.bench, DesignFormat.raw_tvs, DesignFormat.raw_au]
    outputs = [DesignFormat.fault_coverage, DesignFormat.fault_exclusions]

    config_vars = Step.config_vars + [
        Variable(
            "DFT_FAULT_SIM",
            bool,
            "Simulate the uncollapsed stuck-at fault list against the ATPG "
            "patterns, independently of Quaigh.",
            default=True,
        ),
        Variable(
            "DFT_FAULT_SIM_MAX_FAULTS",
            Optional[int],
            "Simulate only the first N faults of the list. For a quick check on a "
            "large design; the report records when it was capped.",
        ),
        Variable(
            "DFT_FAULT_SIM_UNDETECTED_EXAMPLES",
            Optional[int],
            "How many undetected faults to name in the report.",
        ),
        Variable(
            "DFT_FAULT_SIM_PROVE_REDUNDANT",
            bool,
            "Collapse the fault list into equivalence classes and prove each "
            "undetected class redundant with an equivalence check, so the "
            "classes that cannot ever be detected leave the denominator. The "
            "coverage this enables is the one comparable to a testable-coverage "
            "figure; it also reports any undetected fault that turns out to be "
            "detectable, with the pattern that detects it.",
            default=True,
        ),
        Variable(
            "DFT_FAULT_SIM_WITNESSES",
            Optional[int],
            "How many of the patterns that detect otherwise-undetected faults "
            "to keep in the report.",
        ),
        Variable(
            "DFT_FAULT_SIM_RANDOM_TRIES",
            Optional[int],
            "Random patterns to try when neither the pattern set nor the "
            "equivalence checker produced a test for a fault that is provably "
            "detectable. A hit becomes a test vector in the report.",
        ),
    ]

    def get_command(self, state_in):
        out_path = str(state_in[DesignFormat.fault_coverage])
        cmd = [
            sys.executable,
            os.path.join(__file_dir__, "scripts", "common", "fault_coverage.py"),
            "--bench",
            str(state_in[DesignFormat.bench]),
            "--tvs",
            str(state_in[DesignFormat.raw_tvs]),
            "--golden",
            str(state_in[DesignFormat.raw_au]),
            "--output",
            out_path,
        ]
        if (limit := self.config["DFT_FAULT_SIM_MAX_FAULTS"]) is not None:
            cmd.extend(["--max-faults", str(limit)])
        if (examples := self.config["DFT_FAULT_SIM_UNDETECTED_EXAMPLES"]) is not None:
            cmd.extend(["--undetected-examples", str(examples)])
        if self.config["DFT_FAULT_SIM_PROVE_REDUNDANT"]:
            cmd.extend([
                "--prove",
                "--quaigh",
                "quaigh",
                "--workdir",
                os.path.join(self.step_dir, "faultsim"),
            ])
            if (witnesses := self.config["DFT_FAULT_SIM_WITNESSES"]) is not None:
                cmd.extend(["--witnesses", str(witnesses)])
            if (tries := self.config["DFT_FAULT_SIM_RANDOM_TRIES"]) is not None:
                cmd.extend(["--random-tries", str(tries)])
            cmd.extend([
                "--exclusions-out",
                str(state_in[DesignFormat.fault_exclusions]),
            ])
        return cmd

    def run(self, state_in, **kwargs):
        out_path = os.path.join(
            self.step_dir,
            f"{self.config['DESIGN_NAME']}.{DesignFormat.fault_coverage.extension}",
        )
        self.run_subprocess(self.get_command(state_in))
        with open(out_path, encoding="utf8") as f:
            summary = json.load(f)

        metric_updates = {
            "design__faultsim__coverage": Decimal(str(round(summary["ratio"], 4))),
            "design__faultsim__faults": summary["faults"],
            "design__faultsim__faults__detected": summary["detected"],
            "design__faultsim__faults__undetected": summary["undetected"],
        }
        if classes := summary.get("classes"):
            # the class-level figures: undetected-but-proven-redundant classes
            # leave the denominator, which is what makes these the comparable
            # ones, and dominance collapsing is what a target list looks like
            metric_updates.update({
                "design__faultsim__testable_coverage": Decimal(
                    str(round(classes["testable_coverage"], 4))),
                "design__faultsim__classes": classes["classes"],
                "design__faultsim__classes__detected": classes["detected_classes"],
                "design__faultsim__classes__redundant": classes["redundant"],
                "design__faultsim__classes__missed": classes["missed"],
                "design__faultsim__classes__witnessed": classes["witness_verified"],
                "design__faultsim__dominance__dropped":
                    classes["dominance_dropped"],
                "design__faultsim__dominance__coverage": Decimal(
                    str(round(classes["dominance_coverage"], 4))),
            })
        # the tool's own claim, carried beside ours so the pair is in one place
        reported = getattr(state_in, "metrics", None) or {}
        for key, metric in (
            ("design__atpg__coverage", "design__faultsim__coverage__atpg_reported"),
            ("design__atpg__faults__detected", "design__faultsim__atpg_detected"),
        ):
            if (value := reported.get(key)) is not None:
                metric_updates[metric] = value
        return {
            DesignFormat.fault_coverage: Path(out_path),
            DesignFormat.fault_exclusions: state_in[DesignFormat.fault_exclusions],
        }, metric_updates


@Step.factory.register()
class Chain(OpenROADStep):
    """
    Uses OpenROAD to create scan chain(s) between registers.

    Currently only one scan chain is supported.

    The chain's instance order is dumped into a YAML file.
    """

    id = "Difetto.Chain"
    name = "Create Scan Chain(s)"

    outputs = OpenROADStep.outputs + [
        DesignFormat.chain_yml,
        DesignFormat.scan_architecture,
    ]

    config_vars = (
        OpenROADStep.config_vars
        + dft_common_vars
        + dft_pin_vars
        + [
            Variable(
                "DFT_SCAN_OPT",
                bool,
                "Enable scan-chain optimization which will improve total wire length but may take time.",
                default=True,
            ),
            Variable(
                "DFT_SCAN_CHAINS",
                int,
                "How many scan chains to stitch (`set_dft_config -max_chains`). "
                "With `no_mix` clock mixing this is a limit per clock-edge group, "
                "not for the whole design, and it outranks `DFT_SCAN_MAX_LENGTH`. "
                "What was actually built is recorded in the architecture manifest, "
                "so a run that produces more chains than this says so instead of "
                "leaving it for the tester to discover.",
                default=1,
            ),
            Variable(
                "DFT_SCAN_MAX_LENGTH",
                Optional[int],
                "Upper bound on the length of one scan chain "
                "(`set_dft_config -max_length`). Unset leaves OpenROAD's own "
                "default. `DFT_SCAN_CHAINS` takes priority over it.",
            ),
        ]
    )

    def get_script_path(self):
        return os.path.join(__file_dir__, "scripts", "openroad", "chain.tcl")

    def run(self, state_in, **kwargs):
        views, metrics = super().run(state_in, **kwargs)
        chain_path = Path(
            os.path.join(
                self.step_dir,
                f"{self.config['DESIGN_NAME']}.{DesignFormat.chain_yml.extension}",
            )
        )
        views[DesignFormat.chain_yml] = chain_path

        # The YAML is what OpenROAD writes; the manifest is what everything
        # downstream reads, because the YAML has no chain positions, no shift
        # order and no padding. Converting it here keeps the two from being
        # produced by different runs.
        with open(chain_path, encoding="utf8") as f:
            raw = yaml.load(f, Loader=yaml.SafeLoader)
        try:
            # The v1 YAML only carries the chain's clock *domain* ("sys"), not
            # the net that shifts it.  Take the shift clock from the DFT
            # configuration: claiming the reserved scan_clk port while the
            # cells keep sys_clk makes the manifest describe a clock the chain
            # cannot actually use.
            architecture = Architecture.from_v1(
                raw, shift_clock=self.config["DFT_TEST_CLOCK_WIRE"])
        except ArchError as error:
            raise StepException(
                f"the stitched chains cannot be described as an architecture: "
                f"{error}") from None
        # `-max_chains` is a request: with `no_mix` it bounds chains per
        # clock-edge group, and it outranks `-max_length`. What came back is
        # what was built, so a run that stitched more chains than asked for says
        # so instead of leaving it for the tester to discover.
        stitched = len(architecture.chains)
        if stitched > self.config["DFT_SCAN_CHAINS"]:
            warn(
                f"stitching produced {stitched} scan chains for "
                f"DFT_SCAN_CHAINS = {self.config['DFT_SCAN_CHAINS']}: with "
                "no_mix, -max_chains is a limit per clock-edge group, so the "
                "design has more clock-edge groups than it has chains")
        architecture_path = Path(
            os.path.join(
                self.step_dir,
                f"{self.config['DESIGN_NAME']}."
                f"{DesignFormat.scan_architecture.extension}",
            )
        )
        architecture.save(architecture_path)
        views[DesignFormat.scan_architecture] = architecture_path
        metrics["design__dft__scan_chains"] = stitched
        metrics["design__dft__scan_cells"] = sum(
            chain.length for chain in architecture.chains
        )
        return views, metrics


@Step.factory.register()
class DumpCongestionHeatmap(OpenROADStep):
    """
    Uses the OpenROAD GUI to export the congestion heatmap.

    For benchmarking.
    """

    id = "OpenROAD.DumpCongestionHeatmap"

    def get_script_path(self):
        return os.path.join(
            __file_dir__, "scripts", "openroad", "dump_congestion_heatmap.tcl"
        )

    def get_command(self):
        cmd: list = super().get_command()
        cmd.insert(cmd.index("openroad") + 1, "-gui")  # needs -gui
        return cmd

@Step.factory.register()
class WriteLogicalNL(OpenROADStep):
    id = "Difetto.WriteLogicalNL"
    name = "Write Logical Netlist"
    outputs = [DesignFormat.logical_nl, DesignFormat.logical_pnl]

    def get_script_path(self):
        return os.path.join(get_script_dir(), "openroad", "write_views.tcl")


class CocotbStep(Step):
    inputs = [DesignFormat.logical_nl]
    outputs = []

    _cocotb_python_bin: ClassVar[Optional[str]] = None

    config_vars = [
        Variable(
            "DFT_COCOTB_SIM",
            Literal["icarus"],
            "The simulator to use for Cocotb.",
            default="icarus",
        ),
        Variable(
            "DFT_COCOTB_TIMESCALE",
            Optional[Tuple[str, str]],
            "The timescale to use with Cocotb."
        )
    ]

    @classmethod
    def get_cocotb_python_bin(Self):
        if cached := Self._cocotb_python_bin:
            return cached
        cocotb_python_bin = "python3"
        try:
            result = subprocess.run(
                ["cocotb-config", "--python-bin"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                encoding="utf8",
            )
            if result.returncode != 0:
                warn(f"cocotb-config had an unexpected result: {result.stderr}")
            else:
                cocotb_python_bin = result.stdout.strip()
        except FileNotFoundError:
            warn("cocotb-config not found: may fail to run cocotb-based tests")
        Self._cocotb_python_bin = cocotb_python_bin
        return cocotb_python_bin

    def get_command(self, state_in):
        return [
            self.get_cocotb_python_bin(),
            self.get_script_path(),
            "--step-dir",
            self.step_dir,
            "--config",
            self.config_path,
            *[str(model) for model in self.config["CELL_VERILOG_MODELS"]],
        ]

    @abstractmethod
    def get_script_path(self):
        pass

    def run(self, state_in, **kwargs):
        command = self.get_command(state_in)
        kwargs, env = self.extract_env(kwargs)
        env["SIM_BUILD"] = os.path.join(self.step_dir, "sim_build")
        subprocess_result = self.run_subprocess(
            command,
            **kwargs,
            env=env,
        )
        generated_metrics = subprocess_result["generated_metrics"]
        return {}, generated_metrics


@Step.factory.register()
class ValidateChain(CocotbStep):
    """
    Uses Cocotb to validate a netlist with a scan-chain.
    """

    name = "Validate Scan Chain (with Cocotb)"
    id = "Difetto.ValidateChain"

    inputs = CocotbStep.inputs + [DesignFormat.chain_yml]

    config_vars = CocotbStep.config_vars + dft_pin_vars

    def get_command(self, state_in):
        return super().get_command(state_in) + [
            "--chain-yml",
            str(state_in[DesignFormat.chain_yml]),
            str(state_in[DesignFormat.nl]),
        ]

    def get_script_path(self):
        return os.path.join(__file_dir__, "scripts", "cocotb", "validate_chain.py")


DesignFormat(
    "tvs",
    "tvs.bin",
    "Test Vectors (Binary Format)",
).register()

DesignFormat(
    "au",
    "au.bin",
    "Test Vector Golden Output (Binary Format)",
).register()

DesignFormat(
    "mask",
    "mask.bin",
    "Golden Output Mask (Binary Format)",
).register()


DesignFormat(
    "contract",
    "pattern-contract.json",
    "Test Pattern / Artifact Contract",
).register()

@Step.factory.register()
class AssemblePatterns(PyosysStep):
    """
    Uses Yosys, the chain YAML file, the cutaway netlist, and raw test vectors
    to generate:
    - Test Vectors
    - Expected (Golden) Outputs
    - Output Mask

    …all based on the order of the chain. The mask excludes uncontrollable bits
    such as input boundary scan registers.
    """

    id = "Difetto.AssemblePatterns"
    name = "Test Pattern Assembly"

    inputs = [
        DesignFormat.cut_nl,
        DesignFormat.bench,
        DesignFormat.chain_yml,
        DesignFormat.scan_architecture,
        DesignFormat.raw_au,
        DesignFormat.raw_tvs,
    ]
    outputs = [DesignFormat.au, DesignFormat.tvs, DesignFormat.mask, DesignFormat.contract]

    def get_script_path(self):
        return os.path.join(__file_dir__, "scripts", "pyosys", "assemble.py")

    def get_command(self, state_in) -> List[str]:
        out_pfx = os.path.join(
            self.step_dir,
            f"{self.config['DESIGN_NAME']}",
        )

        cmd = super().get_command(state_in)
        for input in self.inputs:
            cmd.extend(["--" + input.id.replace("_", "-"), str(state_in[input])])
        for output in self.outputs:
            cmd.extend(
                [
                    "--" + output.id.replace("_", "-") + "-out",
                    f"{out_pfx}.{output.extension}",
                ]
            )

        cmd.remove("--cut-nl")

        return cmd

    def run(self, state_in, **kwargs):
        kwargs, env = self.extract_env(kwargs)
        env["PYTHONPATH"] = os.path.join(get_script_dir(), "pyosys")
        state_out, metrics = super().run(state_in, env=env, **kwargs)
        out_pfx = os.path.join(
            self.step_dir,
            f"{self.config['DESIGN_NAME']}",
        )
        state_out[DesignFormat.au] = Path(f"{out_pfx}.{DesignFormat.au.extension}")
        state_out[DesignFormat.tvs] = Path(f"{out_pfx}.{DesignFormat.tvs.extension}")
        state_out[DesignFormat.mask] = Path(f"{out_pfx}.{DesignFormat.mask.extension}")
        state_out[DesignFormat.contract] = Path(
            f"{out_pfx}.{DesignFormat.contract.extension}"
        )
        return state_out, metrics


@Step.factory.register()
class SimulateTestVectors(CocotbStep):
    """
    The "finale" - uses all data from all three flows to:

    - Feed in a test vector to the scan chain
    - Wait one cycle
    - Scan out
    - Compare the output with the expected output
    """

    id = "Difetto.SimulateTestVectors"
    name = "Simulate Test Vectors"

    inputs = CocotbStep.inputs + [
        DesignFormat.au,
        DesignFormat.tvs,
        DesignFormat.mask,
        DesignFormat.contract,
    ]

    config_vars = (
        CocotbStep.config_vars
        + dft_pin_vars
        + [
            Variable(
                "DFT_TV_TEST_THREADS",
                Optional[int],
                "Specifies the number of threads to be used for verifying test vectors. If unset, this will be equal to your machine's thread count.",
            )
        ]
    )

    def get_command(self, state_in):
        return super().get_command(state_in) + [
            "--tvs",
            str(state_in[DesignFormat.tvs]),
            "--mask",
            str(state_in[DesignFormat.mask]),
            "--au",
            str(state_in[DesignFormat.au]),
            "--contract",
            str(state_in[DesignFormat.contract]),
            str(state_in[DesignFormat.nl]),
        ]

    def get_script_path(self):
        return os.path.join(__file_dir__, "scripts", "cocotb", "run_tvs.py")

    def run_batch(self, state_in, batch_dir, batch_from: int, batch_to: int, **kwargs):
        kwargs, env = self.extract_env(kwargs)

        log_path = os.path.join(batch_dir, "sim.log")

        env["SIM_BUILD"] = os.path.join(batch_dir, "sim_build")

        subprocess_result = self.run_subprocess(
            self.get_command(state_in)
            + ["--batch-from", str(batch_from), "--batch-to", str(batch_to)],
            log_to=log_path,
            silent=True,
            report_dir=batch_dir,
            env=env,
            **kwargs,
        )

        return subprocess_result["generated_metrics"]

    def run(self, state_in, **kwargs):
        threads = int(self.config["DFT_TV_TEST_THREADS"] or os.cpu_count() or 1)

        if threads == 1:
            return super().run(state_in, **kwargs)

        tpe = ThreadPoolExecutor(max_workers=threads)

        tv_count = sum(
            1 for _ in read_patterns_bin(open(state_in[DesignFormat.tvs], "rb"))
        )
        tvs_per_thread = math.ceil(tv_count / threads)
        tvs_submitted = 0

        futures = {}
        while tvs_submitted < tv_count:
            batch_from = tvs_submitted
            batch_to = tvs_submitted + tvs_per_thread - 1
            if batch_to >= tv_count:
                batch_to = tv_count - 1
            tvs_submitted += batch_to - batch_from + 1
            batch_name = f"batch_{batch_from}_{batch_to}"
            batch_dir = os.path.join(self.step_dir, batch_name)
            mkdirp(batch_dir)
            futures[batch_name] = tpe.submit(
                self.run_batch, state_in, batch_dir, batch_from, batch_to
            )

        metrics_updates = {}
        for future in futures.values():
            metrics_updates.update(future.result())

        return {}, metrics_updates
