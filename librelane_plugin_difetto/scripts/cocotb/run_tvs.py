import itertools
import os
import sys
import json
from pathlib import Path

import cocotb
from cocotb.clock import Clock
from cocotb.handle import HierarchyObject
from cocotb_tools.runner import get_runner

from scan_chain import ChainPorts, run_scan

__file_dir__ = Path(__file__).absolute().parent

sys.path.append(str(__file_dir__.parent / "common"))

from contract import (
    ContractError,
    check_batch,
    check_files,
    check_patterns,
    load,
)
from patterns import read_patterns_bin
from scan_arch import ArchError, PatternSplit, pin_name


def chain_pin(pattern: str, chain: dict, role: str) -> str:
    """The netlist pin for one chain, from the step config.

    The pin pattern is what actually named the ports during stitching, so it wins
    when the two disagree. The manifest's name is what the architecture would have
    called them, and a disagreement means the manifest and the SoC were built
    separately -- worth saying out loud, never worth failing over.
    """

    formatted = pin_name(pattern, chain["id"])
    recorded = chain.get(role)
    if recorded and recorded != formatted:
        cocotb.log.warning(
            f"the pattern contract calls chain {chain['id']}'s {role} "
            f"{recorded!r} and the SoC's pin pattern makes it {formatted!r}: "
            f"driving {formatted!r}, which is what the netlist has"
        )
    return formatted


@cocotb.test()
async def chain_test(dut: HierarchyObject):
    """Test that the chains are valid"""

    batch_from = int(os.environ["BATCH_FROM"])
    batch_to = int(os.environ["BATCH_TO"])

    config_json = os.environ["STEP_CONFIG"]

    with open(config_json, encoding="utf8") as f:
        config = json.load(f)

    # Before anything else: are these the patterns, golden outputs and mask that
    # belong to this netlist? `zip()` over two streams stops at the shorter one,
    # so a truncated file used to be a pass over fewer patterns than ATPG made.
    try:
        contract = load(os.environ["CURRENT_CONTRACT"])
        # only the pattern artifacts exist in this process: the netlist, chain
        # YAML and raw ATPG files were verified by the steps that had them
        check_files(
            contract,
            {
                "outputs": {
                    "tvs": os.environ["CURRENT_TVS"],
                    "au": os.environ["CURRENT_AU"],
                    "mask": os.environ["CURRENT_MASK"],
                }
            },
            groups=("outputs",),
        )
        check_batch(
            contract, batch_from=batch_from, batch_to=batch_to
        )
        split = PatternSplit.from_manifest(
            contract["scan_architecture"], pattern_width=contract["pattern_width"]
        )
    except (ContractError, ArchError) as error:
        raise AssertionError(f"pattern contract: {error}") from None

    with open(os.environ["CURRENT_MASK"], "rb") as f:
        mask = next(read_patterns_bin(f))

    if len(mask) != contract["pattern_width"]:
        raise AssertionError(
            f"the mask is {len(mask)} bits but the pattern is "
            f"{contract['pattern_width']}: the mask is from another assembly"
        )

    tm_s = config["DFT_TEST_MODE_WIRE"]
    tck_s = config["DFT_TEST_CLOCK_WIRE"]
    sce_s = config["DFT_SCAN_ENABLE_PATTERN"].format(0)

    tm = getattr(dut, tm_s)
    tck = getattr(dut, tck_s)
    sce = getattr(dut, sce_s)

    ports = []
    for chain in contract["chains"]:
        sci_s = chain_pin(config["DFT_SCAN_IN_PATTERN"], chain, "scan_in")
        sco_s = chain_pin(config["DFT_SCAN_OUT_PATTERN"], chain, "scan_out")
        ports.append(
            ChainPorts(
                chain_id=chain["id"],
                scan_in=getattr(dut, sci_s),
                scan_out=getattr(dut, sco_s),
                # no_mix keeps a chain inside one edge; which one is recorded,
                # because driving a negative-edge chain on the rising edge
                # returns the neighbouring state rather than an error
                edge=chain.get("edge", "rising"),
            )
        )
    cocotb.log.info(
        f"driving {len(ports)} scan chain(s), "
        f"{contract['shift_cycles']} shift cycles each, "
        f"{contract['pattern_width']} bits per pattern"
    )

    test_clock = Clock(tck, 10, unit="us")

    if excluded := config["DFT_BSCAN_EXCLUDE_IO"]:
        for io in excluded:
            value_to_coerce = 0
            if io.startswith("!"):
                value_to_coerce ^= 1
                io = io[1:]
            port = getattr(dut, io)
            port.value = value_to_coerce
    cocotb.start_soon(test_clock.start(start_high=False))

    step_dir = Path(os.environ["STEP_DIR"])
    diff_dir = step_dir / "diffs"
    diff_dir.mkdir(parents=True, exist_ok=True)

    bad_values = 0
    ran = 0
    with (
        open(os.environ["CURRENT_TVS"], "rb") as tvs_f,
        open(os.environ["CURRENT_AU"], "rb") as au_f,
    ):
        # zip_longest, not zip: unequal streams are exactly the failure this
        # guard exists for, and it must be reported, not absorbed
        for i, pair in enumerate(
            itertools.zip_longest(read_patterns_bin(tvs_f), read_patterns_bin(au_f))
        ):
            if None in pair:
                raise AssertionError(
                    f"test vectors and golden outputs differ in length: the pair "
                    f"for pattern {i} is incomplete, so the comparison would have "
                    "stopped at the shorter file"
                )
            tv, au = pair
            try:
                check_patterns(
                    contract, [tv], width_key="pattern_width", what="test vector"
                )
                check_patterns(
                    contract, [au], width_key="pattern_width", what="golden output"
                )
            except ContractError as error:
                raise AssertionError(f"pattern contract: {error}") from None
            if i < batch_from or (batch_to != -1 and i > batch_to):
                continue
            ran += 1
            cocotb.log.info(f"Running test vector {i}…")
            with open(diff_dir / f"tv_{i}.log", "w", encoding="utf8") as diff_f:
                diff = await run_scan(
                    tck,
                    tm,
                    sce,
                    ports,
                    split,
                    tv,
                    au,
                    mask,
                    diff_file=diff_f,
                    wait_cycle=True,
                )

            if diff.count(1) != 0:
                bad_values += 1
                cocotb.log.error(f"Test vector {i} failed.")
            else:
                cocotb.log.info(f"Test vector {i} succeeded.")

    # a batch that ran nothing is not a pass
    if ran == 0:
        raise AssertionError(
            f"no test vector ran for batch {batch_from}..{batch_to}"
        )
    assert bad_values == 0, "One or more test chains did not respond as expected."


if __name__ == "__main__":
    # keep click import scoped in case the cocotb environment doesnt
    # have click installed
    import click

    @click.command()
    @click.option(
        "--step-dir",
        required=True,
        type=click.Path(
            exists=False,
            file_okay=False,
            dir_okay=True,
        ),
    )
    @click.option(
        "--config",
        required=True,
        type=click.Path(exists=True, file_okay=True, dir_okay=False, readable=True),
    )
    @click.option(
        "--au",
        required=True,
        type=click.Path(exists=True, file_okay=True, dir_okay=False, readable=True),
    )
    @click.option(
        "--tvs",
        required=True,
        type=click.Path(exists=True, file_okay=True, dir_okay=False, readable=True),
    )
    @click.option(
        "--mask",
        required=True,
        type=click.Path(exists=True, file_okay=True, dir_okay=False, readable=True),
    )
    @click.option(
        "--contract",
        required=True,
        type=click.Path(exists=True, file_okay=True, dir_okay=False, readable=True),
    )
    @click.option(
        "--batch-from",
        required=False,
        type=int,
        default=0,
    )
    @click.option(
        "--batch-to",
        required=False,
        type=int,
        default=-1,
    )
    @click.argument("sources", nargs=-1)
    def main(step_dir, config, au, tvs, mask, contract, sources, batch_from, batch_to):
        config_dict = json.load(open(config, encoding="utf8"))
        runner = get_runner(config_dict["DFT_COCOTB_SIM"])
        print("%OL_CREATE_REPORT compile.rpt", flush=True)
        extra_build_kwargs = {}
        if timescale_tuple := config_dict["DFT_COCOTB_TIMESCALE"]:
            extra_build_kwargs["timescale"] = tuple(timescale_tuple)
        runner.build(
            sources=sources,
            defines={"FUNCTIONAL": True},
            hdl_toplevel=config_dict["DESIGN_NAME"],
            always=True,
            waves=True,
            build_dir=os.getenv("SIM_BUILD", "sim_build"),
            **extra_build_kwargs,
        )
        print("%OL_END_REPORT", flush=True)
        extra_env = {
            "CURRENT_AU": au,
            "CURRENT_TVS": tvs,
            "CURRENT_MASK": mask,
            "CURRENT_CONTRACT": contract,
            "STEP_CONFIG": config,
            "STEP_DIR": step_dir,
            "BATCH_FROM": str(batch_from),
            "BATCH_TO": str(batch_to),
        }
        runner.test(
            hdl_toplevel=config_dict["DESIGN_NAME"],
            test_module="run_tvs,",
            extra_env=extra_env,
            waves=True,
        )

    main()
