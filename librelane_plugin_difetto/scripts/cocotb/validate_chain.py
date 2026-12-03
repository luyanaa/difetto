import os
import sys
import json
import random
from pathlib import Path

import yaml

import cocotb
from cocotb.clock import Clock
from cocotb.handle import HierarchyObject
from cocotb_tools.runner import get_runner

from scan_chain import ChainPorts, packed, run_scan

__file_dir__ = Path(__file__).absolute().parent

sys.path.append(str(__file_dir__.parent / "common"))

from scan_arch import Architecture, ArchError, PatternSplit, pin_name


@cocotb.test()
async def chain_test(dut: HierarchyObject):
    """Test that every chain is valid"""

    config_json = os.environ["STEP_CONFIG"]
    chain_yml = os.environ["CURRENT_CHAIN_YML"]

    with open(config_json, encoding="utf8") as f:
        config = json.load(f)

    with open(chain_yml, encoding="utf8") as f:
        chain_list_raw = yaml.load(f, Loader=yaml.SafeLoader)

    # the YAML is what OpenROAD wrote; the architecture is the same information
    # with positions, padding and edges, which is what the shift needs
    try:
        architecture = Architecture.from_v1(chain_list_raw)
        split = PatternSplit.from_architecture(architecture)
    except ArchError as error:
        raise AssertionError(f"the stitched chains cannot be driven: {error}") from None
    if not architecture.chains:
        cocotb.log.warning("No chains found.")
        return

    tm_s = config["DFT_TEST_MODE_WIRE"]
    tck_s = config["DFT_TEST_CLOCK_WIRE"]
    sce_s = config["DFT_SCAN_ENABLE_PATTERN"].format(0)

    tm = getattr(dut, tm_s)
    tck = getattr(dut, tck_s)
    sce = getattr(dut, sce_s)

    parts = {}
    ports = []
    for chain in architecture.chains:
        sci_s = pin_name(config["DFT_SCAN_IN_PATTERN"], chain.id)
        sco_s = pin_name(config["DFT_SCAN_OUT_PATTERN"], chain.id)
        bits = [random.getrandbits(1) for _ in range(chain.length)]
        parts[chain.id] = bits
        ports.append(
            ChainPorts(
                chain_id=chain.id,
                scan_in=getattr(dut, sci_s),
                scan_out=getattr(dut, sco_s),
                edge=chain.edge,
            )
        )
    cocotb.log.info(
        f"walking {len(ports)} chain(s), {split.width} bits, "
        f"{split.shift_cycles} shift cycles"
    )

    test_clock = Clock(tck, 1, unit="ns")

    if excluded := config["DFT_BSCAN_EXCLUDE_IO"]:
        for io in excluded:
            value_to_coerce = 0
            if io.startswith("!"):
                value_to_coerce ^= 1
                io = io[1:]
            port = getattr(dut, io)
            port.value = value_to_coerce

    pattern = packed(split.join(parts))
    mask = packed([1] * split.width)

    cocotb.start_soon(test_clock.start(start_high=False))

    # nothing captures here: the same bits are shifted straight back out, so a
    # bit that comes back wrong is a broken chain, not a broken capture
    diff = await run_scan(
        tck,
        tm,
        sce,
        ports,
        split,
        pattern,
        pattern,
        mask,
        wait_cycle=False,
    )
    assert diff.count(1) == 0, "Chain failed verification"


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
        "--chain-yml",
        required=True,
        type=click.Path(exists=True, file_okay=True, dir_okay=False, readable=True),
    )
    @click.argument("sources", nargs=-1)
    def main(step_dir, config, chain_yml, sources):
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
            **extra_build_kwargs
        )
        print("%OL_END_REPORT", flush=True)
        runner.test(
            hdl_toplevel=config_dict["DESIGN_NAME"],
            test_module="validate_chain,",
            extra_env={
                "CURRENT_CHAIN_YML": chain_yml,
                "STEP_CONFIG": config,
                "STEP_DIR": step_dir,
            },
            waves=True,
        )

    main()
