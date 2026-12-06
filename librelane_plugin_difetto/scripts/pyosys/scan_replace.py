# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 Mohamed Gaber
import json
import os
import shlex
import click

from ys_common import ys


@click.command()
@click.option("--output", type=click.Path(exists=False, dir_okay=False), required=True)
@click.option("--config-in", type=click.Path(exists=True), required=True)
@click.argument("input", nargs=1)
def scan_replace(output, config_in, input):
    with open(config_in, encoding="utf8") as f:
        config = json.load(f)

    d = ys.Design()

    d.run_pass("plugin", "-i", os.environ.get("DIFETTO_PLUGIN", "difetto"))

    # ModWalker needs the mapped cells' port directions to identify which
    # no_scan wires are outputs, rather than treating every pin as a driver.
    for lib in shlex.split(os.environ["_libs_synth"]):
        d.run_pass("read_liberty", "-lib", lib)

    d.run_pass("read_verilog", input)
    d.run_pass("hierarchy", "-top", config["DESIGN_NAME"])

    # Clock domains owned by the test access logic are not part of the
    # functional scan architecture: their flops are clocked by the tester
    # (TCK/BIST) and cannot share a chain with the system clock.  Mark those
    # cells by the clock net they are connected to, because per-wire ``no_scan``
    # attributes do not survive synthesis renaming and ``splitnets``.
    for index, clock in enumerate(config.get("DFT_SCAN_EXCLUDE_CLOCKS") or []):
        d.run_pass("select", "-set", f"exclude_clock{index}",
                   f"{config['DESIGN_NAME']}/w:{clock}")
        d.run_pass("select", "-set", f"exclude_cells{index}",
                   f"@exclude_clock{index}", "%x:+[CLK]", "c:*", "%i")
        d.run_pass("setattr", "-set", "no_scan", "1",
                   f"@exclude_cells{index}")

    dft_top = config["DFT_TOP_MODULE"] or config["DESIGN_NAME"]
    d.run_pass("select", dft_top, "A:hdlname=_difetto_*bsr")

    d.run_pass(
        "scan_replace",
        "-json_mapping",
        config["DFT_JSON_MAPPING"],
    )

    d.run_pass("write_verilog", output)


if __name__ == "__main__":
    scan_replace()
