# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 Mohamed Gaber
import json
import os
import click

from ys_common import ys


@click.command()
@click.option("--output", type=click.Path(exists=False, dir_okay=False), required=True)
@click.option("--config-in", type=click.Path(exists=True), required=True)
@click.argument("input", nargs=1)
def cut(output, config_in, input):
    with open(config_in, encoding="utf8") as f:
        config = json.load(f)

    d = ys.Design()

    d.run_pass("plugin", "-i", os.environ.get("DIFETTO_PLUGIN", "difetto"))

    for macro in (config.get("MACROS") or {}).values():
        d.add_blackbox_models(macro["vh"], includes=[], defines=[])
    d.run_pass("read_verilog", input)
    d.run_pass("hierarchy", "-top", config["DESIGN_NAME"])

    dft_top = config["DFT_TOP_MODULE"] or config["DESIGN_NAME"]
    d.run_pass("select", dft_top)

    exclude_io_args = []
    if exclude_ios := config["DFT_BSCAN_EXCLUDE_IO"]:
        for io in exclude_ios:
            exclude_io_args.append("-exclude_io")
            exclude_io_args.append(io)

    macro_args = []
    for entry in config.get("DFT_MACRO_CUT_LIST") or []:
        instance = entry["instance"] if isinstance(entry, dict) else entry
        if not instance:
            raise click.ClickException(
                "DFT_MACRO_CUT_LIST entry without an instance name: "
                f"{entry!r}")
        macro_args.append("-macro")
        macro_args.append(instance)

    d.run_pass(
        "sdff_cut",
        "-json_mapping",
        config["DFT_JSON_MAPPING"],
        "-test_mode",
        config["DFT_TEST_MODE_WIRE"],
        "-clock",
        config["DFT_TEST_CLOCK_WIRE"],
        *exclude_io_args,
        *macro_args,
    )
    d.run_pass("hierarchy")
    d.run_pass("flatten")
    d.run_pass("write_verilog", output)


if __name__ == "__main__":
    cut()
