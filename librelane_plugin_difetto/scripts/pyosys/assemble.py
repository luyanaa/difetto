# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 Mohamed Gaber
import re
import sys
import json
import bitarray
import click
import yaml
from pathlib import Path

from ys_common import ys

__file_dir__ = Path(__file__).absolute().parent

sys.path.append(str(__file_dir__.parent / "common"))

from chain import load_chains
from contract import ContractError, build, check_counts, save
from patterns import read_patterns_text, write_pattern_bin

BSR_RX = re.compile(
    r"^(?P<name>[\w]+)\.(?P<io>[io])bsr\/(?P<edge>rising|falling)\.bits\\\[(?P<bit>\d+)\\\]\._store_"
)
VERILOG_ESCAPE_RX = re.compile(r"([\[\]])")


def _escape(name):
    return VERILOG_ESCAPE_RX.sub(r"\\\1", name)


def _locations(chain):
    """``{escaped name: position}`` for the whole chain, refusing duplicates.

    Two entries with the same key would silently overwrite each other, and the
    surviving position would then own the bits the *first* one was supposed to
    carry -- every bit after it shifts meaning with nothing in the file to show
    it. A boundary scan register is keyed by the pin bit it carries, which is
    the name the cutaway netlist knows it by.
    """

    locations = {}
    for loc, instance in enumerate(chain.partitions[0].scan_lists[0].insts):
        if match := BSR_RX.match(instance.name):
            key = f"{match.group('name')}\\[{match.group('bit')}\\]"
        else:
            key = instance.name
        if key in locations:
            raise click.ClickException(
                f"scan chain positions {locations[key]} and {loc} are both named "
                f"{key!r}: the chain YAML lists one of them twice"
            )
        locations[key] = loc
    return locations


def _resolve(names, locations, what):
    """Chain positions for a whole stream, or an error naming what is missing."""

    resolved = []
    missing = []
    for name in names:
        key = _escape(name)
        if key not in locations:
            missing.append(name)
            continue
        resolved.append(locations[key])
    if missing:
        preview = ", ".join(repr(name) for name in missing[:8])
        more = "" if len(missing) <= 8 else f" (and {len(missing) - 8} more)"
        raise click.ClickException(
            f"{len(missing)} {what} name(s) in the cutaway netlist have no place in "
            f"the scan chain: {preview}{more} -- the netlist and the chain YAML are "
            "from different runs"
        )
    return resolved


@click.command()
@click.option("--tvs-out", type=click.Path(exists=False, dir_okay=False), required=True)
@click.option("--au-out", type=click.Path(exists=False, dir_okay=False), required=True)
@click.option(
    "--mask-out", type=click.Path(exists=False, dir_okay=False), required=True
)
@click.option(
    "--contract-out", type=click.Path(exists=False, dir_okay=False), required=True
)
@click.option("--raw-tvs", type=click.Path(exists=True, dir_okay=False), required=True)
@click.option("--raw-au", type=click.Path(exists=True, dir_okay=False), required=True)
@click.option(
    "--chain-yml", type=click.Path(exists=True, dir_okay=False), required=True
)
@click.option("--bench", type=click.Path(exists=True, dir_okay=False), required=False)
@click.option("--config-in", type=click.Path(exists=True), required=True)
@click.argument("input", nargs=1)
def assemble(
    tvs_out,
    au_out,
    mask_out,
    contract_out,
    raw_tvs,
    raw_au,
    chain_yml,
    bench,
    config_in,
    input,
):
    with open(config_in, encoding="utf8") as f:
        config = json.load(f)

    with open(chain_yml, encoding="utf8") as f:
        chain_list_raw = yaml.load(f, Loader=yaml.SafeLoader)

    chains = load_chains(chain_list_raw)
    if len(chains) == 0:
        ys.log("No chains found.")
    assert len(chains) == 1, "multiple chains not supported"
    chain = chains[0]
    chain_length = chain.get_length_of_uniform_chain()
    if chain_length == 0:
        raise click.ClickException(
            "the scan chain is empty: there is nothing to assemble patterns for"
        )

    d = ys.Design()

    d.run_pass("read_verilog", input)
    d.run_pass("hierarchy", "-top", config["DESIGN_NAME"])

    name_by_tv_location = []
    name_by_au_location = []
    module = d.top_module()
    for name in module.ports:
        wire = module.wires_[name]
        name_str = name.str()
        if name_str.endswith(".d"):  # reg output, in au
            name_by_au_location.append(name_str[1:-2])
        elif name_str.endswith(".q"):  # reg input, in tv
            name_by_tv_location.append(name_str[1:-2])
        else:  # port/boundary scan
            frm = wire.start_offset + wire.width
            to = wire.start_offset
            # if wire.upto: # nl2bench always presumes the msb is first
            #     frm, to = to, frm
            for i in range(frm - 1, to - 1, -1):
                bit_name = name_str[1:] + f"[{i}]"
                if wire.port_input:
                    name_by_tv_location.append(bit_name)
                elif wire.port_output:
                    name_by_au_location.append(bit_name)

    # every name is resolved before a single pattern is written: a name without
    # a position is a flow bug, and it must not leave half an artifact behind
    locations = _locations(chain)
    tv_assembly_locations = _resolve(name_by_tv_location, locations, "test vector")
    au_assembly_locations = _resolve(name_by_au_location, locations, "golden output")

    mask = bitarray.bitarray("0" * chain_length, endian="little")
    for loc in au_assembly_locations:
        mask[loc] = 1

    tv_width = len(tv_assembly_locations)
    au_width = len(au_assembly_locations)

    patterns_written = 0
    with (
        open(
            raw_tvs,
            encoding="utf8",
        ) as tv_in_f,
        open(tvs_out, "wb") as tv_out_f,
    ):
        for index, tv in enumerate(read_patterns_text(tv_in_f), start=1):
            if len(tv) != tv_width:
                raise click.ClickException(
                    f"test vector {index} has {len(tv)} bits, the cutaway netlist "
                    f"has {tv_width} inputs: the patterns do not belong to this "
                    "netlist"
                )
            assembled = bitarray.bitarray("0" * chain_length, endian="little")
            for value, location in zip(tv, tv_assembly_locations, strict=True):
                assembled[location] = value
            write_pattern_bin(tv_out_f, assembled)
            patterns_written += 1

    golden_written = 0
    with (
        open(
            raw_au,
            encoding="utf8",
        ) as au_in_f,
        open(au_out, "wb") as au_out_f,
    ):
        for index, au in enumerate(read_patterns_text(au_in_f), start=1):
            if len(au) != au_width:
                raise click.ClickException(
                    f"golden output {index} has {len(au)} bits, the cutaway netlist "
                    f"has {au_width} outputs: the patterns do not belong to this "
                    "netlist"
                )
            assembled = bitarray.bitarray("0" * chain_length, endian="little")
            for value, location in zip(au, au_assembly_locations, strict=True):
                assembled[location] = value
            write_pattern_bin(au_out_f, assembled)
            golden_written += 1

    with open(
        mask_out,
        "wb",
    ) as mask_out_f:
        write_pattern_bin(mask_out_f, mask)

    contract_inputs = {
        "cut_netlist": input,
        "chain_yml": chain_yml,
        "config": config_in,
        "raw_tvs": raw_tvs,
        "raw_au": raw_au,
    }
    if bench:
        contract_inputs["bench"] = bench
    if tech := config.get("DFT_JSON_MAPPING"):
        contract_inputs["technology"] = tech

    try:
        contract = build(
            design=config["DESIGN_NAME"],
            chain_name=chain.name,
            chain_length=chain_length,
            pattern_count=patterns_written,
            input_width=tv_width,
            output_width=au_width,
            inputs=contract_inputs,
            outputs={"tvs": tvs_out, "au": au_out, "mask": mask_out},
        )
        check_counts(contract, patterns=patterns_written, golden=golden_written)
        save(contract_out, contract)
    except ContractError as error:
        raise click.ClickException(str(error)) from None


if __name__ == "__main__":
    assemble()
