# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 Mohamed Gaber
import os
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

from contract import ContractError, build, check_counts, save
from patterns import read_patterns_text, write_pattern_bin
from scan_arch import Architecture, ArchError, PatternLayout

#: A boundary-scan store flop, however the producer spelled it.
#:
#: Which spelling arrives is a property of the producer, not of the design:
#: OpenROAD keeps the hierarchy, so the instance is
#: ``a.ibsr/rising.bits\[0\]._store_`` (yosys' escaped brackets, ``/`` between the
#: levels), while a producer that flattened the netlist first gets
#: ``a.ibsr.rising.bits[0]._store_`` from the same cell.  Both name the same bit
#: of the same pin, so both are accepted: refusing one of them would reject a
#: chain that is correct.
BSR_RX = re.compile(
    r"^(?P<name>[\w]+)\.(?P<io>[io])bsr[/.](?P<edge>rising|falling)\.bits\\?\[(?P<bit>\d+)\]\._store_"
)
VERILOG_ESCAPE_RX = re.compile(r"\\([\[\]])")


def _plain(name):
    """The name with yosys' bracket escapes removed.

    Yosys spells ``a[0]`` as ``a\[0\]`` in ``IdString::str()``, while the cutaway
    netlist it writes carries the unescaped form in its port list.  Comparing the
    two without normalising them first is how a chain and a cutaway that agree
    perfectly end up looking like they came from different runs.
    """

    return VERILOG_ESCAPE_RX.sub(r"\1", name)


def _locations(architecture):
    """``{escaped name: (chain id, position)}`` for the whole architecture.

    Two entries with the same key would silently overwrite each other, and the
    surviving position would then own the bits the *first* one was supposed to
    carry -- every bit after it shifts meaning with nothing in the file to show
    it. A boundary scan register is keyed by the pin bit it carries, which is
    the name the cutaway netlist knows it by.

    A cell wider than one bit owns its ``bits`` positions, and the netlist names
    those bits individually (``name[0]``, ``name[1]``...), so each of them gets
    an entry of its own. The plain name keeps pointing at the cell's first
    position, which is what the single-bit cells have always meant.
    """

    locations = {}
    for chain in architecture.chains:
        for cell in chain.cells:
            instance = _plain(cell.instance)
            boundary = BSR_RX.match(instance)
            base = (f"{boundary.group('name')}[{boundary.group('bit')}]"
                    if boundary else instance)
            named = [(base, cell.position)]
            if cell.bits > 1:
                named += [(f"{base}[{bit}]", cell.position + bit)
                          for bit in range(cell.bits)]
            if boundary:
                # a boundary-scan cell is a cut flop too -- `sdff_cut` exposes it
                # as `<instance>.q` / `.d` like any other -- so the instance is
                # the same position under a second name
                named.append((instance, cell.position))
            for key, position in named:
                if key in locations and locations[key] != (chain.id, position):
                    raise click.ClickException(
                        f"{key!r} is at {locations[key]} and at "
                        f"{(chain.id, position)}: the architecture lists it twice"
                    )
                locations[key] = (chain.id, position)
    return locations


def _resolve(names, locations, what):
    """Chain positions for a whole stream, or an error naming what is missing."""

    resolved = []
    missing = []
    for name in names:
        key = _plain(name)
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


def port_names(module):
    """``(test-vector names, golden names)`` for a cutaway module, in file order.

    A cutaway netlist has three kinds of port, and the raw patterns have to agree
    with all three in this order:

    * ``<inst>.q`` -- the Q output of a cut flop, so its value is an *input* to the
      cutaway and belongs in the test vector;
    * ``<inst>.d`` -- the D input of that flop, so what the cutaway has to drive is
      the golden value, in the ``au``;
    * everything else -- a real top-level or macro pin. An input is what the tester
      drives, an output what it observes, and a bus is walked from its MSB because
      ``nl2bench --msb-first`` wrote the patterns that way.

    Kept out of the click command because an independent test has to ask the same
    question -- in what order do the raw patterns arrive? -- and it can only get
    the answer from the code that reads them.
    """

    name_by_tv_location = []
    name_by_au_location = []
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
    return name_by_tv_location, name_by_au_location


def _partial(path):
    """A write-then-rename target, so a half-written artifact never looks final.

    Assembly checks widths and counts while it writes. A failure halfway used to
    leave a truncated ``.tvs`` behind under its final name, which the next step
    would happily read as the real thing. The partial name is not something any
    consumer asks for, so an aborted assembly leaves nothing importable.
    """

    path = Path(path)
    return path.with_name(path.name + ".partial")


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
@click.option(
    "--scan-architecture",
    type=click.Path(exists=True, dir_okay=False),
    required=False,
    help="the schema v2 scan architecture manifest; without it the chain YAML "
         "is converted, which can only describe the single chain it holds",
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
    scan_architecture,
    bench,
    config_in,
    input,
):
    with open(config_in, encoding="utf8") as f:
        config = json.load(f)

    with open(chain_yml, encoding="utf8") as f:
        chain_list_raw = yaml.load(f, Loader=yaml.SafeLoader)

    try:
        # the chain YAML is what this step's own run wrote, so it is the floor:
        # a manifest that disagrees with it is stale, and assembling against a
        # stale manifest would produce patterns for a chain that does not exist
        written = Architecture.from_v1(chain_list_raw)
        architecture = written
        if scan_architecture:
            architecture = Architecture.load(scan_architecture)
            in_yaml = len(written.chains) and sum(len(chain.cells)
                                                  for chain in written.chains)
            in_manifest = sum(len(chain.cells) for chain in architecture.chains)
            if in_yaml != in_manifest:
                raise click.ClickException(
                    f"the chain YAML lists {in_yaml} scan instances and the "
                    f"architecture {in_manifest}: they are from different runs")
        layout = PatternLayout(architecture)
    except ArchError as error:
        raise click.ClickException(str(error)) from None

    pattern_width = layout.width
    if pattern_width == 0:
        raise click.ClickException(
            "the scan chain is empty: there is nothing to assemble patterns for")

    d = ys.Design()

    d.run_pass("read_verilog", input)
    d.run_pass("hierarchy", "-top", config["DESIGN_NAME"])

    name_by_tv_location, name_by_au_location = port_names(d.top_module())

    # every name is resolved before a single pattern is written: a name without
    # a position is a flow bug, and it must not leave half an artifact behind
    locations = _locations(architecture)
    tv_assembly_locations = _resolve(name_by_tv_location, locations, "test vector")
    au_assembly_locations = _resolve(name_by_au_location, locations, "golden output")

    def packed(vector):
        return bitarray.bitarray(list(layout.packed(vector)), endian="little")

    mask = layout.empty()
    for chain_id, position in au_assembly_locations:
        mask[chain_id][position] = 1

    tv_width = len(tv_assembly_locations)
    au_width = len(au_assembly_locations)

    outputs = {"tvs": Path(tvs_out), "au": Path(au_out), "mask": Path(mask_out)}
    partials = {role: _partial(path) for role, path in outputs.items()}

    patterns_written = 0
    golden_written = 0
    try:
        with (
            open(
                raw_tvs,
                encoding="utf8",
            ) as tv_in_f,
            open(partials["tvs"], "wb") as tv_out_f,
        ):
            for index, tv in enumerate(read_patterns_text(tv_in_f), start=1):
                if len(tv) != tv_width:
                    raise click.ClickException(
                        f"test vector {index} has {len(tv)} bits, the cutaway netlist "
                        f"has {tv_width} inputs: the patterns do not belong to this "
                        "netlist"
                    )
                assembled = layout.empty()
                for value, (chain_id, position) in zip(tv, tv_assembly_locations,
                                                       strict=True):
                    assembled[chain_id][position] = value
                write_pattern_bin(tv_out_f, packed(assembled))
                patterns_written += 1

        with (
            open(
                raw_au,
                encoding="utf8",
            ) as au_in_f,
            open(partials["au"], "wb") as au_out_f,
        ):
            for index, au in enumerate(read_patterns_text(au_in_f), start=1):
                if len(au) != au_width:
                    raise click.ClickException(
                        f"golden output {index} has {len(au)} bits, the cutaway netlist "
                        f"has {au_width} outputs: the patterns do not belong to this "
                        "netlist"
                    )
                assembled = layout.empty()
                for value, (chain_id, position) in zip(au, au_assembly_locations,
                                                       strict=True):
                    assembled[chain_id][position] = value
                write_pattern_bin(au_out_f, packed(assembled))
                golden_written += 1

        with open(partials["mask"], "wb") as mask_out_f:
            write_pattern_bin(mask_out_f, packed(mask))
    except BaseException:
        for partial in partials.values():
            partial.unlink(missing_ok=True)
        raise

    # all three streams are complete and self-consistent: only now do they get
    # the names a consumer asks for, because the contract below digests those
    for role, path in outputs.items():
        os.replace(partials[role], path)

    contract_inputs = {
        "cut_netlist": input,
        "chain_yml": chain_yml,
        "scan_architecture": scan_architecture or chain_yml,
        "config": config_in,
        "raw_tvs": raw_tvs,
        "raw_au": raw_au,
    }
    if bench:
        contract_inputs["bench"] = bench
    if tech := config.get("DFT_JSON_MAPPING"):
        contract_inputs["technology"] = tech

    try:
        plan = architecture.shift_plan()
        contract = build(
            design=config["DESIGN_NAME"],
            # geometry in packed order: which chain, how long, how much padding
            # makes it finish on the same edge as the longest one, and which pins
            # drive it. The executor needs all four and can verify none of them.
            chains=[
                {
                    "id": chain.id,
                    "length": chain.length,
                    "padding": plan.by_id()[chain.id].padding,
                    "scan_in": chain.scan_in,
                    "scan_out": chain.scan_out,
                    "edge": chain.edge,
                }
                for chain in architecture.chains
            ],
            architecture=architecture.architecture,
            pattern_count=patterns_written,
            input_width=tv_width,
            output_width=au_width,
            inputs=contract_inputs,
            outputs={role: str(path) for role, path in outputs.items()},
        )
        check_counts(contract, patterns=patterns_written, golden=golden_written)
        save(contract_out, contract)
    except ContractError as error:
        raise click.ClickException(str(error)) from None


if __name__ == "__main__":
    assemble()
