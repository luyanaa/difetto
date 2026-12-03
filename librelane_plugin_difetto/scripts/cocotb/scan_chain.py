# SPDX-License-Identifier: Apache-2.0
"""Driving N scan chains through one test clock.

The arithmetic of a shift -- which chain is padded by how much, which position a
bit that leaves ``scan_out`` at shift ``k`` was sitting in -- lives in
``scan_arch.PatternSplit``, next to the assembler that wrote the file and the
model that is tested. This module is only the part that needs a simulator: it
drives ``scan_in``, samples ``scan_out``, and decides which edge belongs to which
chain.

The protocol is the one the ATPG patterns assume:

1. ``test_mode = 1`` and a few clocks for clock muxes to settle.
2. ``scan_enable = 1``; shift every chain in parallel for ``shift_cycles``.
   Chains shorter than the longest lead with their padding, so all of them
   finish on the same edge -- shifting a short chain without padding is how a
   pattern ends up testing its neighbour's state.
3. ``scan_enable = 0`` for one clock: capture.
4. ``scan_enable = 1``; shift ``shift_cycles`` more, collecting ``scan_out``.

A chain whose registers are negative-edge triggered samples on the falling edge
of the same test clock. It is driven and sampled on that edge and the rising-edge
chains are driven and sampled on theirs, so both finish together without either
being given an extra clock. ``no_mix`` keeps a chain inside one edge; two edges in
one pattern are still two timed paths, and this loop is where that is respected
rather than assumed away.
"""

import sys
from pathlib import Path

from bitarray import bitarray

from cocotb.triggers import FallingEdge, RisingEdge

__file_dir__ = Path(__file__).absolute().parent

# the shift arithmetic is shared with the assembler and the host-side tests, and
# this file is imported by cocotb itself, whose sys.path has scripts/cocotb and
# not scripts/common
if str(__file_dir__.parent / "common") not in sys.path:
    sys.path.append(str(__file_dir__.parent / "common"))

from scan_arch import ArchError, PatternSplit


class ChainPorts:
    """One chain's pins, and which edge it is clocked on."""

    def __init__(self, chain_id: int, scan_in, scan_out, edge: str = "rising"):
        if edge not in ("rising", "falling"):
            raise ArchError(f"chain {chain_id}: edge {edge!r} is not an edge")
        self.chain_id = chain_id
        self.scan_in = scan_in
        self.scan_out = scan_out
        self.edge = edge


def packed(values) -> bitarray:
    # `assemble.py` writes with endian="little"; the comparison below has to read
    # the same way round or every pattern mismatches by bit order alone
    return bitarray(list(values), endian="little")


async def run_scan(
    tck,
    tm,
    sce,
    ports,
    split: PatternSplit,
    tv: bitarray,
    au: bitarray,
    mask: bitarray,
    diff_file=sys.stdout,
    wait_cycle=True,
):
    """Shift one pattern through every chain and return the mismatching bits.

    ``ports`` is a list of :class:`ChainPorts`; ``split`` is the geometry the
    patterns were assembled for. A pattern that does not fit the geometry is
    refused here rather than shifted into a neighbouring state.
    """

    geometry = {port.chain_id for port in ports}
    if geometry != set(split.chain_ids):
        raise ArchError(
            f"the pattern covers chains {list(split.chain_ids)} and the DUT has "
            f"{sorted(geometry)}: the pattern and the netlist are from different runs")

    vectors = split.split(tv)
    expected = split.split(au)
    masks = split.split(mask)
    streams = {
        chain_id: split.load_stream(chain_id, vector)
        for chain_id, vector in vectors.items()
    }
    samples = {chain_id: [] for chain_id in split.chain_ids}

    rising = [port for port in ports if port.edge == "rising"]
    falling = [port for port in ports if port.edge == "falling"]

    tm.value = 1
    for _ in range(0, 4):  # wait a couple cycles for clock multiplexers and such
        await RisingEdge(tck)

    await RisingEdge(tck)
    sce.value = 1

    # load: every chain shifts in parallel, each on its own edge
    for cycle in range(split.shift_cycles):
        for port in rising:
            port.scan_in.value = streams[port.chain_id][cycle]
        if falling:
            # one rising edge even when no chain uses it, so a negative-edge
            # chain still sees the clock's other half before its own edge
            await RisingEdge(tck)
            for port in falling:
                port.scan_in.value = streams[port.chain_id][cycle]
            await FallingEdge(tck)
        else:
            await RisingEdge(tck)

    if wait_cycle:
        sce.value = 0
        await RisingEdge(tck)
        sce.value = 1

    # unload: the bits come out in shift order, the reverse of position order
    for _ in range(split.shift_cycles):
        if rising:
            await RisingEdge(tck)
            for port in rising:
                samples[port.chain_id].append(int(port.scan_out.value))
        if falling:
            await FallingEdge(tck)
            for port in falling:
                samples[port.chain_id].append(int(port.scan_out.value))

    observed = split.join({
        chain_id: split.place_samples(chain_id, bits)
        for chain_id, bits in samples.items()
    })
    out = packed(observed) & mask
    diff = au ^ out

    if diff_file is not None:
        # a mismatch that is reported as "somewhere in 4000 bits" is a mismatch
        # nobody debugs: say which chain, and how many bits of it
        for chain_id in split.chain_ids:
            chain_diff = [
                (expected_bit ^ (observed_bit & chain_mask_bit))
                for expected_bit, observed_bit, chain_mask_bit in zip(
                    expected[chain_id], observed[chain_id], masks[chain_id],
                    strict=True)
            ]
            print(f"* chain {chain_id}: {sum(chain_diff)} of "
                  f"{split.lengths[chain_id]} bits differ "
                  f"({split.paddings[chain_id]} of padding)",
                  file=diff_file)
        print("&", mask.to01(), file=diff_file)
        print("-", au.to01(), file=diff_file)
        print("+", out.to01(), file=diff_file)
        print("^", diff.to01(), file=diff_file)

    return diff
