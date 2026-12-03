# SPDX-License-Identifier: Apache-2.0
"""The scan architecture: how the scan registers are organised and driven.

Everything downstream of scan insertion needs the same three facts, and they are
*not* interchangeable:

===============  =========================================================
logical id       the ATPG-side identity of a state bit; what a pattern says
instance         the netlist instance name that bit lives in
chain position   where the bit sits on the physical shift path
===============  =========================================================

A synthesis-time ATPG run only knows the first two. Placement, stitching and
`scan_opt` decide the third, and they are free to reorder it without rerunning
ATPG: the patterns stay valid, only their assembly changes. Keeping the three
apart is the whole reason this module exists.

It is also where the shift protocol stops being implicit. The old chain YAML was
a single list read with `lreverse` inside a Tcl script; here the order bits enter
at `scan_in` and leave at `scan_out` is written down (see :meth:`shift_plan`),
padding for chains of different lengths is explicit, and a bank-selected
architecture has to say how the unselected chains are held.

Runs on the standard library alone, so it can be used and tested without the
plugin's environment.
"""

import json
from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional, Sequence, Tuple

SCHEMA_VERSION = 2

#: how the chains are reached from outside
ARCH_TYPES = ("parallel", "bank")
#: how chains from different clocks may be combined
CLOCK_MIXING = ("no_mix", "clock_mix")


class ArchError(ValueError):
    """A scan architecture that cannot be driven as written."""


@dataclass(frozen=True)
class Cell:
    """One scan cell: one bit of state, at one place on one chain."""

    logical_id: str
    instance: str
    position: int
    bits: int = 1

    def positions(self) -> Tuple[int, ...]:
        return tuple(range(self.position, self.position + self.bits))


@dataclass(frozen=True)
class Chain:
    id: int
    clock_domain: str
    shift_clock: str
    capture_clock: str
    edge: str
    scan_in: str
    scan_out: str
    cells: Tuple[Cell, ...] = ()

    @property
    def length(self) -> int:
        return sum(cell.bits for cell in self.cells)

    def positions(self) -> Dict[int, Cell]:
        """``{position: cell}`` for every bit position on this chain."""

        table: Dict[int, Cell] = {}
        for cell in self.cells:
            for position in cell.positions():
                if position in table:
                    raise ArchError(
                        f"chain {self.id}: positions {table[position].position} and "
                        f"{cell.position} both come from {cell.instance!r}, and they "
                        "overlap"
                    )
                table[position] = cell
        return table

    def validate(self):
        if self.edge not in ("rising", "falling"):
            raise ArchError(f"chain {self.id}: edge {self.edge!r} is neither rising "
                            "nor falling")
        for name in ("clock_domain", "shift_clock", "capture_clock", "scan_in",
                     "scan_out"):
            if not getattr(self, name):
                raise ArchError(f"chain {self.id}: {name} is empty, and every chain "
                                "needs one to be driven")
        if not self.cells:
            raise ArchError(f"chain {self.id}: no cells")
        positions = sorted(self.positions())
        if positions != list(range(len(positions))):
            missing = sorted(set(range(max(positions) + 1)) - set(positions))
            raise ArchError(
                f"chain {self.id}: positions are not 0..{len(positions) - 1} "
                f"(missing {missing[:8]}{'...' if len(missing) > 8 else ''}): a shift "
                "path has no gaps")


@dataclass(frozen=True)
class Protocol:
    """How one pattern is applied, independent of how many chains carry it."""

    shift_parallel: bool = True
    capture_cycles: int = 1
    max_shift_cycles: int = 0

    def validate(self, chains: Sequence[Chain]):
        if self.capture_cycles < 1:
            raise ArchError("capture_cycles has to be at least 1")
        longest = max((chain.length for chain in chains), default=0)
        if self.max_shift_cycles and self.max_shift_cycles < longest:
            raise ArchError(
                f"max_shift_cycles is {self.max_shift_cycles} but the longest chain "
                f"is {longest}: the protocol cannot shift a chain it is shorter than")


def _v1_clock(chain, default_domain: str, default_edge: str):
    """The clock domain and edge a chain of the old YAML actually holds.

    The old insts carry ``clk`` and ``edge`` entries, with a leading ``!`` on the
    name meaning the falling edge. They are per instance, so a chain can hold
    more than one domain -- which is exactly what ``clock_mixing: no_mix`` says
    must not happen, and what a multi-chain run has to split rather than discover
    at the tester. A chain that holds one pair is reported with it; a chain that
    holds several is refused, naming what it found.
    """

    def entries(instances):
        for instance in instances:
            if isinstance(instance, dict):
                yield instance.get("clk"), instance.get("edge")

    seen = {}
    for index, (clk, edge) in enumerate(entries(_v1_instances_raw(chain))):
        if clk is None and index:
            # the YAML only writes clk/edge when they change, so the earlier
            # instance's value carries over
            continue
        name = clk or default_domain
        domain = name.lstrip("!")
        falling = name.startswith("!") or (edge not in (None, 0, "0"))
        seen.setdefault((domain, "falling" if falling else "rising"), index)

    if not seen:
        return default_domain, default_edge
    if len(seen) > 1:
        found = ", ".join(f"{domain}/{edge}" for domain, edge in sorted(seen))
        raise ArchError(
            f"chain holds more than one clock domain or edge ({found}): with "
            "clock_mixing: no_mix these have to be split into separate chains, "
            "which is what a multi-chain run does")
    (domain, edge), _ = next(iter(seen.items()))
    return domain, edge


def _v1_instances_raw(chain) -> List:
    """The old YAML's per-instance entries, untouched (so ``clk``/``edge`` survive)."""

    def parts(chain):
        return chain.get("partitions", ()) if isinstance(chain, dict) else chain.partitions

    def lists(partition):
        return partition.get("scan_lists", ()) if isinstance(partition, dict) \
            else partition.scan_lists

    def insts(scan_list):
        return scan_list.get("insts", ()) if isinstance(scan_list, dict) \
            else scan_list.insts

    return [instance for partition in parts(chain)
            for scan_list in lists(partition)
            for instance in insts(scan_list)]


def _v1_instances(chain) -> List[Tuple[str, int]]:
    """``[(instance name, bits)]`` from one chain of the old YAML.

    Accepts both the marshmallow objects `chain.py` produces inside the flow and
    the plain dictionaries `yaml.safe_load` produces outside it. The manifest has
    to be producible in a host-side test run too, where marshmallow is not
    installed, and a reader that insists on one of the two shapes would make the
    old file readable only from inside the flow that wrote it.
    """

    def parts(chain):
        if isinstance(chain, dict):
            return chain.get("partitions", ())
        return chain.partitions

    def lists(partition):
        if isinstance(partition, dict):
            return partition.get("scan_lists", ())
        return partition.scan_lists

    def insts(scan_list):
        if isinstance(scan_list, dict):
            return scan_list.get("insts", ())
        return scan_list.insts

    instances = []
    for partition in parts(chain):
        for scan_list in lists(partition):
            for instance in insts(scan_list):
                if isinstance(instance, dict):
                    instances.append((instance["name"], instance.get("bits", 1)))
                elif isinstance(instance, str):
                    instances.append((instance, 1))
                else:
                    instances.append((instance.name, instance.bits))
    return instances


def shift_order(length: int) -> Tuple[int, ...]:
    """The positions a chain passes through, in the order the bits arrive.

    ``scan_in -> position 0 -> ... -> position n-1 -> scan_out`` means the bit
    presented *first* at ``scan_in`` ends up at the highest position, and the bit
    that appears *first* at ``scan_out`` was the one at the highest position too.
    Both orders are therefore the reverse of the position order -- the one thing
    about a scan chain that is silently wrong when it is wrong, because a reversed
    pattern still shifts, still captures and still compares.
    """

    return tuple(range(length - 1, -1, -1))


@dataclass(frozen=True)
class ChainShift:
    """One chain's part of one pattern: what goes in, what comes out, when."""

    chain_id: int
    length: int
    input_order: Tuple[int, ...]
    output_order: Tuple[int, ...]
    padding: int
    valid: Tuple[int, ...]

    @property
    def shift_cycles(self) -> int:
        return self.length + self.padding


@dataclass(frozen=True)
class ShiftPlan:
    """The whole pattern's shift schedule, chains side by side."""

    shift_cycles: int
    chains: Tuple[ChainShift, ...]
    bank: bool = False

    def by_id(self) -> Dict[int, ChainShift]:
        return {chain.chain_id: chain for chain in self.chains}


@dataclass(frozen=True)
class Architecture:
    architecture: str = "parallel"
    scan_enable: str = "scan_enable"
    test_mode: str = "test_mode"
    clock_mixing: str = "no_mix"
    chains: Tuple[Chain, ...] = ()
    protocol: Protocol = field(default_factory=Protocol)
    schema_version: int = SCHEMA_VERSION

    # -- construction ------------------------------------------------------
    @classmethod
    def from_v1(cls, raw: Sequence, *, clock_domain: str = "sys",
                shift_clock: str = "scan_clk", capture_clock: str = "sys_clk",
                edge: str = "rising", names: Optional[Sequence[str]] = None
                ) -> "Architecture":
        """The old chain YAML, as an architecture.

        The old format is a list of chains, each a list of partitions of scan
        lists of instances, and it only ever produced one partition with one scan
        list (``chain.tcl`` pins ``-max_chains 1``). Nothing in it is a chain
        position order that anyone wrote down -- the position is the file order --
        so the manifest records that order explicitly and gives every cell the
        same logical id it had, since ATPG has no other identity to offer.
        """

        chains: List[Chain] = []
        for chain_index, chain in enumerate(raw):
            cells: List[Cell] = []
            position = 0
            for name, bits in _v1_instances(chain):
                cells.append(Cell(logical_id=name, instance=name,
                                  position=position, bits=bits))
                position += bits
            chain_clock, chain_edge = _v1_clock(chain, clock_domain, edge)
            chains.append(Chain(
                id=chain_index,
                clock_domain=chain_clock,
                shift_clock=shift_clock,
                capture_clock=capture_clock,
                edge=chain_edge,
                scan_in=(names[chain_index] if names
                         else (f"scan_in_{chain_index}" if len(raw) > 1 else "scan_in")),
                scan_out=(f"scan_out_{chain_index}" if len(raw) > 1 else "scan_out"),
                cells=tuple(cells),
            ))
        architecture = cls(chains=tuple(chains))
        architecture.validate()
        return architecture

    # -- validation --------------------------------------------------------
    def validate(self):
        if self.schema_version != SCHEMA_VERSION:
            raise ArchError(f"schema_version is {self.schema_version}, this reader "
                            f"speaks {SCHEMA_VERSION}")
        if self.architecture not in ARCH_TYPES:
            raise ArchError(f"architecture {self.architecture!r} is not one of "
                            f"{ARCH_TYPES}")
        if self.clock_mixing not in CLOCK_MIXING:
            raise ArchError(f"clock_mixing {self.clock_mixing!r} is not one of "
                            f"{CLOCK_MIXING}")
        if not self.chains:
            raise ArchError("the architecture has no chains")
        seen_ids = set()
        for chain in self.chains:
            if chain.id in seen_ids:
                raise ArchError(f"two chains share id {chain.id}")
            seen_ids.add(chain.id)
            chain.validate()
        for attribute in ("scan_in", "scan_out"):
            names = [getattr(chain, attribute) for chain in self.chains]
            if len(set(names)) != len(names):
                raise ArchError(f"two chains share a {attribute} pin: {names}")
        if self.clock_mixing == "no_mix":
            groups: Dict[Tuple[str, str], List[int]] = {}
            for chain in self.chains:
                groups.setdefault((chain.clock_domain, chain.edge), []).append(chain.id)
            # one chain per group is the only thing `no_mix` promises; a chain
            # that spans domains is a stitching decision, and the two are combined
            # here only when the architecture says so
        self.protocol.validate(self.chains)

    # -- the shift schedule ------------------------------------------------
    def shift_plan(self) -> ShiftPlan:
        """Who shifts what, in which order, and how the short chains pad.

        The chain is ``scan_in -> position 0 -> ... -> position n-1 -> scan_out``,
        so the bit presented *first* at ``scan_in`` ends up at the highest
        position and the bit that appears *first* at ``scan_out`` is the one that
        was at the highest position too. Both orders are therefore the reverse of
        the position order. That used to be an `lreverse` inside a Tcl script;
        it is written down here, and a test asserts it, because getting it
        backwards produces patterns that look plausible and test nothing.
        """

        longest = max(chain.length for chain in self.chains)
        shifts = []
        for chain in self.chains:
            length = chain.length
            order = shift_order(length)
            shifts.append(ChainShift(
                chain_id=chain.id,
                length=length,
                input_order=order,
                output_order=order,
                # shorter chains load first and shift their padding out first, so
                # every chain starts and finishes on the same edge
                padding=longest - length,
                valid=order,
            ))
        return ShiftPlan(shift_cycles=longest, chains=tuple(shifts),
                         bank=self.architecture == "bank")

    def chain(self, chain_id: int) -> Chain:
        for chain in self.chains:
            if chain.id == chain_id:
                return chain
        raise ArchError(f"there is no chain {chain_id} in this architecture")

    # -- serialisation -----------------------------------------------------
    def to_dict(self) -> dict:
        return {
            "schema_version": SCHEMA_VERSION,
            "architecture": self.architecture,
            "scan_enable": self.scan_enable,
            "test_mode": self.test_mode,
            "clock_mixing": self.clock_mixing,
            "chains": [
                {
                    "id": chain.id,
                    "clock_domain": chain.clock_domain,
                    "shift_clock": chain.shift_clock,
                    "capture_clock": chain.capture_clock,
                    "edge": chain.edge,
                    "scan_in": chain.scan_in,
                    "scan_out": chain.scan_out,
                    "length": chain.length,
                    "cells": [
                        {"logical_id": cell.logical_id, "instance": cell.instance,
                         "position": cell.position, "bits": cell.bits}
                        for cell in chain.cells
                    ],
                }
                for chain in self.chains
            ],
            "protocol": {
                "shift_parallel": self.protocol.shift_parallel,
                "capture_cycles": self.protocol.capture_cycles,
                "max_shift_cycles": self.protocol.max_shift_cycles,
            },
        }

    @classmethod
    def from_dict(cls, raw: dict) -> "Architecture":
        chains = tuple(
            Chain(
                id=chain["id"],
                clock_domain=chain["clock_domain"],
                shift_clock=chain["shift_clock"],
                capture_clock=chain["capture_clock"],
                edge=chain["edge"],
                scan_in=chain["scan_in"],
                scan_out=chain["scan_out"],
                cells=tuple(
                    Cell(logical_id=cell["logical_id"], instance=cell["instance"],
                         position=cell["position"], bits=cell.get("bits", 1))
                    for cell in chain.get("cells", ())
                ),
            )
            for chain in raw["chains"]
        )
        protocol = Protocol(**raw.get("protocol", {}))
        architecture = cls(
            architecture=raw.get("architecture", "parallel"),
            scan_enable=raw.get("scan_enable", "scan_enable"),
            test_mode=raw.get("test_mode", "test_mode"),
            clock_mixing=raw.get("clock_mixing", "no_mix"),
            chains=chains,
            protocol=protocol,
            schema_version=raw.get("schema_version", SCHEMA_VERSION),
        )
        architecture.validate()
        return architecture

    def save(self, path):
        with open(path, "w", encoding="utf8") as handle:
            json.dump(self.to_dict(), handle, indent=2, sort_keys=True)
            handle.write("\n")

    @classmethod
    def load(cls, path) -> "Architecture":
        with open(path, encoding="utf8") as handle:
            return cls.from_dict(json.load(handle))

    # -- what the SoC has to reserve --------------------------------------
    def budget(self) -> dict:
        """The hardware the SoC has to provide, without knowing the final chains.

        LiteX builds the RTL before placement decides how many chains there are,
        so the SoC cannot depend on the finished manifest. What it *can* reserve
        is this: the pins, the clocks and the upper bound. If stitching later
        needs more chains than this says, that is an error to report rather than
        a test interface to invent.
        """

        domains = sorted({chain.clock_domain for chain in self.chains})
        return {
            "chains": len(self.chains),
            "scan_in_pins": len(self.chains),
            "scan_out_pins": len(self.chains),
            "clock_domains": domains,
            "shift_clocks": sorted({chain.shift_clock for chain in self.chains}),
            "longest_chain": max(chain.length for chain in self.chains),
            "cells": sum(chain.length for chain in self.chains),
            "bank_selected": self.architecture == "bank",
        }


class PatternLayout:
    """Where one pattern's bits go, once there is more than one chain.

    The assembler needs exactly three things from the architecture -- how wide
    each chain is, which (chain, position) a netlist name belongs to, and how a
    per-chain vector is packed into one file -- and none of them need bitarray,
    yosys or the flow. Keeping them here means the packing can be tested on the
    host, where the flow's own environment is not available, and the assembler
    keeps only the part that really needs the cut netlist.
    """

    def __init__(self, architecture: Architecture):
        architecture.validate()
        self.architecture = architecture
        self.chain_ids = [chain.id for chain in architecture.chains]
        self.lengths = {chain.id: chain.length for chain in architecture.chains}
        self.width = sum(self.lengths.values())
        self.locations: Dict[str, Tuple[int, int]] = {}
        for chain in architecture.chains:
            for cell in chain.cells:
                if cell.instance in self.locations:
                    raise ArchError(
                        f"{cell.instance!r} is on chain "
                        f"{self.locations[cell.instance][0]} and on chain "
                        f"{chain.id}: an instance sits on one chain, so the "
                        "architecture lists it twice")
                self.locations[cell.instance] = (chain.id, cell.position)
                if cell.bits > 1:
                    for offset in range(cell.bits):
                        self.locations[f"{cell.instance}[{offset}]"] = (
                            chain.id, cell.position + offset)

    def empty(self) -> Dict[int, List[int]]:
        return {chain_id: [0] * self.lengths[chain_id] for chain_id in self.chain_ids}

    def place(self, vector: Dict[int, List[int]], name: str, value: int):
        """Put one bit where the netlist name says it belongs."""

        if name not in self.locations:
            raise ArchError(f"{name!r} has no place in the scan architecture")
        chain_id, position = self.locations[name]
        vector[chain_id][position] = value

    def packed(self, vector: Dict[int, List[int]]) -> List[int]:
        """The chains one after another, which is the order the executor reads."""

        out: List[int] = []
        for chain_id in self.chain_ids:
            expected = self.lengths[chain_id]
            if len(vector[chain_id]) != expected:
                raise ArchError(
                    f"chain {chain_id} is {expected} bits and the vector is "
                    f"{len(vector[chain_id])}: they are from different runs")
            out.extend(vector[chain_id])
        return out

    def unpacked(self, bits: Sequence[int]) -> Dict[int, List[int]]:
        """The inverse of :meth:`packed`, which is what a reader has to do."""

        if len(bits) != self.width:
            raise ArchError(f"a pattern is {self.width} bits, got {len(bits)}")
        vectors, offset = {}, 0
        for chain_id in self.chain_ids:
            length = self.lengths[chain_id]
            vectors[chain_id] = list(bits[offset:offset + length])
            offset += length
        return vectors


def pin_name(pattern: str, chain_id: int) -> str:
    """The netlist pin for one chain, from a step's pin pattern.

    ``DFT_SCAN_IN_PATTERN`` and its neighbours may carry one pair of braces, filled
    with the chain number; a single-chain run usually has none, and then the one
    chain is the pin. Formatting is not `str.format` on a name that happens to
    contain braces, which is why this is a function and not an f-string in three
    places.
    """

    return pattern.format(chain_id) if "{}" in pattern else pattern


@dataclass(frozen=True)
class PatternSplit:
    """One packed pattern, cut into chains, and the executor's two directions.

    The assembler writes the chains one after another with their bits in
    *position* order (:meth:`PatternLayout.packed`). An executor holds one vector
    per chain, shifts it in, and receives it *out* of the chain in shift order,
    which is reversed. Both directions are written down here, so the assembler,
    the cocotb executor and the tests cannot disagree about which end of the chain
    bit 0 of a file is -- and so what a reader needs can be reconstructed from a
    pattern contract alone, without the cells.

    This is the contract-shaped view of the architecture: it needs nothing but the
    per-chain ``id``, ``length`` and ``padding``, which is exactly what a consumer
    that only has the pattern files is allowed to see.
    """

    chain_ids: Tuple[int, ...]
    lengths: Dict[int, int]
    paddings: Dict[int, int]
    shift_cycles: int

    @classmethod
    def from_manifest(cls, raw: dict, *, pattern_width: Optional[int] = None
                      ) -> "PatternSplit":
        """The ``scan_architecture`` block of a pattern contract."""

        try:
            chains = raw["chains"]
        except (KeyError, TypeError):
            raise ArchError(
                "the scan architecture block has no chains: a pattern assembled "
                "for one chain cannot be unpacked for another") from None
        chain_ids, lengths, paddings = [], {}, {}
        for chain in chains:
            chain_id = chain["id"]
            if chain_id in lengths:
                raise ArchError(f"two chains share id {chain_id}")
            chain_ids.append(chain_id)
            lengths[chain_id] = int(chain["length"])
            paddings[chain_id] = int(chain.get("padding", 0))
        if not chain_ids:
            raise ArchError("the scan architecture block lists no chains")
        shift_cycles = max(lengths.values())
        split = cls(tuple(chain_ids), lengths, paddings, shift_cycles)
        split.validate(pattern_width)
        return split

    @classmethod
    def from_architecture(cls, architecture: "Architecture") -> "PatternSplit":
        plan = architecture.shift_plan()
        return cls(
            chain_ids=tuple(chain.id for chain in architecture.chains),
            lengths={chain.id: chain.length for chain in architecture.chains},
            paddings={shift.chain_id: shift.padding for shift in plan.chains},
            shift_cycles=plan.shift_cycles,
        )

    # -- the invariants a packed pattern depends on ------------------------
    @property
    def width(self) -> int:
        return sum(self.lengths[chain_id] for chain_id in self.chain_ids)

    def validate(self, pattern_width: Optional[int] = None):
        for chain_id in self.chain_ids:
            length = self.lengths[chain_id]
            padding = self.paddings[chain_id]
            if length <= 0:
                raise ArchError(f"chain {chain_id} is {length} bits long")
            if padding < 0:
                raise ArchError(f"chain {chain_id} pads by {padding} bits")
            if length + padding != self.shift_cycles:
                raise ArchError(
                    f"chain {chain_id} is {length} bits with {padding} of padding, "
                    f"which shifts in {length + padding} cycles while the plan shifts "
                    f"{self.shift_cycles}: the chain and the plan are from different "
                    "runs")
        if pattern_width is not None and pattern_width != self.width:
            raise ArchError(
                f"a pattern is {pattern_width} bits and the chains hold "
                f"{self.width}: the pattern and the architecture are from different "
                "runs")

    # -- packed <-> per-chain ---------------------------------------------
    def split(self, bits: Sequence[int]) -> Dict[int, List[int]]:
        """``{chain id: bits in position order}`` for one packed pattern."""

        if len(bits) != self.width:
            raise ArchError(
                f"a pattern is {self.width} bits, got {len(bits)}: the pattern and "
                "the chains are from different runs")
        vectors, offset = {}, 0
        for chain_id in self.chain_ids:
            length = self.lengths[chain_id]
            vectors[chain_id] = list(bits[offset:offset + length])
            offset += length
        return vectors

    def join(self, vectors: Dict[int, Sequence[int]]) -> List[int]:
        """The inverse: one packed pattern, chains one after another."""

        out: List[int] = []
        for chain_id in self.chain_ids:
            vector = vectors[chain_id]
            if len(vector) != self.lengths[chain_id]:
                raise ArchError(
                    f"chain {chain_id} is {self.lengths[chain_id]} bits and the "
                    f"vector is {len(vector)}: they are from different runs")
            out.extend(vector)
        return out

    def load_stream(self, chain_id: int, bits: Sequence[int]) -> List[int]:
        """What to present at ``scan_in``, cycle by cycle.

        Two things happen here, and neither is optional:

        * the bits go out in the reverse of the order the file packs them, because
          the bit for position 0 is the one nearest ``scan_in`` and therefore the
          one that has to arrive last;
        * a shorter chain pads *first*, so that every chain starts and finishes on
          the same edge.
        """

        length = self.lengths[chain_id]
        if len(bits) != length:
            raise ArchError(f"chain {chain_id} takes {length} bits, got {len(bits)}")
        return [0] * self.paddings[chain_id] + [bits[position]
                                              for position in shift_order(length)]

    def place_samples(self, chain_id: int, samples: Sequence[int]) -> List[int]:
        """Bits *out* of a chain, put back into position order.

        ``samples[k]`` left the chain at shift ``k``, having been at position
        ``shift_order(length)[k]`` -- the reverse of the order the file packs them
        in. A padded chain is sampled for ``shift_cycles`` shift steps, of which
        only the first ``length`` carry state: the rest are the padding going out
        the far end, so they are not part of the answer.
        """

        length = self.lengths[chain_id]
        if len(samples) < length:
            raise ArchError(
                f"chain {chain_id} is {length} bits and {len(samples)} were "
                "sampled: the unload was cut short")
        samples = samples[:length]
        order = shift_order(length)
        out = [0] * len(samples)
        for index, position in enumerate(order):
            out[position] = samples[index]
        return out

    def to_dict(self) -> dict:
        """The block as it appears in a pattern contract."""

        return {
            "chains": [
                {"id": chain_id, "length": self.lengths[chain_id],
                 "padding": self.paddings[chain_id]}
                for chain_id in self.chain_ids
            ],
            "packed_order": list(self.chain_ids),
            "shift_cycles": self.shift_cycles,
            "pattern_width": self.width,
        }


class ScanExecutor:
    """A model of the shift protocol, so its rules can be tested without RTL.

    This is not a simulator of the design: it is the state machine the test
    controller has to implement, written down where it can be checked. It exists
    because the properties that go wrong quietly are not electrical ones -- they
    are "did the short chain pad", "did an unselected bank move anyway", "did the
    unload order match the load order". Those are answerable here, quickly and
    exactly, before a single VCD is looked at.
    """

    def __init__(self, architecture: Architecture):
        self.architecture = architecture
        architecture.validate()
        self.plan = architecture.shift_plan()
        self.contents: Dict[int, List[int]] = {
            chain.id: [0] * chain.length for chain in architecture.chains}
        self.selected: List[int] = [chain.id for chain in architecture.chains]
        self.test_mode = False
        self.captures = 0

    # -- test mode and bank selection --------------------------------------
    def enter_test_mode(self):
        self.test_mode = True

    def exit_test_mode(self):
        self.test_mode = False

    def select(self, chain_ids: Sequence[int]):
        if not self.plan.bank and set(chain_ids) != {c.id for c in
                                                    self.architecture.chains}:
            raise ArchError(
                "this architecture is parallel: every chain shifts together, so a "
                "subset of chains cannot be selected")
        for chain_id in chain_ids:
            self.architecture.chain(chain_id)
        self.selected = list(chain_ids)

    # -- the protocol ------------------------------------------------------
    def load(self, chain_id: int, stream: Sequence[int]) -> List[int]:
        """Shift one pattern into a chain and return the bits that fell out.

        ``stream`` is the state as it is presented at ``scan_in``, i.e. the last
        ``length`` cycles of the shift, in the order they arrive -- not the order
        the file packs them in, which is the reverse of it because position 0 is
        the cell nearest ``scan_in``. ``PatternSplit.load_stream`` produces the
        whole stream: this model prepends the padding itself.

        Only selected chains shift; the others keep their state, which is what
        makes a bank-selected architecture safe to drive one bank at a time.
        """

        if not self.test_mode:
            raise ArchError("shift without test_mode: the chain is not in test mode")
        if chain_id not in self.selected:
            raise ArchError(f"chain {chain_id} is not selected, so it must not shift")
        shift = self.plan.by_id()[chain_id]
        chain = self.architecture.chain(chain_id)
        if len(stream) != chain.length:
            raise ArchError(
                f"chain {chain_id} takes {chain.length} bits, got {len(stream)}: the "
                "pattern and the chain are from different runs")
        stream = [0] * shift.padding + list(stream)
        out = []
        for value in stream:
            # shift_in -> position 0 -> ... -> position n-1 -> shift_out
            out.append(self.contents[chain_id][-1])
            self.contents[chain_id] = [value] + self.contents[chain_id][:-1]
        return out

    def unload(self, chain_id: int) -> List[int]:
        """The chain's content, in the order it appears at ``scan_out``."""

        chain = self.architecture.chain(chain_id)
        order = self.plan.by_id()[chain_id].output_order
        return [self.contents[chain_id][position] for position in order]

    def capture(self, values: Dict[int, Sequence[int]]):
        """Capture one cycle's worth of state into the selected chains."""

        if not self.test_mode:
            raise ArchError("capture without test_mode")
        for chain_id, content in values.items():
            if chain_id not in self.selected:
                raise ArchError(f"chain {chain_id} is not selected, so it must not "
                                "capture: an unselected bank captures nothing")
            chain = self.architecture.chain(chain_id)
            if len(content) != chain.length:
                raise ArchError(f"chain {chain_id} captures {chain.length} bits, got "
                                f"{len(content)}")
            self.contents[chain_id] = list(content)
        self.captures += 1
