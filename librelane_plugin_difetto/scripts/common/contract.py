# SPDX-License-Identifier: Apache-2.0
"""The binding between a pattern file and the run that produced it.

``assemble.py`` rewrites the ATPG patterns -- which are in the cutaway
netlist's port order -- into chain order. Everything in that rewrite is
positional: a bit means what it means because of its index in the chain
architecture and because of a ``zip()`` over a list of names. Nothing inside the
resulting file says which netlist, which architecture or which bit order it came
from, so a stale file, a file from another branch of the flow, or a file that
lost its last few patterns reads exactly like a good one -- and the comparison in
``run_tvs.py`` then quietly tests fewer patterns than ATPG generated, which is a
pass that means nothing.

This module is the sidecar that closes that hole: a JSON file written next to
the patterns, holding the digests of every artifact the patterns were derived
from and every artifact they were written to, plus the widths, the chain
geometry and the count. ``run_tvs.py`` checks it before it touches the DUT.

Schema 2 is the multi-chain shape: a pattern is no longer one chain's worth of
bits but the chains side by side, and each chain has its own length and padding.
The padding is recorded rather than recomputed because it is what turns a chain
length into a shift schedule, and a reader that guessed it would shift two chains
of different lengths by the same number of cycles and compare bits that never met
each other.

It is deliberately import-free (standard library only) so it can be imported
and unit-tested without the plugin's nix environment -- the checks below are
the kind that have to be tested directly, because the failure mode they
prevent is silence.
"""

import hashlib
import json
from pathlib import Path

#: Bumped when the meaning of a field changes. A contract from an older schema
#: is refused rather than guessed at.
SCHEMA_VERSION = 2

#: The fault model the patterns were generated for. Reported, not verified:
#: `quaigh atpg` only does stuck-at today, and this field exists so a contract
#: from a transition-fault run can never be mistaken for a stuck-at one.
FAULT_MODEL = "stuck-at"

#: What a pattern string's position means: position 0 is the first name in the
#: cutaway's port order, which is that port's MSB (``nl2bench --msb-first``).
BIT_ORDER = "msb-first"

#: How the chains are reached from outside. Recorded because a bank-selected
#: architecture is driven one bank at a time, and an executor that shifted every
#: chain at once would report a failure that is really a protocol mismatch.
ARCHITECTURES = ("parallel", "bank")

_CHUNK = 1 << 20


class ContractError(RuntimeError):
    """An artifact does not match the contract, or the contract is unusable."""


def digest_file(path):
    """The SHA-256 of a file, read in chunks so a large netlist is fine."""

    path = Path(path)
    try:
        handle = open(path, "rb")
    except FileNotFoundError:
        raise ContractError(f"missing artifact: {path}") from None
    with handle:
        digest = hashlib.sha256()
        for chunk in iter(lambda: handle.read(_CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _artifact(path):
    path = Path(path)
    return {"name": path.name, "sha256": digest_file(path)}


_REQUIRED = (
    "schema_version",
    "design",
    "fault_model",
    "bit_order",
    "architecture",
    "pattern_count",
    "pattern_width",
    "input_width",
    "output_width",
    "shift_cycles",
    "chains",
    "inputs",
    "outputs",
)

_CHAIN_REQUIRED = ("id", "length", "padding", "scan_in", "scan_out")


def _chain_geometry(chains):
    """Normalise and check the chain list, returning ``(chains, width, cycles)``."""

    if not chains:
        raise ContractError("a pattern contract needs at least one chain")
    normalised = []
    seen = set()
    for chain in chains:
        missing = [key for key in _CHAIN_REQUIRED if key not in chain]
        if missing:
            raise ContractError(
                f"chain {chain.get('id')!r} is missing {', '.join(missing)}")
        chain_id = chain["id"]
        if chain_id in seen:
            raise ContractError(f"two chains share id {chain_id}")
        seen.add(chain_id)
        length, padding = chain["length"], chain["padding"]
        for name, value in (("length", length), ("padding", padding)):
            if not isinstance(value, int) or isinstance(value, bool):
                raise ContractError(f"chain {chain_id} has a non-integer {name}: "
                                    f"{value!r}")
        if length <= 0:
            raise ContractError(f"chain {chain_id} is {length} bits long")
        if padding < 0:
            raise ContractError(f"chain {chain_id} pads by {padding} bits")
        edge = chain.get("edge", "rising")
        if edge not in ("rising", "falling"):
            raise ContractError(f"chain {chain_id} shifts on {edge!r}, which is not "
                                "an edge")
        # recorded, not derived: the executor has to pick an edge per chain, and a
        # negative-edge chain driven on the rising one returns the wrong state
        # without failing
        normalised.append({**{key: chain[key] for key in _CHAIN_REQUIRED},
                           "edge": edge})
    width = sum(chain["length"] for chain in normalised)
    cycles = max(chain["length"] for chain in normalised)
    for chain in normalised:
        # padding is what makes every chain finish on the same edge; computed by
        # the plan, recorded here, and refused if it belongs to a different plan
        if chain["length"] + chain["padding"] != cycles:
            raise ContractError(
                f"chain {chain['id']} is {chain['length']} bits with "
                f"{chain['padding']} of padding, which shifts in "
                f"{chain['length'] + chain['padding']} cycles while the longest "
                f"chain needs {cycles}: the padding is from another run")
    return normalised, width, cycles


def build(
    *,
    design,
    chains,
    pattern_count,
    input_width,
    output_width,
    inputs,
    outputs,
    architecture="parallel",
):
    """Assemble a contract.

    ``chains`` is the per-chain geometry in packed order; ``inputs`` and
    ``outputs`` are ``{role: path}``. Every file is digested here, so a caller
    cannot record a digest it did not compute.
    """

    chains, pattern_width, shift_cycles = _chain_geometry(chains)
    geometry = {
        "scan_architecture": {
            "type": architecture,
            "chains": chains,
            "packed_order": [chain["id"] for chain in chains],
            "shift_cycles": shift_cycles,
            "pattern_width": pattern_width,
        }
    }
    contract = {
        "schema_version": SCHEMA_VERSION,
        "design": design,
        "fault_model": FAULT_MODEL,
        "bit_order": BIT_ORDER,
        "architecture": architecture,
        "pattern_count": pattern_count,
        "pattern_width": pattern_width,
        "input_width": input_width,
        "output_width": output_width,
        "shift_cycles": shift_cycles,
        "chains": chains,
        "inputs": {role: _artifact(path) for role, path in inputs.items()},
        "outputs": {role: _artifact(path) for role, path in outputs.items()},
        **geometry,
    }
    return contract


def save(path, contract):
    """Write the contract, refusing to write one this module would reject."""

    check_shape(contract)
    with open(path, "w", encoding="utf8") as f:
        json.dump(contract, f, indent=2, sort_keys=True)
        f.write("\n")


def load(path):
    """Read a contract and refuse anything this module did not write."""

    try:
        with open(path, encoding="utf8") as f:
            contract = json.load(f)
    except FileNotFoundError:
        raise ContractError(
            f"no pattern contract at {path}: the patterns were not assembled by "
            "a step that writes one, so nothing binds them to a netlist"
        ) from None
    except json.JSONDecodeError as error:
        raise ContractError(f"pattern contract {path} is not JSON: {error}") from None
    check_shape(contract)
    return contract


def check_shape(contract):
    """Every field a consumer relies on is present and self-consistent."""

    missing = [key for key in _REQUIRED if key not in contract]
    if missing:
        raise ContractError(f"pattern contract is missing {', '.join(missing)}")
    if contract["schema_version"] != SCHEMA_VERSION:
        raise ContractError(
            f"pattern contract schema {contract['schema_version']} is not "
            f"{SCHEMA_VERSION}: regenerate the patterns rather than guess"
        )
    if contract["fault_model"] != FAULT_MODEL:
        raise ContractError(
            f"patterns are for {contract['fault_model']} faults, this flow "
            f"reports {FAULT_MODEL}"
        )
    if contract["bit_order"] != BIT_ORDER:
        raise ContractError(
            f"pattern bit order {contract['bit_order']} is not {BIT_ORDER}"
        )
    if contract["architecture"] not in ARCHITECTURES:
        raise ContractError(
            f"scan architecture {contract['architecture']!r} is not one of "
            f"{ARCHITECTURES}"
        )
    chains, width, cycles = _chain_geometry(contract["chains"])
    if contract["pattern_width"] != width:
        raise ContractError(
            f"pattern_width is {contract['pattern_width']} but the chains hold "
            f"{width}: the width and the chains are from different runs"
        )
    if contract["shift_cycles"] != cycles:
        raise ContractError(
            f"shift_cycles is {contract['shift_cycles']} but the longest chain is "
            f"{cycles}: the shift plan and the chains are from different runs"
        )
    recorded = contract.get("scan_architecture")
    if recorded is not None:
        # the geometry is written twice: once for a reader that only wants widths,
        # once in the block an executor reconstructs its plan from. Two copies that
        # can drift are worse than one, so they are compared here
        if recorded.get("packed_order") != [chain["id"] for chain in chains]:
            raise ContractError(
                "the scan architecture block packs the chains in a different order "
                "than the contract lists them"
            )
        blocks = [{"id": chain["id"], "length": chain["length"],
                   "padding": chain["padding"]}
                  for chain in recorded.get("chains", ())]
        wanted = [{"id": chain["id"], "length": chain["length"],
                   "padding": chain["padding"]} for chain in chains]
        if blocks != wanted:
            raise ContractError(
                f"the scan architecture block describes {blocks} and the contract "
                f"records {wanted}: the two halves of the contract disagree"
            )
    for key in ("pattern_count", "input_width", "output_width"):
        if not isinstance(contract[key], int) or contract[key] <= 0:
            raise ContractError(f"pattern contract has a bad {key}: {contract[key]!r}")


def chains_by_id(contract):
    """``{chain id: geometry}``, in packed order."""

    return {chain["id"]: chain for chain in contract["chains"]}


def check_files(contract, paths, *, groups=("inputs", "outputs")):
    """The files on disk are the ones the contract was written against.

    ``paths`` is ``{"inputs"/"outputs": {role: path}}``. Within ``groups``, a
    role the contract records but the caller does not have is a mismatch, not a
    skip -- a consumer that can only see some of the artifacts has to say so
    with ``groups``, so what was *not* checked is visible in the call.
    """

    for group in groups:
        recorded = contract[group]
        for role in sorted(recorded):
            if role not in paths.get(group, {}):
                raise ContractError(
                    f"pattern contract records {group}/{role} "
                    f"({recorded[role]['name']}) but it was not provided"
                )
            actual = digest_file(paths[group][role])
            if actual != recorded[role]["sha256"]:
                raise ContractError(
                    f"{group}/{role} {recorded[role]['name']} has changed since the "
                    f"patterns were assembled (expected {recorded[role]['sha256']}, "
                    f"found {actual})"
                )


def check_patterns(contract, patterns, *, width_key, what):
    """Walk a pattern stream, checking every width against the contract.

    Returns the number of patterns seen. Raises on the first pattern whose
    width differs, because a shifted column silently renames every bit after
    it -- an error that otherwise only shows up as mysterious mismatches.
    """

    width = contract[width_key]
    count = 0
    for index, pattern in enumerate(patterns, start=1):
        if len(pattern) != width:
            raise ContractError(
                f"{what} pattern {index} has {len(pattern)} bits, the contract "
                f"says {width}: the pattern and the chain are from different runs"
            )
        count += 1
    return count


def check_counts(contract, *, patterns, golden):
    """The pattern stream, the golden stream and the contract agree."""

    if patterns != golden:
        raise ContractError(
            f"{patterns} test vectors but {golden} golden outputs: comparing them "
            "would stop at the shorter one and report a pass"
        )
    if patterns != contract["pattern_count"]:
        raise ContractError(
            f"{patterns} patterns, the contract recorded {contract['pattern_count']}: "
            "the pattern file was truncated or replaced"
        )


def check_batch(contract, *, batch_from, batch_to):
    """A requested batch range exists in this pattern set."""

    if batch_from < 0:
        raise ContractError(f"batch from {batch_from} is negative")
    if batch_from >= contract["pattern_count"]:
        raise ContractError(
            f"batch from {batch_from} but there are only "
            f"{contract['pattern_count']} patterns"
        )
    if batch_to != -1 and batch_to < batch_from:
        raise ContractError(f"batch {batch_from}..{batch_to} is empty")
    if batch_to != -1 and batch_to >= contract["pattern_count"]:
        raise ContractError(
            f"batch to {batch_to} but there are only {contract['pattern_count']} patterns"
        )
