# SPDX-License-Identifier: Apache-2.0
"""The binding between a pattern file and the run that produced it.

``assemble.py`` rewrites the ATPG patterns -- which are in the cutaway
netlist's port order -- into chain order. Everything in that rewrite is
positional: a bit means what it means because of its index in
``chain.partitions[0].scan_lists[0].insts`` and because of a ``zip()`` over a
list of names. Nothing inside the resulting file says which netlist, which
chain YAML or which bit order it came from, so a stale file, a file from
another branch of the flow, or a file that lost its last few patterns reads
exactly like a good one -- and the comparison in ``run_tvs.py`` then quietly
tests fewer patterns than ATPG generated, which is a pass that means nothing.

This module is the sidecar that closes that hole: a JSON file written next to
the patterns, holding the digests of every artifact the patterns were derived
from and every artifact they were written to, plus the widths and the count.
``run_tvs.py`` checks it before it touches the DUT.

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
SCHEMA_VERSION = 1

#: The fault model the patterns were generated for. Reported, not verified:
#: `quaigh atpg` only does stuck-at today, and this field exists so a contract
#: from a transition-fault run can never be mistaken for a stuck-at one.
FAULT_MODEL = "stuck-at"

#: What a pattern string's position means: position 0 is the first name in the
#: cutaway's port order, which is that port's MSB (``nl2bench --msb-first``).
BIT_ORDER = "msb-first"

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
    "pattern_count",
    "input_width",
    "output_width",
    "chain_name",
    "chain_length",
    "inputs",
    "outputs",
)


def build(
    *,
    design,
    chain_name,
    chain_length,
    pattern_count,
    input_width,
    output_width,
    inputs,
    outputs,
):
    """Assemble a contract.

    ``inputs`` and ``outputs`` are ``{role: path}``; every file is digested
    here, so a caller cannot record a digest it did not compute.
    """

    return {
        "schema_version": SCHEMA_VERSION,
        "design": design,
        "fault_model": FAULT_MODEL,
        "bit_order": BIT_ORDER,
        "pattern_count": pattern_count,
        "input_width": input_width,
        "output_width": output_width,
        "chain_name": chain_name,
        "chain_length": chain_length,
        "inputs": {role: _artifact(path) for role, path in inputs.items()},
        "outputs": {role: _artifact(path) for role, path in outputs.items()},
    }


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
    for key in ("pattern_count", "input_width", "output_width", "chain_length"):
        if not isinstance(contract[key], int) or contract[key] <= 0:
            raise ContractError(f"pattern contract has a bad {key}: {contract[key]!r}")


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
