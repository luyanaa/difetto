# SPDX-License-Identifier: Apache-2.0
"""What ``quaigh atpg`` actually reported, read from its log.

The step used to take the first ``"<n>% coverage"`` it could find and report
that as ``design__atpg__coverage``. Quaigh prints one line per stage:

* the random stage -- ``Generated 448 random patterns, detecting 42328/48000
  faults (88.18% coverage)``,
* and, after static compaction, the patterns that are actually written --
  ``Kept 1949 patterns, detecting 47640/48000 faults (99.25% coverage)``.

So the number that reached the metrics was the *pre-compaction* random
coverage: on this design 88.18% was reported where the pattern set that the
rest of the flow consumes achieves 99.25%. The file the flow goes on to
simulate holds the 1949 kept patterns, not the 448 random ones.

This module reads the whole log instead of the first match, keeps every stage,
and reports the last one as the coverage, together with the fault counts that
make the percentage checkable. It also insists on the numbers being internally
consistent: detection counts out of the same total, kept patterns equal to the
number of patterns the ATPG step wrote out.
"""

import re

#: Quaigh's progress bars rewrite their line with ``\r``, so the log is one
#: long "line" per bar. Matching over the whole text (not line by line) is what
#: makes ``findall`` see every stage.
_ANALYZED = re.compile(
    r"Analyzing network with (?P<inputs>\d+) inputs, (?P<outputs>\d+) outputs, "
    r"(?P<gates>\d+) gates, (?P<possible>\d+) possible faults, "
    r"(?P<unique>\d+) unique faults"
)
_STAGE = re.compile(
    r"(?:Generated (?P<random>\d+) random patterns, detecting|"
    r"Kept (?P<kept>\d+) patterns, detecting)?\s*"
    r"(?P<detected>\d+)/(?P<total>\d+) faults \((?P<coverage>[\d.]+)% coverage\)"
)


class AtpgReportError(RuntimeError):
    """The log does not support the summary the flow wants to publish."""


def parse(text):
    """Summarize an ATPG log.

    The result is a dict with the network size, the fault counts, the random
    stage (if any) and the final stage. ``coverage`` is the final stage's
    percentage as a float, exactly as reprinted by the tool -- not recomputed,
    so a tool that changes what it means by "coverage" cannot be hidden by our
    own arithmetic.
    """

    analyzed = _ANALYZED.search(text)
    if not analyzed:
        raise AtpgReportError(
            "the ATPG log has no 'Analyzing network with …' line: the run did not "
            "get far enough to define a fault universe"
        )

    stages = []
    for match in _STAGE.finditer(text):
        detected = int(match["detected"])
        total = int(match["total"])
        if detected > total:
            raise AtpgReportError(
                f"ATPG reports {detected} detected faults out of {total}: the log "
                "cannot be summarized"
            )
        stages.append(
            {
                "patterns": int(match["random"] or match["kept"] or 0),
                "kind": "random" if match["random"] else "kept",
                "detected": detected,
                "total": total,
                "coverage": float(match["coverage"]),
            }
        )
    if not stages:
        raise AtpgReportError(
            "the ATPG log has no 'detecting N/M faults (P% coverage)' line: no "
            "coverage was measured, so there is nothing to report"
        )

    unique = int(analyzed["unique"])
    totals = {stage["total"] for stage in stages}
    if totals != {unique}:
        raise AtpgReportError(
            f"ATPG stages disagree on the fault universe: {sorted(totals)} vs "
            f"{unique} unique faults"
        )

    final = stages[-1]
    if final["kind"] != "kept":
        # Without compaction the random stage *is* the final pattern set, and
        # the count still has to match what was written.
        final = dict(final, kind="final")

    report = {
        "inputs": int(analyzed["inputs"]),
        "outputs": int(analyzed["outputs"]),
        "gates": int(analyzed["gates"]),
        "possible_faults": int(analyzed["possible"]),
        "unique_faults": unique,
        "patterns": final["patterns"],
        "detected_faults": final["detected"],
        "coverage": final["coverage"],
    }
    if len(stages) > 1 and stages[0]["kind"] == "random":
        report["random_patterns"] = stages[0]["patterns"]
        report["random_coverage"] = stages[0]["coverage"]
    return report


def check_pattern_count(report, written):
    """The patterns the log says it kept are the patterns in the file.

    ``quaigh`` prints the kept count before writing the file; a count that does
    not match what landed on disk means the file is truncated, which would make
    every later coverage claim inapplicable.
    """

    if written != report["patterns"]:
        raise AtpgReportError(
            f"ATPG kept {report['patterns']} patterns but wrote {written}: the "
            "pattern file does not match the coverage it is supposed to justify"
        )
    return True
