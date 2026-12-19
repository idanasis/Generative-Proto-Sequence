"""Inventory every run in sbatch/logs/ as one row: config in, success out.

    poetry run python inventory.py                  # every log
    poetry run python inventory.py --pairs 100      # only 100-pair runs
    poetry run python inventory.py --map room       # substring match on the map
    poetry run python inventory.py --csv > runs.csv

WHY. compare_runs.py answers "what did these N runs do", which needs you to already know
which runs to ask about. This answers the prior question -- what has been run at all -- so a
cell that already exists is not paid for twice, and a gap in the grid is visible rather than
assumed. EVIDENCE.md 11.5 records two separate occasions where a conclusion was drawn from a
cell that a already-finished log would have settled or contradicted.

Reads the same `=== J1:` / `=== J2:` header line the sbatch scripts echo, so every flag that
matters is parsed generically as key=value -- new sbatch arguments show up here with no
change to this file. Success is the test-set figure compare_runs.py reports.

RUNS WITH NO END MARKER have no WALL_CLOCK_HOURS. That is true of a crashed run AND of one
still in progress, which this cannot tell apart from the log alone -- so it splits on log
age: UNFINISHED (touched within the hour, probably running) vs NO-END (stale, probably
crashed). `squeue --me` is authoritative. They are printed rather than dropped, because a
missing cell and a crashed cell are different problems.
"""

from __future__ import annotations

import argparse
import re
import time
from pathlib import Path

LOG_DIR = Path("sbatch/logs")

HEADER = re.compile(r"^=== (J\d):\s*(.*?)\s*===\s*$", re.MULTILINE)
KV = re.compile(r"(\w+)=(\S+)")
SUCCESS = re.compile(
    r"^test dataset(?: with critic)?(?:-deterministic inference)? mean success:\s*([\d.]+)",
    re.MULTILINE,
)
BEST_VAL = re.compile(r"best val mean success=([\d.]+)")
BEST_STEP = re.compile(r"best val mean global step=(\d+)")
HOURS = re.compile(r"WALL_CLOCK_HOURS=([\d.]+)")
GENS = re.compile(r"mean num decoder generations(?: per episode)?[:=]\s*([\d.]+)")

# Columns pulled from the header, in display order. Missing ones render as "-".
HEADER_COLS = [
    ("map", "map"),
    ("train_pairs", "pairs"),
    ("total_steps", "steps"),
    ("levels", "levels"),
    ("decoder", "decoder"),
    ("length_weight", "lw"),
    ("z_all_positions", "zall"),
    ("pretrained", "pretrained"),
    ("freeze", "frz"),
    ("paper_decoder", "paperdec"),
    ("actor_lr", "actor_lr"),
    ("nondeterministic", "nondet"),
]


def shorten(key: str, value: str) -> str:
    if key == "pretrained":
        if value in ("none", "-"):
            return "no"
        return Path(value).name.replace("gptVAE_", "").replace(".pt", "")
    if key == "total_steps":
        try:
            return f"{int(value) / 1_000_000:g}M"
        except ValueError:
            return value
    return value


def parse(path: Path) -> dict | None:
    try:
        text = path.read_text(errors="replace")
    except OSError:
        return None
    header = HEADER.search(text)
    if not header:
        return None

    row = {"job": path.stem.split("-")[-1], "arm": header.group(1)}
    row.update(dict(KV.findall(header.group(2))))

    # j2 has no `decoder=` field; it is always the paper's 2,466-param MLP.
    row.setdefault("decoder", "MLP-2466" if row["arm"] == "J2" else "?")

    # j1 echoes freeze=1 unconditionally, but DECODER_FREEZE is only consulted when a
    # checkpoint was passed. Printing frz=1 next to pretrained=no reads as "frozen from
    # scratch", which is not a thing. Blank it so the column means what it says.
    if row.get("pretrained", "none") in ("none", "-"):
        row["freeze"] = "-"

    hours = HOURS.search(text)
    if hours:
        row["status"] = "ok"
        row["hours"] = hours.group(1)
    else:
        # No WALL_CLOCK_HOURS means the script never reached its last line -- which is TRUE
        # OF A RUN STILL IN PROGRESS as well as a crashed one. Calling both "DIED" reads as
        # a failure report on jobs that are fine, so split on how recently the log was
        # touched. This is a heuristic: `squeue --me` is authoritative, and a job whose node
        # died can leave a stale-but-recent log. Treat UNFINISHED as "go look", not "broken".
        age_min = (time.time() - path.stat().st_mtime) / 60
        row["status"] = "UNFINISHED" if age_min < 60 else "NO-END"
        row["hours"] = f"{age_min / 60:.1f}+"

    for name, pat in (("success", SUCCESS), ("bestval", BEST_VAL),
                      ("beststep", BEST_STEP), ("gens", GENS)):
        m = pat.findall(text)
        row[name] = m[-1] if m else "-"
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default=str(LOG_DIR))
    ap.add_argument("--map", help="substring filter on the map name")
    ap.add_argument("--pairs", help="exact train_pairs filter")
    ap.add_argument("--arm", choices=["J1", "J2"])
    ap.add_argument("--unfinished", action="store_true",
                help="runs with no end marker: still running, or crashed")
    ap.add_argument("--csv", action="store_true")
    args = ap.parse_args()

    logs = sorted(Path(args.dir).glob("*.out"))
    parsed = [(p, parse(p)) for p in logs]
    rows = [r for _, r in parsed if r]
    # Logs from sbatch families other than j1/j2 (e*, a*, b*, d*, f*, g*, h1_mlp_*, k1_*)
    # echo a different header and are invisible to this parser. Dropping them silently is how
    # a run looks MISSING when it is only UNREADABLE -- which is what sent us hunting for the
    # corridors MLP cells. Name the families so the blind spot is visible.
    skipped = sorted({p.stem.rsplit("-", 1)[0] for p, r in parsed if not r})
    if args.map:
        rows = [r for r in rows if args.map in r.get("map", "")]
    if args.pairs:
        rows = [r for r in rows if r.get("train_pairs") == args.pairs]
    if args.arm:
        rows = [r for r in rows if r["arm"] == args.arm]
    if args.unfinished:
        rows = [r for r in rows if r["status"] != "ok"]

    rows.sort(key=lambda r: (r.get("map", ""), r.get("train_pairs", ""),
                             r.get("pretrained", ""), r["arm"], r["job"]))

    cols = ["job", "arm"] + [c[0] for c in HEADER_COLS] + [
        "success", "bestval", "beststep", "gens", "hours", "status"]
    labels = ["job", "arm"] + [c[1] for c in HEADER_COLS] + [
        "success", "bestval", "beststep", "gens", "h", "status"]

    table = [[shorten(c, str(r.get(c, "-"))) for c in cols] for r in rows]

    if args.csv:
        print(",".join(labels))
        for t in table:
            print(",".join(t))
    else:
        widths = [max(len(labels[i]), *(len(t[i]) for t in table)) if table
                  else len(labels[i]) for i in range(len(cols))]
        print("  ".join(l.ljust(w) for l, w in zip(labels, widths)))
        print("-" * (sum(widths) + 2 * (len(widths) - 1)))
        for t in table:
            print("  ".join(v.ljust(w) for v, w in zip(t, widths)))

    if skipped:
        print(f"\n{len(logs) - len(rows)} log(s) NOT PARSED -- no `=== J1:`/`=== J2:` header, "
              f"so they are absent from the table above.")
        print(f"  Families: {', '.join(skipped)}")
        print("  Search them directly, e.g.:  grep -l '<map>' sbatch/logs/<family>-*.out")

    n_unf = sum(1 for r in rows if r["status"] != "ok")
    print(f"\n{len(rows)} runs parsed"
          + (f", {n_unf} with no end marker (UNFINISHED = log touched within the hour,"
             " probably still running; NO-END = stale, probably crashed."
             " `squeue --me` is authoritative)" if n_unf else ""))


if __name__ == "__main__":
    main()
