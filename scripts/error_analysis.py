"""Where do Japanese ASR errors come from?

For each model: error rate by script of the reference character (kanji / hiragana / katakana / digits / latin),
the most frequent substitutions, the worst utterances, and how many outputs are runaway repetition loops.
"""
import argparse
import re
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from textnorm import align, errors_by_script


LOOP = re.compile(r"(.{1,10}?)\1{3,}")  # a 1-10 char chunk repeated 4+ times in a row


def is_runaway(ref: str, hyp: str) -> bool:
    """Repetition loop / hallucination: a chunk repeated 4+ times that the reference doesn't have,
    or a hypothesis more than 1.5x as long as the reference."""
    m = LOOP.search(hyp)
    looped = bool(m) and m.group(0) not in ref
    return looped or len(hyp) > 1.5 * max(len(ref), 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["tiny", "base", "small"])
    parser.add_argument("--top", type=int, default=15)
    args = parser.parse_args()

    out_dir = Path("results")
    script_rows, loop_rows = [], []
    for name in args.models:
        df = pd.read_csv(out_dir / f"per_utt_{name}.csv", keep_default_na=False)
        totals, errors, subs = Counter(), Counter(), Counter()
        for r, h in zip(df["ref_norm"], df["hyp_norm"]):
            t, e = errors_by_script(r, h)
            totals.update(t); errors.update(e)
            subs.update((a, b) for op, a, b in align(r, h) if op == "S")
        for script, n in totals.items():
            script_rows.append({"model": name, "script": script, "ref_chars": n,
                                "errors": errors.get(script, 0), "error_rate": round(errors.get(script, 0) / n, 4)})
        pd.DataFrame([{"ref": a, "hyp": b, "count": c} for (a, b), c in subs.most_common(args.top)]) \
            .to_csv(out_dir / f"top_substitutions_{name}.csv", index=False)
        df["cer"] = (df["S"] + df["D"] + df["I"]) / df["N"].clip(lower=1)
        df.sort_values("cer", ascending=False).head(args.top)[["id", "cer", "ref", "hyp"]] \
            .to_csv(out_dir / f"worst_{name}.csv", index=False)

        runaway = df.apply(lambda r: is_runaway(r["ref_norm"], r["hyp_norm"]), axis=1)
        loop_rows.append({"model": name, "utterances": len(df), "runaway_utts": int(runaway.sum()),
                          "runaway_share_of_insertions": round(df.loc[runaway, "I"].sum() / max(df["I"].sum(), 1), 3)})

    loops = pd.DataFrame(loop_rows)
    loops.to_csv(out_dir / "runaway_summary.csv", index=False)
    print(loops.to_string(index=False))

    by_script = pd.DataFrame(script_rows)
    by_script.to_csv(out_dir / "error_rate_by_script.csv", index=False)
    pivot = by_script.pivot(index="script", columns="model", values="error_rate")[args.models]
    print(pivot)

    ax = pivot.plot.bar(figsize=(7, 4))
    ax.set_ylabel("Error rate (S + D) / reference chars")
    ax.set_title("Japanese ASR errors by script (FLEURS ja_jp test)")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "error_rate_by_script.png", dpi=150)
    print(f"Saved results to {out_dir}/")


if __name__ == "__main__":
    main()
