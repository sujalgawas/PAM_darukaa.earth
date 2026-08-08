"""
Submission formatter for the BioDCASE 2026 Bird Counting challenge.

Required submission format (per the challenge rules):
    aviary_id, species, predicted_count
    (one row per eval_aviary × target_species combination)

The main leaderboard evaluates 8 rows:
    eval_aviary_? × {Greater Flamingo, Red-billed Quelea, Hadada Ibis}
    (exact aviaries TBD from dataset card)
"""
import os
import pandas as pd
from typing import List, Optional

from config import TARGET_SPECIES, EVAL_AVIARIES


def format_submission(predictions: List[dict],
                       output_path: str = "submissions/submission.csv",
                       validate: bool = True) -> pd.DataFrame:
    """
    Format and write a submission CSV.

    Parameters
    ----------
    predictions  : list of {"aviary_id", "species", "predicted_count"} dicts
    output_path  : where to write the CSV
    validate     : if True, warn about missing (aviary, species) pairs

    Returns the submission DataFrame.
    """
    df = pd.DataFrame(predictions)
    if df.empty:
        raise ValueError("No predictions to write.")

    # Ensure correct columns
    required_cols = {"aviary_id", "species", "predicted_count"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    # Clip counts to non-negative integers
    df["predicted_count"] = df["predicted_count"].clip(lower=0).round().astype(int)

    # Sort for readability
    df = df.sort_values(["aviary_id", "species"]).reset_index(drop=True)

    if validate:
        _validate_submission(df)

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"[submission] Saved {len(df)} rows → {output_path}")
    return df


def _validate_submission(df: pd.DataFrame):
    """Warn about missing or unexpected (aviary, species) pairs."""
    present = set(zip(df["aviary_id"], df["species"]))
    eval_ids = [a for a in df["aviary_id"].unique() if a.startswith("eval_")]

    missing = []
    for aviary_id in eval_ids:
        for sp in TARGET_SPECIES:
            if (aviary_id, sp) not in present:
                missing.append((aviary_id, sp))

    if missing:
        print(f"[submission] WARNING: {len(missing)} (aviary, species) pairs missing:")
        for a, s in missing[:10]:
            print(f"  {a} × {s}")

    # Check for zeroes (possible missed detections)
    zeros = df[df["predicted_count"] == 0]
    if not zeros.empty:
        print(f"[submission] INFO: {len(zeros)} rows with predicted_count=0 "
              f"(verify species was genuinely absent)")

    # Sanity range check against known dev populations
    from config import DEV_AVIARY_POPULATIONS
    for (aviary_id, sp), true_count in DEV_AVIARY_POPULATIONS.items():
        row = df[(df["aviary_id"] == aviary_id) & (df["species"] == sp)]
        if not row.empty:
            pred = row["predicted_count"].iloc[0]
            err = abs(pred - true_count)
            if err > true_count * 0.5:
                print(f"[submission] WARN: {aviary_id} × {sp}: "
                      f"pred={pred} vs true={true_count} (err={err:.0f})")


def load_and_display(path: str = "submissions/submission.csv"):
    """Load and pretty-print a submission CSV."""
    if not os.path.exists(path):
        print(f"No submission found at {path}")
        return
    df = pd.read_csv(path)
    print(df.to_string(index=False))
    return df


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        load_and_display(sys.argv[1])
    else:
        load_and_display()
