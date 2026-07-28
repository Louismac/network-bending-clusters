"""
Aggregate {layer,cluster}_activation_correlations.csv (from
generate_activation_correlation_csvs.py) into mean pitch/bpm correlation
by stimulus-type / distribution group.

Uses the same categorisation as
analyse-cross-layer-correlations/cluster_layer_comparison.py:
  - stimulus_type: natural (strings/vocals/drum_loops) vs synthetic (stimuli)
  - distribution: for natural rows, in-distribution if the dataset matches
    the model's own training dataset (strings->strings, drum_loops->drum_loops,
    taylor_vocal->vocals), else out-of-distribution. Synthetic rows form
    their own group.

MODEL_FILTER excludes the "encodec" baseline model present in these CSVs —
it has no natural training dataset, so in/out-of-distribution doesn't apply
to it (same exclusion cluster_layer_comparison.py's MODEL_FILTER applies).
"""

import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).parent
INPUT_DIR = BASE_DIR / "analysis_output"

STIMULUS_TYPE = {
    "strings":    "natural",
    "vocals":     "natural",
    "drum_loops": "natural",
    "stimuli":    "synthetic",
}

ID_DATASET = {
    "strings":      "strings",
    "drum_loops":   "drum_loops",
    "taylor_vocal": "vocals",
}

MODEL_FILTER = ["strings", "drum_loops", "taylor_vocal"]

CORR_COLS = ["pitch_mean_corr", "bpm_mean_corr"]


def categorise(model, dataset):
    stype = STIMULUS_TYPE.get(dataset, "unknown")
    if stype == "synthetic":
        return "synthetic", "synthetic"
    dist = "in-distribution" if ID_DATASET.get(model) == dataset else "out-of-distribution"
    return stype, dist


def build_aggregate(df, model_filter=MODEL_FILTER):
    df = df.copy()
    if model_filter:
        df = df[df["model"].isin(model_filter)]

    cats = df.apply(lambda r: categorise(r["model"], r["dataset"]), axis=1)
    df["stimulus_type"] = [c[0] for c in cats]
    df["distribution"]  = [c[1] for c in cats]

    groups = {
        "all":                 df,
        "natural":             df[df["stimulus_type"] == "natural"],
        "synthetic":           df[df["stimulus_type"] == "synthetic"],
        "in-distribution":     df[df["distribution"] == "in-distribution"],
        "out-of-distribution": df[df["distribution"] == "out-of-distribution"],
    }

    rows = []
    for group_name, gdf in groups.items():
        row = {"group": group_name, "n_rows": len(gdf)}
        for col in CORR_COLS:
            row[f"{col}_mean"] = gdf[col].mean()
            row[f"{col}_std"]  = gdf[col].std()
            row[f"{col}_max"]  = gdf[col].max()
        rows.append(row)

    return pd.DataFrame(rows)


def process(name):
    in_path = INPUT_DIR / f"{name}_activation_correlations.csv"
    if not in_path.exists():
        print(f"  skipping {name}: {in_path} not found")
        return

    df = pd.read_csv(in_path)
    agg = build_aggregate(df)

    out_path = INPUT_DIR / f"{name}_activation_correlations_aggregate.csv"
    agg.to_csv(out_path, index=False)

    print(f"\n=== {name} ===")
    print(agg.to_string(index=False))
    print(f"Saved: {out_path}")


def main():
    process("layer")
    process("cluster")


if __name__ == "__main__":
    main()
