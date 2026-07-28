

import json
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import wilcoxon
import matplotlib.pyplot as plt

# ── configuration ─────────────────────────────────────────────────────────────

results_path = Path(__file__).parent.parent.resolve() / "results" / "6_cluster"
OUTPUT_DIR = Path(__file__).parent

MODELS             = ["strings", "drum_loops", "taylor_vocal"]
csv_path = OUTPUT_DIR / "natural_vs_synthetic_results.csv"
out = OUTPUT_DIR / "natural_vs_synthetic.png"

out.parent.mkdir(exist_ok=True, parents=True)

NATURAL_DATASETS   = ["strings", "vocals", "drum_loops"]
SYNTHETIC_DATASETS = ["stimuli"]

PROPERTIES = ["pitch", "bpm"]

# Datasets excluded per feature (no valid signal)
EXCLUSIONS = {
    "pitch": ["drum_loops"],
}

PROP_LABELS = {
    "pitch": "Pitch",
    "bpm":   "BPM",
}

METRICS = ["mean_r"]

METRIC_LABELS = {
    "mean_r": "Mean |r|",
}

METRIC_NULL_LINES = {
    "mean_r": None,
}



# ── load per-layer data ───────────────────────────────────────────────────────

print("=" * 80)
print("STATISTICAL TESTS: SYNTHETIC vs NATURAL AUDIO")
print(f"Properties: {PROPERTIES}")
print("=" * 80)

all_data = []

for model in MODELS:
    for dataset in NATURAL_DATASETS + SYNTHETIC_DATASETS:
        var_path = results_path / model / dataset / "variance_correlation.json"

        if not var_path.exists():
            continue

        with open(var_path) as f:
            var = json.load(f)

        content_type = "synthetic" if dataset in SYNTHETIC_DATASETS else "natural"

        for layer_name, layer_data in var.items():
            if layer_name.startswith("section_"):
                continue
            for prop in PROPERTIES:
                if prop not in layer_data:
                    continue
                corrs = np.array(layer_data[prop].get("all_correlations", []))
                if len(corrs) == 0:
                    continue
                all_data.append({
                    "model":        model,
                    "dataset":      dataset,
                    "content_type": content_type,
                    "layer":        layer_name,
                    "property":     prop,
                    "mean_r":       float(corrs.mean()),
                })

df = pd.DataFrame(all_data)
print(f"\nLoaded {len(df)} layer×property observations")
print(f"  Natural:   {(df['content_type']=='natural').sum()}")
print(f"  Synthetic: {(df['content_type']=='synthetic').sum()}")

# ── layer-matched Wilcoxon ────────────────────────────────────────────────────

print("\n" + "=" * 80)
print("LAYER-MATCHED WILCOXON (within-layer, testing synthetic > natural)")
print("=" * 80)

results = {}   # (prop, metric) -> (comp_df, w_stat, w_p)

for prop in PROPERTIES:
    excluded = EXCLUSIONS.get(prop, [])
    feat_df = df[(df["property"] == prop) & (~df["dataset"].isin(excluded))].copy()

    if feat_df.empty:
        continue

    print(f"\n--- {PROP_LABELS.get(prop, prop).upper()} ---")
    if excluded:
        print(f"  (excluding datasets: {excluded})")

    for metric in METRICS:
        pairs = []
        for model in MODELS:
            model_df = feat_df[feat_df["model"] == model]
            for layer in model_df["layer"].unique():
                layer_df = model_df[model_df["layer"] == layer]
                nat = layer_df[layer_df["content_type"] == "natural"][metric].mean()
                syn = layer_df[layer_df["content_type"] == "synthetic"][metric].mean()
                if not (np.isnan(nat) or np.isnan(syn)):
                    pairs.append({
                        "model": model, "layer": layer,
                        "natural": nat, "synthetic": syn,
                        "difference": syn - nat,
                    })

        print(f"N={len(pairs)}")
        if len(pairs) < 2:
            print(f"  [{metric}]  insufficient paired data — skipping")
            continue

        comp_df = pd.DataFrame(pairs)
        w_stat, w_p = wilcoxon(comp_df["synthetic"], comp_df["natural"], alternative="greater")

        unit = "%" if metric == "pct_above_p95" else ""
        sig  = "***" if w_p < 0.001 else ("**" if w_p < 0.01 else ("*" if w_p < 0.05 else "n.s."))
        print(f"  [{metric}]  N pairs={len(comp_df)}")
        print(f"    Natural mean:   {comp_df['natural'].mean():.3f}{unit}")
        print(f"    Synthetic mean: {comp_df['synthetic'].mean():.3f}{unit}")
        print(f"    Wilcoxon  W={w_stat:.1f}, p={w_p:.6f}  {sig}")

        diffs = comp_df["synthetic"].values - comp_df["natural"].values

        groups = comp_df["model"].values

        results[(prop, metric)] = {
            "comp_df":         comp_df,
            "W": w_stat, "p": w_p, "p_adj": np.nan,
            "N":               len(comp_df),
            "nat_median":      float(np.median(comp_df["natural"])),
            "nat_q1":          float(np.percentile(comp_df["natural"], 25)),
            "nat_q3":          float(np.percentile(comp_df["natural"], 75)),
            "syn_median":      float(np.median(comp_df["synthetic"])),
            "syn_q1":          float(np.percentile(comp_df["synthetic"], 25)),
            "syn_q3":          float(np.percentile(comp_df["synthetic"], 75)),
            "p_within_adj":    np.nan,
        }

csv_rows = []
for (prop, metric), r in results.items():
    csv_rows.append({
        "analysis":        "natural_vs_synthetic",
        "feature":         prop,
        "metric":          metric,
        "N":               r["N"],
        "nat_median":      r["nat_median"],
        "syn_median":      r["syn_median"],
        "W":               r["W"],
        "p":               r["p"],
    })
pd.DataFrame(csv_rows).to_csv(csv_path, index=False)
print(f"\nCSV saved: {csv_path}")

