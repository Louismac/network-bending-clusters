import sys
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from pathlib import Path
from scipy.stats import wilcoxon
sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "analyse-within-layer-correlations"))
from rave_activation_clustering import RAVEActivationAnalyser
import warnings
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

# ── configuration ─────────────────────────────────────────────────────────────

RESULTS_DIR = Path(__file__).parent.parent / "results" / "6_cluster"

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

PROPERTIES = ["pitch", "bpm"]

# Only keep rows whose "model" column contains one of these substrings
# (case-insensitive). Set to None to keep all models, e.g. ["encodec"].
OUTPUT_DIR = Path(__file__).parent


MODEL_FILTER = ["strings", "drum_loops","taylor_vocal"]
csv_out = OUTPUT_DIR / "cluster_layer_summary.csv"


EXCLUSIONS = {
    "pitch":             ["drum_loops"],
}

PROP_LABELS = {
    "pitch":              "Pitch",
    "bpm":                "BPM"
}

# Section split: layer ordinal positions within each cell.
# Each cell has 28 layers; default split is 9/10/9.
# If your pipeline uses a different split, change these boundaries.
SECTION_BOUNDARIES = {
    "early":  (0,  9),   # layers 0..8 (9 layers)
    "middle": (9,  19),  # layers 9..18 (10 layers)
    "late":   (19, 28),  # layers 19..27 (9 layers)
}
SECTION_ORDER = ["early", "middle", "late"]


def layer_name_to_section(layer_name):
    """
    Map layer name to early/middle/late section, delegating to
    RAVEActivationAnalyser._assign_section so RAVE ('net.X...') and EnCodec
    ('layers.X...') naming schemes stay consistent with the section
    boundaries used elsewhere in the pipeline (e.g. the clustering that
    produced the cluster CSVs this script compares against).
    """
    return RAVEActivationAnalyser._assign_section(None, str(layer_name))


MEASURES = {
    "mean_r": {
        "label":          "Per-neuron mean |ρ|",
        "ylabel":         "Mean |ρ|",
        "layer_col":      "obs_mean_r",
        "cluster_col":    "observed_mean_r",
        "interpretation": "per-neuron",
    }
}

# ── helpers ───────────────────────────────────────────────────────────────────

def categorise_cell(model, dataset):
    stype = STIMULUS_TYPE.get(dataset, "unknown")
    if stype == "synthetic":
        dist = "synthetic"
    else:
        dist = "in-distribution" if ID_DATASET.get(model) == dataset else "out-of-distribution"
    return stype, dist


def assign_layer_sections(layers_df):
    """
    Add a 'section' column to a layers DataFrame based on the numeric index
    in the layer name (matches the section logic used to define the
    cross-layer clusters).
    """
    layers_df = layers_df.copy()
    layers_df["section"] = layers_df["layer"].apply(layer_name_to_section)
    return layers_df


def load_layers_and_clusters_from_results(results_dir, properties, model_filter=None):
    """
    Walk results_dir/{model}/{dataset}/ and build the same long-format
    layers/clusters tables load_best_per_cell() expects (columns:
    model, dataset, layer/section, feature, obs_mean_r/observed_mean_r,
    n_channels/n_neurons), sourced directly from variance_correlation.json
    (per-layer) and cross_layer_cluster_correlation_all_neurons.json
    (per-cluster) — the plain results/ produced by get_correlations_clusters.py
    — instead of the permutations/ baseline CSVs.

    Neuron/channel counts come from len(all_correlations) for each property
    (present per-neuron regardless of measure), so no separate size lookup
    is needed.
    """
    layer_rows = []
    cluster_rows = []

    for model_dir in sorted(p for p in results_dir.iterdir() if p.is_dir()):
        model = model_dir.name
        if model_filter and not any(f.lower() in model.lower() for f in model_filter):
            continue

        for dataset_dir in sorted(p for p in model_dir.iterdir() if p.is_dir()):
            dataset = dataset_dir.name

            var_path = dataset_dir / "variance_correlation.json"
            if var_path.exists():
                with open(var_path) as f:
                    var_data = json.load(f)
                for layer_name, layer_data in var_data.items():
                    for prop in properties:
                        prop_data = layer_data.get(prop)
                        if not prop_data or "all_correlations" not in prop_data:
                            continue
                        layer_rows.append({
                            "model":       model,
                            "dataset":     dataset,
                            "layer":       layer_name,
                            "feature":     prop,
                            "obs_mean_r":  prop_data["mean_correlation"],
                            "n_channels":  len(prop_data["all_correlations"]),
                        })

            cluster_path = dataset_dir / "cross_layer_cluster_correlation_all_neurons.json"
            if cluster_path.exists():
                with open(cluster_path) as f:
                    cluster_data = json.load(f)
                for section_name, section_info in cluster_data.items():
                    for cluster_key, cluster_info in section_info.items():
                        props = cluster_info.get("properties", {})
                        for prop in properties:
                            prop_data = props.get(prop)
                            if not prop_data or "all_correlations" not in prop_data:
                                continue
                            cluster_rows.append({
                                "model":             model,
                                "dataset":           dataset,
                                "section":           section_name,
                                "feature":           prop,
                                "cluster":           cluster_key,
                                "observed_mean_r":   prop_data["mean_correlation"],
                                "n_neurons":         len(prop_data["all_correlations"]),
                            })

    return pd.DataFrame(layer_rows), pd.DataFrame(cluster_rows)


def load_best_per_cell(layers, layer_col, clusters, cluster_col,
                       min_cluster_size=5, cluster_size_col="n_neurons",
                       layer_size_col=None,
                       model_filter=None):
    """
    Given pre-loaded per-layer and per-cluster DataFrames (see
    load_layers_and_clusters_from_results), return one row per
    (model, dataset, section, feature) cell with the best layer value
    and best cluster value within that section.

    Parameters
    ----------
    layers, layer_col : DataFrame, str
        Per-layer table and column for the metric.
    clusters, cluster_col : DataFrame, str
        Per-cluster table and column for the metric.
    min_cluster_size : int or None
        If provided, exclude individual clusters with fewer than this many
        neurons.
    cluster_size_col : str
        Column in clusters DataFrame giving each cluster's size.
    layer_size_col : str or None
        Column in the layers DataFrame giving each layer's neuron/channel
        count. When provided the best layer's n is captured via idxmax.
    model_filter : list[str] or None
        If given, only keep rows whose "model" value contains one of these
        substrings (case-insensitive).
    """
    if layers.empty or clusters.empty:
        print(f"  WARNING: no data")
        return pd.DataFrame()

    if model_filter:
        pattern = "|".join(model_filter)
        layers   = layers[layers["model"].str.contains(pattern, case=False, na=False)]
        clusters = clusters[clusters["model"].str.contains(pattern, case=False, na=False)]

    # ── Assign each layer to a section ─────────────────────────────────────
    layers = assign_layer_sections(layers)
    n_unassigned = layers["section"].isna().sum()
    if n_unassigned > 0:
        print(f"  WARNING: {n_unassigned} layer rows could not be assigned a section")
        layers = layers.dropna(subset=["section"])

    # ── Optional cluster-size filter (absolute neuron count) ───────────────
    if min_cluster_size is not None:
        if cluster_size_col not in clusters.columns:
            print(f"  WARNING: column '{cluster_size_col}' not found; "
                  f"skipping min-size filter")
        else:
            n_before = len(clusters)
            clusters = clusters[clusters[cluster_size_col] >= min_cluster_size].copy()
            n_after = len(clusters)
            print(f"  Cluster size filter (min {min_cluster_size} neurons) "
                  f"{n_before} → {n_after} clusters retained")

    # ── Best layer per (model, dataset, section, feature) ──────────────────
    cell_keys = ["model", "dataset", "section", "feature"]

    if layer_size_col and layer_size_col in layers.columns:
        idx_best_layer = layers.groupby(cell_keys)[layer_col].idxmax()
        best_layer = (layers
                      .loc[idx_best_layer, cell_keys + [layer_col, layer_size_col]]
                      .reset_index(drop=True)
                      .rename(columns={layer_col: "best_layer",
                                       layer_size_col: "best_layer_n"}))
    else:
        best_layer = (layers
                      .groupby(cell_keys)[layer_col]
                      .max()
                      .reset_index()
                      .rename(columns={layer_col: "best_layer"}))
        best_layer["best_layer_n"] = np.nan

    # ── Section total n (pre-size-filter: pool a layer sees) ───────────────
    has_size_col = cluster_size_col in clusters.columns
    if has_size_col:
        section_total = (clusters
                         .groupby(cell_keys)[cluster_size_col]
                         .sum()
                         .reset_index()
                         .rename(columns={cluster_size_col: "section_total_n"}))

    # ── Best cluster per cell (after optional filter) ──────────────────────
    if has_size_col:
        idx_best = clusters.groupby(cell_keys)[cluster_col].idxmax()
        best_cluster = (clusters
                        .loc[idx_best, cell_keys + [cluster_col, cluster_size_col]]
                        .reset_index(drop=True)
                        .rename(columns={cluster_col: "best_cluster",
                                         cluster_size_col: "best_cluster_n"}))
    else:
        best_cluster = (clusters
                        .groupby(cell_keys)[cluster_col]
                        .max()
                        .reset_index()
                        .rename(columns={cluster_col: "best_cluster"}))
        best_cluster["best_cluster_n"] = np.nan

    merged = best_layer.merge(best_cluster, on=cell_keys, how="inner")
    merged["delta"] = merged["best_cluster"] - merged["best_layer"]

    cat = merged.apply(lambda r: categorise_cell(r["model"], r["dataset"]),
                       axis=1)
    merged["stimulus_type"] = [c[0] for c in cat]
    merged["distribution"]  = [c[1] for c in cat]

    return merged


def apply_exclusions(df, exclusions):
    rows = []
    for _, r in df.iterrows():
        if r["dataset"] in exclusions.get(r["feature"], []):
            continue
        rows.append(r)
    return pd.DataFrame(rows)


def sig_stars(p):
    if p is None or np.isnan(p): return "?"
    if p < 0.001: return "***"
    if p < 0.01:  return "**"
    if p < 0.05:  return "*"
    return "n.s."


def paired_test(df, group_label, pooled=False):
    """
    Wilcoxon signed-rank on cluster-minus-layer deltas.
    """
    n = len(df)
    if n < 2:
        return {"n": n, "group": group_label, "pooled": pooled}

    deltas = df["delta"].values
    layer_mean   = float(df["best_layer"].mean())
    cluster_mean = float(df["best_cluster"].mean())
    mean_delta   = float(np.mean(deltas))
    median_delta = float(np.median(deltas))
    n_positive   = int(np.sum(deltas > 0))
    pct_delta    = (mean_delta / layer_mean * 100) if layer_mean != 0 else np.nan

    p_val = np.nan
    W = np.nan
    if n >= 5 and np.any(deltas != 0):
        try:
            W, p_val = wilcoxon(deltas, zero_method="wilcox", alternative="two-sided")
            W = float(W); p_val = float(p_val)
        except Exception:
            pass

    return {
        "group":        group_label,
        "pooled":       pooled,
        "n":            n,
        "layer_mean":   layer_mean,
        "cluster_mean": cluster_mean,
        "mean_delta":   mean_delta,
        "pct_delta":    pct_delta,
        "median_delta": median_delta,
        "n_positive":   n_positive,
        "W":            W,
        "p_value":      p_val,
        "sem":          float(np.std(deltas, ddof=1) / np.sqrt(n)) if n > 1 else np.nan,
    }


# ── plots ────────────────────────────────────────────────────────────────────

def plot_scatter(measures_results, output_path):
    """Scatter of best layer vs best cluster, one point per cell (natural stimuli only)."""
    n_measures = len(measures_results)
    fig, axes = plt.subplots(1, n_measures,
                             figsize=(5.5 * n_measures, 5),
                             squeeze=False)

    colors    = cm.tab10(np.linspace(0, 1, len(PROPERTIES)))
    feat_colors = dict(zip(PROPERTIES, colors))

    section_markers = {
        "early":  "o",
        "middle": "^",
        "late":   "s",
    }

    for col_idx, (measure_key, info) in enumerate(measures_results.items()):
        ax = axes[0][col_idx]
        df = info["df"]
        df = df[df["stimulus_type"] == "natural"]
        if len(df) == 0:
            continue

        lo = min(df["best_layer"].min(), df["best_cluster"].min())
        hi = max(df["best_layer"].max(), df["best_cluster"].max())
        ax.plot([lo, hi], [lo, hi], "--", color="gray", linewidth=1, alpha=0.6, zorder=1)

        for sec in SECTION_ORDER:
            ss = df[df["section"] == sec]
            for feat in PROPERTIES:
                sss = ss[ss["feature"] == feat]
                if len(sss) == 0: continue
                ax.scatter(sss["best_layer"], sss["best_cluster"],
                        color=feat_colors[feat],
                        marker=section_markers[sec],
                        s=70, alpha=0.75, edgecolor="white", linewidth=0.6,
                       zorder=3)

        for feat, color in feat_colors.items():
            if (df["feature"] == feat).any():
                ax.scatter([], [], color=color, s=70, label=feat,
                           edgecolor="white", linewidth=0.6)

        for sec, marker in section_markers.items():
            if (df["section"] == sec).any():
                ax.scatter([], [], color="black", marker=marker,
                            s=70, label=sec, edgecolor="white", linewidth=0.6)

        ax.set_xlabel(f"Best layer in section  ({MEASURES[measure_key]['ylabel']})", fontsize=10)
        ax.set_ylabel(f"Best cluster in section  ({MEASURES[measure_key]['ylabel']})", fontsize=10)
        ax.set_title(f"{info['label']}\n({info['interpretation']})",
                     fontsize=11, fontweight="bold")
        ax.legend(loc="best", fontsize=7, framealpha=0.85, ncol=2)
        ax.grid(True, alpha=0.25)

    fig.suptitle(
        "Within-section cluster vs best individual layer, natural stimuli only "
        "(one point = one section of one cell)\n"
        "Above identity line: cluster > layer.  Below: layer > cluster.",
        fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    print(f"\nSaved scatter plot: {output_path}")
    plt.close(fig)


def build_summary_csv(measures_results):
    """
    Build a tidy summary DataFrame.
    One row per (measure × feature × group); groups are:
      all | natural | synthetic | ID natural | OOD natural
    (section sub-groups excluded — the test there is not valid).

    Permutation p-values use sign-flip tests on the cluster-minus-layer deltas.
    BH correction is applied within each (measure × group) family across the 4 features.
    """
    groups_def = [
        ("all",         lambda df: df),
        ("natural",     lambda df: df[df["stimulus_type"] == "natural"]),
        ("synthetic",   lambda df: df[df["stimulus_type"] == "synthetic"]),
        ("ID natural",  lambda df: df[df["distribution"] == "in-distribution"]),
        ("OOD natural", lambda df: df[df["distribution"] == "out-of-distribution"]),
    ]

    rows = []
    for measure_key, info in measures_results.items():
        df = info["df"]
        has_cluster_n = "best_cluster_n" in df.columns
        has_layer_n   = "best_layer_n"   in df.columns

        for feat in PROPERTIES:
            sub = df[df["feature"] == feat]
            if len(sub) == 0:
                continue
            for gname, gfunc in groups_def:
                gdf = gfunc(sub)
                if len(gdf) < 2:
                    continue
                deltas       = gdf["delta"].values
                layer_mean   = float(gdf["best_layer"].mean())
                cluster_mean = float(gdf["best_cluster"].mean())
                mean_delta   = float(np.mean(deltas))
                median_delta = float(np.median(deltas))
                pct_delta    = (mean_delta / layer_mean * 100
                                if layer_mean != 0 else np.nan)
                n_positive   = int(np.sum(deltas > 0))
                sem          = (float(np.std(deltas, ddof=1) / np.sqrt(len(deltas)))
                                if len(deltas) > 1 else np.nan)

                models_g   = gdf["model"].values
                datasets_g = gdf["dataset"].values
    

                rows.append({
                    "measure":               info["label"],
                    "measure_key":           measure_key,
                    "feature":               PROP_LABELS.get(feat, feat),
                    "group":                 gname,
                    "n_cells":               len(gdf),
                    "layer_mean":            layer_mean,
                    "cluster_mean":          cluster_mean,
                    "mean_delta":            mean_delta,
                    "median_delta":          median_delta,
                    "sem_delta":             sem,
                    "pct_delta":             pct_delta,
                    "n_positive":            n_positive,
                    "avg_best_cluster_n":    float(gdf["best_cluster_n"].mean())
                                             if has_cluster_n else np.nan,
                    "avg_best_layer_n":      float(gdf["best_layer_n"].mean())
                                             if has_layer_n else np.nan,
                    "p_adj":                 np.nan,   # filled below by BH
                })

    summary_df = pd.DataFrame(rows)
    if summary_df.empty:
        return summary_df

    return summary_df


# ── main ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 80)
    print("CLUSTER vs BEST LAYER: section-stratified paired per-cell comparison")

    measures_results = {}

    layers_df, clusters_df = load_layers_and_clusters_from_results(
        RESULTS_DIR, PROPERTIES, model_filter=MODEL_FILTER)

    for measure_key, info in MEASURES.items():
        print(f"\n{'='*80}")
        print(f"MEASURE: {info['label']}  ({info['interpretation']})")
        print(f"{'='*80}")

        df = load_best_per_cell(
            layers_df, info["layer_col"],
            clusters_df, info["cluster_col"],
            cluster_size_col=info.get("cluster_size_col", "n_neurons"),
            layer_size_col=info.get("layer_size_col", "n_channels"),
            model_filter=MODEL_FILTER,
        )
        if len(df) == 0:
            continue
        df = apply_exclusions(df, EXCLUSIONS)
        measures_results[measure_key] = {
            "df":             df,
            "label":          info["label"],
            "interpretation": info["interpretation"],
        }

        # ── PER FEATURE (primary analysis) ──────────────────────────
        print("\n  PER FEATURE")
        for feat in PROPERTIES:
            sub = df[df["feature"] == feat]
            if len(sub) == 0:
                continue
            print(f"\n  {PROP_LABELS.get(feat, feat).upper()}")
            print_test_result(paired_test(sub, "all cells"))
            for stype in ["natural", "synthetic"]:
                ss = sub[sub["stimulus_type"] == stype]
                if len(ss) > 0:
                    print_test_result(paired_test(ss, stype))
            for dist in ["in-distribution", "out-of-distribution"]:
                ss = sub[sub["distribution"] == dist]
                if len(ss) > 0:
                    print_test_result(paired_test(ss, dist))
            for sec in SECTION_ORDER:
                ss = sub[(sub["section"] == sec) & (sub["stimulus_type"] == "natural")]
                if len(ss) > 0:
                    print_test_result(paired_test(ss, f"natural × {sec}"))

        # ── CROSS-FEATURE POOLED (secondary) ─────────────────────────
        print("\n  CROSS-FEATURE POOLED  [stacks multiple features — interpret with care]")
        print_test_result(paired_test(df, "all cells", pooled=True))
        for stype in ["natural", "synthetic"]:
            sub = df[df["stimulus_type"] == stype]
            print_test_result(paired_test(sub, stype, pooled=True))
        for dist in ["in-distribution", "out-of-distribution"]:
            sub = df[df["distribution"] == dist]
            print_test_result(paired_test(sub, dist, pooled=True))
        for sec in SECTION_ORDER:
            sub = df[(df["section"] == sec) & (df["stimulus_type"] == "natural")]
            print_test_result(paired_test(sub, f"natural × {sec}", pooled=True))

        # ── PER CELL ────────────────────────────────────────────────
        print_per_cell_breakdown(df, info["label"])

    # ── plots ─────────────────────────────────────────────────────────
    if measures_results:
        OUTPUT_DIR = Path(__file__).parent
        plot_scatter(measures_results,
                     OUTPUT_DIR / "cluster_vs_layer_scatter_section.png")


    # ── CSV summary ────────────────────────────────────────────────────
    if measures_results:
        
        summary_df = build_summary_csv(measures_results)
        
        summary_df.to_csv(csv_out, index=False)
        print(f"CSV saved: {csv_out}")
        print(summary_df.to_string(index=False))
