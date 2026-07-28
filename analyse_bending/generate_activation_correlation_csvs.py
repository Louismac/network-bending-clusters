

import json
import pandas as pd
from pathlib import Path

from analyse_neuron_selection_methods import layer_name_to_position

BASE_DIR = Path(__file__).parent
PROJECT_DIR = BASE_DIR.parent
RESULTS_DIR = Path("/home/louis/Documents/notebooks/rave-wip/network-bending-clusters/results_44100_dedup/6_cluster")
OUTPUT_DIR = BASE_DIR / "analysis_output"

FEATURE_CORR_COLS = {'pitch': 'pitch_mean_corr', 'bpm': 'bpm_mean_corr'}
OUTPUT_COLS = ['model', 'dataset', 'section', 'cluster', 'pitch_mean_corr', 'bpm_mean_corr', 'n_neurons']


def _model_dataset_dirs():
    for model_dir in sorted(p for p in RESULTS_DIR.iterdir() if p.is_dir()):
        for dataset_dir in sorted(p for p in model_dir.iterdir() if p.is_dir()):
            yield model_dir.name, dataset_dir.name, dataset_dir


def build_cluster_activation_correlations() -> pd.DataFrame:
    rows = []
    for model, dataset, dataset_dir in _model_dataset_dirs():
        cluster_path = dataset_dir / "cross_layer_cluster_correlation_all_neurons.json"
        if not cluster_path.exists():
            continue
        with open(cluster_path) as f:
            cluster_data = json.load(f)

        for section_name, section_info in cluster_data.items():
            for cluster_key, cluster_info in section_info.items():
                props = cluster_info.get("properties", {})
                row = {"model": model, "dataset": dataset,
                       "section": section_name, "cluster": cluster_key}

                n_neurons = None
                for prop, col in FEATURE_CORR_COLS.items():
                    prop_data = props.get(prop)
                    row[col] = prop_data["mean_correlation"] if prop_data else float('nan')

                bpm_data = props.get('bpm')
                if bpm_data and 'all_correlations' in bpm_data:
                    n_neurons = len(bpm_data['all_correlations'])
                row["n_neurons"] = n_neurons

                rows.append(row)

    return pd.DataFrame(rows, columns=OUTPUT_COLS)


def build_layer_activation_correlations() -> pd.DataFrame:
    """Reads variance_correlation.json once per (model, dataset), pulling both
    mean_correlation per property and neuron counts (via bpm's
    all_correlations length) in a single pass."""
    rows = []
    for model, dataset, dataset_dir in _model_dataset_dirs():
        var_path = dataset_dir / "variance_correlation.json"
        if not var_path.exists():
            continue
        with open(var_path) as f:
            var_data = json.load(f)

        for layer_name, layer_data in var_data.items():
            row = {"model": model, "dataset": dataset,
                   "section": layer_name_to_position(layer_name), "cluster": layer_name}

            n_neurons = None
            for prop, col in FEATURE_CORR_COLS.items():
                prop_data = layer_data.get(prop)
                row[col] = prop_data["mean_correlation"] if prop_data else float('nan')

            bpm_data = layer_data.get('bpm')
            if bpm_data and 'all_correlations' in bpm_data:
                n_neurons = len(bpm_data['all_correlations'])
            row["n_neurons"] = n_neurons

            rows.append(row)

    return pd.DataFrame(rows, columns=OUTPUT_COLS)


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)

    cluster_df = build_cluster_activation_correlations()
    cluster_out = OUTPUT_DIR / "cluster_activation_correlations.csv"
    cluster_df.to_csv(cluster_out, index=False)
    print(f"Saved {cluster_out} ({len(cluster_df)} rows)")

    layer_df = build_layer_activation_correlations()
    layer_out = OUTPUT_DIR / "layer_activation_correlations.csv"
    layer_df.to_csv(layer_out, index=False)
    print(f"Saved {layer_out} ({len(layer_df)} rows)")


if __name__ == "__main__":
    main()
