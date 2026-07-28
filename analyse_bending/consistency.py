import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt

base_path = Path(__file__).parent.parent / "results" / "6_cluster"
models = ['strings', 'drum_loops', 'taylor_vocal']
datasets = ['strings', 'drum_loops', 'vocals']

# Load all data
all_data = {}
for model in models:
    all_data[model] = {}
    for dataset in datasets:
        path = base_path / model / dataset
        table1_path = path / 'table1_layer_statistics.csv'
        if table1_path.exists():
            df = pd.read_csv(table1_path)
            #Layer,Pitch Hz Resp %,Pitch Hz Corr,BPM Resp %,BPM Corr
            df.columns = ['layer', 'pitch_hz_resp_pct', 'pitch_hz_correlation',
                         'bpm_resp_pct', 'bpm_correlation']
            all_data[model][dataset] = {'layer_stats': df}


print(f"\n✓ Loaded data for {len(models)} models × {len(datasets)} datasets\n")

def get_top_layers_for_property(all_data, models, dataset, property_name, correlation_col, top_n=5):
    """
    Get top N layers for a given property across all models.

    Args:
        all_data: Dictionary of model -> dataset -> stats
        models: List of model names
        dataset: Dataset name
        property_name: Human-readable property name (for display)
        correlation_col: Column name in stats dataframe
        top_n: Number of top layers to return

    Returns:
        Dictionary mapping model name to set of top layer names
    """
    layers = {}
    for model in models:
        if dataset in all_data[model]:
            stats = all_data[model][dataset]['layer_stats']
            sorted_stats = stats.iloc[abs(stats[correlation_col]).argsort()[::-1]]
            layers[model] = set(sorted_stats.head(top_n)['layer'].values)
    return layers

def find_common_layers(layer_sets, models):
    """
    Find layers common to all models.

    Args:
        layer_sets: Dictionary mapping model name to set of layers
        models: List of all model names

    Returns:
        Set of layers common to all models, or None if not all models present
    """
    if len(layer_sets) == len(models):
        return set.intersection(*[layer_sets[model] for model in models])
    return None

for dataset in datasets:
    print(f"\n--- Dataset: {dataset.upper()} ---")

    if dataset == 'drum_loops':
        # Only BPM for drums
        bpm_layers = get_top_layers_for_property(all_data, models, dataset, 'BPM', 'bpm_correlation')
        bpm_common = find_common_layers(bpm_layers, models)

        if bpm_common is not None:
            print(f"  BPM-sensitive layers common to ALL models: {sorted(bpm_common) if bpm_common else 'None'}")
    else:
        # BPM, Pitch Hz, and Pitch Class for pitched content
        bpm_layers = get_top_layers_for_property(all_data, models, dataset, 'BPM', 'bpm_correlation')
        pitch_hz_layers = get_top_layers_for_property(all_data, models, dataset, 'Pitch Hz', 'pitch_hz_correlation')
        bpm_common = find_common_layers(bpm_layers, models)
        pitch_hz_common = find_common_layers(pitch_hz_layers, models)

        if bpm_common is not None:
            print(f"  BPM-sensitive layers common to ALL models: {sorted(bpm_common) if bpm_common else 'None'}")
            print(f"  Pitch Hz-sensitive layers common to ALL models: {sorted(pitch_hz_common) if pitch_hz_common else 'None'}")

import re
from scipy.stats import rankdata

def kendalls_w(rank_matrix):
    """
    Kendall's W (coefficient of concordance) for an (n_raters, n_items) rank matrix.
    0 = models disagree completely on layer ordering, 1 = perfect agreement.
    """
    m, n = rank_matrix.shape
    R = rank_matrix.sum(axis=0)
    S = np.sum((R - R.mean()) ** 2)
    return 12 * S / (m ** 2 * (n ** 3 - n))

def permutation_test_w(rank_matrix, n_perm=5000, rng=None):
    """
    Empirical p-value for observed Kendall's W under the null that each model's
    ranking is independent (permute each model's ranks independently, n_perm times).
    """
    rng = rng or np.random.default_rng(42)
    observed_w = kendalls_w(rank_matrix)
    count = 0
    for _ in range(n_perm):
        permuted = np.array([rng.permutation(row) for row in rank_matrix])
        if kendalls_w(permuted) >= observed_w:
            count += 1
    p_value = (count + 1) / (n_perm + 1)
    return observed_w, p_value

def layer_sort_key(layer_name):
    match = re.search(r'net\.(\d+)', layer_name)
    return int(match.group(1)) if match else -1

def get_layer_r_map(model, dataset, corr_col):
    """{layer: |r|} for one (model, dataset) pair, or None if that combo/column doesn't exist."""
    if dataset not in all_data.get(model, {}):
        return None
    stats = all_data[model][dataset]['layer_stats']
    if corr_col not in stats.columns:
        return None
    return dict(zip(stats['layer'], stats[corr_col].abs()))

def consistency_test(rater_ids, layer_r_maps, top_n=5):
    """
    Generic Kendall's W + permutation test over any set of 'raters' (models, datasets,
    or model x dataset combos) ranking the same layers by |r|.
    """
    if len(rater_ids) < 2:
        return None

    common_layers = sorted(
        set.intersection(*[set(m.keys()) for m in layer_r_maps]),
        key=layer_sort_key
    )
    if len(common_layers) < 2:
        return None

    r_matrix = np.array([[m[layer] for layer in common_layers] for m in layer_r_maps])
    rank_matrix = np.array([rankdata(-row, method='average') for row in r_matrix])  # strongest = rank 1

    observed_w, p_value = permutation_test_w(rank_matrix)

    mean_rank = rank_matrix.mean(axis=0)
    consensus_order = np.argsort(mean_rank)

    # Strict agreement: layers that land in EVERY rater's own top-N
    per_rater_top_n = [set(np.array(common_layers)[np.argsort(rank_matrix[i])[:top_n]])
                        for i in range(len(rater_ids))]
    strict_agreement = set.intersection(*per_rater_top_n)

    return {
        'rater_ids': rater_ids,
        'common_layers': common_layers,
        'rank_matrix': rank_matrix,
        'mean_rank': mean_rank,
        'consensus_order': consensus_order,
        'W': observed_w,
        'p': p_value,
        'strict_agreement': strict_agreement,
    }

def print_consistency_result(title, res, top_n=5):
    print(f"\n--- {title} ---")
    print(f"  Kendall's W = {res['W']:.4f}, permutation p = {res['p']:.4f} "
          f"(n_layers={len(res['common_layers'])}, n_raters={len(res['rater_ids'])})")
    print(f"  Top {top_n} consensus layers (lowest mean rank across raters):")
    for idx in res['consensus_order'][:top_n]:
        layer = res['common_layers'][idx]
        per_rater_ranks = ", ".join(f"{r}=rank {int(res['rank_matrix'][i, idx])}"
                                     for i, r in enumerate(res['rater_ids']))
        print(f"    {layer}: mean rank {res['mean_rank'][idx]:.1f}  ({per_rater_ranks})")
    if res['strict_agreement']:
        print(f"  Layers in EVERY rater's own top-{top_n}: {sorted(res['strict_agreement'], key=layer_sort_key)}")
    else:
        print(f"  Layers in EVERY rater's own top-{top_n}: None")

def bonferroni_summary(results, key_fmt):
    if not results:
        return
    corrected_alpha = 0.05 / len(results)
    p_values = {key_fmt(k): r['p'] for k, r in results.items()}
    print(f"\nCorrected significance threshold: {corrected_alpha}")
    print(f"All tests significant? {all(p < corrected_alpha for p in p_values.values())}, {p_values}")

pitch_datasets = ['strings', 'vocals', 'stimuli']       # drum_loops has no pitch signal
bpm_datasets = ['strings', 'drum_loops', 'vocals', 'stimuli']

all_combo_results = {}
for property_name, corr_col, candidate_datasets in [('Pitch Hz', 'pitch_hz_correlation', pitch_datasets),
                                                      ('BPM', 'bpm_correlation', bpm_datasets)]:
    rater_ids, layer_r_maps = [], []
    for model in models:
        for dataset in candidate_datasets:
            m = get_layer_r_map(model, dataset, corr_col)
            if m is not None:
                rater_ids.append(f"{model}/{dataset}")
                layer_r_maps.append(m)
    res = consistency_test(rater_ids, layer_r_maps, top_n=8)
    if res is None:
        continue
    all_combo_results[property_name] = res
    print_consistency_result(f"ALL COMBOS / {property_name}", res, top_n=8)

bonferroni_summary(all_combo_results, lambda k: k)

import re

def layer_to_section(layer_name: str) -> str:
    """
    Map layer name to section (early/middle/late) based on layer index.
    RAVE has ~22 layers: early (0-7), middle (8-14), late (15+)
    """
    match = re.search(r'net\.(\d+)', layer_name)
    if match:
        layer_idx = int(match.group(1))
        if layer_idx <= 7:
            return 'early'
        elif layer_idx <= 14:
            return 'middle'
        else:
            return 'late'
    return 'unknown'

# Flatten to list of dicts
layer_correlations = []
for model in models:
    for dataset in datasets:
        if dataset in all_data[model]:
            stats = all_data[model][dataset]['layer_stats']
            for _, row in stats.iterrows():
                layer_correlations.append({
                    'model': model,
                    'dataset': dataset,
                    'section': layer_to_section(row['layer']),
                    'cluster': row['layer'],  # Using layer name as cluster identifier
                    'pitch_mean_corr': abs(row['pitch_hz_correlation']) if dataset != 'drum_loops' else np.nan,
                    'bpm_mean_corr': abs(row['bpm_correlation']),
                })

# Create DataFrame
layer_df = pd.DataFrame(layer_correlations)

# =============================================================================
layer_df['mean_r'] = layer_df[['pitch_mean_corr', 'bpm_mean_corr']].mean(axis=1, skipna=True)

for model in models:
    model_df = layer_df[layer_df['model'] == model]
    layer_means = (model_df.groupby('cluster')['mean_r']
                   .mean()
                   .sort_index(key=lambda idx: idx.str.extract(r'net\.(\d+)')[0].astype(int)))

# =============================================================================
# Plot mean r per layer per model, split by pitch vs bpm
# =============================================================================
layer_order = (layer_df['cluster'].drop_duplicates()
               .sort_values(key=lambda idx: idx.str.extract(r'net\.(\d+)')[0].astype(int))
               .tolist())

def plot_mean_r(group_col, group_values, title_suffix, output_name):
    """
    Plot mean r per layer on a single axis: one colour per source (model,
    dataset, or 'all' if pooled), with Pitch Hz as a solid circle-marked line
    and BPM as a dashed square-marked line in the same colour.
    """
    if group_values is None:
        group_values = ['all']

    color_cycle = plt.rcParams['axes.prop_cycle'].by_key()['color']
    colors = {value: color_cycle[i % len(color_cycle)] for i, value in enumerate(group_values)}

    fig, ax = plt.subplots(figsize=(14, 7))

    for value in group_values:
        sub_df = layer_df if group_col is None else layer_df[layer_df[group_col] == value]
        pitch_means = sub_df.groupby('cluster')['pitch_mean_corr'].mean().reindex(layer_order)
        bpm_means = sub_df.groupby('cluster')['bpm_mean_corr'].mean().reindex(layer_order)
        color = colors[value]
        ax.plot(layer_order, pitch_means.values, marker='o', linestyle='-',
                color=color, label=f'{value} — Pitch Hz')
        ax.plot(layer_order, bpm_means.values, marker='x', linestyle='--',
                color=color, label=f'{value} — BPM')

    ax.set_xlabel('Layer')
    ax.set_ylabel('Mean r')
    ax.set_title(f'Mean r per layer {title_suffix}')
    ax.legend(ncol=2, fontsize=9)
    ax.tick_params(axis='x', rotation=90)

    fig.tight_layout()

    output_png = Path(__file__).parent / output_name
    fig.savefig(output_png, dpi=150)
    plt.close(fig)
    print(f"\n✓ Saved plot to {output_png}")

plot_mean_r('model', models, 'per model', 'mean_r_per_layer_by_model.png')
plot_mean_r('dataset', datasets, 'per dataset', 'mean_r_per_layer_by_dataset.png')
plot_mean_r(None, None, '(all models × datasets pooled)', 'mean_r_per_layer_all.png')


def plot_mean_r_split_by_combo(output_name='mean_r_per_layer_split_by_combo.png'):
    """
    Plot mean r per layer with Pitch Hz and BPM on separate panels, and every
    (model, dataset) combo drawn as its own line (no averaging within model
    or dataset).
    """
    combos = (layer_df[['model', 'dataset']]
              .drop_duplicates()
              .sort_values(['model', 'dataset'])
              .apply(tuple, axis=1)
              .tolist())

    color_cycle = plt.rcParams['axes.prop_cycle'].by_key()['color']
    colors = {combo: color_cycle[i % len(color_cycle)] for i, combo in enumerate(combos)}

    fig, axes = plt.subplots(2, 1, figsize=(10, 10), sharex=True, sharey=True)

    for ax, (prop_label, corr_col) in zip(axes, [('Pitch Hz', 'pitch_mean_corr'),
                                                   ('BPM', 'bpm_mean_corr')]):
        for combo in combos:
            model, dataset = combo
            sub_df = layer_df[(layer_df['model'] == model) & (layer_df['dataset'] == dataset)]
            means = sub_df.groupby('cluster')[corr_col].mean().reindex(layer_order)
            if means.notna().sum() == 0:
                continue
            ax.plot([i.replace("aligned.branches.","") for i in layer_order], means.values, marker='o', linestyle='-',
                    color=colors[combo], label=f'{model}/{dataset}')

        ax.set_xlabel('Layer')
        ax.set_title(prop_label)
        ax.tick_params(axis='x', rotation=90)
        ax.grid(alpha=0.25)

    axes[0].set_ylabel('Mean r')

    # Legend combined across both panels: a combo missing pitch data (e.g.
    # drum_loops) only has a line on the BPM panel, so axes[0] alone
    # wouldn't have a handle for it.
    handles_by_label = {}
    for ax in axes:
        for handle, label in zip(*ax.get_legend_handles_labels()):
            handles_by_label[label] = handle
    ordered_labels = [f'{model}/{dataset}' for model, dataset in combos if f'{model}/{dataset}' in handles_by_label]
    axes[0].legend([handles_by_label[l] for l in ordered_labels], ordered_labels,
                   fontsize=8, loc='upper right')

    fig.suptitle('Mean r per layer, split by property, every model × dataset combo')

    fig.tight_layout()

    output_png = Path(__file__).parent / output_name
    fig.savefig(output_png, dpi=150)
    plt.close(fig)
    print(f"\n✓ Saved plot to {output_png}")


plot_mean_r_split_by_combo()
