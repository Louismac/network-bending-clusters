

import pandas as pd
import numpy as np
from pathlib import Path
from scipy import stats
from typing import Dict, List, Optional, Tuple, Callable
import warnings
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

warnings.filterwarnings('ignore', category=RuntimeWarning)


# =============================================================================
# CONFIGURATION
# =============================================================================

AUDIO_FEATURES = [
    'spectral_centroid_mean', 'spectral_centroid_std',
    'spectral_rolloff_mean', 'spectral_bandwidth_mean',
    'rms_energy_mean', 'rms_energy_std',
    'zero_crossing_rate_mean', 'bpm',
    'pitch_median_hz', 'pitch_std_hz'  # CREPE-based, NaN for drum_loops model
]

FEATURE_LABELS = {
    'spectral_centroid_mean': 'Brightness',
    'spectral_centroid_std': 'Brightness stability',
    'spectral_rolloff_mean': 'High-freq content',
    'spectral_bandwidth_mean': 'Spectral width',
    'rms_energy_mean': 'Loudness',
    'rms_energy_std': 'Loudness stability',
    'zero_crossing_rate_mean': 'Noisiness',
    'bpm': 'Tempo',
    'pitch_median_hz': 'Pitch (median)',
    'pitch_std_hz': 'Pitch stability',
}

POSITIONS = ['early', 'middle', 'late']


# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================

def format_significance(p: float) -> str:
    """Return significance stars based on p-value."""
    if p < 0.001:
        return '***'
    elif p < 0.01:
        return '**'
    elif p < 0.05:
        return '*'
    return ''


def print_section_header(title: str, char: str = '=', width: int = 80):
    """Print a formatted section header."""
    print()
    print(char * width)
    print(title)
    print(char * width)
    print()


def print_subsection_header(title: str, char: str = '-', width: int = 80):
    """Print a formatted subsection header."""
    print()
    print(char * width)
    print(title)
    print(char * width)
    print()


def report_cohens_d_comparison(
    methods: List[str],
    get_values_fn: Callable[[str, str, str], Optional[float]],
    metric_name: str = "metric",
    header_text: Optional[str] = None
) -> None:
    """
    Print Cohen's d effect size comparisons between methods.

    Args:
        methods: List of method names to compare
        get_values_fn: Function(method, position, feature) -> value or None
        metric_name: Name of metric for display (e.g., "efficiency", "|r|")
        header_text: Optional header description
    """
    if header_text:
        print_subsection_header(header_text)
        print("Cohen's d: |d|<0.2=negligible, 0.2-0.5=small, 0.5-0.8=medium, >=0.8=large")
        print(f"Positive d means first method has higher {metric_name}")
        print()

    for i, method_a in enumerate(methods):
        for method_b in methods[i+1:]:
            print(f"  {method_a} vs {method_b}:")

            # Collect values across all position/feature combos
            vals_a, vals_b = [], []
            for position in POSITIONS:
                for feature in AUDIO_FEATURES:
                    val_a = get_values_fn(method_a, position, feature)
                    val_b = get_values_fn(method_b, position, feature)
                    if val_a is not None and val_b is not None:
                        vals_a.append(val_a)
                        vals_b.append(val_b)

            if len(vals_a) >= 3:
                d = compute_cohens_d(np.array(vals_a), np.array(vals_b))
                interp = interpret_cohens_d(d)
                mean_a, mean_b = np.mean(vals_a), np.mean(vals_b)
                print(f"    Overall: d={d:+.3f} ({interp})")
                print(f"             mean {metric_name}: {method_a[:12]}={mean_a:.4f}, {method_b[:12]}={mean_b:.4f}")

            # By position
            for position in POSITIONS:
                pos_vals_a, pos_vals_b = [], []
                for feature in AUDIO_FEATURES:
                    val_a = get_values_fn(method_a, position, feature)
                    val_b = get_values_fn(method_b, position, feature)
                    if val_a is not None and val_b is not None:
                        pos_vals_a.append(val_a)
                        pos_vals_b.append(val_b)

                if len(pos_vals_a) >= 3:
                    d = compute_cohens_d(np.array(pos_vals_a), np.array(pos_vals_b))
                    interp = interpret_cohens_d(d)
                    print(f"    {position:8s}: d={d:+.3f} ({interp})")

            print()


# =============================================================================
# DATA LOADING
# =============================================================================

import re as _re

def _layer_from_output_file(output_file: str) -> str:
    """Parse the layer name from an output_file path like sample_0001/crosslayer_early_cluster0_scale_0.wav."""
    stem = Path(output_file).stem
    # cross-layer cluster: crosslayer_{section}_{cluster_n}_...
    m = _re.match(r'crosslayer_(early|middle|late)_(random_)?cluster\d+', stem)
    if m:
        return f'cross_layer_{m.group(1)}'
    # random percentage layer: random_{layer}_{pct}pct_...
    m = _re.match(r'random_(.+?)_\d+pct_', stem)
    if m:
        return m.group(1)
    return None


def load_all_experiment_data(base_dir: Path) -> pd.DataFrame:
    """Load all experiment results from audio_analysis_all.csv.

    Expects base_dir/audio_analysis_all.csv produced by analyse_rendered_audio.py.
    Derives the `layer` column from output_file since it is not written by the
    audio analysis step.
    """
    csv_path = base_dir / 'audio_analysis_all.csv'
    if not csv_path.exists():
        raise FileNotFoundError(f"audio_analysis_all.csv not found in {base_dir}")

    df = pd.read_csv(csv_path)

    # layer is not produced by analyse_rendered_audio — derive from filename
    df['layer'] = df['output_file'].map(_layer_from_output_file)

    # Drop duplicate rows
    dedup_cols = ['model', 'dataset', 'audio_index', 'cluster_type', 'cluster_id',
                  'bend_type', 'scale_factor', 'noise_scale']
    dedup_cols = [c for c in dedup_cols if c in df.columns]
    n_before = len(df)
    df = df.drop_duplicates(subset=dedup_cols, keep='first')
    if len(df) != n_before:
        print(f"Removed {n_before - len(df)} duplicate rows")

    print(f"Loaded {len(df)} rows from {csv_path}")
    return df


def compute_deltas(df: pd.DataFrame) -> pd.DataFrame:
    """Compute feature deltas from decoded baseline."""
    df = df.copy()

    for feat in AUDIO_FEATURES:
        decoded_col = f'decoded_{feat}'
        out_col = f'out_{feat}'
        delta_col = f'delta_{feat}'

        if decoded_col in df.columns and out_col in df.columns:
            df[delta_col] = df[out_col] - df[decoded_col]

    return df


def layer_name_to_position(layer_name: str) -> str:
    """
    Map a layer name to a position (early/middle/late).
    """
    layer_lower = layer_name.lower()

    if 'early' in layer_lower:
        return 'early'
    elif 'middle' in layer_lower:
        return 'middle'
    elif 'late' in layer_lower:
        return 'late'

    import re
    match = re.search(r'\.(\d+)(?:$|[._])', layer_name)
    if match:
        layer_idx = int(match.group(1))
        if layer_idx <= 7:
            return 'early'
        elif layer_idx <= 14:
            return 'middle'
        else:
            return 'late'

    return None


def extract_position(df: pd.DataFrame) -> pd.DataFrame:
    """Extract layer position (early/middle/late) from various column formats."""
    df = df.copy()

    if 'position' not in df.columns or df['position'].isna().all():
        if 'layer' in df.columns:
            df['position'] = df['layer'].str.extract(r'(early|middle|late)')[0]
            missing_mask = df['position'].isna()
            if missing_mask.any():
                df.loc[missing_mask, 'position'] = df.loc[missing_mask, 'layer'].apply(layer_name_to_position)
        elif 'cluster_id' in df.columns:
            df['position'] = df['cluster_id'].str.extract(r'(early|middle|late)')[0]

    return df


def normalise_selection_method(df: pd.DataFrame) -> pd.DataFrame:
    """Normalise cluster_type to a standard selection_method column."""
    df = df.copy()

    if 'cluster_type' in df.columns:
        method_map = {
            'cross_layer': 'cross_layer_cluster',
            'random_cross_layer': 'random_matched',
            'within_layer': 'within_layer_cluster',
            'random_percentage': 'random_percentage'
        }
        df['selection_method'] = df['cluster_type'].map(method_map).fillna(df['cluster_type'])
    else:
        df['selection_method'] = 'unknown'

    return df


def filter_by_model_dataset(
    df: pd.DataFrame,
    models: Optional[List[str]] = None,
    datasets: Optional[List[str]] = None
) -> pd.DataFrame:
    """Filter data to only include specific models and/or datasets."""
    df = df.copy()

    if models is not None and 'model' in df.columns:
        n_before = len(df)
        df = df[df['model'].isin(models)]
        print(f"Filtered by models {models}: {n_before} -> {len(df)} rows")

    if datasets is not None and 'dataset' in df.columns:
        n_before = len(df)
        df = df[df['dataset'].isin(datasets)]
        print(f"Filtered by datasets {datasets}: {n_before} -> {len(df)} rows")

    return df

def filter_random_percentage(df: pd.DataFrame, percentage: int = 50) -> pd.DataFrame:
    """Filter random_percentage data to only include a single percentage value."""
    df = df.copy()

    is_random_pct = df['selection_method'] == 'random_percentage'

    if not is_random_pct.any():
        return df

    if 'neuron_percentage' in df.columns:
        keep_mask = ~is_random_pct | (df['neuron_percentage'] == percentage)
    else:
        keep_mask = ~is_random_pct | df['cluster_id'].str.endswith(f'_{percentage}pct')

    n_before = is_random_pct.sum()
    n_after = (is_random_pct & keep_mask).sum()
    print(f"Filtered random_percentage: {n_before} -> {n_after} rows (keeping {percentage}% only)")

    return df[keep_mask].copy()

def filter_in_distribution(df: pd.DataFrame, in_distribution:bool = True) -> pd.DataFrame:
    df = df.copy()

    matched_pairs = {
        ('drum_loops', 'drum_loops'),
        ('strings', 'strings'),
        ('taylor_vocal', 'vocals'),
    }

    # Filter DataFrame to only matched combinations
    mask = df.apply(lambda row: (row['model'], row['dataset']) in matched_pairs, axis=1)
    if in_distribution:
        return df[mask].copy()
    else:
        return df[~mask].copy()

def prepare_data(
    base_dir: Path,
    models: Optional[List[str]] = None,
    datasets: Optional[List[str]] = None,
    random_percentage: int = 100,
    in_distribution: bool = None
) -> pd.DataFrame:
    """Load and prepare all experiment data."""
    print("Loading experiment data...")
    df = load_all_experiment_data(base_dir)

    print(f"Loaded {len(df)} experiments")
    df = df.dropna(subset="scale_factor")
    print("df.dropna(subset=\"scale_factor\")", df.shape)   
    df = filter_by_model_dataset(df, models=models, datasets=datasets)
    print("filter_by_model_dataset", df.shape)
    df = normalise_selection_method(df)

    #only keep 100% layers
    df = filter_random_percentage(df, percentage=random_percentage)
    print("filter_random_percentage", df.shape)

    if not in_distribution is None:
        df = filter_in_distribution(df, in_distribution)
    
    df = compute_deltas(df)
    df = extract_position(df)
    if 'scale_factor' in df.columns:
        df['signed_distance'] = df['scale_factor'] - 1

    if 'selection_method' in df.columns:
        print(f"Selection methods: {df['selection_method'].value_counts().to_dict()}")
    if 'position' in df.columns:
        print(f"Positions: {df['position'].value_counts().to_dict()}")
    if 'bend_type' in df.columns:
        print(f"Bend types: {df['bend_type'].value_counts().to_dict()}")

    if 'n_neurons_affected' in df.columns and 'selection_method' in df.columns:
        print("\nAverage neurons per cluster/layer by method:")
        for method in df['selection_method'].dropna().unique():
            method_df = df[df['selection_method'] == method]
            cluster_neurons = method_df.groupby('cluster_id')['n_neurons_affected'].first()
            mean_neurons = cluster_neurons.mean()
            std_neurons = cluster_neurons.std()
            n_clusters = len(cluster_neurons)
            print(f"  {method}: {mean_neurons:.1f} ± {std_neurons:.1f} neurons "
                  f"(n={n_clusters} clusters/layers)")

    return df


# =============================================================================
# CORE METRIC FUNCTIONS
# =============================================================================

def compute_controllability(
    subset_df: pd.DataFrame, 
    feature: str, 
    feature_std: Optional[float] = None
) -> Tuple[float, float, float, float]:
    """
    Compute controllability and magnitude metrics for a neuron subset.
    
    Parameters
    ----------
    subset_df : pd.DataFrame
        DataFrame containing scale_factor, delta_{feature} columns
    feature : str
        Name of the feature to analyse
    feature_std : float, optional
        Standard deviation of the feature for normalisation.
        If None, magnitude is not standardised across features.
    
    Returns
    -------
    r : float
        Pearson correlation between log(scale_factor) and delta (controllability)
    p : float
        p-value for the correlation
    magnitude : float
        Mean |delta| per unit log-scale intervention, standardised by feature_std
    """
    
    # Filter to scale bend type only
    scale_df = subset_df[subset_df['bend_type'] == 'scale'].copy()
    if len(scale_df) < 5:
        return np.nan, np.nan, np.nan, np.nan
    
    delta_col = f'delta_{feature}'
    if delta_col not in scale_df.columns or 'scale_factor' not in scale_df.columns:
        return np.nan, np.nan, np.nan, np.nan
    
    # Remove scale_factor == 1 (no intervention) and scale_factor <= 0 (can't log)
    valid = scale_df[['scale_factor', delta_col]].dropna()
    valid = valid[(valid['scale_factor'] != 1) & (valid['scale_factor'] > 0)]
    
    if len(valid) < 5:
        return np.nan, np.nan, np.nan, np.nan
    
    # Compute log-scaled signed distance (symmetric around 1)
    # log(2) = +0.69, log(0.5) = -0.69 (symmetric)
    log_distance = np.log(valid['scale_factor'])
    abs_log_distance = np.abs(log_distance)
    deltas = valid[delta_col]
    
    # Controllability: correlation between log(scale_factor) and delta
    r, p = stats.pearsonr(log_distance, deltas)
    
    # Magnitude: mean |delta| per unit log-scale intervention
    # This captures "how much effect per unit of scaling" 
    raw_magnitude = (deltas.abs() / abs_log_distance).mean()
    
    # Standardised magnitude (comparable across features)
    if feature_std is not None and feature_std > 0:
        magnitude = raw_magnitude / feature_std
    else:
        magnitude = raw_magnitude
    
    return r, p, magnitude


def compute_efficiency(
    subset_df: pd.DataFrame, 
    feature: str, 
    feature_std: Optional[float] = None
) -> float:
    """
    Compute efficiency = |standardised effect| / n_neurons_affected / |log(scale_factor)|.
    
    This captures "how much effect per neuron per unit of scaling intervention".
    
    Parameters
    ----------
    subset_df : pd.DataFrame
        DataFrame containing scale_factor, delta_{feature}, n_neurons_affected columns
    feature : str
        Name of the feature to analyse
    feature_std : float, optional
        Standard deviation of the feature for normalisation.
    
    Returns
    -------
    efficiency : float
        Mean standardised absolute effect per neuron per unit log-scale intervention
    """
    
    if 'n_neurons_affected' not in subset_df.columns:
        return np.nan
    
    delta_col = f'delta_{feature}'
    if delta_col not in subset_df.columns or 'scale_factor' not in subset_df.columns:
        return np.nan
    
    valid = subset_df[[delta_col, 'n_neurons_affected', 'scale_factor']].dropna()
    valid = valid[
        (valid['n_neurons_affected'] > 0) & 
        (valid['scale_factor'] != 1) & 
        (valid['scale_factor'] > 0)
    ]
    
    if len(valid) == 0:
        return np.nan
    
    abs_log_distance = np.abs(np.log(valid['scale_factor']))
    deltas = valid[delta_col].abs()
    
    # Standardise by feature std if provided
    if feature_std is not None and feature_std > 0:
        deltas = deltas / feature_std
    
    # Efficiency: effect per neuron per unit log-scale
    efficiency = (deltas / valid['n_neurons_affected'] / abs_log_distance).mean()
    
    return efficiency




def compute_cohens_d(group1: np.ndarray, group2: np.ndarray) -> float:
    """
    Compute Cohen's d effect size between two groups.

    Returns:
        Cohen's d (positive if group1 > group2)
    """
    group1 = np.array(group1)
    group2 = np.array(group2)

    group1 = group1[~np.isnan(group1)]
    group2 = group2[~np.isnan(group2)]

    if len(group1) < 2 or len(group2) < 2:
        return np.nan

    mean1, mean2 = np.mean(group1), np.mean(group2)
    var1, var2 = np.var(group1, ddof=1), np.var(group2, ddof=1)
    n1, n2 = len(group1), len(group2)

    pooled_std = np.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))

    if pooled_std == 0:
        return np.nan

    return (mean1 - mean2) / pooled_std


def interpret_cohens_d(d: float) -> str:
    """Return interpretation of Cohen's d magnitude."""
    if np.isnan(d):
        return "n/a"
    abs_d = abs(d)
    if abs_d < 0.2:
        return "negligible"
    elif abs_d < 0.5:
        return "small"
    elif abs_d < 0.8:
        return "medium"
    else:
        return "large"



# =============================================================================
# MAIN REPORT FUNCTIONS
# =============================================================================

def report_activation_vs_controllability(df):
    """
    Compare activation correlations against controllability and magnitude for clusters and layers.
    Reports separately by method type (cross-layer clusters vs whole layers).
    """
    base_dir = Path(__file__).parent
    analysis_dir = base_dir / "analysis_output"

    cluster_corr_path = analysis_dir / "cluster_activation_correlations.csv"
    layer_corr_path = analysis_dir / "layer_activation_correlations.csv"

    if not cluster_corr_path.exists():
        print(f"ERROR: {cluster_corr_path} not found. Run analyse_cross_layer_correlations.py first.")
        return
    if not layer_corr_path.exists():
        print(f"ERROR: {layer_corr_path} not found. Run analyse_universal_42.py first.")
        return

    cluster_corr_df = pd.read_csv(cluster_corr_path)
    layer_corr_df = pd.read_csv(layer_corr_path)

    print_section_header("ACTIVATION CORRELATION VS CONTROLLABILITY & MAGNITUDE")
    print("Comparing activation correlations against bending controllability and magnitude")
    print("Reported separately by selection method")
    print()

    # Compute feature stds for magnitude normalisation
    feature_stds = {}
    for feature in ['pitch_median_hz', 'bpm']:
        delta_col = f'delta_{feature}'
        if delta_col in df.columns:
            feature_stds[feature] = df[delta_col].std()

    # =========================================================================
    # CROSS-LAYER CLUSTER ANALYSIS
    # =========================================================================
    print_subsection_header("CROSS-LAYER CLUSTERS: Activation Corr vs Controllability/Magnitude")

    cluster_results = []
    for _, row in cluster_corr_df.iterrows():
        model = row['model']
        dataset = row['dataset']
        section = row['section']
        cluster = row['cluster']

        if dataset == 'stimuli':
            continue

        cluster_num = cluster.replace('cluster_', '')
        cluster_id = f"{section}_cluster{cluster_num}"

        # PITCH
        pitch_corr_activation = row.get('pitch_mean_corr', np.nan)
        if not np.isnan(pitch_corr_activation) and model != 'drum_loops':
            mask = (
                (df['model'] == model) &
                (df['dataset'] == dataset) &
                (df['cluster_id'] == cluster_id) &
                (df['cluster_type'] == 'cross_layer')
            )
            cluster_df_subset = df[mask]
            if len(cluster_df_subset) > 0:
                r, p, mag = compute_controllability(
                    cluster_df_subset, 'pitch_median_hz', 
                    feature_stds.get('pitch_median_hz')
                ) 
                cluster_results.append({
                    'method': 'cross_layer_cluster',
                    'model': model,
                    'dataset': dataset,
                    'section': section,
                    'cluster': cluster,
                    'feature': 'pitch',
                    'activation_corr': pitch_corr_activation,
                    'controllability_r': r,
                    'controllability_p': p,
                    'magnitude': mag
                })

        # BPM
        bpm_corr_activation = row.get('bpm_mean_corr', np.nan)
        if not np.isnan(bpm_corr_activation):
            mask = (
                (df['model'] == model) &
                (df['dataset'] == dataset) &
                (df['cluster_id'] == cluster_id) &
                (df['cluster_type'] == 'cross_layer')
            )
            cluster_df_subset = df[mask]
            if len(cluster_df_subset) > 0:
                r, p, mag = compute_controllability(
                    cluster_df_subset, 'bpm',
                    feature_stds.get('bpm')
                )
                cluster_results.append({
                    'method': 'cross_layer_cluster',
                    'model': model,
                    'dataset': dataset,
                    'section': section,
                    'cluster': cluster,
                    'feature': 'bpm',
                    'activation_corr': bpm_corr_activation,
                    'controllability_r': r,
                    'controllability_p': p,
                    'magnitude': mag
                })

    cluster_results_df = pd.DataFrame(cluster_results)

    # =========================================================================
    # WHOLE LAYER ANALYSIS
    # =========================================================================
    print_subsection_header("WHOLE LAYERS: Activation Corr vs Controllability/Magnitude")

    layer_results = []
    for _, row in layer_corr_df.iterrows():
        model = row['model']
        dataset = row['dataset']
        section = row['section']
        layer = row['cluster']

        if dataset == 'stimuli':
            continue

        # PITCH
        pitch_corr_activation = row.get('pitch_mean_corr', np.nan)
        if not np.isnan(pitch_corr_activation) and model != 'drum_loops':
            mask = (
                (df['model'] == model) &
                (df['dataset'] == dataset) &
                (df['cluster_id'] == f"{layer}_100pct")
            )
            layer_df_subset = df[mask]

            if len(layer_df_subset) > 0:
                r, p, mag = compute_controllability(
                    layer_df_subset, 'pitch_median_hz',
                    feature_stds.get('pitch_median_hz')
                )
                layer_results.append({
                    'method': 'whole_layer',
                    'model': model,
                    'dataset': dataset,
                    'section': section,
                    'cluster': layer,
                    'feature': 'pitch',
                    'activation_corr': pitch_corr_activation,
                    'controllability_r': r,
                    'controllability_p': p,
                    'magnitude': mag
                })

        # BPM
        bpm_corr_activation = row.get('bpm_mean_corr', np.nan)
        if not np.isnan(bpm_corr_activation):
            mask = (
                (df['model'] == model) &
                (df['dataset'] == dataset) &
                (df['cluster_id'] == f"{layer}_100pct")
            )
            layer_df_subset = df[mask]
            if len(layer_df_subset) > 0:
                r, p, mag = compute_controllability(
                    layer_df_subset, 'bpm',
                    feature_stds.get('bpm')
                )
                layer_results.append({
                    'method': 'whole_layer',
                    'model': model,
                    'dataset': dataset,
                    'section': section,
                    'cluster': layer,
                    'feature': 'bpm',
                    'activation_corr': bpm_corr_activation,
                    'controllability_r': r,
                    'controllability_p': p,
                    'magnitude': mag
                })

    layer_results_df = pd.DataFrame(layer_results)

    # Combine results
    all_results_df = pd.concat([cluster_results_df, layer_results_df], ignore_index=True)
    all_results_df = all_results_df[all_results_df['controllability_r'].notna()]

    output_path = analysis_dir / "activation_vs_controllability_by_method.csv"
    all_results_df.to_csv(output_path, index=False)
    print(f"Saved results to {output_path}")
    print()

    # =========================================================================
    # CORRELATION ANALYSIS BY METHOD
    # =========================================================================
    print_section_header("CORRELATION: Activation vs Controllability/Magnitude BY METHOD")
    print("Does high activation correlation predict high controllability or magnitude?")
    print()

    for method in ['cross_layer_cluster', 'whole_layer']:
        method_df = all_results_df[all_results_df['method'] == method]
        
        print_subsection_header(f"{method.upper().replace('_', ' ')}")
        
        for feature in ['pitch', 'bpm']:
            feat_df = method_df[method_df['feature'] == feature]
            feat_df = feat_df[
                feat_df['controllability_r'].notna() & 
                feat_df['activation_corr'].notna()
            ]
            
            if len(feat_df) >= 5:
                # Activation vs Controllability
                corr_ctrl, p_ctrl = stats.pearsonr(
                    feat_df['activation_corr'].abs(),
                    feat_df['controllability_r'].abs()
                )
                sig_ctrl = format_significance(p_ctrl)
                
                # Activation vs Magnitude
                feat_df_mag = feat_df[feat_df['magnitude'].notna()]
                if len(feat_df_mag) >= 5:
                    corr_mag, p_mag = stats.pearsonr(
                        feat_df_mag['activation_corr'].abs(),
                        feat_df_mag['magnitude']
                    )
                    sig_mag = format_significance(p_mag)
                else:
                    corr_mag, p_mag, sig_mag = np.nan, np.nan, ""
                
                print(f"  {feature.upper():6s}:")
                print(f"    Activation vs |Controllability|: r={corr_ctrl:+.3f}, p={p_ctrl:.4f} {sig_ctrl} (n={len(feat_df)})")
                if not np.isnan(corr_mag):
                    print(f"    Activation vs Magnitude:         r={corr_mag:+.3f}, p={p_mag:.4f} {sig_mag} (n={len(feat_df_mag)})")
                else:
                    print(f"    Activation vs Magnitude:         insufficient data")
            else:
                print(f"  {feature.upper():6s}: insufficient data (n={len(feat_df)})")
        print()

    # =========================================================================
    # SUMMARY COMPARISON
    # =========================================================================
    print_section_header("SUMMARY: Does Encoding Predict Control or Magnitude?")
    print()
    
    summary_rows = []
    for method in ['cross_layer_cluster', 'whole_layer']:
        method_df = all_results_df[all_results_df['method'] == method]
        for feature in ['pitch', 'bpm']:
            feat_df = method_df[method_df['feature'] == feature]
            feat_df = feat_df[
                feat_df['controllability_r'].notna() & 
                feat_df['activation_corr'].notna() &
                feat_df['magnitude'].notna()
            ]
            
            if len(feat_df) >= 5:
                corr_ctrl, p_ctrl = stats.pearsonr(
                    feat_df['activation_corr'].abs(),
                    feat_df['controllability_r'].abs()
                )
                corr_mag, p_mag = stats.pearsonr(
                    feat_df['activation_corr'].abs(),
                    feat_df['magnitude']
                )
                summary_rows.append({
                    'Method': method,
                    'Feature': feature,
                    'n': len(feat_df),
                    'Activation→Control (r)': corr_ctrl,
                    'Activation→Control (p)': p_ctrl,
                    'Activation→Magnitude (r)': corr_mag,
                    'Activation→Magnitude (p)': p_mag
                })
    
    summary_df = pd.DataFrame(summary_rows)
    print(summary_df.to_string(index=False))
    print()
    
    # Overall interpretation
    print_subsection_header("INTERPRETATION")
    for method in ['cross_layer_cluster', 'whole_layer']:
        method_summary = summary_df[summary_df['Method'] == method]
        if len(method_summary) > 0:
            mean_ctrl_r = method_summary['Activation→Control (r)'].mean()
            mean_mag_r = method_summary['Activation→Magnitude (r)'].mean()
            print(f"  {method}:")
            print(f"    Mean correlation (activation → controllability): {mean_ctrl_r:+.3f}")
            print(f"    Mean correlation (activation → magnitude):       {mean_mag_r:+.3f}")
    print()

    # =========================================================================
    # PLOTTING
    # =========================================================================
    _plot_activation_vs_controllability_by_method(all_results_df, analysis_dir)

    return all_results_df


def _plot_activation_vs_controllability_by_method(results_df, output_dir):
    """
    Create scatter plots of activation correlation vs controllability and magnitude,
    separated by method.
    """
    import matplotlib.pyplot as plt
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    methods = ['cross_layer_cluster', 'whole_layer']
    method_labels = ['Cross-Layer Clusters', 'Whole Layers']
    
    for col, (method, method_label) in enumerate(zip(methods, method_labels)):
        method_df = results_df[results_df['method'] == method]
        
        # Top row: Activation vs Controllability
        ax = axes[0, col]
        for feature, marker, color in [('pitch', 'o', 'blue'), ('bpm', 's', 'red')]:
            feat_df = method_df[method_df['feature'] == feature]
            feat_df = feat_df[feat_df['controllability_r'].notna() & feat_df['activation_corr'].notna()]
            
            if len(feat_df) > 0:
                ax.scatter(
                    feat_df['activation_corr'].abs(),
                    feat_df['controllability_r'].abs(),
                    marker=marker, color=color, alpha=0.6,
                    label=f"{feature.upper()} (n={len(feat_df)})"
                )
                
                # Add correlation line
                if len(feat_df) >= 5:
                    corr, p = stats.pearsonr(
                        feat_df['activation_corr'].abs(),
                        feat_df['controllability_r'].abs()
                    )
                    ax.text(0.05, 0.95 - (0.1 if feature == 'bpm' else 0), 
                           f"{feature}: r={corr:.3f}", 
                           transform=ax.transAxes, fontsize=9,
                           color=color)
        
        ax.set_xlabel('|Activation Correlation|')
        ax.set_ylabel('|Controllability|')
        ax.set_title(f'{method_label}\nActivation vs Controllability')
        ax.legend(loc='lower right')
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        
        # Bottom row: Activation vs Magnitude
        ax = axes[1, col]
        for feature, marker, color in [('pitch', 'o', 'blue'), ('bpm', 's', 'red')]:
            feat_df = method_df[method_df['feature'] == feature]
            feat_df = feat_df[feat_df['magnitude'].notna() & feat_df['activation_corr'].notna()]
            
            if len(feat_df) > 0:
                ax.scatter(
                    feat_df['activation_corr'].abs(),
                    feat_df['magnitude'],
                    marker=marker, color=color, alpha=0.6,
                    label=f"{feature.upper()} (n={len(feat_df)})"
                )
                
                # Add correlation line
                if len(feat_df) >= 5:
                    corr, p = stats.pearsonr(
                        feat_df['activation_corr'].abs(),
                        feat_df['magnitude']
                    )
                    ax.text(0.05, 0.95 - (0.1 if feature == 'bpm' else 0), 
                           f"{feature}: r={corr:.3f}", 
                           transform=ax.transAxes, fontsize=9,
                           color=color)
        
        ax.set_xlabel('|Activation Correlation|')
        ax.set_ylabel('Magnitude')
        ax.set_title(f'{method_label}\nActivation vs Magnitude')
        ax.legend(loc='lower right')
        ax.set_xlim(0, 1)
    
    plt.tight_layout()
    
    output_path = output_dir / "activation_vs_controllability_magnitude_by_method.png"
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"Saved plot to {output_path}")
    plt.close()




def report_best_of_k_validated(
    df: pd.DataFrame,
    methods: List[str],
    test_fraction: float = 0.3,
    random_state: int = 42
):
    """
    Report BEST-OF-K with train/test validation, selecting by both controllability and magnitude.

    This mimics real-world usage: clusters are selected on training data,
    then evaluated on held-out test data (new material).
    
    Reports two selection strategies:
    - Select by controllability: "Which subset gives most predictable control?"
    - Select by magnitude: "Which subset gives largest effects?"
    """
    print_section_header("VALIDATED BEST-OF-K ANALYSIS (Train/Test Split)")
    print(f"Split: {100*(1-test_fraction):.0f}% train (selection) / {100*test_fraction:.0f}% test (evaluation)")
    print()

    p = POSITIONS.copy()
    p.append("ALL")

    # Store results for both selection strategies
    all_results = []

    # =========================================================================
    # PART 1: SELECT BY CONTROLLABILITY
    # =========================================================================
    print_section_header("SELECTION BY CONTROLLABILITY")
    print("Subsets selected for highest |r| on train data")
    print("Reports: controllability and magnitude of that subset on test data")
    print()

    for position in p:
        print_subsection_header(f"{position.upper()} LAYERS")

        header = f"  {'Feature':<22s} |"
        for m in methods:
            header += f"  {m[:18]:^18s}  |"
        print(header)

        subheader = f"  {'':<22s} |"
        for m in methods:
            subheader += f"  {'|r|':>5s} {'Mag':>5s} {'Eff':>5s} |"
        print(subheader)
        print("  " + "-" * (24 + 21 * len(methods)))

        for feature in AUDIO_FEATURES:
            label = FEATURE_LABELS.get(feature, feature)[:22]
            row = f"  {label:<22s} |"

            for method in methods:
                result = compute_best_of_k_validated(
                    df, method, position, feature, 
                    test_fraction, random_state,
                    rank_by="controllability"
                )

                all_results.append({
                    'position': position,
                    'feature': feature,
                    'method': method,
                    'rank_by': 'controllability',
                    'train_r': result['train_r'],
                    'test_r': result['test_r'],
                    'train_mag': result['train_mag'],
                    'test_mag': result['test_mag'],
                    'train_eff': result['train_eff'],
                    'test_eff': result['test_eff'],
                    'cluster': result['best_cluster'],
                    'n_clusters': result['n_clusters']
                })

                if np.isnan(result['test_r']):
                    row += f"  {'n/a':>5s} {'n/a':>5s} {'n/a':>5s} |"
                else:
                    r_str = f"{abs(result['test_r']):.2f}"
                    mag_str = f"{result['test_mag']:.2f}" if not np.isnan(result['test_mag']) else "n/a"
                    eff_str = f"{result['test_eff']:.3f}" if not np.isnan(result['test_eff']) else "n/a"
                    row += f"  {r_str:>5s} {mag_str:>5s} {eff_str:>5s} |"

            print(row)

        # Mean row
        row = f"  {'Mean':<22s} |"
        for m in methods:
            method_results = [r for r in all_results 
                            if r['method'] == m and r['position'] == position 
                            and r['rank_by'] == 'controllability']
            mean_r = np.nanmean([abs(r['test_r']) for r in method_results])
            mean_mag = np.nanmean([r['test_mag'] for r in method_results])
            mean_eff = np.nanmean([r['test_eff'] for r in method_results])
            row += f"  {mean_r:>5.2f} {mean_mag:>5.2f} {mean_eff:>5.3f} |"
        print(row)
        print()

    # =========================================================================
    # PART 2: SELECT BY MAGNITUDE
    # =========================================================================
    print_section_header("SELECTION BY MAGNITUDE")
    print("Subsets selected for highest magnitude on train data")
    print("Reports: controllability and magnitude of that subset on test data")
    print()

    for position in p:
        print_subsection_header(f"{position.upper()} LAYERS")

        header = f"  {'Feature':<22s} |"
        for m in methods:
            header += f"  {m[:18]:^18s}  |"
        print(header)

        subheader = f"  {'':<22s} |"
        for m in methods:
            subheader += f"  {'|r|':>5s} {'Mag':>5s} {'Eff':>5s} |"
        print(subheader)
        print("  " + "-" * (24 + 21 * len(methods)))

        for feature in AUDIO_FEATURES:
            label = FEATURE_LABELS.get(feature, feature)[:22]
            row = f"  {label:<22s} |"

            for method in methods:
                result = compute_best_of_k_validated(
                    df, method, position, feature, 
                    test_fraction, random_state,
                    rank_by="magnitude"
                )

                all_results.append({
                    'position': position,
                    'feature': feature,
                    'method': method,
                    'rank_by': 'magnitude',
                    'train_r': result['train_r'],
                    'test_r': result['test_r'],
                    'train_mag': result['train_mag'],
                    'test_mag': result['test_mag'],
                    'train_eff': result['train_eff'],
                    'test_eff': result['test_eff'],
                    'cluster': result['best_cluster'],
                    'n_clusters': result['n_clusters']
                })

                if np.isnan(result['test_mag']):
                    row += f"  {'n/a':>5s} {'n/a':>5s} {'n/a':>5s} |"
                else:
                    r_str = f"{abs(result['test_r']):.2f}" if not np.isnan(result['test_r']) else "n/a"
                    mag_str = f"{result['test_mag']:.2f}"
                    eff_str = f"{result['test_eff']:.3f}" if not np.isnan(result['test_eff']) else "n/a"
                    row += f"  {r_str:>5s} {mag_str:>5s} {eff_str:>5s} |"

            print(row)

        # Mean row
        row = f"  {'Mean':<22s} |"
        for m in methods:
            method_results = [r for r in all_results 
                            if r['method'] == m and r['position'] == position 
                            and r['rank_by'] == 'magnitude']
            mean_r = np.nanmean([abs(r['test_r']) for r in method_results])
            mean_mag = np.nanmean([r['test_mag'] for r in method_results])
            mean_eff = np.nanmean([r['test_eff'] for r in method_results])
            row += f"  {mean_r:>5.2f} {mean_mag:>5.2f} {mean_eff:>5.3f} |"
        print(row)
        print()

    results_df = pd.DataFrame(all_results)

    # =========================================================================
    # PART 3: SELECTION BIAS ANALYSIS
    # =========================================================================
    print_section_header("SELECTION BIAS ANALYSIS")
    print("Bias = Train metric - Test metric (positive means overestimation)")
    print()

    for rank_by in ['controllability', 'magnitude']:
        print_subsection_header(f"Selection by {rank_by}")
        
        metric_col = 'test_r' if rank_by == 'controllability' else 'test_mag'
        train_col = 'train_r' if rank_by == 'controllability' else 'train_mag'
        
        for method in methods:
            method_df = results_df[(results_df['method'] == method) & 
                                   (results_df['rank_by'] == rank_by)].dropna(subset=[train_col, metric_col])
            if len(method_df) == 0:
                continue

            if rank_by == 'controllability':
                train_vals = method_df[train_col].abs()
                test_vals = method_df[metric_col].abs()
            else:
                train_vals = method_df[train_col]
                test_vals = method_df[metric_col]
            
            bias = train_vals - test_vals
            
            print(f"  {method}:")
            print(f"    Mean train: {train_vals.mean():.3f}")
            print(f"    Mean test:  {test_vals.mean():.3f}")
            if train_vals.mean() > 0:
                print(f"    Mean bias:  {bias.mean():+.3f} ({100*bias.mean()/train_vals.mean():+.1f}% inflation)")
            print()

    # =========================================================================
    # PART 4: DO CONTROLLABILITY AND MAGNITUDE SELECT THE SAME SUBSETS?
    # =========================================================================
    print_section_header("SUBSET AGREEMENT ANALYSIS")
    print("How often do controllability and magnitude select the same subset?")
    print()
    #DROP ALL
    p = POSITIONS
    for method in methods:
        ctrl_df = results_df[(results_df['method'] == method) & 
                            (results_df['rank_by'] == 'controllability')]
        mag_df = results_df[(results_df['method'] == method) & 
                           (results_df['rank_by'] == 'magnitude')]
        
        matches = 0
        total = 0
        
        for position in p:
            for feature in AUDIO_FEATURES:
                ctrl_row = ctrl_df[(ctrl_df['position'] == position) & 
                                   (ctrl_df['feature'] == feature)]
                mag_row = mag_df[(mag_df['position'] == position) & 
                                (mag_df['feature'] == feature)]
                
                if len(ctrl_row) > 0 and len(mag_row) > 0:
                    ctrl_cluster = ctrl_row.iloc[0]['cluster']
                    mag_cluster = mag_row.iloc[0]['cluster']
                    if pd.notna(ctrl_cluster) and pd.notna(mag_cluster):
                        total += 1
                        if ctrl_cluster == mag_cluster:
                            matches += 1
        
        if total > 0:
            print(f"  {method}: {matches}/{total} ({100*matches/total:.1f}%) same subset selected")
    print()

    # =========================================================================
    # PART 5: METHOD COMPARISON ON TEST DATA
    # =========================================================================
    print_section_header("METHOD COMPARISON ON TEST DATA (Unbiased)")
    
    for rank_by in ['controllability', 'magnitude']:
        print_subsection_header(f"Selection by {rank_by}")
        
        metric_col = 'test_r' if rank_by == 'controllability' else 'test_mag'
        subset_df = results_df[results_df['rank_by'] == rank_by]
        
        wins_r = {m: 0 for m in methods}
        wins_mag = {m: 0 for m in methods}
        ties_r = 0
        ties_mag = 0

        for position in p:
            print(f"  {position.upper()}:")
            for feature in AUDIO_FEATURES:
                label = FEATURE_LABELS.get(feature, feature)[:20]
                
                method_results = {}
                for method in methods:
                    row = subset_df[(subset_df['position'] == position) &
                                    (subset_df['feature'] == feature) &
                                    (subset_df['method'] == method)]
                    if len(row) > 0:
                        r = row.iloc[0]['test_r']
                        mag = row.iloc[0]['test_mag']
                        if not (np.isnan(r) and np.isnan(mag)):
                            method_results[method] = {'r': r, 'mag': mag}

                if method_results:
                    # Best by controllability
                    valid_rs = {m: abs(v['r']) for m, v in method_results.items() 
                               if not np.isnan(v['r'])}
                    if valid_rs:
                        best_r = max(valid_rs.values())
                        best_r_methods = [m for m, v in valid_rs.items() 
                                         if abs(v - best_r) < 0.05]
                        if len(best_r_methods) > 1:
                            ties_r += 1
                        else:
                            wins_r[best_r_methods[0]] += 1

                    # Best by magnitude
                    valid_mags = {m: v['mag'] for m, v in method_results.items() 
                                 if not np.isnan(v['mag'])}
                    if valid_mags:
                        best_mag = max(valid_mags.values())
                        best_mag_methods = [m for m, v in valid_mags.items() 
                                           if abs(v - best_mag) < 0.05 * best_mag]
                        if len(best_mag_methods) > 1:
                            ties_mag += 1
                        else:
                            wins_mag[best_mag_methods[0]] += 1

            print()

        print(f"  TOTALS (subsets selected by {rank_by}):")
        print("  Controllability wins on test data:")
        for method in methods:
            print(f"    {method[:20]:<20s}: {wins_r[method]} wins")
        print(f"    {'Ties':<20s}: {ties_r}")
        print()
        print("  Magnitude wins on test data:")
        for method in methods:
            print(f"    {method[:20]:<20s}: {wins_mag[method]} wins")
        print(f"    {'Ties':<20s}: {ties_mag}")
        print()

    # =========================================================================
    # PART 6: EFFECT SIZES (Cohen's d)
    # =========================================================================
    for rank_by in ['controllability', 'magnitude']:
        subset_df = results_df[results_df['rank_by'] == rank_by]
        
        def get_test_r(method, position, feature):
            row = subset_df[(subset_df['position'] == position) &
                            (subset_df['feature'] == feature) &
                            (subset_df['method'] == method)]
            if len(row) > 0 and not np.isnan(row.iloc[0]['test_r']):
                return abs(row.iloc[0]['test_r'])
            return None

        def get_test_mag(method, position, feature):
            row = subset_df[(subset_df['position'] == position) &
                            (subset_df['feature'] == feature) &
                            (subset_df['method'] == method)]
            if len(row) > 0 and not np.isnan(row.iloc[0]['test_mag']):
                return row.iloc[0]['test_mag']
            return None

        report_cohens_d_comparison(
            methods,
            get_test_r,
            metric_name="|r| (test)",
            header_text=f"EFFECT SIZES - CONTROLLABILITY (selected by {rank_by})"
        )

        report_cohens_d_comparison(
            methods,
            get_test_mag,
            metric_name="magnitude (test)",
            header_text=f"EFFECT SIZES - MAGNITUDE (selected by {rank_by})"
        )

    _plot_controllability_comparison(results_df, methods)

    return results_df


def compute_best_of_k_validated(
    df: pd.DataFrame,
    method: str,
    position: str,
    feature: str,
    test_fraction: float = 0.3,
    random_state: int = 42,
    rank_by: str = "controllability",
    feature_std: Optional[float] = None
):
    """
    Compute best-of-k with train/test split to avoid selection bias.

    Mimics real-world usage: clusters are selected on training data,
    then evaluated on held-out test data.

    Split is done by audio_index to prevent leakage (same audio at different
    scales stays together).

    Args:
        df: DataFrame with experiment data
        method: Selection method to evaluate
        position: Layer position ('early', 'middle', 'late', 'ALL')
        feature: Audio feature to measure
        test_fraction: Fraction of audio samples to hold out for testing
        random_state: Random seed for reproducibility
        rank_by: "controllability" or "magnitude" - which metric to use for selection
        feature_std: Standard deviation of feature for normalisation.
                    If None, will compute from the data.

    Returns: Dict with keys:
        - test_r, test_p, test_mag, test_eff: Metrics on held-out test data
        - train_r, train_mag, train_eff: Metrics on training data
        - best_cluster: ID of the cluster selected on training data
        - n_clusters: Number of clusters evaluated
    """
    result = {
        'test_r': np.nan, 'test_p': np.nan, 'test_mag': np.nan, 'test_eff': np.nan,
        'train_r': np.nan, 'train_mag': np.nan, 'train_eff': np.nan,
        'best_cluster': None, 'n_clusters': 0
    }

    # Filter to method/position
    if position == "ALL":
        method_pos_df = df[df['selection_method'] == method].copy()
    else:
        method_pos_df = df[(df['selection_method'] == method) &
                          (df['position'] == position)].copy()

    if len(method_pos_df) == 0:
        return result

    # Compute feature_std from full data if not provided
    delta_col = f'delta_{feature}'
    if feature_std is None and delta_col in method_pos_df.columns:
        feature_std = method_pos_df[delta_col].std()

    # Split by audio_index (not by row!) to prevent leakage
    audio_indices = method_pos_df['audio_index'].unique()
    n_test = max(1, int(len(audio_indices) * test_fraction))

    rng = np.random.RandomState(random_state)
    test_audio = set(rng.choice(audio_indices, size=n_test, replace=False))

    train_df = method_pos_df[~method_pos_df['audio_index'].isin(test_audio)]
    test_df = method_pos_df[method_pos_df['audio_index'].isin(test_audio)]

    # SELECTION: Find best cluster on TRAIN data
    best_rank_value = np.nan
    best_cluster = None
    best_train_r = np.nan
    best_train_mag = np.nan
    best_train_eff = np.nan
    n_clusters = 0

    for cluster_id, cluster_df in train_df.groupby('cluster_id', dropna=False):
        if pd.isna(cluster_id):
            continue
        n_clusters += 1
        
        r, p, mag = compute_controllability(cluster_df, feature, feature_std)
        eff = compute_efficiency(cluster_df, feature, feature_std)

        # Determine rank value based on selection criterion
        if rank_by == "magnitude":
            rank_value = mag
        elif rank_by == "efficiency":
            rank_value = eff
        else:  # controllability
            rank_value = abs(r) if not np.isnan(r) else np.nan

        if np.isnan(rank_value):
            continue

        if np.isnan(best_rank_value) or rank_value > best_rank_value:
            best_rank_value = rank_value
            best_cluster = cluster_id
            best_train_r = r
            best_train_mag = mag
            best_train_eff = eff

    result['n_clusters'] = n_clusters
    result['best_cluster'] = best_cluster
    result['train_r'] = best_train_r
    result['train_mag'] = best_train_mag
    result['train_eff'] = best_train_eff

    if best_cluster is None:
        return result

    # EVALUATION: Measure that cluster on TEST data
    test_cluster_df = test_df[test_df['cluster_id'] == best_cluster]
    test_r, test_p, test_mag = compute_controllability(test_cluster_df, feature, feature_std)
    test_eff = compute_efficiency(test_cluster_df, feature, feature_std)

    result['test_r'] = test_r
    result['test_p'] = test_p
    result['test_mag'] = test_mag
    result['test_eff'] = test_eff

    return result

def _plot_controllability_comparison(results_df: pd.DataFrame, methods: List[str]):
    """
    Plot best-of-k controllability |r| (test data) across methods and positions.
    Expects the results_df produced by report_best_of_k_validated.
    """
    positions_to_plot = POSITIONS + ['all']

    # Use results selected by controllability
    ctrl_df = results_df[results_df['rank_by'] == 'controllability']

    plot_data = {}
    for position in POSITIONS:
        plot_data[position] = {}
        for method in methods:
            values = []
            for feature in AUDIO_FEATURES:
                row = ctrl_df[
                    (ctrl_df['position'] == position) &
                    (ctrl_df['method'] == method) &
                    (ctrl_df['feature'] == feature)
                ]
                r = row.iloc[0]['test_r'] if len(row) > 0 else np.nan
                values.append(abs(r) if not np.isnan(r) else 0.0)
            plot_data[position][method] = np.array(values)

    plot_data['all'] = {}
    for method in methods:
        all_vals = (np.abs(plot_data['early'][method]) +
                    np.abs(plot_data['middle'][method]) +
                    np.abs(plot_data['late'][method])) / 3
        plot_data['all'][method] = all_vals

    feature_labels = [FEATURE_LABELS.get(f, f) for f in AUDIO_FEATURES]

    method_display_names = {
        'cross_layer': 'Cross Layer Clusters',
        'random_cross_layer': 'Random Matched Clusters',
        'random_percentage': 'Whole Layer',
    }
    method_colors = {
        'cross_layer': '#EF16CB',
        'random_cross_layer': '#0080FF',
        'random_percentage': '#00FF3C',
    }

    fig, axes = plt.subplots(2, 2, figsize=(14, 10), sharey=True)
    axes = axes.flatten()

    bar_width = 0.25
    x = np.arange(len(AUDIO_FEATURES))

    position_titles = {'early': 'Early', 'middle': 'Middle', 'late': 'Late', 'all': 'All (Mean)'}

    for ax, position in zip(axes, positions_to_plot):
        for i, method in enumerate(methods):
            values = np.abs(plot_data[position][method])
            label = method_display_names.get(method, method) if ax is axes[0] else None
            color = method_colors.get(method, f'C{i}')

            ax.bar(
                x + i * bar_width,
                values,
                width=bar_width,
                label=label,
                color=color,
            )

        ax.set_title(position_titles.get(position, position.title()))
        ax.set_xticks(x + bar_width * (len(methods) - 1) / 2)
        ax.set_xticklabels(feature_labels, rotation=45, ha='right', fontsize=9)
        ax.axhline(0, color='black', linewidth=0.8)
        ax.set_ylim(0, 1)
        ax.grid(axis='y', alpha=0.3)

    axes[0].set_ylabel('Controllability |r|')
    axes[2].set_ylabel('Controllability |r|')
    axes[0].legend(title='Method', frameon=False, loc='upper right')

    plt.tight_layout()

    output_path = Path(__file__).parent / 'analysis_output' / 'controllability_comparison.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"\nSaved controllability comparison plot to: {output_path}")
    plt.close()

def report_size_controllability_correlation(df: pd.DataFrame, methods: List[str]):
    """Analyse correlation between cluster/layer size and controllability."""
    print_section_header("SIZE vs CONTROLLABILITY CORRELATION")
    print("Tests whether larger clusters/layers have higher |controllability|")
    print()

    dfs = {}
    for method in methods:
        method_df = df[df['selection_method'] == method]
        if len(method_df) == 0:
            continue

        print(f"  {method}:")

        size_ctrl_pairs = []

        for (cluster_id, position), cluster_df in method_df.groupby(['cluster_id', 'position'], dropna=False):
            if pd.isna(cluster_id):
                continue

            n_neurons = cluster_df['n_neurons_affected'].iloc[0] if 'n_neurons_affected' in cluster_df.columns else np.nan
            if pd.isna(n_neurons):
                continue

            ctrl_values = []
            for feature in AUDIO_FEATURES:
                r, _, _ = compute_controllability(cluster_df, feature)
                if not np.isnan(r):
                    ctrl_values.append(abs(r))

            if ctrl_values:
                max_ctrl = np.max(ctrl_values)
                size_ctrl_pairs.append({
                    'cluster_id': cluster_id,
                    'position': position,
                    'n_neurons': n_neurons,
                    'selection_method': method,
                    'max_abs_controllability': max_ctrl
                })

        if len(size_ctrl_pairs) < 5:
            print(f"    Insufficient data (n={len(size_ctrl_pairs)} clusters)")
            continue

        pairs_df = pd.DataFrame(size_ctrl_pairs)
        dfs[method] = pairs_df

        r, p = stats.pearsonr(pairs_df['n_neurons'], pairs_df['max_abs_controllability'])
        sig = format_significance(p)
        print(f"    Overall: r={r:+.3f}{sig} (n={len(pairs_df)} clusters)")

        for position in POSITIONS:
            pos_df = pairs_df[pairs_df['position'] == position]
            if len(pos_df) >= 3:
                r_pos, p_pos = stats.pearsonr(pos_df['n_neurons'], pos_df['max_abs_controllability'])
                sig_pos = format_significance(p_pos)
                print(f"      {position}: r={r_pos:+.3f}{sig_pos} (n={len(pos_df)})")

        print(f"    Size range: {pairs_df['n_neurons'].min():.0f} - {pairs_df['n_neurons'].max():.0f} neurons")
        print()

    # Plotting
    color_map = {
        "cross_layer_cluster": "#4C72B0",
        "random_matched": "#DD8452",
        "random_percentage": "#55A868",
    }
    marker_map = {"early": "o", "middle": "s", "late": "^"}

    fig, ax = plt.subplots(figsize=(8.5, 6.5))
    for method_name, method_df in dfs.items():
        for pos, mk in marker_map.items():
            d = method_df[method_df["position"].str.lower() == pos]
            ax.scatter(
                d["n_neurons"], d["max_abs_controllability"],
                s=70, marker=mk, color=color_map.get(method_name, "gray"),
                alpha=0.85, edgecolor="white", linewidth=0.7
            )

    ax.set_xlabel("n_neurons")
    ax.set_ylabel("max_abs_controllability")
    ax.set_title("n_neurons vs max_abs_controllability\nColor=data source, Marker=position")

    ax.set_xscale("log")
    x_ticks = np.logspace(1, np.log10(1600), 10)
    ax.set_xticks(x_ticks)
    ax.set_xticklabels([str(int(x)) for x in x_ticks])

    ax.grid(True, linestyle="--", alpha=0.25)

    color_handles = [
        Line2D([0], [0], marker='o', linestyle='None',
               markersize=9, markerfacecolor=color_map.get(name, "gray"),
               markeredgecolor="none", label=name)
        for name in dfs.keys()
    ]
    shape_handles = [
        Line2D([0], [0], marker=marker_map[pos], linestyle='None',
               markersize=9, markerfacecolor="black",
               markeredgecolor="none", label=pos)
        for pos in ["early", "middle", "late"]
    ]

    leg1 = ax.legend(handles=color_handles, title="Data source",
                     loc="upper left", frameon=False)
    ax.add_artist(leg1)
    ax.legend(handles=shape_handles, title="Position",
              loc="lower right", frameon=False)

    plt.tight_layout()
    plt.savefig(Path(__file__).parent / 'analysis_output' / 'size_vs_controllability.png', bbox_inches='tight')

# =============================================================================
# MAIN ENTRY POINT
# =============================================================================

def run_full_analysis(
    base_dir: Path,
    output_dir: Path,
    models: Optional[List[str]] = None,
    datasets: Optional[List[str]] = None,
    random_percentage: int = 100
):
    """Run the complete neuron selection method analysis."""
    df = prepare_data(base_dir, models=models, datasets=datasets,
                     random_percentage=random_percentage)
    # df_outdist = prepare_data(base_dir, models=models, datasets=datasets,
    #                   random_percentage=random_percentage, in_distribution=False)
    # df_indist = prepare_data(base_dir, models=models, datasets=datasets,
    #                   random_percentage=random_percentage, in_distribution=True)


    methods = df['selection_method'].dropna().unique().tolist()

    all_results_df = report_activation_vs_controllability(df)
    report_best_of_k_validated(df, methods, test_fraction=0.3)
    # report_best_of_k_validated(df_outdist, methods, test_fraction=0.3)
    # report_best_of_k_validated(df_indist, methods, test_fraction=0.3)
    report_size_controllability_correlation(df, methods)


def main():
    base_dir = Path(__file__).parent / "bending_experiments"
    output_dir = Path(__file__).parent / "analysis_output"

    models = ['drum_loops', 'strings', 'taylor_vocal']
    datasets = ['drum_loops', 'strings', 'vocals']

    run_full_analysis(
        base_dir,
        output_dir,
        models=models,
        datasets=datasets,
        random_percentage=100
    )


if __name__ == "__main__":
    main()








