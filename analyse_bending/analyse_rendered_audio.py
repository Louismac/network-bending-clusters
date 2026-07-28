"""
Analyse rendered audio files in bending_experiments and produce experiment_results.csv
for each model/dataset combination.

Parses filenames to extract metadata, runs librosa audio analysis + optional CREPE
pitch analysis on each wav, and writes one CSV per (model, dataset) pair.

Does NOT require loading the RAVE model.
"""

from __future__ import annotations

import re
import warnings
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

import librosa
import numpy as np
import pandas as pd
import soundfile as sf

warnings.filterwarnings('ignore')

SAMPLE_RATE = 44100

# Models with no pitched content — skip CREPE for these
NO_PITCH_MODELS = {'drum_loops'}

# Datasets to skip pitch analysis for
NO_PITCH_DATASETS = {'stimuli'}


# ---------------------------------------------------------------------------
# Librosa audio features (mirrors NetworkBender.analyze_audio)
# ---------------------------------------------------------------------------

def analyze_audio(audio_path: Path, sample_rate: int = SAMPLE_RATE) -> dict:
    audio, sr = librosa.load(audio_path, sr=sample_rate, mono=True)

    tempo, _ = librosa.beat.beat_track(y=audio, sr=sr)
    bpm = float(tempo) if not isinstance(tempo, np.ndarray) else float(tempo[0])

    spectral_centroids = librosa.feature.spectral_centroid(y=audio, sr=sr)[0]
    spectral_rolloff   = librosa.feature.spectral_rolloff(y=audio, sr=sr)[0]
    spectral_bandwidth = librosa.feature.spectral_bandwidth(y=audio, sr=sr)[0]
    rms = librosa.feature.rms(y=audio)[0]
    zcr = librosa.feature.zero_crossing_rate(audio)[0]

    return {
        'bpm':                      bpm,
        'spectral_centroid_mean':   float(np.mean(spectral_centroids)),
        'spectral_centroid_std':    float(np.std(spectral_centroids)),
        'spectral_rolloff_mean':    float(np.mean(spectral_rolloff)),
        'spectral_bandwidth_mean':  float(np.mean(spectral_bandwidth)),
        'rms_energy_mean':          float(np.mean(rms)),
        'rms_energy_std':           float(np.std(rms)),
        'zero_crossing_rate_mean':  float(np.mean(zcr)),
    }


# ---------------------------------------------------------------------------
# CREPE pitch analysis (from pitch_analysis.py)
# ---------------------------------------------------------------------------

def analyze_pitch_crepe(
    audio_path: Path,
    sample_rate: int = SAMPLE_RATE,
    confidence_threshold: float = 0.5,
    step_size: int = 10,
) -> dict:
    """Analyse pitch using CREPE. Returns dict with pitch_median_hz, pitch_std_hz, etc."""
    import crepe

    audio, sr = sf.read(audio_path)
    if audio.ndim == 2:
        audio = audio.mean(axis=1)

    if sr != 16000:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)
        sr = 16000

    _, frequency, confidence, _ = crepe.predict(
        audio, sr,
        model_capacity='small',
        step_size=step_size,
        viterbi=True,
        verbose=0,
    )

    valid = confidence >= confidence_threshold
    valid_freq = frequency[valid]

    if len(valid_freq) == 0:
        return {
            'pitch_median_hz': np.nan,
            'pitch_std_hz':    np.nan,
            'voiced_fraction': 0.0,
        }

    return {
        'pitch_median_hz': float(np.median(valid_freq)),
        'pitch_std_hz':    float(np.std(valid_freq)),
        'voiced_fraction': float(len(valid_freq) / len(frequency)),
    }


def _pitch_delta(out_hz: float, decoded_hz: float) -> float:
    if np.isnan(out_hz) or np.isnan(decoded_hz):
        return np.nan
    return out_hz - decoded_hz


# ---------------------------------------------------------------------------
# Filename parsing
# ---------------------------------------------------------------------------

def _insert_neuron_count(stem: str, n: int) -> str:
    """Insert _n{count} before _scale_ or _noise_ in a filename stem."""
    if re.search(r'_n\d+_', stem):
        return stem  # already has neuron count
    return re.sub(r'_(scale|noise)_', f'_n{n}_\\1_', stem, count=1)


def parse_wav_filename(filename: str) -> dict | None:
    """
    Parse a rendered wav filename into its metadata components.

    Supported patterns (neuron count _n{N}_ is optional):
      crosslayer_{section}_cluster{N}[_n{count}]_{bend_type}_{value}.wav
        → cluster_type=cross_layer, cluster_id={section}_cluster{N}
      crosslayer_{section}_random_cluster{N}[_n{count}]_{bend_type}_{value}.wav
        → cluster_type=random_cross_layer, cluster_id={section}_random_cluster{N}
      random_{layer}_{pct}pct[_n{count}]_{bend_type}_{value}.wav
        → cluster_type=random_percentage, cluster_id={layer}_{pct}pct

    Returns None for unrecognised filenames.
    """
    stem = Path(filename).stem

    m = re.fullmatch(
        r'crosslayer_(early|middle|late)_(cluster\d+)(?:_n(\d+))?_(scale|noise)_([\d.]+)',
        stem
    )
    if m:
        section, cluster_n, n_neurons, bend_type, value = m.groups()
        return {
            'cluster_type':       'cross_layer',
            'cluster_id':         f'{section}_{cluster_n}',
            'section':            section,
            'bend_type':          bend_type,
            'scale_factor':       float(value) if bend_type == 'scale' else np.nan,
            'noise_scale':        float(value) if bend_type == 'noise' else np.nan,
            'n_neurons_affected': int(n_neurons) if n_neurons is not None else np.nan,
        }

    m = re.fullmatch(
        r'crosslayer_(early|middle|late)_(random_cluster\d+)(?:_n(\d+))?_(scale|noise)_([\d.]+)',
        stem
    )
    if m:
        section, cluster_n, n_neurons, bend_type, value = m.groups()
        return {
            'cluster_type':       'random_cross_layer',
            'cluster_id':         f'{section}_{cluster_n}',
            'section':            section,
            'bend_type':          bend_type,
            'scale_factor':       float(value) if bend_type == 'scale' else np.nan,
            'noise_scale':        float(value) if bend_type == 'noise' else np.nan,
            'n_neurons_affected': int(n_neurons) if n_neurons is not None else np.nan,
        }

    m = re.fullmatch(
        r'random_(.+?)_(\d+)pct(?:_n(\d+))?_(scale|noise)_([\d.]+)',
        stem
    )
    if m:
        layer, pct, n_neurons, bend_type, value = m.groups()
        return {
            'cluster_type':       'random_percentage',
            'cluster_id':         f'{layer}_{pct}pct',
            'section':            np.nan,
            'neuron_percentage':  int(pct),
            'bend_type':          bend_type,
            'scale_factor':       float(value) if bend_type == 'scale' else np.nan,
            'noise_scale':        float(value) if bend_type == 'noise' else np.nan,
            'n_neurons_affected': int(n_neurons) if n_neurons is not None else np.nan,
        }

    return None


# ---------------------------------------------------------------------------
# Per-sample processing
# ---------------------------------------------------------------------------

def process_sample_dir(
    sample_dir: Path,
    model: str,
    dataset: str,
    analyse_pitch: bool = True,
    random_percentages: set | None = None,
    neuron_count_lookup: dict | None = None,
) -> list[dict]:
    """
    Analyse all rendered wav files in one sample_NNNN directory.
    Returns a list of row dicts (one per rendered file).

    neuron_count_lookup: mapping from original filename stem to n_neurons_affected.
    If provided, files are renamed on disk to embed the neuron count before analysis.
    """
    audio_index = int(sample_dir.name.split('_')[1])
    do_pitch = analyse_pitch and model not in NO_PITCH_MODELS and dataset not in NO_PITCH_DATASETS

    orig_path    = sample_dir / 'original.wav'
    decoded_path = sample_dir / 'decoded.wav'

    orig_feats    = analyze_audio(orig_path)    if orig_path.exists()    else {}
    decoded_feats = analyze_audio(decoded_path) if decoded_path.exists() else {}

    decoded_pitch = {}
    if do_pitch and decoded_path.exists():
        try:
            decoded_pitch = analyze_pitch_crepe(decoded_path)
        except Exception as e:
            print(f'  WARNING: pitch failed for {decoded_path}: {e}')

    rows = []
    for wav_path in sorted(sample_dir.glob('*.wav')):
        if wav_path.name in ('original.wav', 'decoded.wav'):
            continue
        if '_noise_' in wav_path.name:
            continue

        # Rename file to embed neuron count if lookup available and not yet embedded
        if neuron_count_lookup is not None:
            stem = wav_path.stem
            if not re.search(r'_n\d+_', stem):
                n = neuron_count_lookup.get(stem)
                if n is not None:
                    new_stem = _insert_neuron_count(stem, n)
                    new_path = wav_path.with_name(new_stem + wav_path.suffix)
                    wav_path.rename(new_path)
                    wav_path = new_path

        meta = parse_wav_filename(wav_path.name)
        if meta is None:
            print(f'  WARNING: could not parse {wav_path.name}')
            continue

        if (
            random_percentages is not None
            and meta.get('cluster_type') == 'random_percentage'
            and meta.get('neuron_percentage') not in random_percentages
        ):
            continue

        try:
            out_feats = analyze_audio(wav_path)
        except Exception as e:
            print(f'  ERROR analysing {wav_path}: {e}')
            continue

        row = {
            'model':       model,
            'dataset':     dataset,
            'audio_index': audio_index,
            'output_file': f'{sample_dir.name}/{wav_path.name}',
            **meta,
        }

        for k, v in orig_feats.items():
            row[f'orig_{k}'] = v
        for k, v in decoded_feats.items():
            row[f'decoded_{k}'] = v
        for k, v in out_feats.items():
            row[f'out_{k}'] = v

        # Pitch columns
        if do_pitch:
            try:
                out_pitch = analyze_pitch_crepe(wav_path)
            except Exception as e:
                print(f'  WARNING: pitch failed for {wav_path}: {e}')
                out_pitch = {}

            dec_median = decoded_pitch.get('pitch_median_hz', np.nan)
            dec_std    = decoded_pitch.get('pitch_std_hz',    np.nan)
            out_median = out_pitch.get('pitch_median_hz', np.nan)
            out_std    = out_pitch.get('pitch_std_hz',    np.nan)

            row['decoded_pitch_median_hz'] = dec_median
            row['decoded_pitch_std_hz']    = dec_std
            row['out_pitch_median_hz']     = out_median
            row['out_pitch_std_hz']        = out_std
            row['delta_pitch_median_hz']   = _pitch_delta(out_median, dec_median)
            row['delta_pitch_std_hz']      = _pitch_delta(out_std,    dec_std)
            row['voiced_fraction']         = out_pitch.get('voiced_fraction', np.nan)

        rows.append(row)

    return rows


# ---------------------------------------------------------------------------
# Per model/dataset combination
# ---------------------------------------------------------------------------

def _build_neuron_count_lookup(combo_dir: Path) -> dict[str, int]:
    """
    Build a mapping from filename stem → n_neurons_affected using experiment_results.csv.
    Keys are the bare stems without any neuron-count suffix (i.e. old-style filenames).
    """
    csv_path = combo_dir / 'experiment_results.csv'
    if not csv_path.exists():
        return {}
    try:
        df = pd.read_csv(csv_path, usecols=['output_file', 'n_neurons_affected'])
    except Exception:
        return {}
    lookup = {}
    for _, row in df.iterrows():
        stem = Path(row['output_file']).stem
        # Only store if the stem doesn't already have _n\d+_ (old-style only)
        if not re.search(r'_n\d+_', stem):
            lookup[stem] = int(row['n_neurons_affected'])
    return lookup


def analyse_combination(
    combo_dir: Path,
    model: str,
    dataset: str,
    output_path: Path,
    n_workers: int = 4,
    scale_only: bool = True,
    analyse_pitch: bool = True,
    random_percentages: set | None = None,
) -> pd.DataFrame:
    sample_dirs = sorted(combo_dir.glob('sample_*'))
    if not sample_dirs:
        print(f'  No sample dirs found in {combo_dir}')
        return pd.DataFrame()

    existing_df = None
    already_done = set()
    if output_path.exists():
        existing_df = pd.read_csv(output_path)
        if 'audio_index' in existing_df.columns:
            already_done = set(existing_df['audio_index'].unique())

    new_sample_dirs = [
        d for d in sample_dirs
        if int(d.name.split('_')[1]) not in already_done
    ]

    if not new_sample_dirs:
        print(f'  {model}/{dataset}: {len(sample_dirs)} samples, all already analysed — skipping')
        return existing_df if existing_df is not None else pd.DataFrame()

    do_pitch = analyse_pitch and model not in NO_PITCH_MODELS and dataset not in NO_PITCH_DATASETS
    print(f'  {model}/{dataset}: {len(new_sample_dirs)} new samples of {len(sample_dirs)} total  pitch={do_pitch}', flush=True)

    neuron_count_lookup = _build_neuron_count_lookup(combo_dir)
    if neuron_count_lookup:
        print(f'  Loaded neuron count lookup ({len(neuron_count_lookup)} entries) — renaming files', flush=True)

    all_rows = []
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        futures = {
            pool.submit(
                process_sample_dir, d, model, dataset, analyse_pitch,
                random_percentages, neuron_count_lookup or None,
            ): d
            for d in new_sample_dirs
        }
        for i, fut in enumerate(as_completed(futures), 1):
            d = futures[fut]
            try:
                all_rows.extend(fut.result())
            except Exception as e:
                print(f'  ERROR in {d.name}: {e}')
            if i % 5 == 0 or i == len(new_sample_dirs):
                print(f'    {i}/{len(new_sample_dirs)} new samples done', flush=True)

    new_df = pd.DataFrame(all_rows)

    if scale_only and 'bend_type' in new_df.columns:
        new_df = new_df[new_df['bend_type'] == 'scale'].copy()

    # Librosa deltas (out - decoded)
    for feat in [
        'bpm', 'spectral_centroid_mean', 'spectral_centroid_std',
        'spectral_rolloff_mean', 'spectral_bandwidth_mean',
        'rms_energy_mean', 'rms_energy_std', 'zero_crossing_rate_mean',
    ]:
        out_col, dec_col = f'out_{feat}', f'decoded_{feat}'
        if out_col in new_df.columns and dec_col in new_df.columns:
            new_df[f'delta_{feat}'] = new_df[out_col] - new_df[dec_col]

    if existing_df is not None and len(existing_df):
        df = pd.concat([existing_df, new_df], ignore_index=True)
    else:
        df = new_df

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f'  Saved {len(df)} rows ({len(new_df)} new) → {output_path}')
    return df


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run(
    bending_experiments_dir: Path,
    output_dir: Path,
    n_workers: int = 4,
    scale_only: bool = True,
    analyse_pitch: bool = True,
    random_percentages: set | None = None,
    skip_models: set | None = None,
    skip_datasets: set | None = None,
):
    """Walk bending_experiments/{model}/{dataset}/ and produce one CSV per combo."""
    print(f'Scanning {bending_experiments_dir}')

    combos = [
        (p.parent.name, p.name, p)
        for p in sorted(bending_experiments_dir.glob('*/*'))
        if p.is_dir() and any(p.glob('sample_*'))
    ]

    if skip_models:
        combos = [(m, d, p) for m, d, p in combos if m not in skip_models]
    if skip_datasets:
        combos = [(m, d, p) for m, d, p in combos if d not in skip_datasets]

    print(f'Found {len(combos)} model/dataset combinations\n')

    all_dfs = []
    for model, dataset, combo_dir in combos:
        output_path = output_dir / model / dataset / 'audio_analysis_results.csv'

        df = analyse_combination(
            combo_dir, model, dataset, output_path,
            n_workers=n_workers,
            scale_only=scale_only,
            analyse_pitch=analyse_pitch,
            random_percentages=random_percentages,
        )
        if len(df):
            all_dfs.append(df)

    if all_dfs:
        combined = pd.concat(all_dfs, ignore_index=True)
        combined_path = output_dir / 'audio_analysis_all.csv'
        combined.to_csv(combined_path, index=False)
        print(f'\nCombined CSV ({len(combined)} rows) → {combined_path}')

    print('\nDone.')


if __name__ == '__main__':
    home = Path('/home/louis/Documents/notebooks/rave-wip/network-bending-clusters/bending_output_44100')

    run(
        bending_experiments_dir=home ,
        output_dir=home,
        n_workers=14,
        scale_only=True,           # set False to include noise bends
        analyse_pitch=True,        # set False to skip CREPE (much faster)
        random_percentages={100},
        skip_datasets={"stimuli"}  # set None to include all percentages
    )
