"""
Render all bending experiment WAVs.

For each model × dataset combination, produces per-sample:
  original.wav, decoded.wav
  crosslayer_{section}_cluster{N}_scale_{v}.wav        (real cross-layer clusters)
  crosslayer_{section}_random_cluster{N}_scale_{v}.wav (random matched baseline)
  random_{layer}_{pct}pct_scale_{v}.wav                (random percentage baseline)

Does NOT run any audio analysis — run analyse_rendered_audio.py afterwards.
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import gin
import numpy as np

# Repo root (one level up) and its dataset/ subdir hold audio_dataset.py,
# rave_activation_clustering.py etc. — make them importable regardless of cwd.
_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))
sys.path.insert(0, str(_REPO_ROOT / 'dataset'))

from rave import RAVE
from audio_dataset import AudioDataset
from rave_activation_clustering import RAVEActivationAnalyser
from networkbender import NetworkBender
from get_correlations_clusters import convert_channels, load_balanced_datasets

warnings.filterwarnings('ignore')


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

HOME = _REPO_ROOT 

RESULTS_ROOT = HOME / 'results_44100' / '6_cluster'

BENDING_OUTPUT_ROOT = HOME / "bending_output_44100"
BENDING_OUTPUT_ROOT.mkdir(exist_ok=True, parents=True)

# Same balanced, 500-per-feature dataset cache get_correlations_clusters.py
# uses to produce RESULTS_ROOT, so the audio rendered here is drawn from
# exactly the population the clusters were fit on.
BALANCED_CACHE_DIR = RESULTS_ROOT.parent.parent / 'cache' / '500_pitch_100_bpm_4_sc_4_sb_4'

MODELS = ['strings', 'drum_loops', 'taylor_vocal']

SCALE_FACTORS      = [0, 0.25, 0.5, 2, 4]
# SCALE_FACTORS      = [1]
NEURON_PERCENTAGES = [100]
N_RANDOM_CLUSTERS  = 6
NUM_SAMPLES        = 100
SAMPLE_RATE        = 44100
DEVICE             = 'cuda'


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def _load_rave_model(model_path: Path, config_path: Path) -> RAVE:
    gin.clear_config()
    gin.parse_config_file(str(config_path))
    return RAVE.load_from_checkpoint(model_path, strict=False).eval()


def _get_analyser(model_name: str) -> RAVEActivationAnalyser:
    model_path  = HOME / 'runs' / model_name / 'best.ckpt'
    config_path = HOME / 'runs' / model_name / 'config.gin'
    print(f'  Loading model {model_name}...')
    model = _load_rave_model(model_path, config_path)
    return RAVEActivationAnalyser(model, DEVICE)


# ---------------------------------------------------------------------------
# Dataset loading
# ---------------------------------------------------------------------------

_DATASET_KEYS = ('strings', 'drum_loops', 'vocals')
# _DATASET_KEYS = ('vocals',)


def load_datasets() -> dict[str, dict]:
    """
    Load the same balanced, 500-per-feature datasets get_correlations_clusters.py
    uses (merged/deduplicated per dataset via load_balanced_datasets), so the
    audio rendered here matches the population the clusters in RESULTS_ROOT
    were fit on. Each value is {'audio_list', 'metadata_list', 'feature_indices'}.
    """
    datasets_dict = load_balanced_datasets(BALANCED_CACHE_DIR)
    missing = set(_DATASET_KEYS) - set(datasets_dict)
    if missing:
        print(f'  WARNING: no balanced cache found for {sorted(missing)} '
              f'under {BALANCED_CACHE_DIR}')
    return datasets_dict


# ---------------------------------------------------------------------------
# Sample selection (deterministic)
# ---------------------------------------------------------------------------

def _full_window_audio(audio, meta, sample_rate):
    target_dur = meta.get('chunk_duration', meta.get('duration', 4.0))
    current_dur = audio.shape[-1] / sample_rate
    if current_dur >= target_dur - 1e-3:
        return audio
    channels = audio.shape[0] if audio.dim() > 1 else 1
    full = AudioDataset.load_full_window(meta, sample_rate=sample_rate, channels=channels)
    return full if full is not None else audio


def _select_samples(audio_list, metadata_list, model_name, dataset_name, n, sample_rate=SAMPLE_RATE):
    seed = hash(f'{model_name}_{dataset_name}') % (2 ** 32)
    np.random.seed(seed)
    indices = np.random.permutation(len(audio_list))[:n]
    sel_audio = [_full_window_audio(audio_list[i], metadata_list[i], sample_rate) for i in indices]
    sel_meta  = [metadata_list[i] for i in indices]
    return sel_audio, sel_meta


# ---------------------------------------------------------------------------
# Main render loop
# ---------------------------------------------------------------------------

def run_experiments(
    models: list[str],
    datasets: dict[str, dict],
    num_samples: int = NUM_SAMPLES,
    skip_models: set[str] | None = None,
    skip_datasets: set[str] | None = None,
    resume: bool = True,
):
    for model_name in models:
        if skip_models and model_name in skip_models:
            print(f'Skipping model: {model_name}')
            continue

        print(f'\n{"=" * 70}')
        print(f'Model: {model_name}')
        print(f'{"=" * 70}')

        analyser = _get_analyser(model_name)
        bender   = NetworkBender(analyser.model, device=DEVICE)

        for dataset_name, dataset in datasets.items():
            if skip_datasets and dataset_name in skip_datasets:
                print(f'  Skipping dataset: {dataset_name}')
                continue

            audio_list, metadata_list = dataset['audio_list'], dataset['metadata_list']

            results_dir          = RESULTS_ROOT / model_name / dataset_name
            cross_layer_path     = results_dir / 'cross_layer_clustering_results_all_neurons.json'
            bending_output_dir   = BENDING_OUTPUT_ROOT / model_name / dataset_name

            if not results_dir.exists():
                print(f'  WARNING: no results dir for {model_name}/{dataset_name}, skipping')
                continue

            audio_sel, meta_sel = _select_samples(
                audio_list, metadata_list, model_name, dataset_name, num_samples)

            if resume:
                n_existing = len(list(bending_output_dir.glob('sample_*'))) if bending_output_dir.exists() else 0
                if n_existing >= len(audio_sel):
                    print(f'  {model_name}/{dataset_name}: {n_existing} samples already rendered, '
                          f'nothing new (requested {num_samples}) — skipping')
                    continue
                if n_existing:
                    print(f'  {model_name}/{dataset_name}: {n_existing} existing, '
                          f'rendering {len(audio_sel) - n_existing} new')
                audio_sel = audio_sel[n_existing:]
                meta_sel  = meta_sel[n_existing:]

            model_channels = getattr(analyser.model, 'n_channels', 1)
            audio_sel = convert_channels(audio_sel, model_channels)

            try:
                bender.render_experiments(
                    analyser=analyser,
                    audio_list=audio_sel,
                    output_base_dir=bending_output_dir,
                    model_name=model_name,
                    dataset_name=dataset_name,
                    cross_layer_clusters_path=cross_layer_path,
                    scale_factors=SCALE_FACTORS,
                    neuron_percentages=NEURON_PERCENTAGES,
                    n_random_clusters=N_RANDOM_CLUSTERS,
                    sample_rate=SAMPLE_RATE,
                    resume=resume,
                )
            except Exception as e:
                print(f'  ERROR: {e}')
                import traceback; traceback.print_exc()

    print('\nAll experiments done.')


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    datasets = load_datasets()

    run_experiments(
        models=MODELS,
        datasets=datasets,
        num_samples=NUM_SAMPLES,
        skip_datasets={'stimuli'},
        resume=True,
    )
