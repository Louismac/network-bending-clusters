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

import pickle
import warnings
from pathlib import Path

import gin
import numpy as np

from rave import RAVE
from audio_dataset import AudioDataset
from rave_activation_clustering import RAVEActivationAnalyser
from networkbender import NetworkBender

warnings.filterwarnings('ignore')


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

HOME = Path('/home/louis/Documents/notebooks/rave-activations/RAVE-activations-2025')

MODELS = ['strings', 'drum_loops', 'taylor_vocal']

SCALE_FACTORS      = [0, 0.25, 0.5, 2, 4]
NEURON_PERCENTAGES = [25, 50, 75, 100]
N_RANDOM_CLUSTERS  = 6
NUM_SAMPLES        = 20
SAMPLE_RATE        = 48000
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

def _save_cache(path: Path, audio_list, metadata_list):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'wb') as f:
        pickle.dump({'audio_list': audio_list, 'metadata_list': metadata_list}, f)
    print(f'  Cached → {path}')


def _load_cache(path: Path):
    if not path.exists():
        return None, None
    with open(path, 'rb') as f:
        d = pickle.load(f)
    print(f'  Loaded from cache: {path}')
    return d['audio_list'], d['metadata_list']


def load_datasets() -> dict[str, tuple]:
    cache_dir = HOME / 'cache'
    cache_dir.mkdir(exist_ok=True, parents=True)

    def _extract_pitched(audio_list, metadata_list):
        return AudioDataset.extract_pitched_segments(
            audio_list, metadata_list,
            segment_duration=0.1, sample_rate=SAMPLE_RATE,
            fmin=80.0, fmax=800.0,
        )

    audio, meta = _load_cache(cache_dir / 'strings_dataset.pkl')
    if audio is None:
        audio, meta = AudioDataset.select_strings(
            '/home/louis/Documents/datasets/string_loops', 100, channels=2)
        audio, meta = _extract_pitched(audio, meta)
        _save_cache(cache_dir / 'strings_dataset.pkl', audio, meta)

    drums_audio, drums_meta = _load_cache(cache_dir / 'drums_dataset.pkl')
    if drums_audio is None:
        drums_audio, drums_meta = AudioDataset.select_drums(
            '/home/louis/Documents/datasets/drum_loops', 100, channels=2)
        drums_audio, drums_meta = _extract_pitched(drums_audio, drums_meta)
        _save_cache(cache_dir / 'drums_dataset.pkl', drums_audio, drums_meta)

    stim_audio, stim_meta = _load_cache(cache_dir / 'stimuli_dataset.pkl')
    if stim_audio is None:
        stim_audio, stim_meta = AudioDataset.generate_test_dataset(channels=2)
        stim_audio, stim_meta = _extract_pitched(stim_audio, stim_meta)
        _save_cache(cache_dir / 'stimuli_dataset.pkl', stim_audio, stim_meta)

    voc_audio, voc_meta = _load_cache(cache_dir / 'vocals_dataset.pkl')
    if voc_audio is None:
        voc_audio, voc_meta = AudioDataset.select_vocals_from_csv(
            HOME / 'taylor_extras/dataset_analysis', 100, channels=2)
        voc_audio, voc_meta = _extract_pitched(voc_audio, voc_meta)
        _save_cache(cache_dir / 'vocals_dataset.pkl', voc_audio, voc_meta)

    return {
        'strings':    (audio,       meta),
        'drum_loops': (drums_audio, drums_meta),
        'stimuli':    (stim_audio,  stim_meta),
        'vocals':     (voc_audio,   voc_meta),
    }


# ---------------------------------------------------------------------------
# Sample selection (deterministic)
# ---------------------------------------------------------------------------

def _select_samples(audio_list, metadata_list, model_name, dataset_name, n):
    seed = hash(f'{model_name}_{dataset_name}') % (2 ** 32)
    np.random.seed(seed)
    indices = np.random.permutation(len(audio_list))[:n]
    return [audio_list[i] for i in indices], [metadata_list[i] for i in indices]


# ---------------------------------------------------------------------------
# Main render loop
# ---------------------------------------------------------------------------

def run_experiments(
    models: list[str],
    datasets: dict[str, tuple],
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

        for dataset_name, (audio_list, metadata_list) in datasets.items():
            if skip_datasets and dataset_name in skip_datasets:
                print(f'  Skipping dataset: {dataset_name}')
                continue

            results_dir          = HOME / 'results' / model_name / dataset_name
            cross_layer_path     = results_dir / 'cross_layer_clustering_results.json'
            bending_output_dir   = HOME / 'bending_experiments' / model_name / dataset_name

            if not results_dir.exists():
                print(f'  WARNING: no results dir for {model_name}/{dataset_name}, skipping')
                continue

            try:
                analyser.load_cluster_results(str(results_dir))
            except Exception as e:
                print(f'  ERROR loading cluster results: {e}')
                continue

            audio_sel, meta_sel = _select_samples(
                audio_list, metadata_list, model_name, dataset_name, num_samples)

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
