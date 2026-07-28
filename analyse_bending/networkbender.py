import json

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torchaudio
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional

from rave_activation_clustering import RAVEActivationAnalyser

class NetworkBender:
    """
    Apply network bending techniques to clustered neurons
    """

    def __init__(self, rave_model: nn.Module, device: str = 'cuda'):
        self.model = rave_model
        self.device = device
        self.model.to(device)

        # Store original weights
        self.original_weights = {}

        # Set for the duration of render_experiments() so forward_pass /
        # save_raw_audio can hand disk writes to a worker thread and let the
        # GPU move on to the next bend immediately. None => write inline.
        self._io_pool: Optional[ThreadPoolExecutor] = None

    def _write_wav(self, output_path: Path, audio_np: np.ndarray, sample_rate: int):
        data = audio_np.T if audio_np.ndim > 1 else audio_np
        if self._io_pool is not None:
            self._io_pool.submit(sf.write, output_path, data, samplerate=sample_rate)
        else:
            sf.write(output_path, data, samplerate=sample_rate)

    def save_raw_audio(
        self,
        audio: torch.Tensor,
        output_path: Path,
        sample_rate: int = 44100
    ):
        """Save audio tensor directly to file without passing through model."""
        if isinstance(audio, torch.Tensor):
            audio_np = audio.cpu().numpy()
        else:
            audio_np = audio

        if audio_np.ndim == 3:
            audio_np = audio_np.squeeze(0)

        self._write_wav(output_path, audio_np, sample_rate)

    def forward_pass(self,
            analyser: RAVEActivationAnalyser,
            test_audio: torch.Tensor,
            output_path: Path):

        with torch.no_grad():
            test_audio_device = test_audio.unsqueeze(0) if test_audio.dim() == 1 else test_audio
            if test_audio_device.dim() == 2:
                test_audio_device = test_audio_device.unsqueeze(0)
            test_audio_device = test_audio_device.to(analyser.device)

            model_channels = analyser.model.n_channels
            audio_channels = test_audio_device.shape[1]

            if audio_channels != model_channels:
                if model_channels == 1 and audio_channels > 1:
                    test_audio_device = test_audio_device.mean(dim=1, keepdim=True)
                elif model_channels == 2 and audio_channels == 1:
                    test_audio_device = test_audio_device.repeat(1, 2, 1)

            if hasattr(analyser.model, 'decode'):
                z = analyser.model.encode(test_audio_device)
                z = analyser.model.encoder.reparametrize(z)[0]
                output = analyser.model.decode(z)
            else:
                output = analyser.model(test_audio_device)

            audio_out = output.squeeze().cpu().numpy()
            self._write_wav(output_path, audio_out, sample_rate=44100)

    def add_noise(
        self,
        layer_name: str,
        cluster_neurons: List[int],
        noise_std: float = 0.1,
        noise_type: str = 'gaussian'
    ):
        layer = self._get_layer(layer_name)

        def noise_hook(module, input, output):
            if isinstance(output, torch.Tensor):
                noise_shape = list(output.shape)
                if noise_type == 'gaussian':
                    noise = torch.randn(noise_shape, device=output.device) * noise_std
                elif noise_type == 'uniform':
                    noise = (torch.rand(noise_shape, device=output.device) - 0.5) * 2 * noise_std
                else:
                    raise ValueError(f"Unknown noise type: {noise_type}")
                if len(output.shape) == 3:
                    output[:, cluster_neurons, :] += noise[:, cluster_neurons, :]
            return output

        return layer.register_forward_hook(noise_hook)

    def _get_layer(self, layer_name: str) -> nn.Module:
        decoder = self.model.decoder
        for name, module in decoder.named_modules():
            if name == layer_name:
                return module

    def scale_activations(
        self,
        layer_name: str,
        cluster_neurons: List[int],
        scale_factor: float = 1.0
    ):
        layer = self._get_layer(layer_name)

        def scale_hook(module, input, output):
            if isinstance(output, torch.Tensor):
                if len(output.shape) == 3:
                    output[:, cluster_neurons, :] *= scale_factor
            return output

        return layer.register_forward_hook(scale_hook)

    def add_noise_scaled(
        self,
        layer_name: str,
        cluster_neurons: List[int],
        noise_scale: float = 0.1,
        noise_type: str = 'gaussian'
    ):
        return self.add_noise(layer_name, cluster_neurons, noise_std=noise_scale, noise_type=noise_type)

    def generate_random_cross_layer_clusters(
        self,
        cross_layer_clusters: Dict,
        analyser: 'RAVEActivationAnalyser',
        n_random_clusters: int = 6,
        seed: Optional[int] = None
    ) -> Dict:
        """
        Generate random cluster assignments matching the structure of real cross-layer clusters.

        For each section (early/middle/late):
          - Randomly samples the same number of neurons as the real clusters
          - Assigns them to clusters of the same sizes
        """
        from collections import Counter

        if seed is not None:
            np.random.seed(seed)

        random_clusters = {}

        for section_name, section_info in cross_layer_clusters.items():
            section_layers = section_info['layers']
            real_cluster_labels = section_info.get('cluster_labels', [])
            n_real_neurons = len(section_info['neuron_layer_map'])

            real_cluster_sizes = Counter(real_cluster_labels)

            all_section_neurons = []
            for layer_name in section_layers:
                if layer_name in analyser.activation_records:
                    n_neurons = analyser.activation_records[layer_name].activations.shape[1]
                    for neuron_idx in range(n_neurons):
                        all_section_neurons.append((layer_name, neuron_idx))

            n_available = len(all_section_neurons)
            if n_available == 0:
                continue

            n_to_sample = min(n_real_neurons, n_available)
            sampled_indices = np.random.choice(n_available, size=n_to_sample, replace=False)
            sampled_neurons = [all_section_neurons[i] for i in sampled_indices]

            random_labels = []
            current_idx = 0
            for cluster_id in range(n_random_clusters):
                cluster_size = real_cluster_sizes.get(cluster_id, n_to_sample // n_random_clusters)
                for _ in range(min(cluster_size, n_to_sample - current_idx)):
                    random_labels.append(cluster_id)
                    current_idx += 1
            while len(random_labels) < n_to_sample:
                random_labels.append(n_random_clusters - 1)
            shuffle_idx = np.random.permutation(n_to_sample)
            random_labels = [random_labels[i] for i in shuffle_idx]

            random_clusters[section_name] = {
                'n_clusters': n_random_clusters,
                'n_neurons': n_to_sample,
                'layers': section_layers,
                'cluster_labels': random_labels,
                'neuron_layer_map': sampled_neurons,
            }

        return random_clusters

    # ---------------------------------------------------------------------------
    # Internal render helpers
    # ---------------------------------------------------------------------------

    @staticmethod
    def _load_cross_layer_clusters(path: Path) -> Dict:
        if not path or not path.exists():
            return {}
        with open(path, 'r') as f:
            data = json.load(f)
        return {
            section: {
                'n_clusters':      info['n_clusters'],
                'n_neurons':       info['n_neurons'],
                'layers':          info['layers'],
                'cluster_labels':  info.get('cluster_labels', []),
                'neuron_layer_map': [tuple(x) for x in info['neuron_layer_map']],
            }
            for section, info in data.items()
        }

    def _render_cross_layer_bends(
        self,
        analyser: RAVEActivationAnalyser,
        audio: torch.Tensor,
        sample_dir: Path,
        clusters: Dict,
        available_layers: List[str],
        scale_factors: List[float],
        cluster_id_prefix: str = '',
        resume: bool = True,
    ) -> None:
        """Render crosslayer_{section}_{prefix}cluster{N}_scale_{v}.wav for each cluster."""
        for section_name, section_info in clusters.items():
            cluster_labels  = section_info.get('cluster_labels', [])
            neuron_layer_map = section_info['neuron_layer_map']
            n_clusters       = section_info['n_clusters']

            for cluster_id in range(n_clusters):
                neuron_indices = [i for i, lbl in enumerate(cluster_labels) if lbl == cluster_id]
                if not neuron_indices:
                    continue

                neurons_by_layer: Dict[str, List[int]] = {}
                for idx in neuron_indices:
                    layer, neuron_id = neuron_layer_map[idx]
                    neurons_by_layer.setdefault(layer, []).append(neuron_id)

                for scale in scale_factors:
                    out = sample_dir / f'crosslayer_{section_name}_{cluster_id_prefix}cluster{cluster_id}_scale_{scale}.wav'
                    if resume and out.exists():
                        continue
                    handles = [
                        self.scale_activations(layer, neurons, scale)
                        for layer, neurons in neurons_by_layer.items()
                        if layer in available_layers
                    ]
                    self.forward_pass(analyser, audio, out)
                    for h in handles:
                        h.remove()

    def _render_random_percentage_bends(
        self,
        analyser: RAVEActivationAnalyser,
        audio: torch.Tensor,
        sample_dir: Path,
        audio_idx: int,
        available_layers: List[str],
        neuron_percentages: List[int],
        scale_factors: List[float],
        resume: bool = True,
    ) -> None:
        """Render random_{layer}_{pct}pct_scale_{v}.wav for each layer × percentage."""
        for layer_name in available_layers:
            # Neuron count only — doesn't need within-layer clustering results,
            # just the layer's own activation array (one column per neuron).
            total_neurons = analyser.activation_records[layer_name].activations.shape[1]
            for percentage in neuron_percentages:
                n_select = max(1, int(total_neurons * percentage / 100.0))
                seed = hash(f'{audio_idx}_{layer_name}_{percentage}') % (2 ** 32)
                np.random.seed(seed)
                neuron_indices = np.random.choice(total_neurons, size=n_select, replace=False).tolist()

                for scale in scale_factors:
                    out = sample_dir / f'random_{layer_name}_{percentage}pct_scale_{scale}.wav'
                    if resume and out.exists():
                        continue
                    handle = self.scale_activations(layer_name, neuron_indices, scale)
                    self.forward_pass(analyser, audio, out)
                    handle.remove()

    # ---------------------------------------------------------------------------
    # Public entry point
    # ---------------------------------------------------------------------------

    def render_experiments(
        self,
        analyser: RAVEActivationAnalyser,
        audio_list: List[torch.Tensor],
        output_base_dir: Path,
        model_name: str,
        dataset_name: str,
        cross_layer_clusters_path: Path,
        scale_factors: List[float] = [0, 0.25, 0.5, 2, 4],
        neuron_percentages: List[int] = [25, 50, 75, 100],
        n_random_clusters: int = 6,
        sample_rate: int = 44100,
        resume: bool = True,
    ) -> None:
        """
        Render all bending experiment WAVs for one model/dataset combination.

        Per sample produces:
          original.wav, decoded.wav
          crosslayer_{section}_cluster{N}_scale_{v}.wav       (real cross-layer)
          crosslayer_{section}_random_cluster{N}_scale_{v}.wav (random matched)
          random_{layer}_{pct}pct_scale_{v}.wav               (random percentage)
        """
        output_base_dir.mkdir(parents=True, exist_ok=True)

        cross_layer_clusters = self._load_cross_layer_clusters(cross_layer_clusters_path)
        if not cross_layer_clusters:
            raise ValueError(f'No cross-layer clusters at {cross_layer_clusters_path}')

        # Populate activation_records so random cluster generation knows layer sizes
        if not analyser.activation_records:
            print('  Populating activation records...')
            analyser.activate([audio_list[0]], [{}])

        available_layers = list(analyser.activation_records.keys())

        # Determine starting sample index (for resume)
        start_idx = 0
        if resume:
            existing = sorted(output_base_dir.glob('sample_*'))
            if existing:
                nums = []
                for d in existing:
                    try:
                        nums.append(int(d.name.split('_')[1]))
                    except (IndexError, ValueError):
                        pass
                start_idx = max(nums) + 1 if nums else 0

        print(f'\n{model_name}/{dataset_name}: rendering {len(audio_list)} samples '
              f'(starting at sample_{start_idx:04d})', flush=True)

        # WAV writes (CPU/disk-bound) run on a worker pool so they overlap
        # with the next GPU forward pass instead of blocking it. Torn down
        # (waiting for all pending writes) before this call returns, so a
        # resumed run never sees a file that's still mid-write.
        self._io_pool = ThreadPoolExecutor(max_workers=4)
        try:
            for i, audio in enumerate(audio_list):
                audio_idx = start_idx + i
                print(f'  sample_{audio_idx:04d} ({i + 1}/{len(audio_list)})', flush=True)

                sample_dir = output_base_dir / f'sample_{audio_idx:04d}'
                sample_dir.mkdir(parents=True, exist_ok=True)

                # original + decoded
                original_path = sample_dir / 'original.wav'
                if not (resume and original_path.exists()):
                    self.save_raw_audio(audio, original_path, sample_rate)

                decoded_path = sample_dir / 'decoded.wav'
                if not (resume and decoded_path.exists()):
                    self.forward_pass(analyser, audio, decoded_path)

                # Real cross-layer cluster bends
                self._render_cross_layer_bends(
                    analyser, audio, sample_dir,
                    clusters=cross_layer_clusters,
                    available_layers=available_layers,
                    scale_factors=scale_factors,
                    cluster_id_prefix='',
                    resume=resume,
                )

                # Random matched cross-layer bends (same structure, random neuron assignments)
                random_clusters = self.generate_random_cross_layer_clusters(
                    cross_layer_clusters=cross_layer_clusters,
                    analyser=analyser,
                    n_random_clusters=n_random_clusters,
                    seed=audio_idx,
                )
                self._render_cross_layer_bends(
                    analyser, audio, sample_dir,
                    clusters=random_clusters,
                    available_layers=available_layers,
                    scale_factors=scale_factors,
                    cluster_id_prefix='random_',
                    resume=resume,
                )

                # Random percentage bends
                self._render_random_percentage_bends(
                    analyser, audio, sample_dir,
                    audio_idx=audio_idx,
                    available_layers=available_layers,
                    neuron_percentages=neuron_percentages,
                    scale_factors=scale_factors,
                    resume=resume,
                )
        finally:
            self._io_pool.shutdown(wait=True)
            self._io_pool = None

        print(f'Done: {model_name}/{dataset_name}', flush=True)
