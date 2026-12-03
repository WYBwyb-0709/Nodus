"""训练数据/声码器形状契约测试（回归：AudioPairDataset 多送了一维）。"""
from __future__ import annotations

import numpy as np
import torch


def _sine(sr: int, seconds: float = 1.0) -> np.ndarray:
    t = np.arange(int(sr * seconds), dtype=np.float32) / float(sr)
    return (0.1 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32)


def test_audio_pair_dataset_batches_are_3d() -> None:
    from cfg import load_cfg
    from train import AudioPairDataset

    cfg = load_cfg()
    sr = int(cfg.model["audio"]["sample_rate"])
    hop = 256
    ds = AudioPairDataset([_sine(sr)], cfg, hop=hop, n_speakers=8)
    assert len(ds) == 1

    wave, mel, spk, _emo = ds[0]
    assert tuple(wave.shape) == (1, sr)
    assert mel.dim() == 2 and int(mel.shape[0]) == int(cfg.model["audio"]["n_mels"])
    assert int(mel.shape[-1]) == sr // hop

    loader = torch.utils.data.DataLoader(ds, batch_size=1)
    wave_b, mel_b, spk_b, _ = next(iter(loader))
    assert tuple(wave_b.shape) == (1, 1, sr)
    assert tuple(mel_b.shape) == (1, int(cfg.model["audio"]["n_mels"]), sr // hop)
    assert spk_b.dtype == torch.long


def test_vocoder_accepts_dataset_shapes() -> None:
    """声码器训练张量：(B,1,T) + (B,n_mels,T/hop)，不得出现 4D mel。"""
    from audio import MelVocoder
    from flow import RectifiedFlow

    n_mels, hop, T = 40, 256, 4096
    model = MelVocoder(n_mels=n_mels, ch=8, n_layers=2)
    wave = torch.randn(2, 1, T)
    mel = torch.randn(2, n_mels, T // hop)
    spk = torch.zeros(2, dtype=torch.long)
    emo = torch.zeros(2, dtype=torch.long)

    out = model(wave, torch.full((2,), 0.5), mel, spk, emo)
    assert tuple(out.shape) == (2, 1, T)
    loss = model.training_loss(wave, mel, spk, emo, RectifiedFlow())
    assert torch.isfinite(loss)


def test_physics_features_match_node_default() -> None:
    from physics import NODE_FEAT, PhysicsGNN, PhysicsSimulator

    n = 5
    pos = torch.randn(n, 3)
    vel = torch.randn(n, 3)
    latent = torch.zeros(n, 16)          # world.Character.shape_latent 固定 16
    cls = torch.zeros(n, dtype=torch.long)
    x = PhysicsSimulator.make_node_features(pos, vel, latent, cls)
    assert int(x.shape[-1]) == NODE_FEAT

    gnn = PhysicsGNN(16, 2)
    assert gnn.inp.in_features == int(x.shape[-1])
