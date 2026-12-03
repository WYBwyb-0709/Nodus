"""tools/bench.py — 可复现的极小配置微基准（CPU / 3GB 笔记本友好）。

目的：不做"跑通全片"，而是用极小分辨率 / 极少帧数 / tiny 模型，测量各阶段
的真实耗时与内存峰值，供优化前后对比。

用法::

    .venv\\Scripts\\python.exe tools\\bench.py                 # 全部阶段
    .venv\\Scripts\\python.exe tools\\bench.py --repeat 5
    .venv\\Scripts\\python.exe tools\\bench.py --only render,compact
    .venv\\Scripts\\python.exe tools\\bench.py --json %TEMP%\\bench.json

约定：
- 每个阶段构造一次模型（不计时），先 warmup 一次，再重复 N 次取中位数；
- 内存用 Windows WorkingSet / Linux RSS 采样（10ms 间隔后台线程），
  记录"阶段内峰值相对阶段开始"的增量，以及全进程峰值；
- 所有随机输入固定种子，结果可复现；不写项目内 data/weights/projects/logs。
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import statistics
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import numpy as np                        # noqa: E402
import torch                              # noqa: E402

torch.set_num_threads(int(os.environ.get("NODUS_BENCH_THREADS", "2")))
torch.manual_seed(42)
np.random.seed(42)

import memguard                           # noqa: E402


# ---------------------------------------------------------------- 内存采样

class PeakSampler(threading.Thread):
    """后台每 10ms 采样一次进程 WorkingSet，记录峰值。"""

    def __init__(self):
        super().__init__(daemon=True)
        self._stop = threading.Event()
        self.peak = 0
        self.base = 0
        self._lock = threading.Lock()

    def run(self):
        while not self._stop.wait(0.01):
            try:
                rss = memguard.system_memory().process_rss
            except Exception:
                continue
            with self._lock:
                self.peak = max(self.peak, rss)

    def begin(self) -> int:
        with self._lock:
            self.base = memguard.system_memory().process_rss
            self.peak = self.base
        return self.base

    def snapshot(self) -> tuple[int, int]:
        with self._lock:
            return self.base, self.peak

    def stop(self):
        self._stop.set()
        self.join(timeout=1.0)


# ---------------------------------------------------------------- 阶段注册

def _gauss(n: int, device="cpu"):
    from render import GaussianSet
    g = GaussianSet(n).to(device)
    with torch.no_grad():
        g.mu.mul_(0.6)
    return g


def _cam(w: int, h: int):
    from render import Camera
    return Camera(torch.tensor([0.0, 0.3, 5.0]), torch.tensor([0.0, 0.0, 0.0]),
                  1.0, w, h)


def stage_moe():
    from moe import MoEFeedForward
    m = MoEFeedForward(128, 512, n_experts=8, top_k=2, d_style=64)
    x = torch.randn(256, 128)
    style = torch.tensor([1])

    def run():
        with torch.no_grad():
            return m(x, style=style)

    return run


def stage_shape_vae_decode():
    from shape import ShapeVAE
    vae = ShapeVAE(4, 8)
    z = torch.randn(1, 4, 8, 8, 8)

    def run():
        with torch.no_grad():
            return vae.decode(z)

    return run


def stage_shape_sample():
    from flow import RectifiedFlow
    from shape import Text2ShapeLDM
    ldm = Text2ShapeLDM(4, 8, 32, moe_kw=dict(n_experts=8, top_k=2, d_style=64))
    cond = torch.randn(1, 32)
    flow = RectifiedFlow()

    def run():
        with torch.no_grad():
            return ldm.sample(cond, flow, 8, steps=8, style=torch.tensor([1]))

    return run


def stage_sdf_mesh():
    from shape import sdf_to_mesh, simplify_mesh
    r = 64
    xs = torch.linspace(-1, 1, r)
    grid = torch.stack(torch.meshgrid(xs, xs, xs, indexing="ij"), dim=0)
    sdf = (grid.square().sum(0).sqrt() - 0.55).numpy()

    def run():
        v, f = sdf_to_mesh(sdf)
        return simplify_mesh(v, f, 2000)

    return run


def stage_motion_sample():
    from flow import RectifiedFlow
    from motion import MotionDiffusion
    m = MotionDiffusion(144, 120, 16, 32, moe_kw=dict(n_experts=8, top_k=2, d_style=64))
    cond = torch.randn(1, 32)
    state = torch.randn(1, 6)
    flow = RectifiedFlow()

    def run():
        with torch.no_grad():
            return m.sample(cond, state, flow, steps=8, style=torch.tensor([1]))

    return run


def _make_render(n: int, w: int, h: int):
    from render import GaussianRenderer
    g = _gauss(n)
    cam = _cam(w, h)
    r = GaussianRenderer(kernel_radius=2)

    def run():
        with torch.no_grad():
            return r(g, cam)

    return run


def stage_render_512():
    return _make_render(512, 96, 64)


def stage_render_4096():
    return _make_render(4096, 160, 96)


def stage_camera_100():
    from camera import KEYFRAME_DIM, interpolate_camera
    kf = torch.randn(8, KEYFRAME_DIM)
    kf[:, 0] = kf[:, 0].abs() + 0.05

    def run():
        out = None
        for i in range(100):
            out = interpolate_camera(kf, i / 99.0, 96, 64, torch.device("cpu"))
        return out

    return run


def stage_interp():
    from enhance import FlowInterpolator
    m = FlowInterpolator(8)
    a = torch.rand(1, 3, 48, 32)
    b = torch.rand(1, 3, 48, 32)
    seq = torch.rand(6, 3, 48, 32)

    def run():
        with torch.no_grad():
            mid = m(a, b, 0.5)
            return m.interpolate_video(seq, 2), mid

    return run


def stage_sr1():
    from enhance import VideoSRFlow
    from flow import RectifiedFlow
    m = VideoSRFlow(8, 4, moe_kw=dict(n_experts=8, top_k=2, d_style=64))
    frames = torch.rand(6, 3, 24, 16)
    flow = RectifiedFlow()

    def run():
        with torch.no_grad():
            return m.upscale_video(frames, flow, steps=8, style=torch.tensor([1]))

    return run


def stage_sr2():
    from enhance import CascadeSR
    from flow import RectifiedFlow
    m = CascadeSR(8, 4, 2, moe_kw=dict(n_experts=8, top_k=2, d_style=64))
    frames = torch.rand(6, 3, 24, 16)
    flow = RectifiedFlow()

    def run():
        with torch.no_grad():
            return m(frames, flow, steps=8, style=torch.tensor([1]))

    return run


def stage_lut():
    from enhance import LUTNet, apply_lut
    net = LUTNet(17, base_ch=16)
    frames = torch.rand(1, 5, 3, 192, 108)

    def run():
        with torch.no_grad():
            lut = net(frames)
            return apply_lut(frames, lut)

    return run


def stage_audio_vocoder():
    from audio import MelVocoder
    from flow import RectifiedFlow
    voc = MelVocoder(16, 16)
    mel = torch.randn(1, 16, 32)
    flow = RectifiedFlow()

    def run():
        with torch.no_grad():
            return voc.synthesize(mel, torch.zeros(1, dtype=torch.long),
                                 torch.zeros(1, dtype=torch.long), flow, steps=8)

    return run


def stage_compact():
    from simplify import compact
    g = _gauss(5000)
    cfg = dict(voxel=0.05, color_thresh=0.08, planarize=True)

    def run():
        return compact(g, **cfg)

    return run


def stage_stl_sample():
    from gen import GenerationPipeline
    from shape import write_stl
    tmp = tempfile.mkdtemp(prefix="nodus_bench_")
    n_tri = 1248
    rng = np.random.default_rng(0)
    v = rng.random((n_tri * 3, 3)).astype(np.float32)
    f = np.arange(n_tri * 3, dtype=np.int64).reshape(-1, 3)
    p = Path(tmp) / "sample.stl"
    write_stl(v, f, p)

    def run():
        return GenerationPipeline._sample_stl_points(p, 5000)

    return run


def stage_encode():
    from utils import encode_frames_to_mp4
    frames = np.random.randint(0, 255, (60, 64, 96, 3), dtype=np.uint8)
    tmp = tempfile.mkdtemp(prefix="nodus_bench_")

    def run():
        out = Path(tmp) / f"e{time.time_ns()}.mp4"
        encode_frames_to_mp4(iter(frames), out, 60, (96, 64), 18)
        return out.stat().st_size

    return run


def stage_llm_train():
    from llm import GPT, GPTConfig
    m = GPT(GPTConfig(vocab_size=300, block_size=32, n_layer=2, n_head=2, d_model=64,
                      use_moe=True, moe_kw=dict(n_experts=8, top_k=2, d_style=64)))
    x = torch.randint(0, 300, (2, 24))
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)

    def run():
        opt.zero_grad(set_to_none=True)
        logits, loss, _, aux = m(x[:, :-1], x[:, 1:], style=torch.tensor([1]))
        (loss + 0.01 * aux).backward()
        opt.step()
        return float(loss.detach())

    return run


def stage_gpt_generate():
    from llm import GPT, GPTConfig
    m = GPT(GPTConfig(vocab_size=300, block_size=64, n_layer=2, n_head=2, d_model=64,
                      use_moe=True, moe_kw=dict(n_experts=8, top_k=2, d_style=64)))
    m.eval()

    def run():
        with torch.no_grad():
            return m.generate(torch.randint(0, 300, (1, 4)), 16,
                              style=torch.tensor([1]))

    return run


STAGES = {
    "moe": stage_moe,
    "shape_vae": stage_shape_vae_decode,
    "shape_sample": stage_shape_sample,
    "sdf_mesh": stage_sdf_mesh,
    "motion": stage_motion_sample,
    "render512": stage_render_512,
    "render4096": stage_render_4096,
    "camera100": stage_camera_100,
    "interp": stage_interp,
    "sr1": stage_sr1,
    "sr2": stage_sr2,
    "lut": stage_lut,
    "audio": stage_audio_vocoder,
    "compact": stage_compact,
    "stl_sample": stage_stl_sample,
    "encode": stage_encode,
    "llm_train": stage_llm_train,
    "gpt_gen": stage_gpt_generate,
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeat", type=int, default=3, help="每阶段计时重复次数")
    ap.add_argument("--only", default="", help="逗号分隔的阶段名；空=全部")
    ap.add_argument("--json", default="", help="把结果写到指定 JSON（可选）")
    ap.add_argument("--warmup", action="store_true", default=True)
    args = ap.parse_args()

    names = [n.strip() for n in args.only.split(",") if n.strip()] or list(STAGES)
    unknown = [n for n in names if n not in STAGES]
    if unknown:
        print(f"未知阶段: {unknown}；可选: {', '.join(STAGES)}", file=sys.stderr)
        return 2

    sampler = PeakSampler()
    sampler.start()
    results: dict[str, dict] = {}
    print(f"# torch {torch.__version__} threads={torch.get_num_threads()} "
          f"repeat={args.repeat} 阶段={len(names)}")
    try:
        for name in names:
            try:
                fn = STAGES[name]()
                if args.warmup:
                    fn()
                gc.collect()
                sampler.begin()
                times = []
                for _ in range(max(1, args.repeat)):
                    t0 = time.perf_counter()
                    fn()
                    times.append(time.perf_counter() - t0)
                base, peak = sampler.snapshot()
                med = statistics.median(times)
                results[name] = {
                    "median_ms": round(med * 1000, 1),
                    "min_ms": round(min(times) * 1000, 1),
                    "max_ms": round(max(times) * 1000, 1),
                    "reps": len(times),
                    "rss_before_mb": round(base / memguard.MiB, 1),
                    "stage_peak_mb": round((peak - base) / memguard.MiB, 1),
                }
                print(f"{name:12s} median={med * 1000:8.1f}ms "
                      f"min={min(times) * 1000:8.1f} "
                      f"max={max(times) * 1000:8.1f} "
                      f"rss={base / memguard.MiB:7.1f}MB "
                      f"Δpeak={max(0, peak - base) / memguard.MiB:6.1f}MB")
            except Exception as e:                    # noqa: BLE001
                import traceback
                traceback.print_exc()
                results[name] = {"error": f"{type(e).__name__}: {e}"}
                print(f"{name:12s} FAIL {type(e).__name__}: {e}")
    finally:
        sampler.stop()

    st = memguard.system_memory()
    print(f"# 进程峰值 RSS 采样={sampler.peak / memguard.MiB:.1f}MB "
          f"| 系统 total={st.total / memguard.MiB:.0f}MB "
          f"avail={st.available / memguard.MiB:.0f}MB")
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(results, ensure_ascii=False, indent=2),
                                   encoding="utf-8")
        print(f"# JSON -> {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
