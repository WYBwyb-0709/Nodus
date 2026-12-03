"""smoke_test.py — 冒烟测试：逐模块跑一遍最小前向/反向，验证 v15 关键修复。

用法：
    .venv\\Scripts\\python.exe smoke_test.py     # 全部通过退出码 0

注意：用例**登记**在 PENDING，统一由文件末尾的 `main()` 执行（Windows spawn
下必须有 `if __name__ == "__main__"` 守卫，否则 mp.Manager() 的子进程会重跑
整个测试文件）。
"""
from __future__ import annotations

import json, sys, tempfile, os
import traceback
from pathlib import Path
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
import numpy as np
import torch

ok: list[tuple[str, str]] = []
PENDING: list[tuple[str, object]] = []


def check(name, fn):
    """登记一个用例（真正执行在 run_checks，见文件末尾 main 守卫）。"""
    PENDING.append((name, fn))


def run_checks() -> None:
    for name, fn in PENDING:
        try:
            fn()  # type: ignore[operator]
            ok.append((name, "PASS"))
            print(f"PASS  {name}")
        except Exception as e:
            ok.append((name, f"FAIL: {type(e).__name__}: {e}"))
            traceback.print_exc()
            print(f"FAIL  {name}: {type(e).__name__}: {e}")


# 1. 配置（v14：8K@60）
def t_cfg():
    from cfg import load_cfg
    cfg = load_cfg()
    assert cfg.gen["fps"] == 60 and cfg.gen["resolution"] == [7680, 4320]
    assert cfg.gen["sr_stages"] == [4, 8] and cfg.gen["flow_steps"] == 8
    assert cfg.model["moe"]["n_experts"] == 8
check("cfg", t_cfg)

# 2. 分词器
def t_tok():
    from tokenizer import BPETokenizer
    tk = BPETokenizer(400)
    tk.train(["这是一个测试剧本。角色李明站在门口。" * 20, "hello world 123" * 20])
    ids = tk.encode("李明站在门口，hello 123", add_bos=True, add_eos=True)
    s = tk.decode(ids)
    assert "李明" in s and "123" in s, s
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
        tk.save(f.name); tk2 = BPETokenizer.load(f.name)
    assert tk2.decode(tk2.encode("测试 123")) == "测试 123"
check("tokenizer", t_tok)

# 3. Rectified Flow
def t_flow():
    from flow import RectifiedFlow, flow_matching_loss
    flow = RectifiedFlow()
    x0 = torch.randn(4, 3, 8, 8)
    # 组合损失接口：(model_forward, x0, flow, **cond) -> MSE(v_hat, v)
    fm_loss = flow_matching_loss(lambda xt, tt, **kw: torch.zeros_like(x0), x0, flow)
    assert torch.isfinite(fm_loss) and float(fm_loss) >= 0
    t = flow.sample_t(4)
    x_t, v = flow.noisy_and_target(x0, t)
    assert x_t.shape == x0.shape and v.shape == x0.shape
    # 恒等模型（v=0）采样 8 步
    out = flow.sample(lambda x, tt, **kw: torch.zeros_like(x), (2, 3, 8, 8), steps=8)
    assert out.shape == (2, 3, 8, 8)
check("rectified_flow", t_flow)

# 4. MoE
def t_moe():
    from moe import MoEFeedForward, STYLE_NAMES, style_id
    assert "写实" in STYLE_NAMES and len(STYLE_NAMES) >= 5
    moe = MoEFeedForward(32, 64, n_experts=4, top_k=2, d_style=16)
    x = torch.randn(5, 32)
    out0, aux0 = moe(x, style=torch.tensor([0]))
    out1, aux1 = moe(x, style=torch.tensor([3]))
    assert out0.shape == x.shape and aux0.item() > 0
    # 不同风格 -> 路由不同 -> 输出不同
    assert not torch.allclose(out0, out1)
    out0.sum().backward()
    assert style_id("赛博朋克") == 2 and style_id("不存在") == 0
check("moe", t_moe)

# 5. GPT（MoE + KV cache 一致性）
def t_gpt():
    from llm import GPT, GPTConfig
    mcfg = dict(vocab_size=300, block_size=32, n_layer=2, n_head=2, d_model=64,
                use_moe=True, moe_kw=dict(n_experts=4, top_k=2, d_style=16))
    m = GPT(GPTConfig(**mcfg))
    x = torch.randint(0, 300, (2, 16))
    logits, loss, _, aux = m(x[:, :-1], x[:, 1:], style=torch.tensor([1]))
    (loss + 0.01 * aux).backward()
    # KV cache：全量前向 vs 增量前向的 logits 一致性
    m.eval()
    with torch.no_grad():
        full, _, _, _ = m(x[:1])
        past = None
        inc_logits = []
        for i in range(x.shape[1]):
            l, _, past, _ = m(x[:1, i:i+1], past=past, use_cache=True)
            inc_logits.append(l)
    inc = torch.cat(inc_logits, dim=1)
    assert torch.allclose(full, inc, atol=1e-4), (full - inc).abs().max()
    out = m.generate(torch.randint(0, 300, (1, 4)), 8, style=torch.tensor([2]))
    assert out.shape[1] == 12
check("gpt_moe_kvcache", t_gpt)

# 6. 剧本优化器 + Schema 约束解码
def t_opt():
    from llm import (OptimizerConfig, SchemaJSONDecoder, ScriptOptimizer, extract_json)
    assert extract_json('说明: {"a": 1} 结束') == '{"a": 1}'
    from tokenizer import BPETokenizer
    tk = BPETokenizer(400)
    tk.train(['{"title": "测试", "scenes": [], "characters": []} 剧本' * 5])
    m = ScriptOptimizer(OptimizerConfig(vocab_size=400, block_size=64, n_layer=1,
                                        n_head=2, d_model=32))
    src = torch.randint(0, 400, (1, 16))
    tgt = torch.randint(0, 400, (1, 16))
    _, loss = m(src, tgt[:, :-1], tgt[:, 1:])
    loss.backward()
    dec = SchemaJSONDecoder(tk)
    out = dec.generate_json(m, src, tk.bos_id, tk.eos_id, max_len=20)
    json.loads(out)
    # Schema 状态机：对象键位置只允许 Schema 键名
    mask = dec.allowed_mask('{"ti', 400, torch.device("cpu"))
    assert mask.any()
check("optimizer+schema", t_opt)

# 7. ShapeVAE + LDM（流匹配 + MoE + 风格）+ STL
def t_shape():
    from flow import RectifiedFlow
    from shape import (ShapeVAE, Text2ShapeLDM, sdf_to_mesh, simplify_mesh, write_stl)
    vae = ShapeVAE(latent_ch=4, base_ch=8)
    sdf = torch.randn(1, 1, 64, 64, 64)
    recon, loss, logs = vae(sdf)
    loss.backward()
    ldm = Text2ShapeLDM(4, 8, 32, vae, moe_kw=dict(n_experts=4, top_k=2, d_style=16))
    cond = torch.randn(2, 32)
    flow = RectifiedFlow()
    l = ldm.training_loss(torch.randn(2, 1, 64, 64, 64), cond, flow,
                          style=torch.tensor([1]))
    l.backward()
    out = ldm.sample(cond, flow, 8, steps=3, style=torch.tensor([1]))
    assert out.shape == (2, 1, 64, 64, 64)
    grid = np.ones((16, 16, 16), np.float32)
    grid[4:12, 4:12, 4:12] = -1.0
    v, f = sdf_to_mesh(grid)
    v, f = simplify_mesh(v, f, 20000)
    with tempfile.NamedTemporaryFile(suffix=".stl", delete=False) as fp:
        write_stl(v, f, fp.name)
        assert Path(fp.name).stat().st_size > 84
check("text2shape_flow_moe", t_shape)

# 8. 运动流匹配
def t_motion():
    from flow import RectifiedFlow
    from motion import MotionDiffusion
    m = MotionDiffusion(144, 120, 16, 32, moe_kw=dict(n_experts=4, top_k=2, d_style=16))
    flow = RectifiedFlow()
    loss = m.training_loss(torch.randn(2, 120, 144), torch.randn(2, 32),
                           torch.randn(2, 6), flow, style=torch.tensor([0]))
    loss.backward()
    out = m.sample(torch.randn(1, 32), torch.randn(1, 6), flow, steps=3)
    assert out.shape == (1, 120, 144)
check("motion_flow", t_motion)

# 9. 物理 GNN
def t_physics():
    from physics import PhysicsGNN, PhysicsSimulator, build_radius_graph
    gnn = PhysicsGNN(32, 3)
    sim = PhysicsSimulator(gnn)
    pos, vel = torch.randn(5, 3), torch.randn(5, 3)
    lat, cls = torch.randn(5, 16), torch.randint(0, 5, (5,))
    p2, v2 = sim.step(pos, vel, lat, cls, sdf_fn=lambda p: p[:, 1] - 0.2)
    x = PhysicsSimulator.make_node_features(pos, vel, lat, cls)
    acc = gnn(x, pos, build_radius_graph(pos))
    acc.sum().backward()
check("physics", t_physics)

# 10. 渲染器（torch 路径 + 梯度；GPU 时顺带验证 Triton 一致性）
def t_render():
    from render import (Camera, DeformNet, GaussianRenderer, GaussianSet, render_loss,
                        HAS_TRITON)
    g = GaussianSet(200)
    r = GaussianRenderer(kernel_radius=2)
    cam = Camera(torch.tensor([0., 0., 5.]), torch.tensor([0., 0., 0.]), 1.0, 64, 48)
    d = DeformNet(144, 32, 2)
    rgb, depth = r(g, cam, d, 0.5, torch.randn(144))
    assert rgb.shape == (3, 48, 64) and depth.shape == (1, 48, 64)
    loss = render_loss(rgb, torch.rand_like(rgb))
    loss.backward()
    assert g.mu.grad is not None and g.mu.grad.abs().sum() > 0
    if HAS_TRITON:
        g2 = GaussianSet(200).cuda()
        r_t = GaussianRenderer(kernel_radius=2).cuda()
        cam_c = Camera(torch.tensor([0., 0., 5.]), torch.tensor([0., 0., 0.]), 1.0, 64, 48)
        rgb_t, _ = r_t(g2, cam_c)
        rgb_p, _ = GaussianRenderer(kernel_radius=2, force_torch=True).cuda()(g2, cam_c)
        assert torch.allclose(rgb_t, rgb_p, atol=1e-4)
check("render", t_render)

# 11. 镜头规划
def t_camera():
    from camera import ShotPlanner, interpolate_camera, KEYFRAME_DIM
    assert KEYFRAME_DIM > 0
    m = ShotPlanner(node_feat=32, d_model=64, n_layers=1, max_keyframes=8)
    kf = m(torch.randn(1, 5, 32))[0]
    cam = interpolate_camera(kf, 0.5, 64, 48, torch.device("cpu"))
    assert cam.width == 64
check("camera", t_camera)

# 12. 超分（流匹配+MoE）/ PWC 插帧 / 调色时序平滑
def t_enhance():
    from enhance import (CascadeSR, FlowInterpolator, LUTNet, VideoSRFlow,
                         apply_lut, lut_temporal_loss, smooth_luts)
    from flow import RectifiedFlow
    flow = RectifiedFlow()
    sr = VideoSRFlow(base_ch=8, window=4, moe_kw=dict(n_experts=4, top_k=2, d_style=16))
    hr = torch.rand(1, 4, 3, 16, 16)
    lr = torch.rand(1, 4, 3, 8, 8)
    loss = sr.training_loss(hr, lr, flow, style=torch.tensor([2]))
    loss.backward()
    out = sr.upscale_video(torch.rand(5, 3, 8, 8), flow, steps=2,
                           style=torch.tensor([2]))
    assert out.shape == (5, 3, 16, 16), out.shape
    # PWC 金字塔插帧
    interp = FlowInterpolator(8)
    mid = interp(torch.rand(1, 3, 16, 16), torch.rand(1, 3, 16, 16), 0.5)
    assert mid.shape == (1, 3, 16, 16)
    seq = interp.interpolate_video(torch.rand(3, 3, 16, 16), 2)  # 60fps：×2
    assert seq.shape[0] == 5
    # LUT + 时序平滑
    lutnet = LUTNet(9)
    frames = torch.rand(1, 5, 3, 16, 16)
    lut = lutnet(frames)
    luts = torch.cat([lut, lut + 0.1])
    sl = lut_temporal_loss(luts)
    assert sl.item() > 0
    smoothed = smooth_luts(luts, 0.7)
    assert smoothed.shape == luts.shape
    colored = apply_lut(frames, lut, 9)
    assert colored.shape == frames.shape
    cas = CascadeSR(8, 4, 2, moe_kw=dict(n_experts=4, top_k=2, d_style=16))
    r = cas(torch.rand(3, 3, 8, 8), flow, steps=2, style=torch.tensor([1]))
    assert r.shape[1:] == (3, 32, 32)
check("enhance_flow_pwc", t_enhance)

# 13. 音频（流匹配）
def t_audio():
    from audio import (FoleyFlow, MelVocoder, MixerGCN, apply_mix, log_mel, save_wav)
    from flow import RectifiedFlow
    flow = RectifiedFlow()
    mel = log_mel(torch.randn(1, 2205))
    assert mel.shape[1] == 80
    voc = MelVocoder(80, 8, 2)
    loss = voc.training_loss(torch.randn(1, 1, 1024), torch.randn(1, 80, 4),
                             torch.zeros(1, dtype=torch.long),
                             torch.zeros(1, dtype=torch.long), flow)
    loss.backward()
    w = voc.synthesize(torch.randn(1, 80, 4), torch.zeros(1, dtype=torch.long),
                       torch.zeros(1, dtype=torch.long), flow, steps=2)
    assert w.shape == (1, 1024)
    fol = FoleyFlow(80, 32, 8)
    video = torch.rand(1, 8, 3, 16, 16)
    l2 = fol.training_loss(torch.randn(1, 1, 80, 32), video, flow)
    l2.backward()
    g = fol.generate(video, flow, steps=2)
    assert g.shape == (1, 1, 80, 32)
    mixer = MixerGCN()
    params = mixer(torch.randn(1, 3, 16), torch.eye(3).unsqueeze(0))
    mixed = apply_mix([torch.randn(1000), torch.randn(800), torch.randn(1000)], params)
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as fp:
        save_wav(mixed, fp.name)
        assert Path(fp.name).stat().st_size > 44
check("audio_flow", t_audio)

# 14. 剪辑
def t_edit():
    from edit import EditorPolicy, VQAScorer, compute_reward, ppo_update, shot_features
    vqa = VQAScorer(8)
    assert vqa(torch.rand(2, 4, 3, 16, 16)).shape == (2,)
    pol = EditorPolicy()
    opt = torch.optim.Adam(pol.parameters(), 1e-3)
    states = torch.randn(8, 27)
    logits, cut, val = pol(states)
    acts = torch.randint(0, 16, (8,))
    dist = torch.distributions.Categorical(logits=logits)
    ppo_update(pol, opt, states, acts, dist.log_prob(acts).detach(),
               torch.randn(8), torch.randn(8), epochs=1)
    assert shot_features(torch.rand(4, 3, 16, 16), 2).shape == (27,)
    assert compute_reward(torch.rand(4), torch.rand(4, 5), torch.rand(4, 5)).shape == (4,)
check("edit", t_edit)

# 15. 世界状态与检查点
def t_world():
    from world import (ConsistencyMemoryBank, WorldState, layout_from_script,
                       load_world_checkpoint, save_world_checkpoint)
    script = {"characters": [{"name": "李明"}, {"name": "小美"}],
              "scenes": [{"description": "李明站在门口，小美坐在沙发上"}]}
    chars = layout_from_script(script, torch.device("cpu"))
    world = WorldState(chars)
    mem = ConsistencyMemoryBank(0.1)
    with tempfile.TemporaryDirectory() as d:
        save_world_checkpoint(world, mem, Path(d) / "ck.pt")
        w2, m2 = load_world_checkpoint(Path(d) / "ck.pt", torch.device("cpu"))
        assert len(w2.characters) == 2
check("world+checkpoint", t_world)

# 16. 数据工具
def t_data():
    from data import PhysicsDataset, generate_physics_data, LMDataset, SRPairsDataset
    d = generate_physics_data(10, 3)
    assert d["pos"].shape == (10, 3, 3)
    p, v, a = PhysicsDataset(d)[0]
    lm = LMDataset(list(range(500)), 32)
    x, y = lm[0]
    assert (y == x + 1).all()
    sr = SRPairsDataset([np.random.randint(0, 255, (10, 16, 16, 3), dtype=np.uint8)], 4, 2)
    hr, lr = sr[0]
    assert hr.shape == (4, 3, 16, 16) and lr.shape == (4, 3, 8, 8)
check("data", t_data)

# 17. IPC（含风格共享键）
def t_ipc():
    import multiprocessing as mp
    from ipc import Message, Event, make_shared_state, push_feedback, drain_queue
    assert callable(push_feedback)
    mgr = mp.Manager()
    shared = make_shared_state(mgr)
    assert shared["style"] == "写实"
    q = mgr.Queue()
    q.put(Message.event(Event.LOG, text="hi"))
    assert drain_queue(q)[0].payload["text"] == "hi"
    mgr.shutdown()
check("ipc", t_ipc)

# 18. 语法编译全部文件
def t_compile():
    import py_compile
    for f in ["gui.py", "main.py", "crawl.py", "train.py", "gen.py", "flow.py",
              "moe.py", "render.py", "llm.py", "shape.py", "motion.py",
              "enhance.py", "audio.py", "edit.py", "world.py", "data.py",
              "utils.py", "cfg.py", "ipc.py", "tokenizer.py", "camera.py",
              "physics.py", "gates.py", "adapt.py", "openworld.py",
              "simplify.py"]:
        py_compile.compile(str(ROOT / f), doraise=True)
check("compile_all_26", t_compile)



# ---------------------------------------------------------------- 19. 生成流水线集成
def t_pipeline():
    import gen as gen_mod
    from cfg import Cfg
    from world import WorldState, ConsistencyMemoryBank
    from render import GaussianSet, GaussianRenderer
    from camera import ShotPlanner
    from motion import MotionDiffusion
    from physics import PhysicsGNN, PhysicsSimulator
    from enhance import FlowInterpolator, CascadeSR, LUTNet
    from flow import RectifiedFlow

    cfg = Cfg({
        "gen": {"fps": 4, "resolution": [64, 64], "render_res": [32, 32],
                "interp_ratio": 2, "sr_stages": [2, 2], "flow_steps": 2,
                "style": "写实", "use_interp": True},
        "model": {"text_cond_dim": 32,
                  "moe": {"n_experts": 4, "top_k": 2, "d_style": 16},
                  "motion": {"pose_dim": 144, "horizon": 8, "base_ch": 16},
                  "physics": {"hidden": 32, "n_layers": 2},
                  "interp": {"base_ch": 16},
                  "sr": {"base_ch": 16, "window": 4},
                  "color": {"lut_size": 9, "window": 5}},
        "data": {}, "train": {}, "paths": {"ckpt": "/tmp/ckpt", "out": "/tmp/out"},
    })
    dev = "cpu"
    p = gen_mod.GenerationPipeline.__new__(gen_mod.GenerationPipeline)
    p.cfg, p.device, p.style, p.shared = cfg, dev, 0, {}
    p.log = lambda m: None

    gauss = GaussianSet(256).to(dev)
    with torch.no_grad():
        gauss.mu.uniform_(-3, 3)
        gauss.mu[:, 2] -= 6.0
        gauss.logit_opacity.normal_(2.0, 0.5)
    world = WorldState(frame=0, characters=[], scene_gaussians=gauss)
    memory = ConsistencyMemoryBank()
    moe_kw = dict(cfg.model["moe"])
    frames = list(p._render_range(
        world, memory, {"title": "t", "characters": [], "scenes": []},
        ShotPlanner().to(dev), GaussianRenderer().to(dev),
        MotionDiffusion(144, 8, 16, 32, moe_kw=moe_kw).to(dev),
        PhysicsSimulator(PhysicsGNN(32, 2).to(dev), dt=0.25),
        FlowInterpolator(16).to(dev), CascadeSR(16, 4, 2, moe_kw=moe_kw).to(dev),
        LUTNet(9).to(dev), RectifiedFlow(device=dev), 0, 12, 32, 32, 4))
    assert len(frames) == 12, f"帧数错误: {len(frames)}"
    assert frames[0].shape == (64, 64, 3), frames[0].shape
    print("  [PASS] 19. 生成流水线集成（三阶段并行、帧数/分辨率对齐）")
check("pipeline_integration", t_pipeline)



# 20. 审阅门禁（gates）
def t_gates():
    import threading, time
    from gates import GateKeeper, ReviewGate, REVIEW_STAGES
    assert "script" in REVIEW_STAGES and "final" in REVIEW_STAGES
    class FakeQ:
        def __init__(self): self.msgs = []
        def put(self, m): self.msgs.append(m)
    shared = {"review_stages": ["script"], "review_timeout_s": 0.0}
    gk = GateKeeper(FakeQ(), shared)
    assert set(gk.enabled_stages) == {"script"}
    assert gk.check("assets", {"kind": "text", "text": "x"}, artifact=42) == 42
    def user():
        time.sleep(0.3)
        ReviewGate.respond(shared, shared["review_request_id"], False, feedback="重来")
        time.sleep(0.3)
        ReviewGate.respond(shared, shared["review_request_id"], True, edited={"v": 2})
    threading.Thread(target=user, daemon=True).start()
    retries = []
    out = gk.check("script", {"kind": "json", "text": "{}"}, artifact={"v": 1},
                   on_retry=lambda fb: (retries.append(fb), {"v": 9})[1])
    assert retries == ["重来"] and out == {"v": 2}
check("gates_review", t_gates)

# 21. 自适应分辨率（adapt）
def t_adapt():
    from adapt import ResolutionPlanner, RES_TIERS, plan_summary
    pl = ResolutionPlanner(max_tier="8K")
    hi = pl.plan_shot("特写：面部泪水与皮肤纹理细节", 0.95, 0.2)
    lo = pl.plan_shot("过场空镜，远景模糊剪影", 0.2, 0.5)
    assert RES_TIERS[hi.tier][0] > RES_TIERS[lo.tier][0]
    assert ResolutionPlanner(max_tier="4K").plan_shot("特写 细节 纹理", 1.0, 0).tier == "4K"
    plans = ResolutionPlanner(max_tier="16K", budget=2.0).plan_script(
        [{"description": "普通", "importance": 0.1, "motion": 0.1}] * 10)
    assert sum(p.cost for p in plans) / len(plans) <= 2.0 + 1e-6
    assert "镜头" in plan_summary([hi, lo])
check("adaptive_resolution", t_adapt)

# 22. 开放域图元组合（openworld）
def t_openworld():
    from openworld import OpenDomainGate, compose_from_spec, spec_from_json
    spec = [{"type": "sphere", "position": [0, 1, 0], "size": [0.5] * 3, "color": [1, 0, 0]},
            {"type": "box", "position": [0, 0.2, 0], "size": [1, 0.2, 1], "color": [0, 0, 1]},
            {"type": "plane", "position": [0, 0, 0], "size": [2, 2, 0.02], "color": [0.5] * 3}]
    g = compose_from_spec(spec, n_per=64)
    assert g.mu.shape == (192, 3) and g.color_sh.shape == (192, 9, 3)
    assert abs(float(g.color_sh[0, 0, 0].detach()) - 1.0) < 1e-5
    assert len(spec_from_json('x [{"type":"sphere"}] y')) == 1
    odg = OpenDomainGate({"人类", "建筑"}, 0.3)
    assert odg.confidence("人类") > 0 and odg.is_open_domain("水豚月球火锅店zz")
check("openworld_primitives", t_openworld)

# 23. 高斯减面合并（simplify）
def t_simplify():
    import torch
    from render import GaussianSet
    from simplify import compact
    torch.manual_seed(0)
    N = 401
    g = GaussianSet(N)
    with torch.no_grad():
        for c in range(4):
            s = slice(c * 100, (c + 1) * 100)
            g.mu[s] = torch.tensor([c * 5.0, 0, 0]) + torch.randn(100, 3) * 0.01
            col = torch.zeros(3); col[c % 3] = 0.8
            g.color_sh[s, 0] = col
            g.log_scale[s] = -4.0
            g.logit_opacity[s] = 2.0
        g.mu[400] = torch.tensor([50., 50., 50.])
        g.color_sh[400, 0] = torch.tensor([0.1, 0.9, 0.2])
        g.logit_opacity[400] = 2.0
    merged, rep = compact(g, voxel=0.1, color_thresh=0.05, planarize=True)
    assert merged.n <= 45 and rep["ratio"] < 0.15
    sc = merged.scales.detach()
    fr = sc.min(dim=-1).values / sc.max(dim=-1).values
    assert int((fr < 0.5).sum()) >= 4            # 存在压扁的几何面元
    for c in range(4):
        assert (merged.mu - torch.tensor([c * 5.0, 0, 0])).norm(dim=-1).min() < 0.05
    assert float(merged.opacity.max()) > 0.88     # 不透明度聚合 1-Π(1-o)
check("gaussian_merge", t_simplify)

# 24. 内存管家（4GB 机器兜底：探测、预算、封顶、清缓存）
def t_memguard():
    import memguard
    st = memguard.system_memory()
    if st.known:
        assert 0 <= st.available <= st.total and 0 <= st.percent <= 100
    b = memguard.compute_budget(3 * memguard.GiB, 300 * memguard.MiB,
                                cfg_workers=8, cfg_batch=16, max_workers=4)
    assert b.workers <= 4 and b.batch_size >= 1
    assert b.max_pixels >= 640 * 360
    assert b.level in ("ok", "tight", "critical")
    assert memguard.cap_resolution(7680, 4320, 230400) == (640, 360)
    assert memguard.cap_resolution(1280, 720, 10 ** 9) == (1280, 720)
    r = memguard.release_caches()
    assert r["freed"] >= 0
    # 巡检：压力回调只触发一次，恢复后重新武装（不真的开线程）
    class _S:
        total, available, used, process_rss, percent = (1, 1, 0, 0, 0.0)
        known = True
    seen = []
    g = memguard.MemoryGuard(interval=1.0, threshold=10 ** 12,
                             on_pressure=lambda s: seen.append(1))
    import memguard as _m
    orig = _m.system_memory
    try:
        _m.system_memory = lambda: _S()
        g.check_once(); g.check_once()
    finally:
        _m.system_memory = orig
    assert seen == [1]
check("memguard", t_memguard)

def main() -> int:
    """运行全部用例并汇总（Windows spawn 必须有 main 守卫）。"""
    run_checks()
    fails = [x for x in ok if x[1] != "PASS"]
    print(f"\n===== {len(ok) - len(fails)}/{len(ok)} 通过 =====")
    for name, res in fails:
        print(f"  ✖ {name}: {res}")
    return 1 if fails else 0


if __name__ == "__main__":
    import multiprocessing as mp
    mp.freeze_support()
    raise SystemExit(main())
