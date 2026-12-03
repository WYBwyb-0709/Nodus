# Nodus——filmaker · 全自研 AI 电影生成系统（v15.1）

30+ 个 Python 模块 + `cfg.yaml`，三进程架构，全部神经网络从零实现。
默认入口是本地 Web UI（`webui.py` + `web/`，零第三方 Web 依赖，HTTP/SSE 用标准库），
旧 Qt 界面保留为 `python main.py --qt`。在 v14（8K@60 / MoE 风格 / Rectified Flow /
Triton kernel）基础上新增 **人机协同审阅、自适应分辨率、开放域泛化、高斯减面、
终末地工业风 GUI、多来源数据爬虫（含反爬与增量）**，并完成一轮全项目缺陷修复。

## 环境准备（**项目内虚拟环境，不用系统 Python**）

```bash
# 1) 在项目根目录创建虚拟环境（仅这一步用到系统 Python）
python -m venv .venv

# 2) 装依赖（GPU 用户把 cpu 索引换成对应 CUDA 版本）
.venv\Scripts\python.exe -m pip install -U pip
.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu   # Windows/Linux CPU
.venv\Scripts\python.exe -m pip install -r requirements.txt

# 3) 环境自检（解释器/PyTorch/ffmpeg/权重/依赖/可写目录）
.venv\Scripts\python.exe main.py --check

# 4) 启动（默认 Web UI，自动打开浏览器）
.venv\Scripts\python.exe main.py

#    旧 Qt 界面（需要 PySide6）
.venv\Scripts\python.exe main.py --qt
```

其它系统级依赖：**ffmpeg**（编码/抽帧）。Qt 界面的 STL 预览另需可选的
`pyvista`+`pyvistaqt`；Web UI 自带浏览器 STL 查看器，不需要它们。

### Windows：`import torch` 报 WinError 1114

torch 会把 `<venv>\Lib\site-packages\torch\lib` 加进 DLL 搜索路径，优先级高于
`System32`，于是会先加载系统里那份**过旧**的 VC 运行时（如 14.32）导致初始化失败。
用项目自带脚本修复（会把 14.44 的 DLL 复制进 torch/lib，并备份原文件）：

```bash
.venv\Scripts\python.exe tools\fix_vcruntime.py          # 检查并修复
.venv\Scripts\python.exe tools\fix_vcruntime.py --check  # 只看版本
```

> 重装/升级 torch 后 `torch/lib` 会被覆盖，需要重新运行一次。

### Windows：`.venv\Scripts\python.exe` 报 “Unable to create process”

Store 版 Python 通过 `WindowsApps` 下的应用执行别名启动。Store 更新或包注册损坏后，
别名可能失效，venv 的 `python.exe` 转发器就会报：

```text
Unable to create process using '...\WindowsApps\PythonSoftwareFoundation.Python.3.13_qbz5n2kfra8p0\python.exe'
```

先备份 `pyvenv.cfg`，然后在当前用户的普通 PowerShell 中重新注册 Store 包
（管理员窗口会把包注册给管理员，可能修不到当前用户）：

```powershell
Copy-Item .venv\pyvenv.cfg .venv\pyvenv.cfg.bak

# 包名里的 3.13 按 pyvenv.cfg 的 version 替换
$pkg = Get-AppxPackage *PythonSoftwareFoundation.Python.3.13* | Select-Object -First 1
$pkg | Select-Object Name, Version, InstallLocation
Add-AppxPackage -Register "$($pkg.InstallLocation)\AppxManifest.xml" -DisableDevelopmentMode
```

然后确认别名存在，并让 `.venv\pyvenv.cfg` 的 `home` / `executable` 指回可用的
解释器（`home` 是目录，`executable` 才是 `python.exe`）。版本号可能是
3.12 / 3.13 / 3.14，包名后缀以 `Get-AppxPackage` 输出为准：

```ini
home = C:\Users\<用户名>\AppData\Local\Microsoft\WindowsApps\PythonSoftwareFoundation.Python.3.13_qbz5n2kfra8p0
executable = C:\Users\<用户名>\AppData\Local\Microsoft\WindowsApps\PythonSoftwareFoundation.Python.3.13_qbz5n2kfra8p0\python.exe
```

```powershell
Test-Path "$env:LOCALAPPDATA\Microsoft\WindowsApps\PythonSoftwareFoundation.Python.3.13_qbz5n2kfra8p0\python.exe"
.venv\Scripts\python.exe -V
.venv\Scripts\python.exe main.py --check
```

若重新注册后别名仍不可用，通常是 Store 包本身损坏；用 python.org 安装器重建
`.venv` 比继续修 `pyvenv.cfg` 稳。不要直接删除 `pyvenv.cfg` 了事。

## 命令行

```bash
python main.py                                  # 默认：本地 Web UI（自动开浏览器）
python main.py --web --port 8765                # 显式启动 Web UI
python main.py --web --host 127.0.0.1 --no-browser
python main.py --qt                             # 旧 Qt 界面（需要 PySide6）
python main.py --train                          # 无界面训练
python main.py --gen myproject --script 剧本.txt   # 无界面生成
python main.py --crawl 电影 4K 风景               # 多来源爬取训练视频
python main.py --crawl 参考图 --crawl-assets --crawl-sources bing baidu
python main.py --check                          # 环境自检
python main.py --version

# 验证
python smoke_test.py                            # 24 项冒烟测试
python -m pytest -q                             # 全部单元 / 集成 / CLI 测试
.venv\Scripts\python.exe tools\gui_probe.py     # Qt GUI 行为探针
.venv\Scripts\python.exe tools\web_probe.py     # Web UI 行为探针
.venv\Scripts\python.exe tools\verify_all.py --qt windows   # 一条命令跑全量验证
```

`--web` 与 `--qt` 互斥；`--port` 被占用时自动顺延到下一个可用端口。Web UI 的地址、
token 和八个页面见下一节。

无界面生成（`--gen`）时，审阅门禁不会无限等待：未确认的环节按
`NODUS_REVIEW_TIMEOUT`（默认 1800 秒）自动放行；想全自动可把
`gen.review_stages` 设为 `[]`。

## 本地 Web UI（默认入口）

`python main.py` 启动 `webui.py` 的 HTTP 服务，默认打开
`http://127.0.0.1:8765/`；端口被占用时自动顺延。Web 服务不引入 Web 框架
（HTTP/SSE 用标准库），也不 import torch / PySide6，训练、生成、爬取仍在独立
子进程中跑。

```bash
python main.py                       # 默认 Web UI + 自动开浏览器
python main.py --web --port 8765     # 显式指定端口
python main.py --web --host 127.0.0.1 --no-browser
python main.py --qt                  # 旧 Qt 界面
```

| 页面 | 内容 |
|---|---|
| 总览 | 可用内存、活跃任务、项目库、最新成片、内存管家、实时动态、环境自检 |
| 生成 | 剧本导入/粘贴、风格路由、审阅环节预选、开始/暂停/恢复/停止、进度与管线、成片播放器、本次资产 |
| 训练 | 11 个阶段的进度轨、loss 曲线、训练日志、安全停止/强制结束 |
| 资产 | 项目/抓取素材范围、STL/高斯/图片/视频/音频筛选、缩略图、浏览器 STL 查看、修改意见 |
| 爬取 | 关键词、视频/素材模式、来源勾选、每关键词上限、增量/强制重爬、遥测报告与日志 |
| 审阅 | 待审阅预览、通过/编辑通过/打回重生成、预选审阅环节、裁决历史 |
| 日志 | 训练/生成/爬取/系统筛选、搜索、自动滚动、下载、清屏 |
| 设置 | 常用项可视化编辑、`cfg.yaml` 高级编辑、内存/编码/爬取参数、自检、退出服务 |

- **实时状态**：`/api/events` 用 SSE 推送 `state` 与 `logs`，状态约 0.8 秒一次；
  断线后按 `Last-Event-ID` 续传。日志页和总览的“实时动态”都来自这条流。
- **本地绑定与 token**：默认只监听 `127.0.0.1`。每次启动生成一个随机 token，
  写进 `index.html` 的 `<meta name="nodus-token">`；所有 POST 写操作要求
  `X-Nodus-Token`。只读 GET 和静态文件不校验 token，所以不要把 `--host` 改成
  `0.0.0.0` 或公网地址；需要远程访问时自己加反向代理和认证。
- **文件服务**：`/api/file` 支持 `Range`（206/416）、`ETag` 与 `download=1`，
  视频拖动进度和“下载原片”都走这里。
- **STL 查看**：`web/stl.js` 自带二进制/ASCII STL 解析与 canvas 渲染，支持拖拽
  旋转、滚轮缩放，不需要 pyvista/VTK。
- **审阅门禁**：Web UI 启动时即接管审阅端（`gui_attached=True`），被勾选的环节
  会停在审阅页等待裁决；未勾选的环节自动通过。只有 `--gen` 这种无界面生成才
  使用 `NODUS_REVIEW_TIMEOUT` 兜底超时。

## 视频编码与浏览器播放

生成成片默认用 H.264：

- `gen.codec: h264`（默认）：`libx264 -preset veryfast`，`-pix_fmt yuv420p`、
  `-tag:v avc1`、`-movflags +faststart`。主流浏览器可直接播放，低内存 CPU 机器
  编码也更快。
- `gen.codec: h265`：`libx265`，`-tag:v hvc1`，同画质下体积更小，但播放依赖
  浏览器、系统和 GPU 的 HEVC 解码能力。

截至 2026 年，Safari 对 HEVC 支持最完整；Chrome/Edge 依赖操作系统/GPU 提供的
HEVC 解码能力，Chromium 本身不带软件 HEVC 解码器，Windows 上可能还需要安装
HEVC 视频扩展；Firefox 的支持也依赖系统解码器，且不同平台/版本不一致。因此
“MP4 文件”不等于“Chromium 一定能播”。

Web UI 播放器在 `error` 时会显示“无法在此浏览器播放”，并给出“下载成片”按钮
（`/api/file?...&download=1`）。设置页的「视频编码器」或 `cfg.yaml` 的
`gen.codec` 可切换，改动在下次生成时生效。

## 内存管家（低内存机器必备）

默认配置按 8K@60 规划，单帧 RGB float32 就要 ~100MB；在 3GB 内存的机器上
直接开跑，训练/生成会把系统和浏览器一起挤进交换区，表现就是「整个电脑卡死」。
`memguard.py` 把「卡死」变成「降级 + 提示」：

- **探测**：优先 `psutil`，没有就用 Windows `GlobalMemoryStatusEx` / Linux
  `/proc/meminfo`；读不到就什么都不做（绝不误伤）。
- **启动预算**：`install()` 在训练/生成进程开跑前按可用内存下调
  `train.num_workers`、`train.batch_size`、`gen.resolution`（非自适应模式）
  或 `gen.max_tier`（自适应模式），并写进 `shared["mem_budget"]`。
  例：3GB 机器上 8K 固定分辨率会被压到 ~1080p 以内。
- **运行期巡检**：`MemoryGuard` 守护线程每 5 秒看一次可用内存，低于
  「总内存 10%」时触发降级：`gc.collect()` + Windows `EmptyWorkingSet`
  + 压一压子进程工作集，并在分段渲染时继续压低后续片段的分辨率。
- **训练**：每个 epoch 结束回收一次；生成：每个片段结束回收一次
  （都是廉价回收，只有压力状态下才做「清工作集」这种重手段）。
- **Web UI / Qt GUI**：Web UI 总览页、Qt「系统」页有内存面板（总量/可用/本进程 +
  进度条 + 一键释放缓存），5 秒刷新；启动训练/生成前若内存吃紧会先确认，训练与
  生成同时启动会劝阻。
- **CLI**：`python main.py --check` 会报告内存与建议预算。

相关配置（`cfg.yaml` 的 `system` 段，全部可选）：

```yaml
system:
  mem_limit_gb: 0        # 0 = 按物理内存；也可硬性限制（如 2.2）
  reserve_ratio: 0.25    # 留给系统/其他程序的余量比例
  max_workers: 2         # DataLoader 进程数硬上限（3–4GB 机器建议 0-2）
  guard: true            # 运行期巡检
  guard_interval_s: 5.0
  auto_downscale: true   # 启动时自动下调 batch/workers/分辨率
```

### 8K 生成的显存封顶

除了 memguard 的降档，8K 档本身还有两条“不降画质”的封顶路径（`cfg.yaml`）：

```yaml
model:
  sr: {tile_mode: auto, tile_size: 256, tile_overlap: 64, tile_threshold: 4096}
gen:
  stream_window: auto     # 调色：auto = 长边 ≥4096 才按行带流式
```

- **超分空间分块**：`auto`（默认）只在每一级**输出**长边超过 `tile_threshold`
  （4096 ≈ 8K 档）时启用，逐块推理、重叠羽化融合，激活显存按 `tile_size²` 封顶；
  小分辨率行为与旧整帧实现完全一致。块边用「无效带」权重（感受野内压到近 0），
  128/64 分块对整帧的 PSNR ≈ 90dB（最大误差 ~3e-3）。`tile_mode: off` 可强制旧行为。
- **调色窗口流式**：只对窗口中间帧做 3D LUT，并在 8K 下按 512 行一带 `grid_sample`，
  单带临时张量约几十 MB；`stream_window: off` 恢复整帧一次性应用。

### 3GB 机器的现实预期

默认 `cfg.yaml` 是按 8K@60、`train.batch_size: 4`、`train.epochs.*` 60–300
规划的全量配置。3GB Windows 机器上直接按默认参数开训，很可能 OOM 或被系统杀掉；
默认 8K 档的生成也会非常吃力，通常要等 memguard 降档后再跑。memguard 会按可用
内存压低 batch/workers/分辨率，但不会改变模型规模，也不保证全量训练能跑完。

建议顺序：

1. `python main.py --check` 先看内存与建议预算；
2. 先跑 `smoke_test.py`（含端到端流水线集成）确认环境；
3. 训练用一份缩小的配置：复制 `cfg.yaml` 为 `cfg.tiny.yaml`，把
   `train.batch_size` 设为 1、`train.num_workers` 设为 0、`train.epochs.*` 设为 1，
   `gen.resolution` 设为 `[1280, 720]`、`gen.max_tier` 设为 `"1080p"`、
   `system.mem_limit_gb` 设为 2.2，再跑
   `python main.py --cfg cfg.tiny.yaml --check` / `--train`；
4. 生成先用低分辨率、短片段和自适应档位，观察总览页的内存读数，再逐级放大。

3GB 上把“全量训练 + 8K 生成”当作默认路径不现实；把目标换成小模型、小分辨率、
少 epoch 的验证，才能稳定跑完。若在 LLM 阶段仍然 OOM，说明默认模型规模本身超出
3GB；memguard 只调运行时预算，需要缩小 `model.*` 或改用外部小模型。

## Qt GUI（`--qt` · 终末地工业风 · 六页签）

Web UI 是默认入口；这一节只描述 `python main.py --qt` 启动的旧界面，需要额外安装
PySide6。两套界面共用同一套 IPC、审阅门禁和内存管家。

| 页签 | 内容 |
|---|---|
| 剧本 | 上传/粘贴剧本、AI 生成、提交优化、修改意见反馈 |
| 资产审阅 | STL 预览（pyvistaqt）、逐资产修改意见 |
| 训练监控 | 启动/软停训练、实时 loss 曲线（限频重绘+自动抽稀）、日志 |
| 生成与播放 | 项目名、风格、开始/暂停/恢复、进度条、内置播放器 |
| 审阅中心 | 预选要人工确认的环节、分辨率方案、当前审阅请求裁决（通过/打回/编辑通过） |
| 系统 | 设置（分辨率/帧率/SR/训练/路径/爬取/内存）、**内存管家面板**、**自检**、**爬取资产**、输出目录、配置摘要 |

- 审阅请求是**非阻塞**提示：自动切到审阅中心 + 页签高亮 + 状态栏 + 标题栏 ⚠，
  不再用模态弹窗卡住队列轮询。
- 关闭窗口遵循「停止标志 → join → terminate → kill」，不会留孤儿训练进程；
  窗口几何/页签位置用 QSettings 记住。
- 训练/生成/爬取都在子进程跑（**非 daemon**，否则 DataLoader 的 worker 会被禁止），
  异常退出时把 exitcode 写进日志。
- 界面字体在运行时用 `QFontDatabase` 挑一个本机存在的中文字体（微软雅黑优先）；
  QSS 的 `font-family` 不支持逗号回退列表，直接写多个名字会导致整条规则失效。
- loss 曲线（matplotlib）与 STL 预览（VTK）都套用深色主题，避免暗色界面里出现白色大块。
- `tools/gui_shot.py --platform windows` 可把六个页签渲染成 PNG（需要真实桌面字体）；
  默认的 `offscreen` 平台没有字体库，只适合检查布局。

## v15 / v15.1 升级摘要

| 升级项 | 实现 |
|---|---|
| 全环节人工审阅 | `gates.py`：11 个审阅环节（剧本/资产/布局/镜头/关键帧/插帧/超分/调色/音频/分段/成片），Web UI 审阅页或 Qt 审阅中心复选框**预选要看哪些**；被选中环节暂停并推送预览，支持 **通过 / 打回（附意见重生成）/ 编辑后直接采用**；回复走单键原子写（`review_reply`），无界面运行时自动兜底超时 |
| 自适应分辨率 | `adapt.py`：逐镜头由大模型（无权重时启发式）决定 1080p/2K/4K/8K/16K 档，按内容重要度/细节/运动量评分，支持全局算力预算约束（超限自动从低分镜头降级），级联超分按档跑前 k 级 |
| 开放域泛化 | `openworld.py`：置信度门控——已知概念走神经形状生成；**未知概念由 LLM 分解为几何图元场景图**（球/盒/圆柱/平面），实例化为高斯簇资产，与正常资产同管线渲染；图元预算按**最大余数法**分配（任意体积配比下总量恒等于预算） |
| 高斯减面 | `simplify.py`：体素哈希聚类 + 同色细分 + **矩保持合并**（质心/协方差/不透明度聚合）+ **PCA 压扁成几何面元（surfel）**，典型冗余资产压缩至 ~10% |
| 数据爬虫（I 类全部） | `crawl.py`/`crawl_sources.py`/`crawl_net.py`/`crawl_index.py`：B 站/优酷/腾讯/爱奇艺走 yt-dlp，必应/百度/搜狗/小红书/抖音走 HTTP 解析；统一 `SearchAPI` 抽象 + 注册表、URL+sha256 双层去重索引、断点续跑与增量间隔、配额账本（条数/字节/时长）、UA 池/代理池（失败冷却）/Cookie 登录态/robots 缓存/Crawl-delay、验证码与登录墙识别、内容魔数校验、结构化统计与报告 |
| Qt GUI 重设计 | 《明日方舟：终末地》工业机能风：警戒黄 #FFD400 × 工业黑 × 暖白文字、直角控件、HUD 铭牌式分组框、警示条纹进度条；新增"审阅中心"与"系统"页签 |
| 本地 Web UI | `webui.py` + `web/`：默认入口，八页（总览/生成/训练/资产/爬取/审阅/日志/设置）、SSE `/api/events`、浏览器 STL、写操作 token、文件 Range；Qt 界面保留为 `--qt` |

## 文件结构

| 文件 | 职责 |
|---|---|
| `main.py` | 入口：Web UI（默认）/ Qt / 训练 / 生成 / 爬取 / 自检 / 版本 |
| `webui.py` | 本地 Web UI：HTTP/SSE 服务、每轮 token、进程控制、设置、文件 Range |
| `web/` | 前端静态资源（`index.html`/`app.js`/`style.css`/`stl.js`/`icon.svg`），无第三方依赖 |
| `gui.py` | 旧 Qt GUI（`--qt`，六页签）、STL 预览、播放器、loss 曲线、设置/自检/爬取 |
| `selfcheck.py` | 环境自检（Web UI 设置页 / Qt「系统」页与 `--check` 共用） |
| `memguard.py` | **内存管家**：系统内存探测、启动预算（workers/batch/分辨率）、运行期巡检与缓存回收 |
| `cfg.py` / `cfg.yaml` | 配置（范围/枚举/未知键校验、原子保存、路径展开） |
| `ipc.py` | 三进程通信（含 REVIEW_REQUEST 事件与审阅共享状态） |
| `gates.py` | **审阅门禁系统**：环节注册表、阻塞裁决、超时策略、GateKeeper |
| `adapt.py` | **自适应分辨率规划器**：5 档位、LLM/启发式双路径、算力预算约束 |
| `openworld.py` | **开放域图元组合器**：4 种图元表面采样、LLM 场景图解析、置信度门控 |
| `simplify.py` | **高斯减面**：体素聚类、同色合并、矩保持、PCA 面元化、剪枝 |
| `crawl.py` | 爬取主流程：搜索→过滤→下载→校验→索引→配额→报告 |
| `crawl_sources.py` | 搜索来源适配器（9 个来源，统一 `SearchItem`/`SearchAPI`） |
| `crawl_net.py` | 抓取基础设施：HttpSession、UA/代理/Cookie、robots、限速、探测拦截、内容校验 |
| `crawl_index.py` | 去重索引 / 断点与增量状态 / 配额账本 |
| `utils.py` | 种子、AMP、EMA、调度器、fused AdamW、原子 checkpoint、旋转换算、PNG/MP4 编解码 |
| `tokenizer.py` | 从零实现的字节级 BPE（词表 32768） |
| `flow.py` | Rectified Flow 核心（logit-normal 采样、8 步 Euler） |
| `moe.py` | 稀疏 MoE（8 专家 top-2、风格条件路由、Switch 负载均衡） |
| `llm.py` | GPT（MoE + KV cache）、剧本优化器、JSON Schema 约束解码 |
| `shape.py` | 文本→3D 流匹配（VAE + 3D U-Net + MoE）、Marching Cubes → STL |
| `motion.py` | 运动流匹配（1D U-Net + MoE）、Audio2Face、MFCC |
| `physics.py` | 神经物理 GNN、半隐式欧拉、SDF 碰撞 |
| `render.py` | 高斯泼溅（Triton 手写 kernel，仅推理；训练走 PyTorch 等价路径）、SIREN 形变、SH 光照 |
| `camera.py` | 镜头计划 Transformer、非均匀 Catmull-Rom 摄像机插值 |
| `enhance.py` | 级联超分（按镜头跑前 k 级）、PWC 金字塔光流插帧、3D LUT 调色 |
| `audio.py` | 流匹配声码器、FoleyFlow、混音 GCN、5.1 声道 |
| `edit.py` | VQA 美学评分、PPO 剪辑策略 |
| `data.py` | 抽帧、运动分割、标注器、姿态估计、物理数据（解析式回退） |
| `train.py` | 训练进程：12 个模型调度、真实数据集构建、流匹配 + 随机风格训练、断点续训、JSONL loss 日志 |
| `world.py` | 世界状态、一致性记忆库、检查点 |
| `gen.py` | 生成进程：门禁集成、逐镜头分辨率、减面接入、三阶段并行流水线 |
| `smoke_test.py` | 24 项冒烟测试（含端到端流水线集成、内存管家） |
| `tests/` | pytest 用例（配置/爬虫/门禁/工具/GUI/CLI/自检/内存管家/Web UI） |
| `tools/fix_vcruntime.py` | Windows VC 运行时修复脚本 |
| `tools/gui_shot.py` | 离屏截取 Qt GUI 各页签（界面回归/出图） |
| `tools/gui_probe.py` | GUI 行为探针：内存管家面板/启动拦截、审阅请求与裁决写回 |
| `tools/web_probe.py` | Web UI 行为探针：token、SSE、Range、静态资源与关键 API |
| `tools/verify_all.py` | 一条命令跑全量验证（compileall/pyflakes/冒烟/pytest/Web 探针/GUI 探针） |

## 审阅工作流（v15 核心交互）

```
cfg.yaml / Web UI 审阅页 / Qt 审阅中心勾选环节
        │
生成进程走到被勾选环节 ──→ 保存预览（文本/PNG/STL/视频）
        │                   推送 REVIEW_REQUEST
        ▼
Web UI 审阅页 / Qt 审阅中心展示裁决 ──→ 通过 → 继续
                        打回+意见 → 该环节带意见重生成 → 再次审阅
                        编辑通过 → 直接采用用户修改后的产物
```

未勾选环节零阻塞全自动；`review_timeout_s > 0`（或无界面运行时的兜底值）超时自动通过。
Web UI 作为审阅端时不设超时，关掉服务或生成进程退出后待审阅请求失效。

## 验证

### 冒烟测试（24 项）

配置、BPE、Rectified Flow、MoE、GPT+KV cache 等价性、JSON 约束解码、
形状/运动流匹配、物理、渲染与梯度、摄像机、PWC 光流插帧、音频、剪辑、
世界检查点、数据管线、IPC、26 模块编译、流水线端到端集成、
**审阅门禁全链路（打回→重生成→编辑通过 / 超时兜底 / 无界面降级）、
自适应分辨率（分档/封顶/预算）、开放域图元组合、高斯减面（压缩率/面元化/矩保持）**。

### 全部测试与探针

```bash
.venv\Scripts\python.exe smoke_test.py
.venv\Scripts\python.exe -m pytest -q
.venv\Scripts\python.exe tools\gui_probe.py
.venv\Scripts\python.exe tools\web_probe.py
.venv\Scripts\python.exe tools\verify_all.py --qt windows
```

- `pytest` 跑全部单元/集成/CLI 测试；具体数量以本机收集结果为准，不在文档里写死。
- `tools/gui_probe.py` 检查 Qt 的内存管家面板、启动拦截和审阅裁决写回。
- `tools/web_probe.py` 检查 Web 服务的 token、SSE、Range 与关键 API；`tools/verify_all.py`
  已把它纳入同一条命令（`--skip web` 可跳过）。
- `tools/verify_all.py --qt windows` 依次执行 compileall、pyflakes（已安装时）、
  `smoke_test.py`、pytest、Web 探针、GUI 探针；任一步失败退出码为 1。

## 说明

- 自适应分辨率以 1080p 为基准算力 1，16K 为 64；`res_budget` 控制全片均值上限。
- 高斯减面参数在 `gen.gaussian_merge`（体素边长/同色阈值/是否面元化）。
- 开放域词表：`data/datasets/shape_vocab.txt`（训练子系统产出；缺失时默认全部走神经生成）。
- 训练数据通过 yt-dlp 抓取国内平台 + 网页素材爬取；请遵守平台条款与 robots.txt。
- 旧版本号模型（< v15 的 LUT 权重）需重训，`train.py` 会校验 checkpoint 的模型版本。
