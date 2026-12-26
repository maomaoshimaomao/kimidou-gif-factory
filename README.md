# Kimidou GIF Factory (V1.1)

面向人类创作者与**任意 AI Agent**（Claude Code、Codex、Cursor、Antigravity、Gemini CLI 等）的高清趣味/动物动作 GIF 标准化生产工作流。

从公开可下载的 B 站视频或本地 MP4 出发，完成 **去重线索管理 → 1080P SDR 流水线采集与 Y 平面高速概览构建 → 批量标尺精看与零水印裁切 → FFmpeg 内存管道 256 色甜点并发压制 → 首尾帧视觉复核 → 原子化 SHA-256 账本落盘 → 自动清理缓存与本地审片画廊生成** 全闭环。

---

## 核心特性

- **单一真源 CLI（`kimidou_cli.py`）**：统一 `status` / `init-workspace` / `login` / `init-round` / `acquire` / `review` / `batch-focus` / `batch-render` / `finalize` / `verify` / `gallery` / `browse` / `local-prepare` 全流程，告别按轮次复制脚本。
- **V1.1 无损提速引擎**：
  - **渲染提速 ~8×**：单遍 FFmpeg 内存管道（零 BMP 临时盘写入）+ 甜点探测字节流缓存直出（零二次解码/重编）+ `adaptive_schedule` 签名缓存 + `batch-render --workers 3` 并发压制，100% 保持原画质与甜点规则。
  - **采集提速 ~3–4×**：下载网络 IO 与后台 `--decode-workers 2` 多线程 Y 平面解码建总览异步流水线重叠，礼貌限速（`--min-interval 4.0s`）按下载完成时间计算，消除本地解码后的无效死等。
- **开箱即用的通用 Agent Skill**：内置 [skills/kimidou-gif-factory/SKILL.md](skills/kimidou-gif-factory/SKILL.md)，**默认保存在仓库内（不会侵入全局自动前缀）**；任何 AI 读取该文件即可按统一 V1.1 规范稳定产出高质量 GIF。
- **高清甜点压制 + 防卡顿门禁**：默认使用 FFmpeg `palettegen(diff) + paletteuse(bayer_scale=4)` 强制 256 色与自适应原速帧率，分辨率优先（`448–540px`），自动守住防卡顿硬上限（`w <= 540`、`w*h <= 325,000`、`fps <= 18.5`）。
- **原子化增量账本 & 自动清理**：基于 SHA-256 与文件签名校验防止重复入库和半途写坏；`finalize --cleanup` 在确认落盘后自动回收未中选原片与中间审片图。
- **可选 B 站扫码登录（获取 1080P SDR 高码率源）**：内置 `bili_qr_login.py`（纯标准库实现，不依赖第三方加密库），凭证只保存在本地 `.gitignore` 忽略的 `work/.bili_cookies.txt` 中；不登录也可回退到公开可下载清晰度。
- **可选 JEV / Gemini 视觉雷达预筛**：支持通过 `kimidou_radar.py` 在 10 秒下载间隔内并行完成概览预筛，节省审片 Token。
- **单审 & 双审双兼容**：原生支持单 Agent（`resume<N>_review_root`）与双子 Agent 并行审片（`review_a` + `review_b`），无需手工补空壳文件。

---

## 快速开始

### 1. 安装依赖（Python 3.11 + FFmpeg）

确保系统 `PATH` 中已安装 `ffmpeg`，然后创建虚拟环境并安装依赖：

```powershell
# Windows 可直接运行根目录脚本（会自动建 work\shared\.venv311）：
.\安装依赖.bat

# 或手动安装：
python -m venv work/shared/.venv311
work/shared/.venv311/Scripts/python -m pip install -r requirements.txt
```

### 2. 配置环境变量并初始化空工作区

```powershell
# Windows PowerShell：复制模板并按需修改成品输出目录 KIMIDOU_GIF_DIR
Copy-Item .\KIMIDOU_ENV.ps1.example .\KIMIDOU_ENV.ps1
. .\KIMIDOU_ENV.ps1

# 首次克隆初始化空账本与输出目录（不会覆盖已有账本）：
& $KimidouPy -B .\kimidou_cli.py init-workspace
& $KimidouPy -B .\kimidou_cli.py status
```

Linux / macOS：
```bash
export KIMIDOU_GIF_DIR="$PWD/output_gifs"
python3 -B kimidou_cli.py init-workspace
python3 -B kimidou_cli.py status
```

### 3. 批量生产标准流程（第 N 轮）

```bash
# 1) （可选）B 站扫码登录以拉取 1080P SDR 高清源
python -B kimidou_cli.py login --qr-out ./work/bili_qr.png

# 2) 初始化第 1 轮待选清单（支持从 next_unprocessed_leads.json 自动拉取，或显式指定 UID 与 BV）
python -B kimidou_cli.py init-round 1 --uid 21084648 --bvids BV1xxxxxxxxx BV1yyyyyyyyy

# 3) 下载核验原片并单遍预构建 overview_01.jpg（加 --allow-any-author 可抓任意允许下载的 UP 主）
python -B kimidou_cli.py acquire 1 --from-leads --target-count 20 --skip-unavailable

# 4) 审片：看 overview_01.jpg -> 生成带像素标尺的 focus -> 裁剪导出高清 GIF
# 单条模式：
python -B kimidou_cli.py review 1 BV1xxxxxxxxx focus a 5.0 12.0
python -B kimidou_cli.py review 1 BV1xxxxxxxxx render final_01 6.2 8.4 0 160 720 1120
# 批量并发模式（推荐，省冷启动且 2-3 路并发提速 ~8x）：
python -B kimidou_cli.py batch-focus 1 ./focus_jobs.json --workers 2
python -B kimidou_cli.py batch-render 1 ./render_jobs.json --workers 3

# 5) 目检 final_01/visual_evidence/gif_001.jpg 首尾帧后记录结论
python -B kimidou_cli.py review 1 BV1xxxxxxxxx record \
  --note "动作完整搞笑，无水印" \
  --accept final_01 "搞笑名场面" 32 "首尾2帧视觉复核通过，无水印、动作完整清晰"

# 6) 原子化落盘 + 自动清理中间缓存 + 重建本地画廊 + 原件 SHA-256 & 防卡顿验收
python -B kimidou_cli.py finalize 1 --cleanup --gallery --check-caps
```

### 4. 可视化选图台（日常找图发微信，免翻文件夹）

双击根目录的 `打开GIF图库.bat`，或运行：
```bash
python -B kimidou_cli.py browse
```
自动在浏览器打开本地可视化选图台：
- 自动归类为 **炸毛威吓 / 趣味打斗 / 表情反应 / 整活日常 / 跨物种 / 萌趣互动** 6 大类，支持关键词搜索、按作者筛选、收藏夹与手动改分类（保存在本地 `work/gif_user_tags.json`）。
- 每张动图支持 **📋 复制GIF文件**（Windows 直接写入系统剪贴板，去微信/QQ/飞书按 `Ctrl+V` 即发）与 **📂 一键在资源管理器中定位**。

### 5. 本地单视频模式（无需 B 站）

```bash
python -B kimidou_cli.py local-prepare ./path/to/video.mp4 ./work/local_run_01
```
如需启用 YOLO 自动候选框，可按 [work/models/source.json](work/models/source.json) 下载模型并用 `work/models/verify_model.py` 校验 SHA-256；常规手工/AI 审片无需模型权重。

---

## 给 AI Agent 使用（跨工具通用）

在 Claude Code、Codex、Cursor、Antigravity 或任何具备终端与看图能力的 AI 中，直接提示：

> 请先阅读本仓库的 `skills/kimidou-gif-factory/SKILL.md`，然后基于 `kimidou_cli.py` 帮我生产 N 条高清趣味 GIF。

*说明：`SKILL.md` 有意放置在仓库目录 `skills/kimidou-gif-factory/` 下，**不会自动注入**任何客户端的全局默认系统提示词前缀，仅在进入本项目或显式引用时加载。*

---

## 目录结构

```text
kimidou_gif_workflow/
├── kimidou_cli.py                  # V1.0 统一总控 CLI
├── skills/kimidou-gif-factory/
│   └── SKILL.md                    # 跨 AI 通用标准技能文档（按需加载，不污染全局前缀）
├── KIMIDOU_ENV.ps1.example         # PowerShell 环境模板（本地复制为 KIMIDOU_ENV.ps1）
├── requirements.txt                # Python 3.11 依赖清单
├── 安装依赖.bat                    # Windows 一键建虚拟环境脚本
├── 先读我_交给Gemini.md            # 中文速查交接说明
└── work/
    ├── models/                     # 可选 YOLO 模型清单与校验脚本（不含大权重二进制）
    ├── shared/                     # 帧解码、自适应节奏压制、渲染引擎与单测
    ├── v23/                        # V23 归档参考
    └── v24/
        ├── review_workflow.py      # 本地单视频审片管线
        └── production_batch/       # 批量采集、审片、JEV 雷达、登录态、落盘、画廊与单测
            └── archive_migrations/ # 历史一次性迁移脚本归档
```

---

## 运行自动化测试

```bash
python -B -m unittest discover -s work/v24/production_batch -p "test_*.py" -v
```

---

## 隐私与版权声明

- 本仓库**仅包含工作流代码、文档与单元测试**，不包含任何视频原片、GIF 成品、B 站登录 Cookie 或个人本地路径账本。
- 在线采集默认只处理 UP 主公开允许下载（`rights.download == 1`）且非付费的单 P 视频，请尊重原作者版权并合理控制请求频率。

## License

MIT License — see [LICENSE](LICENSE).
