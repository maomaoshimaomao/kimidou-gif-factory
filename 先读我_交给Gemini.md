# 基米斗 GIF 工作流 V1.0（通用 AI 交接入口）

本仓库已固化为 **V1.0 标准化工作流**，任何具备终端与看图能力的 AI（Antigravity、Gemini CLI、Claude Code、Codex、Cursor 等）均可直接按以下两份核心文件零摩擦续做：

1. **标准作业技能（必读）**：[skills/kimidou-gif-factory/SKILL.md](skills/kimidou-gif-factory/SKILL.md)
   - 包含完整 SOP、高趣味选片正反例红线（拒单猫慢走 / 普通缠斗 / 过短残缺 / 暗糊 / 水印 / 烧录字幕）、FFmpeg 256 色高清甜点规格、防卡顿上限（`w <= 540`、`w*h <= 325000`、`fps <= 18.5`）与首尾帧视觉复核硬规矩。
   - 该 Skill 保存在仓库内部，按需加载，**不会自动注入**为全局新会话前缀。
2. **统一总控命令行**：[kimidou_cli.py](kimidou_cli.py)

## 常用一键命令（Windows PowerShell）

```powershell
# 首次使用先复制 KIMIDOU_ENV.ps1.example 为 KIMIDOU_ENV.ps1 并设置 KIMIDOU_GIF_DIR
. .\KIMIDOU_ENV.ps1

# 0) 查看当前成品数、线索余量、B 站登录态与磁盘空间
& $KimidouPy -B .\kimidou_cli.py status

# 1) 全新环境首次建空账本（不覆盖已有账本）
& $KimidouPy -B .\kimidou_cli.py init-workspace

# 2) （可选）B 站扫码登录获取 1080P SDR 源
& $KimidouPy -B .\kimidou_cli.py login --check
& $KimidouPy -B .\kimidou_cli.py login --qr-out .\work\bili_qr.png

# 3) 初始化新一轮并批量下载 + 单遍预构建 overview 概览图
& $KimidouPy -B .\kimidou_cli.py init-round <N> --count 35
& $KimidouPy -B .\kimidou_cli.py acquire <N> --from-leads --target-count 24 --skip-unavailable

# 4) 标尺精看 -> 高清压制 -> 记录结论
& $KimidouPy -B .\kimidou_cli.py review <N> <BV1...> focus a <start> <end>
& $KimidouPy -B .\kimidou_cli.py review <N> <BV1...> render final_01 <start> <end> <x0> <y0> <x1> <y1>
& $KimidouPy -B .\kimidou_cli.py review <N> <BV1...> record --note "..." --accept final_01 "分类" <帧数> "首尾2帧视觉复核通过，无水印、动作完整清晰"

# 5) 原子化落盘 + 自动清理 + 重建画廊 + 原件 SHA-256/防卡顿验收（原生支持单审，无需建空 a/b 文件夹）
& $KimidouPy -B .\kimidou_cli.py finalize <N> --cleanup --gallery --check-caps
```

完整说明与跨平台用法见 [README.md](README.md)。
