---
name: kimidou-gif-factory
description: >
  End-to-end HD visual-comedy & animal-action GIF production pipeline (V1.1).
  Use when a user wants to produce high-fun, crisp, watermark-free GIFs from
  publicly downloadable Bilibili videos or local MP4 files via visual review,
  sweet-spot FFmpeg 256-color encoding, parallel batch rendering, pipelined
  acquisition, SHA-256 ledgering, and automatic cleanup.
  Stored inside this repository (opt-in; NOT installed into global auto-prefix).
---

# Kimidou GIF Factory — Standard Operating Procedure (V1.1)

This skill is **agent-agnostic**: Claude Code, Codex, Cursor, Antigravity, Gemini CLI, or any multimodal coding agent with shell + image-reading tools can execute the exact same V1.1 pipeline.

## 0. Hard Principles (Non-Negotiable)

1. **Visual Honesty**: Every accepted GIF MUST have its rendered endpoint evidence sheet (`final_01/visual_evidence/gif_001.jpg`) inspected visually by the agent before recording acceptance. Never fabricate visual inspection from automated metadata alone.
2. **Zero Watermarks & Zero Burned-In Captions**: Always crop out platform/author watermarks (typically top-right `y < 120` on 720p or `y < 160` on 1080p) and skip clips with center/bottom burned-in text captions that cannot be cleanly cropped without hurting framing.
3. **High-Fun Comedy / Action Bar** *(Zero Filler)*:
   - **ACCEPT**: Unmistakable visual comedy, surprise, dramatic confrontation, expressive micro-reactions, or complete physical gags readable even muted (e.g., arched crab-walk scaring a dog, dangling while chewing a giant meat strip, cardboard divider cutting off "Bluetooth eye-contact", tiny cat flipping a giant cat with fluff flying, cat meditating under a waterfall, disgusted foot-sniff gag, standing zombie-walk into mega-arch).
   - **REJECT**: Slow single-cat walking (`单猫缓慢走路`), ordinary unremarkable 2-cat tussling (`普通缠斗`), truncated/incomplete actions (`过短/动作不全`), dark blurry night scenes (`暗糊`), distant tiny subjects, gruesome content, static staring, or camera shake masquerading as motion.
4. **Action Completeness First, Then HD Sweet-Spot & Anti-Stutter Caps** *(Default in `source_review.py render`)*:
   - **Never chop an ongoing gag/confrontation in half just to hit 4–5 MiB!** Always capture the full single-shot arc (`setup -> peak action -> reaction / settle`, typically `2.5s–6.0s` when the source keeps playing cleanly without cuts or dead static).
   - Encoder: FFmpeg `palettegen(stats_mode=diff) + paletteuse(dither=bayer:bayer_scale=4)`, forced `256` colors, adaptive original-speed cadence (`content_speed=1`, `concatenated_segments=1`).
   - Resolution-first sweet spot: width `384–540 px` (for `2.5–3.8s` aim `448–540 px` / `3.2–6.8 MiB`; for longer `4.0–6.2s` full arcs step width to `384–460 px` and `11–14 fps` to stay around `5.0–8.5 MiB`), hard anti-stutter ceiling `width <= 540`, `width * height <= 325,000`, `fps <= 18.5`.
5. **Disk Hygiene & Auto-Cleanup**: Always run `finalize` with `--cleanup` so rejected raw `.mp4` files and intermediate review sheets are reclaimed immediately after verified publication.

---

## 1. Environment & First-Time Setup

Run all commands from the repository root using the project's Python 3.11 interpreter (with `-B` to avoid `__pycache__` clutter):

- **Windows PowerShell**:
  ```powershell
  . .\KIMIDOU_ENV.ps1   # copy from KIMIDOU_ENV.ps1.example on first run
  & $KimidouPy -B .\kimidou_cli.py status
  ```
- **Fresh clone (no ledgers yet)**:
  ```bash
  python -B kimidou_cli.py init-workspace --gif-dir ./output_gifs
  ```
- **Check / Refresh Bilibili Login (Optional, Recommended for 1080P SDR)**:
  ```bash
  python -B kimidou_cli.py login --check
  # If expired and user wants 1080P login:
  python -B kimidou_cli.py login --qr-out ./work/bili_qr.png
  ```
  - Without cookies, acquisition falls back cleanly to public explicitly-downloadable tracks (`rights.download == 1`).
  - Never hardcode or commit `.bili_cookies.txt` or `.bili_session.json`.

---

## 2. Standard Batch Production Loop (Round N)

### Step 1 — Stage Round N Leads
Pull deduplicated unprocessed leads (or pass explicit `--uid` + `--bvids`):
```bash
python -B kimidou_cli.py init-round <N> --count 35
# Or custom author / explicit BVs:
python -B kimidou_cli.py init-round <N> --uid <UID> --bvids BV1xxxx BV1yyyy
```

### Step 2 — Acquire HD Sources + Prebuild Overviews (Pipelined Download + Multi-Thread Y-Plane Decode)
```bash
python -B kimidou_cli.py acquire <N> --from-leads --target-count 24 --skip-unavailable
# Optional tuning: --min-interval 4.0 --decode-workers 2
# Add --with-radar if Gemini Overview Radar (JEV) is configured
# Add --allow-any-author when sourcing from a custom public Bilibili creator
```
- Built-in safeguards: `retries=15, fragment_retries=15`, polite `--min-interval 4.0s` spacing measured from download completion (no dead wait after local CPU decode), strict PTS monotonicity verification, and asynchronous `--decode-workers 2` Y-plane overview prebuilding (`overview_01.jpg` + `timeline.json`).
- **Multi-Round Pipelining (Zero Bubbles)**: When producing large batches (`>= 30` GIFs), kick off `acquire <N+1>` in the background while visually reviewing/rendering Round `<N>` so network IO and visual review overlap cleanly.
- If a download hits repeated mcdn TCP resets and leaves a `.part` file in `work/v24/production_batch/resume_round<N>/raw/`, remove the `.part` file and skip that BV.

### Step 3 — Visual Triage (Overview -> Batch Focus -> Batch Render)
1. **Inspect `overview_01.jpg`** for each downloaded BV in `work/v24/production_batch/resume<N>_review_root/<BVID>/source_review/`.
   - Fast-reject dark, blurry, captioned, static, or ordinary-wrestling clips immediately (do not waste time focusing them).
2. **Focus promising comedy/action clips** (generates `a_01.jpg`, `a_02.jpg`, ... with pixel coordinate rulers):
   - Single clip:
     ```bash
     python -B kimidou_cli.py review <N> <BVID> focus a <start_s> <end_s>
     ```
   - **Recommended for batches (`>= 3` clips)** — zero cold-start overhead, concurrent workers:
     ```bash
     python -B kimidou_cli.py batch-focus <N> ./focus_jobs.json --workers 2
     ```
3. **Lock full-arc action window & zero-watermark crop** (`x0 y0 x1 y1` read directly from the focus ruler; capture the entire continuous `setup -> climax -> reaction/settle` beat — typically `2.5s–6.0s`, checking 2–3s after the first peak so you never truncate the payoff):
   - Single clip:
     ```bash
     python -B kimidou_cli.py review <N> <BVID> render final_01 <start_s> <end_s> <x0> <y0> <x1> <y1>
     ```
   - **Recommended for batches (`>= 3` clips)** — single-pass FFmpeg memory pipe + cached sweet-spot bytes + concurrent workers (`~8x` faster):
     ```bash
     python -B kimidou_cli.py batch-render <N> ./render_jobs.json --workers 3
     ```
4. **Visually inspect EVERY rendered GIF endpoint sheet**:
   - Open `resume<N>_review_root/<BVID>/final_01/visual_evidence/gif_001.jpg`.
   - Confirm: crisp edges, clean framing, zero watermark bleed, complete action arc, zero palette banding. If anything is off, adjust timestamps/crop and re-render before accepting.

### Step 4 — Record Verdicts for EVERY Acquired Video in Round N
Every BV in `resume_round<N>/verified_catalog.json` MUST be recorded (either accepted or rejected with an honest reason):
```bash
# Accepted:
python -B kimidou_cli.py review <N> <BVID> record \
  --note "<concise description of the visual gag>" \
  --accept final_01 "<category>" <decoded_gif_frames> "首尾2帧视觉复核通过，无水印、动作完整清晰"

# Rejected:
python -B kimidou_cli.py review <N> <BVID> record --note "<honest rejection reason>"
```

### Step 5 — Atomic Finalize, Auto-Cleanup, Gallery Rebuild & Disk Verification
Single-reviewer mode (`resume<N>_review_root/records.json`) works natively without empty `a/b` placeholder files:
```bash
python -B kimidou_cli.py finalize <N> --cleanup --gallery --check-caps
```
This single command executes:
1. Atomic transactional publication into `KIMIDOU_GIF_DIR` + updates `published.json`, `catalog.json`, `coverage.json`, `next_unprocessed_leads.json`, `CURRENT_STATE.json`.
2. Automatic cleanup of rejected raw `.mp4` files and intermediate review sheets (`completed_cleanup/` receipt).
3. Refreshes `review_gallery.html`.
4. Recomputes SHA-256, byte size, and anti-stutter caps directly from every `.gif` file on disk.

---

## 3. Single Local Video Mode (No Bilibili Needed)

For any local `.mp4` video:
```bash
python -B kimidou_cli.py local-prepare <path/to/video.mp4> <run_dir>
# Review generated source_review sheets, author decisions.json, then:
python -B work/v24/review_workflow.py render <run_dir> <decisions.json>
python -B work/v24/review_workflow.py publish <run_dir> <qa.json>
```

---

## 4. Verification Checklist Before Reporting to the User

- [ ] Every newly published GIF's `gif_001.jpg` was visually inspected.
- [ ] `kimidou_cli.py verify --check-caps` reports `"ok": true` (`missing=[]`, `bad_size=[]`, `bad_hash=[]`, `bad_caps=[]`).
- [ ] Intermediate caches cleaned (`--cleanup`), no stray `.part` files left behind.
- [ ] Report the new GIF list (filename, gag summary, dimensions/fps/size), total library count, gallery link, and drive free space (`Before -> After`).
