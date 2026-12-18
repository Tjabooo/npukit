# Changelog

All notable changes to this project are listed here ([Keep a Changelog](https://keepachangelog.com), [SemVer](https://semver.org)).

## [Unreleased]

- Security: the gateway refuses requests that carry a web `Origin` other than this machine's (403). Before, any
  web page open in a browser could POST to `127.0.0.1:13306` and make it load a model and generate (a "no-cors"
  POST needs no preflight). Pages served from localhost still work; `[server] allow_origins` lists other
  origins (`["*"]` = any). Programs that are not browsers are unaffected.
- `install.sh` as an update keeps units you switched off: a disabled `npud.socket` or `npu-index.timer` is no
  longer re-enabled (`NPUKIT_INDEX=1` turns the timer back on).
- GPU backend: a background **OCR lane** (`[llamacpp] ocr_model`, default PaddleOCR-VL 1.6 0.9B on `flm_port + 3`).
  Chat requests for model `ocr` run there, next to the chat model instead of swapping it out, and don't show as busy.
- GPU backend: each model server now unloads after its own idle timeout, so one busy server no longer keeps
  the others in VRAM. `max_components` default 3 → 4. `scripts/get-models.sh` fetches PaddleOCR-VL (`--no-ocr` skips).

## [0.2.0] - 2026-11-10

Rewritten in Rust: one `npu` binary (gateway, CLI, overlay callbacks), same commands, config, files and API.

- `npu` starts in ~1 ms instead of 80–100 ms (Python start-up): every translate-overlay keystroke, chip click,
  waybar click and Hyprland bind is that much quicker. `npu status` 240 → 45 ms (most of it is `flm version`).
- Search ranks on the stored vectors only and fetches the text of the winners afterwards: ~10 ms over 15k
  chunks instead of ~100 ms (with numpy) plus start-up. The existing index is reused as is.
- The gateway runs on a single-threaded tokio loop; idle it still sits in epoll with no timers.
- Model servers get `PR_SET_PDEATHSIG`, so they can't outlive a crashed gateway and hold the NPU or VRAM.
- The file tools no longer follow symlinks out of a granted folder in the built-in search (when `rg` is missing).
- Install: `install.sh` builds with cargo, or installs a prebuilt binary (`NPUKIT_BINARY=…`); it removes the
  Python package and venv and keeps the config and index. No Python or numpy needed at runtime.
- Tests: unit tests plus end-to-end tests that run `npu serve` against the fake flm/llama/whisper servers.

### Earlier, unreleased in 0.1

- `[llamacpp.models] <tag>.idle_unload`: a model can stay loaded longer (or shorter) than `[power]`, e.g. a
  translation model kept warm through a game while a big model still leaves after 5 minutes.
- `npu ocr --pick` starts loading the reading model while the language list is open.

- Memory guard: a PSI memory-pressure trigger kills the model servers when RAM available falls under
  `[server] memory_guard_gb` (1.5 GB), and npud.service sets `OOMScoreAdjust=500`, so a model can't take
  the desktop or a game down. `hf = "…"` models are sized from the Hugging Face file list for the RAM check
  before they download; the check runs off the event loop.

- Translation is faithful by default: the prompt tells the model never to refuse, soften or censor
  profanity, insults or slurs (the 9B model refused vulgar game chat before), and OCR transcribes them as
  written. `[ocr] translate_context` adds notes (source, slang glossary); `[ocr] translate_ocr_model` picks
  the model that reads the region when translating. The GPU quality model gets its vision projector.

- `npu chat` (conversation) and file access for `npu ask` / `npu chat`: with folders in `[tools] read`
  (or `--read PATH`, `/read PATH`) the model calls read-only tools (list_dir, find_files, search_text,
  read_file) before answering. Outside paths, symlink escapes and `[tools] deny` (keys, `.env`, `.ssh/`, …)
  are refused. Falls back to a plain answer on servers without tool calls.
- GPU quality model gets a 32k context for the files it reads.

- `npu translate`: an eww overlay to translate a message you write. Language chips (recent first, any
  language can be typed), Enter translates and copies, Enter again types the translation into the window
  underneath (wtype). Own eww instance, colours from `[translate.colors]`, optional `on_open`/`on_close`
  hooks (a Hyprland submap for Esc). Its own message prompt (`[translate] prompt`): the OCR prompt's
  "return it unchanged if already in {lang}" made small models skip Swedish → English. Also in `npu menu`;
  `npu translate -t LANG "text"` prints without the overlay.
- GPU backend: `[server] backend = "llamacpp"` runs the same tools (dictation, OCR, translate, describe,
  search, the OpenAI endpoint, the waybar module) on llama.cpp + whisper.cpp for machines without an NPU.
  One server per component, so swapping the chat model keeps Whisper loaded; unknown or missing models
  fail before anything is unloaded. `scripts/get-models.sh` downloads the defaults (Qwen3.5-9B + vision
  projector, Whisper large-v3-turbo). `NPUKIT_INDEX=0 ./install.sh` skips the search index timer.
- `npu ocr --describe` / `--ask`: the notification says Describe / Answer instead of OCR.
- GPU backend headroom: `[llamacpp] vram_reserve` (20%) becomes llama.cpp's `--fit-target` (no more
  `-ngl 999`, which forced models that didn't fit into VRAM and spilled), `ram_reserve_gb` (4) refuses
  loads that would starve RAM, `threads` caps CPU threads, Whisper falls back to the CPU at the reserve,
  and npud.service runs with `CPUWeight=50`. `npu status` shows VRAM/RAM per server and overall.
- GPU `quality` is now Qwen3.6-35B-A3B (UD-IQ3_XXS, 13.2 GB) instead of gpt-oss-20b.

- `npu ocr --translate [LANG]`: read a screen region and translate it (default `[ocr] translate_to`,
  English); also in `npu menu`.
- `npu menu`: region actions (OCR, translate, describe) wait for the menu to finish fading out
  before the screen freezes for the selection, so the menu no longer shows up in the capture
  (`[ui] menu_close_wait`, default 0.45 s).
- `npu ocr --pick`: choose the target language in a searchable rofi list before selecting the region
  (English and native names plus codes, the last used on top so Enter repeats it, any unlisted
  language can be typed; `[ui] lang_theme`). "Translate region" in `npu menu` uses it too.
- `status.json` next to the waybar file: the same gateway state as plain JSON for scripts.
- `npu index` also indexes extensionless files that start with `#!` (scripts in `bin/`).
- `npu search --rofi QUERY` skips the prompt and opens the results.
- `[ui] menu_theme` and `search_theme` config keys for the rofi themes.
- Battery and idle-cost runs in `docs/benchmarks.md`.

## [0.1.0] - 2026-11-05

- First release.
