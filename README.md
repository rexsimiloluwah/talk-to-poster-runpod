# Talk to Poster (TtP)

**Talk to Poster (TtP)** is the future of poster reading at conferences. Point your phone at a poster, capture it, and use our AI voice guide, running fully on Runpod, to hear a quick explanation of the poster and ask it questions out loud, like talking to the authors themselves.

You could also use a pair of Meta Ray-Ban glasses to just look at a poster and have a hands-free conversation with it for more convenience. Would be cool to test this out if I win the hackathon, wink wink :))

It uses:

* Qwen2.5-VL-7B-Instruct for reading the poster and answering questions about it
* Kokoro-82M for turning answers into natural-sounding speech
* Whisper large-v3-turbo for transcribing spoken questions
* All models are running on a single Runpod GPU pod, so the phone only sends a photo and a voice clip and plays back the answer
* A basic interface is built using Gradio for interaction. With more time, the UI and UX can be improved with a smoother mobile app, live streaming voice and direct support for smart glasses.

![How Talk to this Poster works](docs/architecture.svg)

## The vision: posters you can talk to through your glasses

- 👓 **The goal:** wear **Ray-Ban Meta glasses**, look at any poster, and just ask about it.
- 🗣️ The glasses' camera sees the poster, their mics hear the question, and their speakers play the answer.
- 🧠 This repo is the backend for that: one Runpod GPU that reads posters, listens and talks.
- 📱 **Today** the same system runs in a phone browser: scan a QR code, with nothing to install.
- 🚀 This is the future of poster sessions:
  - no crowding around the author;
  - no language barrier;
  - answers you can check against the poster.

## Demo

- **Live app:** https://7y6gixsawnhpm1-7860.proxy.runpod.net
- **Runpod Live dashboard:** https://7y6gixsawnhpm1-7860.proxy.runpod.net/?view=live
- Nothing to install. Scan the QR code, then snap a poster or tap one of the three example NeurIPS 2023 posters.

## What it does

- 📸 **Snap a poster.** A spoken 30-second summary covers what the paper does, how it works, and why it matters.
- 🎙️ **Ask by voice or text,** e.g. "What's the main result?" The answer is spoken back.
- 🔍 **Visual citations.** After each answer, the poster dims except the region that answer came from.
- 🌍 **Seven languages:** English, Español, Français, Italiano, Português, हिन्दी, 中文.
- 💬 **Follow-ups.** The poster remembers the conversation.

## Research connection

### Models and papers

| Role | Model | Paper |
|---|---|---|
| Reads, answers, points | Qwen2.5-VL-7B-Instruct | Bai et al., *Qwen2.5-VL Technical Report*, 2025. [arXiv:2502.13923](https://arxiv.org/abs/2502.13923) |
| Listens | Whisper large-v3-turbo | Radford et al., *Robust Speech Recognition via Large-Scale Weak Supervision*, ICML 2023. [arXiv:2212.04356](https://arxiv.org/abs/2212.04356) |
| Speaks | Kokoro-82M | Built on StyleTTS 2: Li et al., **NeurIPS 2023**. [arXiv:2306.07691](https://arxiv.org/abs/2306.07691) |

<details>
<summary><b>🔍 Visual citations (grounded answers)</b></summary>

- A spoken answer can be made up, and the listener has nothing to check it against.
- So after each answer, Qwen2.5-VL is asked to **locate** the poster region that supports it.
- The model returns a bounding box in the photo's own pixels, using Qwen2.5-VL's absolute-coordinate grounding.
- The app spotlights that region. If no region fits, it says so instead of inventing one.
- Photos are resized to whole 28-pixel patches, so the boxes line up exactly with the image.

</details>

<details>
<summary><b>🌍 Multilingual speech-to-speech</b></summary>

- Posters are in English; NeurIPS visitors are not all English speakers.
- Whisper transcribes the question in the visitor's language.
- Qwen reads the English poster and answers in that language.
- Kokoro speaks the answer with a native voice for that language.

</details>

## How it uses Runpod

### Architecture

```
phone ── HTTPS ──▶ Runpod proxy (https://<pod>-7860.proxy.runpod.net)
                       │
         Runpod GPU pod: NVIDIA L40S, 48 GB
         ├─ Whisper large-v3-turbo   speech → text
         ├─ Qwen2.5-VL-7B-Instruct   poster + question → answer + bounding box
         └─ Kokoro-82M               answer → speech (7 voices)
                       │
         optional: Runpod Serverless vLLM endpoint for Qwen (pod GPU is the fallback)
```

- All three models share one GPU (about 19 GB of VRAM).
- All GPU work goes through one queue, so several visitors at once never run out of memory.
- Measured on an L40S: Whisper 0.4 s, Qwen 2–4 s, Kokoro 0.2 s, grounding about 1.5 s.

<details>
<summary><b>📡 Runpod Live monitoring</b></summary>

A second tab, built for the booth screen (`/?view=live`):

- **GPU right now:** utilization, VRAM, power and temperature, read from `nvidia-smi` every second.
- **Live chart** of the last 5 minutes of GPU activity.
- **Cost:** the pod's price live from the Runpod API, spend so far, and **cost per answer** (about $0.001).
- **Usage:** visitors, posters explained, questions by voice or typed, languages used, and the citation hit rate.
- **Latency** for every model, per request.
- **Where it runs:** GPU, pod ID and data centre, plus Serverless worker health when an endpoint is in use.

</details>

## Quick start

### One-command deploy

```bash
pip install -r requirements-deploy.txt
echo "RUNPOD_API_KEY=..." > .env          # never commit this
python runpod_utils.py deploy             # create pod → clone → install → serve → print URL + QR
```

Other commands: `list`, `status`, `wait`, `ssh`, `push`, `run`, `qr`, `serverless`, `health`, `stop`.

### Manual pod setup

1. Runpod console → **Pods → Deploy**: L40S or A40, **Runpod PyTorch 2.x** template.
2. Set container disk to 40 GB and volume to 60 GB, and expose HTTP port **7860**.
3. In the pod's terminal:

```bash
cd /workspace && git clone https://github.com/rexsimiloluwah/talk-to-poster-runpod.git poster
cd poster && bash scripts/bootstrap.sh     # setup + download models + start
tail -f app.log
```

4. Open `https://<POD_ID>-7860.proxy.runpod.net`.

<details>
<summary><b>🛠️ Scripts</b></summary>

| Script | What it does |
|---|---|
| `scripts/setup.sh` | ffmpeg, espeak-ng, Python packages |
| `scripts/download_models.sh` | downloads all models in parallel to `/workspace/hf_cache` |
| `scripts/start.sh` / `stop.sh` | start or stop the app in the background |
| `scripts/bootstrap.sh` | all of the above |

</details>

<details>
<summary><b>☁️ Optional: Serverless vision endpoint</b></summary>

```bash
python runpod_utils.py serverless                 # vLLM endpoint for Qwen2.5-VL
export VLM_ENDPOINT_ID=<id> RUNPOD_API_KEY=<key>  # on the pod
bash scripts/start.sh
```

- The vision model then runs on Serverless.
- If a call fails or takes longer than 30 s, it falls back to the pod GPU.

</details>

## Configuration

Everything lives in [`config.yaml`](config.yaml):

- model IDs, precision and token budgets
- prompts (system, summary, question, grounding)
- languages and their Kokoro voices
- monitoring refresh rates and the fallback price
- Runpod pod and Serverless specs

## Run locally without a GPU

```bash
pip install "gradio>=5.20,<6" numpy pillow pyyaml httpx pandas
MOCK=1 python app.py      # fake models; the UI, grounding and dashboard still run
```

## Project layout

```
app.py              Gradio app: Talk tab, models, grounding, spotlight
telemetry.py        GPU sampler, usage metrics, pod price and Serverless health
dashboard.py        Runpod Live tab rendering
runpod_utils.py     deploy / ssh / push / run / QR / Serverless from config.yaml
config.yaml         models, prompts, languages, monitoring, Runpod specs
scripts/            setup, download_models, start, stop, bootstrap
examples/           three NeurIPS 2023 posters (sources in examples/SOURCES.md)
```

## Team

- Similoluwa Okunowo · `<email>`

## License

MIT
