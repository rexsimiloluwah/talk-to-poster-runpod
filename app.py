"""Talk to this Poster: point your phone at a research poster and talk to it.

A visitor scans a QR code and photographs any poster. The poster explains
itself out loud, answers spoken questions in the visitor's language, and
backs every answer with a visual citation: it lights up the figure, table
or paragraph the answer came from.

Three open models run on one Runpod GPU (all settings live in config.yaml):

- Qwen2.5-VL-7B-Instruct reads the poster, answers, and grounds each answer
  to a region of the poster with its native bounding-box output.
- Whisper large-v3-turbo turns spoken questions into text.
- Kokoro-82M reads every answer aloud.

A second tab, "📡 Runpod Live", shows the GPU, the visitors and the cost
per answer as they happen; open /?view=live fullscreen on the booth screen.

Environment variables:
    MOCK=1           Run the interface with fake models and a simulated GPU.
    VLM_ENDPOINT_ID  Optional Runpod Serverless vLLM endpoint for the vision
                     model. The copy on the pod stays as a fallback.
    RUNPOD_API_KEY   API key for that endpoint, and for looking up the pod's
                     price. Runpod injects a pod-scoped one. Never commit it.
    PORT             Overrides the port in config.yaml.
    PUBLIC_URL       Link for the Live tab's QR code when not on a Runpod pod.
"""

import os
import re
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Callable, Iterator

# Keep model downloads on the persistent Runpod volume
if os.path.isdir("/workspace"):
    os.environ.setdefault("HF_HOME", "/workspace/hf_cache")

import gradio as gr
import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageEnhance, ImageOps

import dashboard
import runpod_utils
import telemetry

CONFIG = yaml.safe_load((Path(__file__).parent / "config.yaml").read_text())
APP = CONFIG["app"]
VISION = CONFIG["models"]["vision"]
LISTEN = CONFIG["models"]["speech_to_text"]
SPEAK = CONFIG["models"]["text_to_speech"]
LANGUAGES = CONFIG["languages"]
PROMPTS = CONFIG["prompts"]
MONITORING = APP["monitoring"]
FLAGS = {name: spec.get("flag", "") for name, spec in LANGUAGES.items()}

MOCK = os.environ.get("MOCK") == "1"
VLM_ENDPOINT_ID = os.environ.get("VLM_ENDPOINT_ID", "")
RUNPOD_API_KEY = os.environ.get("RUNPOD_API_KEY", "")
USE_SERVERLESS = bool(VLM_ENDPOINT_ID and RUNPOD_API_KEY)

# Qwen2.5-VL sees images in 28x28 pixel patches; Kokoro speaks at 24 kHz
PATCH = 28
TTS_RATE = 24000
EVIDENCE_LABEL = "🔍 Where the poster says it"

# Usage counters for the Runpod Live tab, shared by every request
METRICS = telemetry.UsageMetrics(feed_size=MONITORING["feed_size"])


def prepare_image(image: Image.Image) -> Image.Image:
    """Turn a phone photo upright and fit it to the model's pixel budget.

    The size is snapped to whole 28-pixel patches, so Qwen2.5-VL leaves it
    as is and the boxes it returns are in this image's own pixels.

    Args:
        image: Photo as uploaded from the browser.

    Returns:
        An upright RGB image of at most max_pixels pixels.
    """
    image = ImageOps.exif_transpose(image).convert("RGB")
    area = image.width * image.height
    scale = min(1.0, (APP["max_pixels"] / area) ** 0.5)
    width = max(PATCH, int(image.width * scale) // PATCH * PATCH)
    height = max(PATCH, int(image.height * scale) // PATCH * PATCH)
    return image.resize((width, height), Image.Resampling.LANCZOS)


def system_prompt(language: str) -> str:
    """Fill the visitor's language into the system prompt.

    Args:
        language: Key into the languages section of config.yaml.

    Returns:
        The system prompt for the vision model.
    """
    return PROMPTS["system"].replace("{language}", LANGUAGES[language]["name"])


def build_turns(chat: list[dict], question: str | None = None) -> list[dict]:
    """Lay out the conversation for the vision model to continue.

    The first user turn always asks for the summary, and the poster image is
    attached to it. Later turns replay the recent chat so follow-up
    questions keep their context.

    Args:
        chat: Messages shown so far, starting with the poster's summary.
        question: New question to append, or None to ask for the summary.

    Returns:
        A list of {"role", "content"} turns with plain-text content.
    """
    turns = [{"role": "user", "content": PROMPTS["summary"]}]
    turns += chat[:1] + chat[1:][-2 * APP["max_exchanges"]:]
    if question:
        content = f"{question} {PROMPTS['question_suffix']}"
        turns.append({"role": "user", "content": content})
    return turns


def to_qwen_messages(turns: list[dict], system: str | None) -> list[dict]:
    """Format turns for Qwen's chat template, image on the first turn.

    Args:
        turns: Conversation from build_turns.
        system: System prompt, or None for Qwen's default.

    Returns:
        Messages for processor.apply_chat_template.
    """
    messages = []
    if system:
        text = {"type": "text", "text": system}
        messages.append({"role": "system", "content": [text]})
    for index, turn in enumerate(turns):
        content = [{"type": "text", "text": turn["content"]}]
        if index == 0:
            content.insert(0, {"type": "image"})
        messages.append({"role": turn["role"], "content": content})
    return messages


def to_openai_messages(
    image: Image.Image,
    turns: list[dict],
    system: str | None,
) -> list[dict]:
    """Format turns for an OpenAI-style API, image on the first turn.

    Args:
        image: Prepared poster image.
        turns: Conversation from build_turns.
        system: System prompt, or None for the model's default.

    Returns:
        Messages for the Serverless chat completions call.
    """
    messages = [{"role": "system", "content": system}] if system else []
    for index, turn in enumerate(turns):
        content = turn["content"]
        if index == 0:
            content = [
                {
                    "type": "image_url",
                    "image_url": {"url": runpod_utils.image_to_data_url(image)},
                },
                {"type": "text", "text": content},
            ]
        messages.append({"role": turn["role"], "content": content})
    return messages


def clean_for_speech(text: str) -> str:
    """Strip markdown, URLs and LaTeX so the voice does not read them out.

    Args:
        text: Raw model output.

    Returns:
        Plain text ready for text-to-speech.
    """
    text = re.sub(r"https?://\S+", "", text)

    # Drop math the model wrote despite the prompt, e.g. \( O(d\sqrt{T}) \)
    text = re.sub(r"\\\(.*?\\\)|\\\[.*?\\\]|\$\$.*?\$\$|\$[^$]*\$", "", text)
    text = re.sub(r"\\[a-zA-Z]+|[{}\\]", "", text)
    text = re.sub(r"\s+([,.;:])", r"\1", text)

    text = re.sub(r"[*_#`>|~]+", "", text)
    return re.sub(r"\s+", " ", text).strip()


def parse_box(
    text: str,
    size: tuple[int, int],
) -> tuple[tuple[int, int, int, int], str] | None:
    """Read the first bounding box from Qwen2.5-VL's JSON grounding output.

    Args:
        text: Model output, e.g. [{"bbox_2d": [x1, y1, x2, y2], "label": ...}].
        size: Width and height of the image the model saw.

    Returns:
        The box clamped to the image and its label, or None if the output
        holds no usable box.
    """
    # Take the bbox_2d list, or failing that any list of four numbers
    found = re.search(r'"bbox_2d"\s*:\s*\[([^\]]+)\]', text) or re.search(
        r"\[\s*([\d.]+\s*,\s*[\d.]+\s*,\s*[\d.]+\s*,\s*[\d.]+)\s*\]",
        text,
    )
    if not found:
        return None
    try:
        x1, y1, x2, y2 = (float(v) for v in found.group(1).split(",")[:4])
    except ValueError:
        return None

    # Clamp to the image and reject slivers
    width, height = size
    x1, x2 = sorted((min(max(x1, 0), width), min(max(x2, 0), width)))
    y1, y2 = sorted((min(max(y1, 0), height), min(max(y2, 0), height)))
    if x2 - x1 < 8 or y2 - y1 < 8:
        return None

    label = re.search(r'"label"\s*:\s*"([^"]*)"', text)
    box = (int(x1), int(y1), int(x2), int(y2))
    return box, label.group(1) if label else "evidence"


def highlight_region(
    image: Image.Image,
    box: tuple[int, int, int, int],
) -> Image.Image:
    """Dim the poster except the evidence region, and outline that region.

    Args:
        image: Prepared poster image.
        box: Region to keep lit, as (x1, y1, x2, y2) pixels.

    Returns:
        A new image with the region spotlighted.
    """
    spotlight = ImageEnhance.Brightness(image).enhance(0.3)
    spotlight.paste(image.crop(box), box[:2])
    ImageDraw.Draw(spotlight).rectangle(
        box,
        outline=(255, 196, 0),
        width=max(4, image.width // 150),
    )
    return spotlight


def to_playable_audio(chunks: list[np.ndarray]) -> tuple[int, np.ndarray]:
    """Join float audio chunks into 16-bit PCM that browsers play.

    Args:
        chunks: Float waveforms in [-1, 1] at TTS_RATE.

    Returns:
        The sample rate and the joined int16 waveform.
    """
    if chunks:
        audio = np.concatenate(chunks)
    else:
        audio = np.zeros(TTS_RATE // 2, dtype=np.float32)
    pcm = (np.clip(audio, -1, 1) * 32767).astype(np.int16)
    return TTS_RATE, pcm


@contextmanager
def stopwatch(timings: dict, name: str) -> Iterator[None]:
    """Time a model step for the readout and the Runpod Live tab.

    The GPU counts as busy while the block runs.

    Args:
        timings: Dict to record into.
        name: Step name shown in the latency readout.
    """
    start = time.perf_counter()
    with METRICS.busy():
        yield
    seconds = time.perf_counter() - start
    timings[name] = seconds
    METRICS.record_step(name, seconds)


def format_timings(timings: dict) -> str:
    """Render the per-model latency readout shown under the poster.

    Args:
        timings: Seconds per step, in the order the steps ran.

    Returns:
        Markdown for the readout, or an empty string before any step ran.
    """
    if not timings:
        return ""
    steps = " · ".join(f"{name} {sec:.1f}s" for name, sec in timings.items())
    where = f"{HARDWARE} · vision on {MODELS.last_backend}"
    return f"⚡ {steps}<br><small>{where}</small>"


class PosterModels:
    """The three models behind the poster's voice, loaded once on the GPU."""

    def __init__(self) -> None:
        """Load the vision, speech-recognition and text-to-speech models."""
        import torch
        from kokoro import KModel, KPipeline
        from transformers import (
            AutoProcessor,
            Qwen2_5_VLForConditionalGeneration,
            pipeline,
        )

        self.gpu_name = torch.cuda.get_device_name()
        self.last_backend = "pod GPU"

        # Vision-language model that reads and grounds the poster
        self.vlm = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            VISION["id"],
            torch_dtype=getattr(torch, VISION["dtype"]),
            device_map="cuda",
        )
        self.processor = AutoProcessor.from_pretrained(VISION["id"])

        # Speech recognizer for spoken questions
        self.asr = pipeline(
            "automatic-speech-recognition",
            model=LISTEN["id"],
            torch_dtype=getattr(torch, LISTEN["dtype"]),
            device="cuda",
        )

        # One shared Kokoro model with a phonemizer per language; a language
        # that fails to load is skipped rather than crashing the app
        voice_model = KModel(repo_id=SPEAK["id"]).to("cuda").eval()
        self.languages = {}
        for name, spec in LANGUAGES.items():
            try:
                self.languages[name] = KPipeline(
                    lang_code=spec["kokoro"],
                    repo_id=SPEAK["id"],
                    model=voice_model,
                )
            except Exception as error:
                print(f"Skipping {name} voice: {error}")

        # Warm up the voice so the first visitor doesn't wait
        self.speak("Ready.", next(iter(self.languages)))
        print(f"Models loaded on {self.gpu_name}: {list(self.languages)}")

    def ask(
        self,
        image: Image.Image,
        turns: list[dict],
        system: str | None,
        max_tokens: int,
    ) -> str:
        """Run the vision model and count its tokens for the Live tab.

        Args:
            image: Prepared poster image.
            turns: Conversation from build_turns.
            system: System prompt, or None for the model's default.
            max_tokens: Longest reply to generate, in tokens.

        Returns:
            The model's reply text.
        """
        start = time.perf_counter()
        text, tokens = self.generate(image, turns, system, max_tokens)
        METRICS.record_generation(
            tokens,
            time.perf_counter() - start,
            self.last_backend,
        )
        return text

    def generate(
        self,
        image: Image.Image,
        turns: list[dict],
        system: str | None,
        max_tokens: int,
    ) -> tuple[str, int]:
        """Run the vision model on the poster and a conversation.

        Uses the Runpod Serverless endpoint when one is configured, and
        falls back to the copy on this pod if that call fails.

        Args:
            image: Prepared poster image.
            turns: Conversation from build_turns.
            system: System prompt, or None for the model's default.
            max_tokens: Longest reply to generate, in tokens.

        Returns:
            The model's reply text and the number of tokens generated.
        """
        if USE_SERVERLESS:
            try:
                text, tokens = runpod_utils.serverless_chat(
                    VLM_ENDPOINT_ID,
                    RUNPOD_API_KEY,
                    VISION["id"],
                    to_openai_messages(image, turns, system),
                    max_tokens,
                    timeout=APP["serverless_timeout"],
                )
                self.last_backend = "Runpod Serverless"
                return text, tokens
            except Exception as error:
                print(f"Serverless call failed, using the pod GPU: {error}")
        self.last_backend = "pod GPU"
        return self.ask_local(image, turns, system, max_tokens)

    def ask_local(
        self,
        image: Image.Image,
        turns: list[dict],
        system: str | None,
        max_tokens: int,
    ) -> tuple[str, int]:
        """Run Qwen2.5-VL on this pod's GPU.

        Args:
            image: Prepared poster image.
            turns: Conversation from build_turns.
            system: System prompt, or None for Qwen's default.
            max_tokens: Longest reply to generate, in tokens.

        Returns:
            The model's reply text and the number of tokens generated.
        """
        import torch

        prompt = self.processor.apply_chat_template(
            to_qwen_messages(turns, system),
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = self.processor(
            text=[prompt],
            images=[image],
            return_tensors="pt",
        ).to(self.vlm.device)

        # Generate greedily and keep only the new tokens
        with torch.inference_mode():
            output = self.vlm.generate(
                **inputs,
                max_new_tokens=max_tokens,
                do_sample=False,
            )
        new_tokens = output[:, inputs.input_ids.shape[1]:]
        text = self.processor.batch_decode(
            new_tokens,
            skip_special_tokens=True,
        )[0]
        return text, int(new_tokens.shape[1])

    def reply(
        self,
        image: Image.Image,
        chat: list[dict],
        language: str,
        question: str | None = None,
    ) -> str:
        """Summarize the poster, or answer a question about it.

        Args:
            image: Prepared poster image.
            chat: Messages shown so far, starting with the summary.
            language: Visitor's language, a key of config.yaml languages.
            question: Visitor's question, or None for the summary.

        Returns:
            The reply as plain text, ready to speak.
        """
        if question:
            max_tokens = VISION["answer_max_tokens"]
        else:
            max_tokens = VISION["summary_max_tokens"]
        text = self.ask(
            image,
            build_turns(chat, question),
            system_prompt(language),
            max_tokens,
        )
        return clean_for_speech(text)

    def locate(
        self,
        image: Image.Image,
        claim: str,
    ) -> tuple[tuple[int, int, int, int], str] | None:
        """Find the region of the poster that backs up a claim.

        Args:
            image: Prepared poster image.
            claim: Answer whose evidence we want to show.

        Returns:
            The region's box and label, or None if the model gave no box.
        """
        prompt = PROMPTS["grounding"].replace("{claim}", claim[:500])
        text = self.ask(
            image,
            [{"role": "user", "content": prompt}],
            None,
            VISION["grounding_max_tokens"],
        )
        return parse_box(text, image.size)

    def transcribe(self, audio_path: str, language: str) -> str:
        """Turn a recorded question into text with Whisper.

        Args:
            audio_path: Path to the recording from the browser.
            language: Visitor's language, a key of config.yaml languages.

        Returns:
            The transcribed question.
        """
        result = self.asr(
            audio_path,
            generate_kwargs={
                "language": LANGUAGES[language]["name"].lower(),
                "task": "transcribe",
            },
        )
        return result["text"].strip()

    def speak(self, text: str, language: str) -> tuple[int, np.ndarray]:
        """Read text aloud with Kokoro in the visitor's language.

        Args:
            text: Plain text to speak.
            language: Visitor's language, a key of config.yaml languages.

        Returns:
            The sample rate and int16 waveform.
        """
        results = self.languages[language](
            text,
            voice=LANGUAGES[language]["voice"],
            speed=SPEAK["speed"],
        )
        chunks = [
            audio.detach().cpu().numpy() if hasattr(audio, "detach") else audio
            for _, _, audio in results
            if audio is not None
        ]
        return to_playable_audio(chunks)


class MockModels(PosterModels):
    """Fake models so the whole interface runs on a laptop without a GPU.

    Only the model calls are faked; prompts, grounding parsing, drawing and
    the Runpod Live counters run for real. Each fake call sleeps briefly so
    the latency readout and the simulated GPU chart have something to show.
    """

    def __init__(self) -> None:
        """Skip model loading and offer every configured language."""
        self.gpu_name = None
        self.last_backend = "mock"
        self.languages = {name: None for name in LANGUAGES}

    def generate(
        self,
        image: Image.Image,
        turns: list[dict],
        system: str | None,
        max_tokens: int,
    ) -> tuple[str, int]:
        """Return a canned reply, or a canned box for grounding prompts.

        Args:
            image: Prepared poster image.
            turns: Conversation from build_turns.
            system: System prompt (unused).
            max_tokens: Longest reply; half of it is the fake token count.

        Returns:
            Fake model output and a fake token count.
        """
        tokens = max_tokens // 2
        time.sleep(0.15 + tokens / 120)
        last = turns[-1]["content"]
        if "bbox_2d" in last:
            w, h = image.size
            box = [w // 4, h // 4, 3 * w // 4, h // 2]
            text = f'[{{"bbox_2d": {box}, "label": "Figure 2 (mock)"}}]'
            return text, tokens
        return f"Mock reply to: {last[:60]}", tokens

    def transcribe(self, audio_path: str, language: str) -> str:
        """Return a canned question.

        Args:
            audio_path: Path to the recording (unused).
            language: Visitor's language (unused).

        Returns:
            A fake transcription.
        """
        time.sleep(0.3)
        return "What is the main result?"

    def speak(self, text: str, language: str) -> tuple[int, np.ndarray]:
        """Return a short beep instead of speech.

        Args:
            text: Text that would be spoken (unused).
            language: Visitor's language (unused).

        Returns:
            The sample rate and int16 waveform.
        """
        time.sleep(0.25)
        t = np.linspace(0, 0.5, TTS_RATE // 2, endpoint=False)
        return to_playable_audio([0.2 * np.sin(2 * np.pi * 440 * t)])


def session_of(request: gr.Request | None) -> str | None:
    """Get the visitor's Gradio session, which counts unique visitors.

    Args:
        request: Request Gradio passes to the handler, if any.

    Returns:
        The session hash, or None for direct calls.
    """
    return getattr(request, "session_hash", None)


def explain_poster(
    photo: Image.Image | None,
    language: str,
    request: gr.Request | None = None,
) -> tuple:
    """Read a freshly snapped poster aloud and start a new conversation.

    Args:
        photo: Photo from the camera or upload, or None when cleared.
        language: Visitor's language.
        request: Gradio request, for counting visitors.

    Returns:
        The prepared image, the new chat for state and display, the spoken
        summary, the step timings, and the latency readout.
    """
    if photo is None:
        return None, [], [], None, {}, ""
    timings = {}
    image = prepare_image(photo)

    with stopwatch(timings, "Qwen2.5-VL"):
        summary = MODELS.reply(image, [], language)
    with stopwatch(timings, "Kokoro"):
        audio = MODELS.speak(summary, language)

    # Count it for the Runpod Live tab
    session = session_of(request)
    METRICS.record_answer(
        session,
        language,
        "poster",
        summary,
        sum(timings.values()),
    )
    METRICS.record_trace(session, "poster", timings)

    chat = [{"role": "assistant", "content": summary}]
    return image, chat, chat, audio, timings, format_timings(timings)


def answer_question(
    question: str,
    image: Image.Image | None,
    chat: list[dict],
    language: str,
    timings: dict | None = None,
    kind: str = "typed",
    session: str | None = None,
) -> tuple:
    """Answer a question about the current poster and speak the answer.

    Args:
        question: Visitor's question as text.
        image: Current poster image, or None if none was snapped yet.
        chat: Messages shown so far.
        language: Visitor's language.
        timings: Steps already timed for this question, such as Whisper.
        kind: How the question was asked, "voice" or "typed".
        session: Visitor's Gradio session, for the Live tab.

    Returns:
        The updated chat for state and display, the spoken answer, the step
        timings, and the latency readout.
    """
    timings = dict(timings or {})

    # Nudge the visitor when there is nothing to answer yet
    if image is None or not question.strip():
        if image is None:
            nudge = "Snap a photo of a poster first, then ask me about it."
        else:
            nudge = "Sorry, I didn't catch that. Could you ask again?"
        gr.Info(nudge)
        audio = MODELS.speak(nudge, next(iter(MODELS.languages)))
        return chat, chat, audio, timings, format_timings(timings)

    with stopwatch(timings, "Qwen2.5-VL"):
        reply = MODELS.reply(image, chat, language, question)
    with stopwatch(timings, "Kokoro"):
        audio = MODELS.speak(reply, language)

    # Count it for the Runpod Live tab
    METRICS.record_answer(
        session,
        language,
        kind,
        question,
        sum(timings.values()),
    )
    METRICS.record_trace(session, kind, timings)

    chat = chat + [
        {"role": "user", "content": question},
        {"role": "assistant", "content": reply},
    ]
    return chat, chat, audio, timings, format_timings(timings)


def ask_by_voice(
    audio_path: str | None,
    image: Image.Image | None,
    chat: list[dict],
    language: str,
    request: gr.Request | None = None,
) -> tuple:
    """Transcribe a spoken question, answer it, and reset the mic.

    Args:
        audio_path: Path to the recording, or None if nothing was recorded.
        image: Current poster image.
        chat: Messages shown so far.
        language: Visitor's language.
        request: Gradio request, for counting visitors.

    Returns:
        The outputs of answer_question, then None to clear the mic.
    """
    # Empty timings tell show_evidence there is nothing new to ground
    if audio_path is None:
        return chat, chat, gr.update(), {}, gr.update(), None
    timings = {}
    with stopwatch(timings, "Whisper"):
        question = MODELS.transcribe(audio_path, language)
    answer = answer_question(
        question,
        image,
        chat,
        language,
        timings,
        kind="voice",
        session=session_of(request),
    )
    return *answer, None


def ask_by_text(
    question: str,
    image: Image.Image | None,
    chat: list[dict],
    language: str,
    request: gr.Request | None = None,
) -> tuple:
    """Answer a typed question and clear the text box.

    Args:
        question: Typed question.
        image: Current poster image.
        chat: Messages shown so far.
        language: Visitor's language.
        request: Gradio request, for counting visitors.

    Returns:
        The outputs of answer_question, then "" to clear the text box.
    """
    answer = answer_question(
        question,
        image,
        chat,
        language,
        kind="typed",
        session=session_of(request),
    )
    return *answer, ""


def show_evidence(
    image: Image.Image | None,
    chat: list[dict],
    timings: dict,
    request: gr.Request | None = None,
) -> tuple:
    """Spotlight the part of the poster that backs up the latest answer.

    Runs right after the answer is spoken, so it adds no wait before the
    visitor hears the reply.

    Args:
        image: Current poster image.
        chat: Messages shown so far; the last one is the answer to ground.
        timings: Step timings for the current answer.
        request: Gradio request, for the Live tab's latest-request trace.

    Returns:
        The evidence image update, the step timings, and the readout.
    """
    if image is None or not chat:
        evidence = gr.update(value=None, label=EVIDENCE_LABEL)
        return evidence, timings, format_timings(timings)

    # Nothing new was said (a nudge), so keep the current evidence
    if "Qwen2.5-VL" not in timings:
        return gr.update(), timings, format_timings(timings)

    timings = dict(timings)
    with stopwatch(timings, "Grounding"):
        found = MODELS.locate(image, chat[-1]["content"])

    if found is None:
        evidence = gr.update(value=image, label="🔍 No single region found")
    else:
        box, label = found
        evidence = gr.update(
            value=highlight_region(image, box),
            label=f"🔍 Evidence: {label}",
        )

    # Count the citation and extend the latest request's trace
    METRICS.record_grounding(
        found[1] if found else None,
        timings["Grounding"],
    )
    METRICS.record_trace(session_of(request), None, timings)
    return evidence, timings, format_timings(timings)


def public_url(port: int) -> str:
    """Find the link visitors should open, for the Live tab's QR code.

    Args:
        port: Port the app listens on.

    Returns:
        The pod's Runpod proxy URL, else PUBLIC_URL, else "".
    """
    if os.environ.get("RUNPOD_POD_ID"):
        return runpod_utils.proxy_url(os.environ["RUNPOD_POD_ID"], port)
    return os.environ.get("PUBLIC_URL", "")


def refresh_dashboard() -> tuple:
    """Redraw the Runpod Live tab from the latest telemetry.

    Returns:
        The HTML above the chart, the chart's rows, and the HTML below it.
    """
    return dashboard.render_live(
        GPU.snapshot(),
        METRICS.snapshot(),
        POD.snapshot(),
        flags=FLAGS,
        show_questions=MONITORING["show_questions"],
        public_url=PUBLIC_URL,
    )


def refresh_stat_line() -> str:
    """Write the one-line live stat for the phone page.

    Returns:
        The stat line as Markdown.
    """
    return dashboard.stat_line(
        GPU.snapshot(),
        METRICS.snapshot(),
        POD.snapshot(),
    )


def open_page(view: str, request: gr.Request | None = None) -> tuple:
    """Count the visitor, or jump to the Live tab for /?view=live.

    Args:
        view: The page's ?view= query parameter, read in the browser.
        request: Gradio request, for counting visitors.

    Returns:
        The stat line, the tabs update and the refresh timer update.
    """
    if view == "live":
        tabs, timer = gr.Tabs(selected="live"), gr.Timer(active=True)
    else:
        METRICS.record_visit(session_of(request))
        tabs, timer = gr.update(), gr.update()
    return refresh_stat_line(), tabs, timer


def open_live_tab() -> tuple:
    """Start refreshing the Live tab and draw it right away.

    Returns:
        The timer update, then the outputs of refresh_dashboard.
    """
    return gr.Timer(active=True), *refresh_dashboard()


def close_live_tab() -> gr.Timer:
    """Stop refreshing the Live tab while it is hidden.

    Returns:
        The timer update.
    """
    return gr.Timer(active=False)


CSS = """
.gradio-container, .gradio-container .app {
  width: 100% !important; max-width: 1280px !important; margin: auto !important;
}
#title { text-align: center; }
#hud { text-align: center; font-size: 0.9em; opacity: 0.85; }
footer { display: none !important; }
.status {
  display: flex; align-items: center; gap: 10px; padding: 12px 16px;
  border-radius: 12px; font-weight: 600; font-size: 1.02em;
}
.status.busy { background: #eef2ff; color: #3730a3; border: 1px solid #c7d2fe; }
.status.idle { background: #f0fdf4; color: #166534; border: 1px solid #bbf7d0; }
.spinner {
  width: 16px; height: 16px; flex: none; border-radius: 50%;
  border: 3px solid #c7d2fe; border-top-color: #4f46e5;
  animation: spin 0.8s linear infinite;
}
@keyframes spin { to { transform: rotate(360deg); } }
#mic { border: 2px dashed #a5b4fc !important; border-radius: 12px; }
""" + dashboard.CSS

# Reads ?view=live in the browser, so the booth screen opens on the Live tab
READ_VIEW_PARAM = (
    "() => new URLSearchParams(window.location.search).get('view') || ''"
)

# Always open in light mode, whatever the visitor's system theme is
FORCE_LIGHT = """
() => {
  const url = new URL(window.location);
  if (url.searchParams.get('__theme') !== 'light') {
    url.searchParams.set('__theme', 'light');
    window.location.replace(url.href);
  }
}
"""

# Real NeurIPS 2023 posters visitors can tap instead of taking a photo
EXAMPLES_DIR = Path(__file__).parent / "examples"
EXAMPLE_POSTERS = sorted(str(path) for path in EXAMPLES_DIR.glob("*.jpg"))
EXAMPLE_QUESTIONS = [
    "What's the main result?",
    "Explain the method like I'm new to the field.",
    "What are the limitations?",
]


def status_html(text: str, busy: bool = True) -> str:
    """Render the status pill that says what the app is doing.

    Args:
        text: What is happening right now.
        busy: Whether to show the spinner.

    Returns:
        HTML for the status component.
    """
    spinner = '<span class="spinner"></span>' if busy else ""
    state = "busy" if busy else "idle"
    return f'<div class="status {state}">{spinner}{text}</div>'


def status_step(text: str, busy: bool = True) -> Callable[[], str]:
    """Make an instant event step that only updates the status pill.

    Args:
        text: Status message to show.
        busy: Whether to show the spinner.

    Returns:
        A no-argument handler returning the status HTML.
    """
    return lambda: status_html(text, busy)


def build_talk_tab() -> dict:
    """Lay out the Talk page: poster on the left, conversation on the right.

    The two columns stack on a phone.

    Returns:
        The components the events need, by name.
    """
    languages = list(MODELS.languages)
    ui = {
        "poster": gr.State(None),
        "chat": gr.State([]),
        "timings": gr.State({}),
    }

    gr.Markdown(f"# 🗣️ {APP['title']}\n{APP['tagline']}", elem_id="title")
    ui["stat"] = gr.Markdown(elem_id="live-line")

    with gr.Row(equal_height=False):
        # Left: language, the poster, examples and the evidence
        with gr.Column(scale=5, min_width=320):
            ui["language"] = gr.Radio(
                languages,
                value=languages[0],
                label="🌍 Your language",
            )
            ui["photo"] = gr.Image(
                label="📸 Snap or upload a poster",
                sources=["upload", "webcam"],
                type="pil",
                height=380,
            )
            if EXAMPLE_POSTERS:
                gr.Examples(
                    examples=[[path] for path in EXAMPLE_POSTERS],
                    inputs=[ui["photo"]],
                    label="No poster handy? Tap a real NeurIPS 2023 poster",
                )
            with gr.Accordion(
                "🔍 Where the poster says it (tap to reveal)",
                open=False,
                visible=APP["grounding"],
            ):
                ui["evidence"] = gr.Image(
                    label=EVIDENCE_LABEL,
                    interactive=False,
                    height=380,
                )

        # Right: what the app is doing, the answer, and the conversation
        with gr.Column(scale=6, min_width=320):
            ui["status"] = gr.HTML(
                status_html("Snap or pick a poster to start", busy=False),
            )
            ui["voice"] = gr.Audio(
                label="🔊 The poster says",
                type="numpy",
                autoplay=True,
                interactive=False,
            )
            ui["transcript"] = gr.Chatbot(
                label="Conversation",
                type="messages",
                height=340,
                placeholder="The poster's summary and your questions "
                "appear here.",
            )
            ui["hud"] = gr.Markdown(elem_id="hud")

            # Ask by voice or by text
            ui["mic"] = gr.Audio(
                label="🎙️ Ask by voice: tap record, speak, tap stop",
                sources=["microphone"],
                type="filepath",
                show_download_button=False,
                editable=False,
                waveform_options=gr.WaveformOptions(
                    waveform_color="#a5b4fc",
                    waveform_progress_color="#4f46e5",
                    show_recording_waveform=True,
                ),
                elem_id="mic",
            )
            ui["typed"] = gr.Textbox(
                label="⌨️ …or type your question",
                placeholder="What's the main result?",
                submit_btn=True,
            )
            gr.Examples(
                examples=[[question] for question in EXAMPLE_QUESTIONS],
                inputs=[ui["typed"]],
                label="Try asking",
            )

    gr.Markdown(
        "<small>Qwen2.5-VL-7B reads and points · Whisper large-v3-turbo "
        "listens · Kokoro-82M speaks, all on Runpod. "
        "No sound on iPhone? Turn off silent mode or tap play.</small>"
    )
    return ui


def build_live_tab() -> dict:
    """Lay out the Runpod Live dashboard: tiles, a GPU chart, more tiles.

    Returns:
        The components the events need, by name.
    """
    window = MONITORING["window_seconds"]
    return {
        "top": gr.HTML(padding=False),
        "chart": gr.LinePlot(
            x="seconds",
            y="percent",
            color="metric",
            color_map=dashboard.CHART_COLORS,
            x_lim=[-window, 0],
            y_lim=[0, 100],
            x_title="seconds ago",
            y_title="% of capacity",
            height=260,
            show_label=False,
        ),
        "bottom": gr.HTML(padding=False),
    }


def build_interface() -> gr.Blocks:
    """Put the Talk tab and the Runpod Live tab together and wire events.

    Returns:
        The Gradio app, ready to launch.
    """
    with gr.Blocks(
        title=APP["title"],
        css=CSS,
        theme=gr.themes.Soft(primary_hue="indigo"),
        js=FORCE_LIGHT,
    ) as demo:
        view = gr.Textbox(visible=False)
        timer = gr.Timer(MONITORING["refresh_seconds"], active=False)
        with gr.Tabs(elem_id="tabs") as tabs:
            with gr.Tab("🗣️ Talk", id="talk") as talk_tab:
                ui = build_talk_tab()
            with gr.Tab("📡 Runpod Live", id="live") as live_tab:
                live = build_live_tab()

        # GPU work shares one queue and hides Gradio's per-component
        # spinners; the status pill says what is happening instead
        gpu = {
            "concurrency_id": "gpu",
            "concurrency_limit": 1,
            "show_progress": "hidden",
        }
        quiet = {
            "show_progress": "hidden",
            "show_api": False,
            "concurrency_limit": None,
        }
        status = ui["status"]

        # Each event first shows its status, then does the GPU work
        ui["mic"].start_recording(
            status_step("🎙️ Listening… tap stop when you're done"),
            outputs=status,
            **quiet,
        )
        snap = ui["photo"].change(
            status_step("📖 Reading the poster with Qwen2.5-VL…"),
            outputs=status,
            **quiet,
        )
        voice = ui["mic"].stop_recording(
            status_step("🎧 Transcribing with Whisper, then thinking…"),
            outputs=status,
            **quiet,
        )
        typed = ui["typed"].submit(
            status_step("🧠 Thinking about your question…"),
            outputs=status,
            **quiet,
        )
        events = [
            snap.then(
                explain_poster,
                inputs=[ui["photo"], ui["language"]],
                outputs=[
                    ui["poster"],
                    ui["chat"],
                    ui["transcript"],
                    ui["voice"],
                    ui["timings"],
                    ui["hud"],
                ],
                **gpu,
            ),
            voice.then(
                ask_by_voice,
                inputs=[ui["mic"], ui["poster"], ui["chat"], ui["language"]],
                outputs=[
                    ui["chat"],
                    ui["transcript"],
                    ui["voice"],
                    ui["timings"],
                    ui["hud"],
                    ui["mic"],
                ],
                **gpu,
            ),
            typed.then(
                ask_by_text,
                inputs=[ui["typed"], ui["poster"], ui["chat"], ui["language"]],
                outputs=[
                    ui["chat"],
                    ui["transcript"],
                    ui["voice"],
                    ui["timings"],
                    ui["hud"],
                    ui["typed"],
                ],
                **gpu,
            ),
        ]

        # Then point at the evidence, say we're done, update the stat line
        for event in events:
            if APP["grounding"]:
                event = event.then(
                    status_step("📍 Finding the evidence on the poster…"),
                    outputs=status,
                    **quiet,
                ).then(
                    show_evidence,
                    inputs=[ui["poster"], ui["chat"], ui["timings"]],
                    outputs=[ui["evidence"], ui["timings"], ui["hud"]],
                    **gpu,
                )
            event.then(
                status_step(
                    "✅ Your turn: ask a follow-up by voice or text",
                    busy=False,
                ),
                outputs=status,
                **quiet,
            ).then(refresh_stat_line, outputs=ui["stat"], **quiet)

        # Runpod Live: redraw on a timer, only while the tab is open
        dashboard_outputs = [live["top"], live["chart"], live["bottom"]]
        timer.tick(
            refresh_dashboard,
            outputs=dashboard_outputs,
            api_name="refresh_dashboard",
            show_progress="hidden",
            concurrency_limit=None,
        )
        live_tab.select(
            open_live_tab,
            outputs=[timer, *dashboard_outputs],
            **quiet,
        )
        talk_tab.select(close_live_tab, outputs=timer, **quiet)

        # On page load: count the visitor, or open the Live tab directly
        demo.load(
            open_page,
            inputs=view,
            outputs=[ui["stat"], tabs, timer],
            js=READ_VIEW_PARAM,
            **quiet,
        ).then(refresh_dashboard, outputs=dashboard_outputs, **quiet)
    return demo


if __name__ == "__main__":
    port = int(os.environ.get("PORT", APP["port"]))
    PUBLIC_URL = public_url(port)

    # Start watching the GPU first, so the chart catches the models loading
    GPU = telemetry.GpuSampler(
        sample_seconds=MONITORING["sample_seconds"],
        window_seconds=MONITORING["window_seconds"],
        simulate=MOCK,
        is_busy=METRICS.is_busy,
    ).start()
    POD = telemetry.PodWatcher(
        fallback_cost_per_hr=MONITORING["fallback_cost_per_hr"],
        cost_refresh_seconds=MONITORING["cost_refresh_seconds"],
        serverless_refresh_seconds=MONITORING["serverless_refresh_seconds"],
        endpoint_id=VLM_ENDPOINT_ID,
        api_key=RUNPOD_API_KEY,
    ).start()

    MODELS = MockModels() if MOCK else PosterModels()
    HARDWARE = runpod_utils.describe_hardware(MODELS.gpu_name)
    build_interface().queue().launch(
        server_name="0.0.0.0",
        server_port=port,
        allowed_paths=[str(EXAMPLES_DIR)],
    )
