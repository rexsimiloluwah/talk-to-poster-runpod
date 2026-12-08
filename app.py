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

Environment variables:
    MOCK=1           Run the interface with fake models (no GPU needed).
    VLM_ENDPOINT_ID  Optional Runpod Serverless vLLM endpoint for the vision
                     model. The copy on the pod stays as a fallback.
    RUNPOD_API_KEY   API key for that endpoint. Never commit it.
    PORT             Overrides the port in config.yaml.
"""

import os
import re
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

# Keep model downloads on the persistent Runpod volume
if os.path.isdir("/workspace"):
    os.environ.setdefault("HF_HOME", "/workspace/hf_cache")

import gradio as gr
import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageEnhance, ImageOps

import runpod_utils

CONFIG = yaml.safe_load((Path(__file__).parent / "config.yaml").read_text())
APP = CONFIG["app"]
VISION = CONFIG["models"]["vision"]
LISTEN = CONFIG["models"]["speech_to_text"]
SPEAK = CONFIG["models"]["text_to_speech"]
LANGUAGES = CONFIG["languages"]
PROMPTS = CONFIG["prompts"]

MOCK = os.environ.get("MOCK") == "1"
VLM_ENDPOINT_ID = os.environ.get("VLM_ENDPOINT_ID", "")
RUNPOD_API_KEY = os.environ.get("RUNPOD_API_KEY", "")
USE_SERVERLESS = bool(VLM_ENDPOINT_ID and RUNPOD_API_KEY)

# Qwen2.5-VL sees images in 28x28 pixel patches; Kokoro speaks at 24 kHz
PATCH = 28
TTS_RATE = 24000
EVIDENCE_LABEL = "🔍 Where the poster says it"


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
    """Strip markdown and URLs so the voice does not read them out.

    Args:
        text: Raw model output.

    Returns:
        Plain text ready for text-to-speech.
    """
    text = re.sub(r"https?://\S+", "", text)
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
    """Time a block and record the seconds under a name.

    Args:
        timings: Dict to record into.
        name: Step name shown in the latency readout.
    """
    start = time.perf_counter()
    yield
    timings[name] = time.perf_counter() - start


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
        """Run the vision model on the poster and a conversation.

        Uses the Runpod Serverless endpoint when one is configured, and
        falls back to the copy on this pod if that call fails.

        Args:
            image: Prepared poster image.
            turns: Conversation from build_turns.
            system: System prompt, or None for the model's default.
            max_tokens: Longest reply to generate, in tokens.

        Returns:
            The model's reply text.
        """
        if USE_SERVERLESS:
            try:
                text = runpod_utils.serverless_chat(
                    VLM_ENDPOINT_ID,
                    RUNPOD_API_KEY,
                    VISION["id"],
                    to_openai_messages(image, turns, system),
                    max_tokens,
                    timeout=APP["serverless_timeout"],
                )
                self.last_backend = "Runpod Serverless"
                return text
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
    ) -> str:
        """Run Qwen2.5-VL on this pod's GPU.

        Args:
            image: Prepared poster image.
            turns: Conversation from build_turns.
            system: System prompt, or None for Qwen's default.
            max_tokens: Longest reply to generate, in tokens.

        Returns:
            The model's reply text.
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
        return self.processor.batch_decode(
            new_tokens,
            skip_special_tokens=True,
        )[0]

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

    Only the model calls are faked; prompts, grounding parsing and drawing
    run for real.
    """

    def __init__(self) -> None:
        """Skip model loading and offer every configured language."""
        self.gpu_name = None
        self.last_backend = "mock"
        self.languages = {name: None for name in LANGUAGES}

    def ask(
        self,
        image: Image.Image,
        turns: list[dict],
        system: str | None,
        max_tokens: int,
    ) -> str:
        """Return a canned reply, or a canned box for grounding prompts.

        Args:
            image: Prepared poster image.
            turns: Conversation from build_turns.
            system: System prompt (unused).
            max_tokens: Longest reply (unused).

        Returns:
            Fake model output.
        """
        last = turns[-1]["content"]
        if "bbox_2d" in last:
            w, h = image.size
            box = [w // 4, h // 4, 3 * w // 4, h // 2]
            return f'[{{"bbox_2d": {box}, "label": "Figure 2 (mock)"}}]'
        return f"Mock reply to: {last[:60]}"

    def transcribe(self, audio_path: str, language: str) -> str:
        """Return a canned question.

        Args:
            audio_path: Path to the recording (unused).
            language: Visitor's language (unused).

        Returns:
            A fake transcription.
        """
        return "What is the main result?"

    def speak(self, text: str, language: str) -> tuple[int, np.ndarray]:
        """Return a short beep instead of speech.

        Args:
            text: Text that would be spoken (unused).
            language: Visitor's language (unused).

        Returns:
            The sample rate and int16 waveform.
        """
        t = np.linspace(0, 0.5, TTS_RATE // 2, endpoint=False)
        return to_playable_audio([0.2 * np.sin(2 * np.pi * 440 * t)])


def explain_poster(photo: Image.Image | None, language: str) -> tuple:
    """Read a freshly snapped poster aloud and start a new conversation.

    Args:
        photo: Photo from the camera or upload, or None when cleared.
        language: Visitor's language.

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

    chat = [{"role": "assistant", "content": summary}]
    return image, chat, chat, audio, timings, format_timings(timings)


def answer_question(
    question: str,
    image: Image.Image | None,
    chat: list[dict],
    language: str,
    timings: dict | None = None,
) -> tuple:
    """Answer a question about the current poster and speak the answer.

    Args:
        question: Visitor's question as text.
        image: Current poster image, or None if none was snapped yet.
        chat: Messages shown so far.
        language: Visitor's language.
        timings: Steps already timed for this question, such as Whisper.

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
) -> tuple:
    """Transcribe a spoken question, answer it, and reset the mic.

    Args:
        audio_path: Path to the recording, or None if nothing was recorded.
        image: Current poster image.
        chat: Messages shown so far.
        language: Visitor's language.

    Returns:
        The outputs of answer_question, then None to clear the mic.
    """
    if audio_path is None:
        return chat, chat, gr.update(), gr.update(), gr.update(), None
    timings = {}
    with stopwatch(timings, "Whisper"):
        question = MODELS.transcribe(audio_path, language)
    return *answer_question(question, image, chat, language, timings), None


def ask_by_text(
    question: str,
    image: Image.Image | None,
    chat: list[dict],
    language: str,
) -> tuple:
    """Answer a typed question and clear the text box.

    Args:
        question: Typed question.
        image: Current poster image.
        chat: Messages shown so far.
        language: Visitor's language.

    Returns:
        The outputs of answer_question, then "" to clear the text box.
    """
    return *answer_question(question, image, chat, language), ""


def show_evidence(
    image: Image.Image | None,
    chat: list[dict],
    timings: dict,
) -> tuple:
    """Spotlight the part of the poster that backs up the latest answer.

    Runs right after the answer is spoken, so it adds no wait before the
    visitor hears the reply.

    Args:
        image: Current poster image.
        chat: Messages shown so far; the last one is the answer to ground.
        timings: Step timings for the current answer.

    Returns:
        The evidence image update, the step timings, and the readout.
    """
    if image is None or not chat:
        evidence = gr.update(value=None, label=EVIDENCE_LABEL)
        return evidence, timings, format_timings(timings)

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
    return evidence, timings, format_timings(timings)


CSS = """
.gradio-container { max-width: 560px !important; margin: auto !important; }
#title { text-align: center; }
#hud { text-align: center; font-size: 0.9em; opacity: 0.85; }
footer { display: none !important; }
"""


def build_interface() -> gr.Blocks:
    """Lay out the mobile page: pick a language, snap, listen, see, ask.

    Returns:
        The Gradio app, ready to launch.
    """
    languages = list(MODELS.languages)
    with gr.Blocks(
        title=APP["title"],
        css=CSS,
        theme=gr.themes.Soft(),
    ) as demo:
        poster = gr.State(None)
        chat = gr.State([])
        timings = gr.State({})

        gr.Markdown(f"# 🗣️ {APP['title']}\n{APP['tagline']}", elem_id="title")
        language = gr.Radio(
            languages,
            value=languages[0],
            label="🌍 Your language",
        )

        # Step 1: snap the poster, hear it, and see the evidence
        photo = gr.Image(
            label="1 · Snap a poster",
            sources=["upload", "webcam"],
            type="pil",
            height=300,
        )
        voice = gr.Audio(
            label="🔊 The poster says",
            type="numpy",
            autoplay=True,
            interactive=False,
        )
        evidence = gr.Image(
            label=EVIDENCE_LABEL,
            interactive=False,
            height=300,
            visible=APP["grounding"],
        )
        hud = gr.Markdown(elem_id="hud")

        # Step 2: ask follow-up questions by voice or text
        mic = gr.Audio(
            label="2 · Ask a question: tap record, speak, tap stop",
            sources=["microphone"],
            type="filepath",
        )
        typed = gr.Textbox(
            label="…or type it (handy on a loud floor)",
            placeholder="What's the main result?",
            submit_btn=True,
        )
        transcript = gr.Chatbot(
            label="Conversation",
            type="messages",
            height=320,
        )

        gr.Markdown(
            "<small>Qwen2.5-VL-7B reads and points · Whisper large-v3-turbo "
            "listens · Kokoro-82M speaks, all on Runpod.<br>"
            "No sound on iPhone? Turn off silent mode or tap play.</small>"
        )

        # Wire the events; all GPU work shares one queue
        gpu = {"concurrency_id": "gpu", "concurrency_limit": 1}
        events = [
            photo.change(
                explain_poster,
                inputs=[photo, language],
                outputs=[poster, chat, transcript, voice, timings, hud],
                **gpu,
            ),
            mic.stop_recording(
                ask_by_voice,
                inputs=[mic, poster, chat, language],
                outputs=[chat, transcript, voice, timings, hud, mic],
                **gpu,
            ),
            typed.submit(
                ask_by_text,
                inputs=[typed, poster, chat, language],
                outputs=[chat, transcript, voice, timings, hud, typed],
                **gpu,
            ),
        ]

        # Then point at the evidence for whatever was just said
        if APP["grounding"]:
            for event in events:
                event.then(
                    show_evidence,
                    inputs=[poster, chat, timings],
                    outputs=[evidence, timings, hud],
                    **gpu,
                )
    return demo


if __name__ == "__main__":
    MODELS = MockModels() if MOCK else PosterModels()
    HARDWARE = runpod_utils.describe_hardware(MODELS.gpu_name)
    build_interface().queue().launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT", APP["port"])),
    )
