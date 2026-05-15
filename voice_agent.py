"""
VoiceAgent: real-time EN <-> JA translation voice agent.

Pipeline:
    audio_in -> Whisper (STT + language detect)
             -> LLM translator (Qwen2.5-1.5B-Instruct)
             -> Qwen3-TTS-12Hz-1.7B-CustomVoice (streamed by sentence)
             -> audio_out (chunks yielded as numpy arrays)

The Qwen3-TTS Python package does not expose a true audio-chunk streaming
generator (the `non_streaming_mode=False` flag only simulates streaming
*input*). To produce real-time streaming output we split the translated
text into sentence-level chunks and synthesise them sequentially, yielding
each waveform as soon as it is ready. Time-to-first-audio (TTFA) is what
the caller perceives as "streaming latency".
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Iterator, List, Optional, Tuple, Union

import numpy as np
import torch


SENT_SPLIT_RE = re.compile(r"(?<=[\.\!\?。！？])\s*")

# Characters / patterns that cue Qwen3-TTS to add laughs, sighs, gasps, or
# exaggerated prosody. We strip them before synthesis when neutral=True.
_EXPRESSIVE_CHARS = "ーっッ…ぁぃぅぇぉァィゥェォ"  # elongations + small kana used in interjections
_PARENTHETICALS = re.compile(r"[\(\[（【].*?[\)\]）】]")
_REPEAT_PUNCT = re.compile(r"([!?！？])\1+")
_ELLIPSIS = re.compile(r"\.{2,}|…+|ーー+")
_INTERJECTION_RE = re.compile(
    r"^\s*(?:ah+|oh+|uh+|um+|hmm+|huh+|haha+|hehe+|wow+|yay+|"
    r"はぁ+ー*|うっ+|あー+|えー+|おー+|うー+|んー+|ふぅ+|ふー+)[,，、]?\s*",
    re.IGNORECASE,
)


def _clean_tts_text(text: str) -> str:
    """Remove cues that make Qwen3-TTS emit laughs/sighs/exaggerated tone."""
    t = _PARENTHETICALS.sub("", text)
    t = _INTERJECTION_RE.sub("", t)
    t = _ELLIPSIS.sub("", t)
    t = _REPEAT_PUNCT.sub(r"\1", t)
    for ch in _EXPRESSIVE_CHARS:
        # only collapse runs of these chars, don't remove valid single uses
        t = re.sub(re.escape(ch) + "{2,}", ch, t)
    return re.sub(r"\s+", " ", t).strip()


def _split_sentences(text: str, max_chars: int = 120) -> List[str]:
    """Split text into sentence-ish chunks for streaming TTS."""
    text = text.strip()
    if not text:
        return []
    raw = [s.strip() for s in SENT_SPLIT_RE.split(text) if s.strip()]
    out: List[str] = []
    for s in raw:
        if len(s) <= max_chars:
            out.append(s)
        else:
            # fall back on comma split for very long sentences
            parts = re.split(r"(?<=[,，、])\s*", s)
            buf = ""
            for p in parts:
                if len(buf) + len(p) <= max_chars:
                    buf += p
                else:
                    if buf:
                        out.append(buf.strip())
                    buf = p
            if buf:
                out.append(buf.strip())
    return out


@dataclass
class AgentResult:
    src_text: str
    src_lang: str          # "en" or "ja"
    tgt_text: str
    tgt_lang: str          # "en" or "ja"
    audio_chunks: List[np.ndarray] = field(default_factory=list)
    sample_rate: int = 24000
    ttfa_s: float = 0.0     # time-to-first-audio
    total_s: float = 0.0    # total wall-time

    def concat_audio(self) -> np.ndarray:
        if not self.audio_chunks:
            return np.zeros(0, dtype=np.float32)
        return np.concatenate(self.audio_chunks).astype(np.float32)


class VoiceAgent:
    """Streaming EN <-> JA voice translation agent."""

    LANG_MAP_QWEN3_TTS = {"en": "English", "ja": "Japanese"}
    SPEAKER_FOR_LANG = {"en": "Ryan", "ja": "Ono_Anna"}

    def __init__(
        self,
        stt_model_size: str = "small",
        translator_model: str = "gemma4:e4b",
        ollama_url: str = "http://localhost:11434",
        tts_id: str = "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
        device: str = "cuda:0",
        dtype: torch.dtype = torch.bfloat16,
        tts_attn: str = "sdpa",
    ):
        self.device = device
        self.dtype = dtype
        self.translator_model = translator_model
        self.ollama_url = ollama_url.rstrip("/")

        # ---- STT (faster-whisper) ----
        from faster_whisper import WhisperModel
        whisper_device = "cuda" if device.startswith("cuda") else "cpu"
        self.stt = WhisperModel(
            stt_model_size,
            device=whisper_device,
            compute_type="float16" if whisper_device == "cuda" else "int8",
        )

        # ---- Translator: served by Ollama (no in-process model) ----
        # Sidesteps the transformers version conflict between qwen-tts (pinned
        # to 4.57.3) and recent Gemma models (need >=5.5).
        self._check_ollama_model()

        # ---- TTS (Qwen3-TTS) ----
        from qwen_tts import Qwen3TTSModel
        self.tts = Qwen3TTSModel.from_pretrained(
            tts_id,
            device_map=device,
            dtype=dtype,
            attn_implementation=tts_attn,
        )

    def _check_ollama_model(self) -> None:
        import requests
        try:
            r = requests.get(f"{self.ollama_url}/api/tags", timeout=5)
            r.raise_for_status()
        except Exception as e:
            raise RuntimeError(
                f"Cannot reach Ollama at {self.ollama_url}. "
                f"Start it with `ollama serve`. ({e})"
            ) from e
        names = {m["name"] for m in r.json().get("models", [])}
        if self.translator_model not in names and not any(
            n.startswith(self.translator_model + ":") or n == self.translator_model
            for n in names
        ):
            raise RuntimeError(
                f"Model '{self.translator_model}' not in Ollama. "
                f"Run: `ollama pull {self.translator_model}`"
            )

    # ---------- STT ----------

    def transcribe(
        self,
        audio: Union[str, np.ndarray],
        sample_rate: Optional[int] = None,
    ) -> Tuple[str, str]:
        """Return (text, language_code). language_code is ISO 639-1, e.g. 'en'."""
        if isinstance(audio, np.ndarray):
            wav = audio.astype(np.float32)
            if sample_rate is None:
                raise ValueError("sample_rate required for numpy input")
            if sample_rate != 16000:
                import librosa
                wav = librosa.resample(wav, orig_sr=sample_rate, target_sr=16000)
            segments, info = self.stt.transcribe(wav, beam_size=1, vad_filter=False)
        else:
            segments, info = self.stt.transcribe(audio, beam_size=1, vad_filter=False)
        text = " ".join(seg.text for seg in segments).strip()
        return text, info.language

    # ---------- Translate ----------

    def translate(self, text: str, src: str, tgt: str) -> str:
        if not text.strip():
            return ""
        import requests
        names = {"en": "English", "ja": "Japanese"}
        system = (
            f"You are a professional translator. Translate the user's "
            f"{names[src]} text into natural, fluent {names[tgt]}. "
            f"Output ONLY the translation. No quotes, no commentary, "
            f"no romanisation, no English gloss."
        )
        r = requests.post(
            f"{self.ollama_url}/api/chat",
            json={
                "model": self.translator_model,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": text},
                ],
                "stream": False,
                # Disable thinking traces — for reasoning models like Gemma 4
                # the thinking budget will otherwise consume `num_predict`
                # and leave `content` empty.
                "think": False,
                "options": {"temperature": 0.0, "num_predict": 256},
            },
            timeout=120,
        )
        r.raise_for_status()
        return r.json()["message"]["content"].strip()

    # ---------- TTS streaming ----------

    def tts_stream(
        self,
        text: str,
        lang: str,
        neutral: bool = True,
    ) -> Iterator[Tuple[np.ndarray, int]]:
        """Yield (waveform_chunk, sample_rate) per sentence.

        `neutral=True` suppresses the model's tendency to add laughs, sighs,
        and other paralinguistic flourishes by (1) cleaning expressive
        punctuation/interjections out of the input and (2) generating with
        a tight, near-deterministic sampling profile.
        """
        lang_tts = self.LANG_MAP_QWEN3_TTS[lang]
        speaker = self.SPEAKER_FOR_LANG[lang]
        chunks = _split_sentences(_clean_tts_text(text) if neutral else text)
        if not chunks:
            return
        gen_kwargs = (
            dict(
                do_sample=True,
                temperature=0.3,
                top_p=0.8,
                top_k=20,
                repetition_penalty=1.05,
                subtalker_dosample=True,
                subtalker_temperature=0.3,
                subtalker_top_p=0.8,
                subtalker_top_k=20,
            )
            if neutral
            else {}
        )
        for chunk in chunks:
            wavs, sr = self.tts.generate_custom_voice(
                text=chunk,
                language=lang_tts,
                speaker=speaker,
                **gen_kwargs,
            )
            yield wavs[0], sr

    # ---------- Full pipeline ----------

    def process(
        self,
        audio: Union[str, np.ndarray],
        sample_rate: Optional[int] = None,
        force_src: Optional[str] = None,
    ) -> AgentResult:
        """Run STT -> translate -> streaming TTS. Returns AgentResult."""
        t_start = time.time()
        src_text, detected = self.transcribe(audio, sample_rate=sample_rate)
        src = force_src or detected
        if src not in ("en", "ja"):
            src = "en"  # fallback
        tgt = "ja" if src == "en" else "en"
        tgt_text = self.translate(src_text, src, tgt)

        result = AgentResult(
            src_text=src_text,
            src_lang=src,
            tgt_text=tgt_text,
            tgt_lang=tgt,
        )

        t_first: Optional[float] = None
        for wav, sr in self.tts_stream(tgt_text, tgt):
            if t_first is None:
                t_first = time.time()
                result.ttfa_s = t_first - t_start
                result.sample_rate = sr
            result.audio_chunks.append(wav)
        result.total_s = time.time() - t_start
        return result
