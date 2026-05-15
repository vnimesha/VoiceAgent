# VoiceAgent — streaming EN ↔ JA translation

A small Python class that takes audio in, detects whether it's English or
Japanese, translates to the other language, and **streams** synthesised
speech back chunk-by-chunk. The translator is served by Ollama so it stays
out of the same Python process as Qwen3-TTS (which hard-pins
`transformers==4.57.3`).

```
audio ─► faster-whisper-small  ─► Ollama (gemma4:e4b / qwen3.6:27b / …)
       (STT + lang detect)        (translate, think:false)
                                          │
                                          ▼
                                  Qwen3-TTS-12Hz-1.7B
                                  (CustomVoice, streamed per sentence)
                                          │
                                          ▼
                                  numpy waveform chunks
```

## Listen

Four real WAVs the notebook renders end-to-end. The players below work in
the GitHub README web view, in VS Code's markdown preview, and in JetBrains
IDEs. If your renderer strips `<audio>` tags, click the filename to
download.

**Inputs** (synthesised by Qwen3-TTS so we have a known transcript for
Whisper to recover):

🎧 EN — [`samples/sample_en.wav`](samples/sample_en.wav)
*"Hello, my name is Alex. I would like to book a table for two people at seven this evening."*
<audio src="samples/sample_en.wav" controls preload="metadata"></audio>

🎧 JA — [`samples/sample_ja.wav`](samples/sample_ja.wav)
*「こんにちは、私の名前はゆきです。今日はとてもいい天気ですね。一緒に公園へ行きませんか。」*
<audio src="samples/sample_ja.wav" controls preload="metadata"></audio>

**Outputs** (`agent.process()` → faster-whisper → Ollama → streaming Qwen3-TTS):

🔊 EN → JA — [`samples/out_en2ja.wav`](samples/out_en2ja.wav)
*「こんにちは、アレックスと申します。今晩7時に2名でテーブルを予約したいのですが。」*
<audio src="samples/out_en2ja.wav" controls preload="metadata"></audio>

🔊 JA → EN — [`samples/out_ja2en.wav`](samples/out_ja2en.wav)
*"Hello. My name is Yuki. The weather is really nice today, isn't it? Would you like to go to the park with me?"*
<audio src="samples/out_ja2en.wav" controls preload="metadata"></audio>

> Note: GitHub's README sanitiser will sometimes strip `<audio>` and only
> keep the download link. The four files always remain playable locally
> from `samples/` and inside [`QWEN3_TTS.ipynb`](QWEN3_TTS.ipynb) via
> `IPython.display.Audio`.

## Why streamed per sentence

Qwen3-TTS-CustomVoice has no chunk-level streaming generator in its
Python package — its `non_streaming_mode=False` flag only fakes streaming
*input*. To produce real streaming **output**, `VoiceAgent.tts_stream`
splits the translated text on sentence boundaries and yields a waveform
the moment each sentence is synthesised. The caller can start playback at
the first chunk while later sentences are still being generated.

The key latency metric is **TTFA** (time-to-first-audio): wall-clock
seconds from `process(audio)` until the first chunk is ready.

## Requirements

- Linux + NVIDIA GPU with ~22 GB VRAM (RTX 3090 / 4090 / A6000-class).
  CPU works but TTS will be slow.
- Python 3.12 (other 3.10+ versions probably work).
- A running **Ollama** instance (`ollama serve`) reachable at
  `http://localhost:11434`.
- ~12 GB free disk (Qwen3-TTS weights + Whisper-small + Ollama model).

## Install

```bash
# 1. Python env
python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt

# 2. Pull the translator into Ollama (pick one)
ollama pull gemma4:e4b       # ~9.6 GB, fast, good quality
ollama pull qwen3.6:27b      # ~17 GB, higher quality, ~3-4× slower TTFA

# 3. Verify CUDA is wired up
python -c "import torch; print(torch.cuda.get_device_name(0))"
```

The Qwen3-TTS-12Hz-1.7B-CustomVoice weights (~4 GB) and Whisper-small
weights are pulled automatically by the class on first use.

> ⚠️  Do **not** upgrade `transformers` above `4.57.3` — `qwen-tts==0.1.1`
> pins it and qwen-tts will not load on later versions.

## Usage

```python
from voice_agent import VoiceAgent

agent = VoiceAgent(
    stt_model_size='small',
    translator_model='gemma4:e4b',                 # any Ollama chat model
    tts_id='Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice',
    device='cuda:0',
)

# One-shot: full pipeline, returns an AgentResult
result = agent.process('input.wav')
print(result.src_lang, '→', result.tgt_lang)
print(result.src_text)
print(result.tgt_text)
print(f'TTFA={result.ttfa_s:.2f}s  total={result.total_s:.2f}s  chunks={len(result.audio_chunks)}')

import soundfile as sf
sf.write('output.wav', result.concat_audio(), result.sample_rate)
```

### Streaming directly

```python
for wav, sr in agent.tts_stream("こんにちは。今日はよい天気ですね。", lang='ja'):
    play(wav, sr)   # feed your audio output as soon as each chunk arrives
```

### Individual steps

```python
text, lang = agent.transcribe('input.wav')         # 'en' or 'ja'
ja = agent.translate(text, src='en', tgt='ja')
for wav, sr in agent.tts_stream(ja, lang='ja'):
    ...
```

## Switching the translator

`translator_model` is just an Ollama tag. To swap, pull a new model and
pass its name:

```bash
ollama pull qwen3.6:27b
```

```python
agent = VoiceAgent(translator_model='qwen3.6:27b', ...)
```

The class always sends `"think": false` to the Ollama API. This is
**required** for reasoning-tuned models (Gemma 4, Qwen 3.6) — without it
the model spends its `num_predict` budget on a hidden chain of thought
and returns an empty `content` field, so the translation comes back as
the empty string.

## Reducing TTS expressiveness

By default `tts_stream(..., neutral=True)` is on:

- The input text is run through `_clean_tts_text` which strips
  parentheticals, ellipses, repeated punctuation, leading interjections
  (`Ah,`, `Oh wow!`, `はぁー`, `うっ`, etc.) and runs of expressive
  characters (`ー`, `っ`, …).
- TTS sampling is tightened to `temperature=0.3 / top_p=0.8 / top_k=20`
  (the qwen-tts default is `0.9 / 1.0 / 50`).

This removes the laughs, gasps, and exaggerated prosody the CustomVoice
speakers tend to add. Pass `neutral=False` to get the model's full
expressive range back.

## Choosing a speaker

`SPEAKER_FOR_LANG` in `voice_agent.py` selects which CustomVoice voice
renders each language. Defaults:

| Language | Speaker     | Style                                  |
| -------- | ----------- | -------------------------------------- |
| `en`     | `Ryan`      | Dynamic male voice, strong rhythm      |
| `ja`     | `Ono_Anna`  | Playful Japanese female voice          |

Other usable speakers (call `agent.tts.get_supported_speakers()` to
print the live list): `Aiden`, `Serena`, `Vivian`, `Dylan`, `Eric`,
`Uncle_Fu`, `Sohee`.

## Indicative timings (RTX 3090, BF16, no flash-attn)

| Translator   | TTFA EN→JA | TTFA JA→EN | Total wall (4-sent JA) |
| ------------ | ---------- | ---------- | ---------------------- |
| `gemma4:e4b` | ~1.5 s     | ~1.0 s     | ~4 s                   |
| `qwen3.6:27b`| ~5.5 s     | ~6.8 s     | ~8 s                   |

VRAM peak is ~13 GB with `gemma4:e4b`, ~23 GB with `qwen3.6:27b`
(Qwen3-TTS + Whisper + Ollama model combined).

## Files

| Path              | Purpose                                                |
| ----------------- | ------------------------------------------------------ |
| `voice_agent.py`  | The `VoiceAgent` class and helpers                     |
| `QWEN3_TTS.ipynb` | End-to-end notebook: instantiate, test, stream         |
| `requirements.txt`| Python dependencies (excluding torch — install first)  |
| `samples/`        | Audio inputs and pipeline outputs created by notebook  |

## Known limitations

- Only English ↔ Japanese is wired up. The TTS model supports 10
  languages — add new entries to `LANG_MAP_QWEN3_TTS` and
  `SPEAKER_FOR_LANG` to extend.
- The translator must already be pulled in Ollama before construction;
  the class checks but does not auto-pull.
- No interrupting / barge-in: a generation completes before the next
  starts. Build a queue + cancellation layer if you need that.
