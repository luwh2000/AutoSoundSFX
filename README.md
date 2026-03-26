# AutoSoundSFX

A Python desktop app that listens to microphone audio, detects spoken intents, and plays configured sound effects.

## Detection modes
The app supports three fast modes:

1. **Semantic mode (recommended default)**
   - You provide example phrases for each intent.
   - The app uses TF-IDF + cosine similarity.
   - Fully local and lightweight.

2. **Regex mode**
   - You provide explicit regex patterns.
   - Best for strict keyword triggers.

3. **Local LLM mode**
   - You provide intent examples and point to a local OpenAI-compatible endpoint.
   - Useful when you need better semantic disambiguation than TF-IDF.
   - Designed to stay responsive with short timeout + cooldown.

## Features
- Live microphone transcription using offline Vosk model.
- Intent detection via semantic, regex, or local LLM mode.
- Intent-to-sound mapping.
- Simple Tkinter desktop UI.

## Setup
1. Create and activate a virtual environment.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Download a Vosk model (example: `vosk-model-small-en-us-0.15`) from https://alphacephei.com/vosk/models.
4. Place the model under `./models/` or update model path in the UI.
5. Add at least one sound file (example: `./sounds/alert.wav`).
6. Optional (for LLM mode): run a local model server exposing `/v1/chat/completions`.

## Run
```bash
python app.py
```

## Example rules
- Semantic intent:
  - name: `alert`
  - examples: `this is dangerous, warning situation, emergency alert`
- Regex intent:
  - pattern: `(alert|warning|danger)`
- LLM intent:
  - mode: `llm`
  - endpoint: `http://127.0.0.1:11434/v1/chat/completions`
  - model: `llama3.1:8b`
  - examples: `someone is hurt, call help now, this is an emergency`

## Notes
- LLM mode is optional and only used when LLM rules exist.
- Keep 3-8 examples per intent for semantic/LLM modes.
- Cooldown reduces repeated rapid triggers.
