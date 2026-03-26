# AutoSoundSFX

A Python desktop app that listens to microphone audio, detects spoken intents, and plays configured sound effects.

## Detection modes
The app supports two fast modes so you can choose precision or flexibility:

1. **Semantic mode (recommended)**
   - You provide example phrases for each intent.
   - The app computes TF-IDF embeddings and uses cosine similarity to find the closest intent.
   - Works better than pure regex for phrase variations while staying lightweight and fast.

2. **Regex mode**
   - You provide an explicit regex pattern.
   - Useful for strict keyword triggers.

## Features
- Live microphone transcription using an offline Vosk model.
- Two intent detection modes: semantic similarity and regex.
- Intent-to-sound mapping.
- Simple Tkinter desktop UI.

## Setup
1. Create and activate a virtual environment.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Download a Vosk model (example: `vosk-model-small-en-us-0.15`) from https://alphacephei.com/vosk/models.
4. Place the model under `./models/` or update the path in the UI.
5. Add at least one sound file (example: `./sounds/alert.wav`).

## Run
```bash
python app.py
```

## Example rule
- Intent name: `alert`
- Detection mode: `semantic`
- Example phrases: `this is dangerous, warning situation, emergency alert, please help now`
- Sound file: `./sounds/alert.wav`

## Notes
- Semantic mode is fast and local, but still depends on speech-to-text quality.
- For best results, provide 3-8 varied example phrases per intent.
- A cooldown prevents repeated rapid triggers from similar transcript chunks.
