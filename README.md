# AutoSoundSFX

A Python desktop app that listens to microphone audio, detects spoken semantic patterns (via speech text matching), and plays configured sound effects.

## Features
- Live microphone transcription using an offline Vosk model.
- Regex-based semantic intent detection (e.g., detect `alert|warning|danger`).
- Intent-to-sound mapping.
- Simple Tkinter desktop UI.

## Setup
1. Create and activate a virtual environment.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Download a Vosk English model (example: `vosk-model-small-en-us-0.15`) from https://alphacephei.com/vosk/models.
4. Place the model folder under `./models/` or update the model path in the app.
5. Add at least one sound file (e.g., `./sounds/alert.wav`).

## Run
```bash
python app.py
```

## How detection works
- Audio from your microphone is transcribed in real time.
- Each transcript chunk is checked against regex patterns you define.
- When a pattern matches, the linked sound effect is played.
- A short cooldown prevents repeated rapid triggers.

## Example mapping
- Intent name: `alert`
- Regex pattern: `(alert|warning|danger|help)`
- Sound file: `./sounds/alert.wav`

## Notes
- Your default microphone must be accessible from Python.
- If playback/transcription fails, check terminal logs and the app status line.
- Vosk model quality and microphone quality strongly impact detection accuracy.
