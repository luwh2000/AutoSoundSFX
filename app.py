import json
import queue
import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Optional

import sounddevice as sd
from playsound import playsound
from vosk import KaldiRecognizer, Model
import tkinter as tk
from tkinter import filedialog, messagebox, ttk


@dataclass
class IntentRule:
    name: str
    pattern: re.Pattern
    sound_path: Path


class SemanticSoundEngine:
    """Maps recognized speech text to sound effects."""

    def __init__(self) -> None:
        self._rules: Dict[str, IntentRule] = {}
        self._last_trigger: Dict[str, float] = {}
        self.cooldown_seconds = 1.5

    def add_rule(self, intent_name: str, phrase_pattern: str, sound_path: Path) -> None:
        self._rules[intent_name] = IntentRule(
            name=intent_name,
            pattern=re.compile(phrase_pattern, re.IGNORECASE),
            sound_path=sound_path,
        )

    def evaluate(self, text: str) -> Optional[IntentRule]:
        for rule in self._rules.values():
            if rule.pattern.search(text):
                now = time.time()
                if now - self._last_trigger.get(rule.name, 0) < self.cooldown_seconds:
                    return None
                self._last_trigger[rule.name] = now
                return rule
        return None

    @staticmethod
    def play(rule: IntentRule) -> None:
        if not rule.sound_path.exists():
            raise FileNotFoundError(f"Missing sound file: {rule.sound_path}")
        playsound(str(rule.sound_path), block=False)


class LiveSpeechRecognizer:
    def __init__(self, model_path: Path, sample_rate: int = 16000) -> None:
        if not model_path.exists():
            raise FileNotFoundError(
                f"Model folder not found at {model_path}. Download a Vosk model first."
            )
        self._model = Model(str(model_path))
        self._recognizer = KaldiRecognizer(self._model, sample_rate)
        self._sample_rate = sample_rate
        self._buffer: queue.Queue[bytes] = queue.Queue()
        self._running = False

    def _audio_callback(self, indata, frames, time_info, status) -> None:
        if status:
            print(status)
        self._buffer.put(bytes(indata))

    def stream(self, on_text: Callable[[str], None]) -> None:
        self._running = True
        with sd.RawInputStream(
            samplerate=self._sample_rate,
            blocksize=8000,
            dtype="int16",
            channels=1,
            callback=self._audio_callback,
        ):
            while self._running:
                audio_chunk = self._buffer.get()
                if self._recognizer.AcceptWaveform(audio_chunk):
                    result = json.loads(self._recognizer.Result())
                    text = result.get("text", "").strip()
                    if text:
                        on_text(text)
                else:
                    partial = json.loads(self._recognizer.PartialResult()).get("partial", "").strip()
                    if partial:
                        on_text(partial)

    def stop(self) -> None:
        self._running = False


class SoundDeskApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Semantic Audio SFX")
        self.engine = SemanticSoundEngine()
        self.recognizer: Optional[LiveSpeechRecognizer] = None
        self.worker: Optional[threading.Thread] = None

        self.model_path = tk.StringVar(value="./models/vosk-model-small-en-us-0.15")
        self.pattern_text = tk.StringVar(value=r"(alert|warning|danger)")
        self.intent_name = tk.StringVar(value="alert")
        self.sound_file = tk.StringVar(value="./sounds/alert.wav")
        self.status = tk.StringVar(value="Idle")
        self.transcript = tk.StringVar(value="")

        self._build_ui()

    def _build_ui(self) -> None:
        frame = ttk.Frame(self.root, padding=12)
        frame.grid(sticky="nsew")

        ttk.Label(frame, text="Vosk model folder").grid(row=0, column=0, sticky="w")
        ttk.Entry(frame, textvariable=self.model_path, width=45).grid(row=0, column=1, sticky="ew")

        ttk.Label(frame, text="Intent name").grid(row=1, column=0, sticky="w")
        ttk.Entry(frame, textvariable=self.intent_name).grid(row=1, column=1, sticky="ew")

        ttk.Label(frame, text="Regex pattern").grid(row=2, column=0, sticky="w")
        ttk.Entry(frame, textvariable=self.pattern_text).grid(row=2, column=1, sticky="ew")

        ttk.Label(frame, text="Sound file").grid(row=3, column=0, sticky="w")
        sound_entry = ttk.Entry(frame, textvariable=self.sound_file, width=45)
        sound_entry.grid(row=3, column=1, sticky="ew")
        ttk.Button(frame, text="Browse", command=self._select_sound).grid(row=3, column=2, padx=5)

        ttk.Button(frame, text="Add mapping", command=self._add_rule).grid(row=4, column=0, pady=10)
        ttk.Button(frame, text="Start listening", command=self.start).grid(row=4, column=1, sticky="w")
        ttk.Button(frame, text="Stop", command=self.stop).grid(row=4, column=1, sticky="e")

        ttk.Label(frame, textvariable=self.status, foreground="blue").grid(row=5, column=0, columnspan=3, sticky="w")
        ttk.Label(frame, text="Last transcript").grid(row=6, column=0, sticky="w")
        ttk.Label(frame, textvariable=self.transcript, wraplength=480).grid(row=6, column=1, columnspan=2, sticky="w")

        frame.columnconfigure(1, weight=1)

    def _select_sound(self) -> None:
        path = filedialog.askopenfilename(title="Choose sound effect", filetypes=[("Audio", "*.wav *.mp3")])
        if path:
            self.sound_file.set(path)

    def _add_rule(self) -> None:
        try:
            self.engine.add_rule(
                intent_name=self.intent_name.get().strip(),
                phrase_pattern=self.pattern_text.get().strip(),
                sound_path=Path(self.sound_file.get().strip()),
            )
        except re.error as exc:
            messagebox.showerror("Invalid regex", str(exc))
            return

        self.status.set(f"Rule added: {self.intent_name.get()} => {self.sound_file.get()}")

    def _on_text(self, text: str) -> None:
        self.root.after(0, self.transcript.set, text)
        match = self.engine.evaluate(text)
        if not match:
            return

        def _play() -> None:
            try:
                SemanticSoundEngine.play(match)
                self.root.after(0, self.status.set, f"Triggered: {match.name}")
            except Exception as exc:  # noqa: BLE001
                self.root.after(0, self.status.set, f"Playback error: {exc}")

        threading.Thread(target=_play, daemon=True).start()

    def start(self) -> None:
        if self.worker and self.worker.is_alive():
            return

        if not self.engine._rules:
            self._add_rule()

        try:
            self.recognizer = LiveSpeechRecognizer(Path(self.model_path.get().strip()))
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("Recognizer init failed", str(exc))
            return

        self.status.set("Listening...")

        def _runner() -> None:
            try:
                self.recognizer.stream(self._on_text)
            except Exception as exc:  # noqa: BLE001
                self.root.after(0, self.status.set, f"Recognizer error: {exc}")

        self.worker = threading.Thread(target=_runner, daemon=True)
        self.worker.start()

    def stop(self) -> None:
        if self.recognizer:
            self.recognizer.stop()
        self.status.set("Stopped")


def main() -> None:
    root = tk.Tk()
    app = SoundDeskApp(root)
    root.protocol("WM_DELETE_WINDOW", lambda: (app.stop(), root.destroy()))
    root.mainloop()


if __name__ == "__main__":
    main()
