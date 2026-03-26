import json
import queue
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import requests
import sounddevice as sd
import tkinter as tk
from playsound import playsound
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from tkinter import filedialog, messagebox, ttk
from vosk import KaldiRecognizer, Model


@dataclass
class IntentRule:
    name: str
    mode: str  # "regex", "semantic", or "llm"
    sound_path: Path
    pattern: Optional[re.Pattern] = None
    examples: List[str] = field(default_factory=list)


class LocalLLMIntentClassifier:
    """Classifies text into one of the configured intents through a local LLM endpoint."""

    def __init__(self, endpoint: str, model: str, timeout_seconds: float = 1.6) -> None:
        self.endpoint = endpoint
        self.model = model
        self.timeout_seconds = timeout_seconds
        self.min_confidence = 0.35
        self.cooldown_seconds = 0.8
        self._last_call_at = 0.0

    def classify(self, text: str, candidates: Dict[str, List[str]]) -> Optional[Tuple[str, float]]:
        if (time.time() - self._last_call_at) < self.cooldown_seconds:
            return None

        self._last_call_at = time.time()
        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are an intent classifier. Return strict JSON only with keys: "
                        "intent (string or null) and confidence (0..1)."
                    ),
                },
                {
                    "role": "user",
                    "content": self._build_prompt(text, candidates),
                },
            ],
            "temperature": 0,
            "response_format": {"type": "json_object"},
        }

        try:
            response = requests.post(self.endpoint, json=payload, timeout=self.timeout_seconds)
            response.raise_for_status()
            data = response.json()
            content = data["choices"][0]["message"]["content"]
            parsed = json.loads(content)
            intent = parsed.get("intent")
            confidence = float(parsed.get("confidence", 0.0))
            if not intent or confidence < self.min_confidence or intent not in candidates:
                return None
            return intent, confidence
        except Exception:
            return None

    @staticmethod
    def _build_prompt(text: str, candidates: Dict[str, List[str]]) -> str:
        lines = [f'Text: "{text}"', "Candidate intents:"]
        for intent, examples in candidates.items():
            lines.append(f"- {intent}: {', '.join(examples[:6])}")
        lines.append("Choose best intent. Use null if none match.")
        return "\n".join(lines)


class SemanticSoundEngine:
    """Maps recognized speech text to sound effects using regex, semantic similarity, or local LLM."""

    def __init__(self) -> None:
        self._rules: Dict[str, IntentRule] = {}
        self._last_trigger: Dict[str, float] = {}
        self.cooldown_seconds = 1.2
        self.semantic_threshold = 0.33

        self._vectorizer: Optional[TfidfVectorizer] = None
        self._semantic_examples: List[Tuple[str, str]] = []  # (intent_name, example_text)
        self._semantic_matrix = None

        self._llm_classifier: Optional[LocalLLMIntentClassifier] = None

    def configure_llm(self, endpoint: str, model: str) -> None:
        self._llm_classifier = LocalLLMIntentClassifier(endpoint=endpoint.strip(), model=model.strip())

    def add_regex_rule(self, intent_name: str, phrase_pattern: str, sound_path: Path) -> None:
        self._rules[intent_name] = IntentRule(
            name=intent_name,
            mode="regex",
            pattern=re.compile(phrase_pattern, re.IGNORECASE),
            sound_path=sound_path,
        )

    def add_semantic_rule(self, intent_name: str, examples: Sequence[str], sound_path: Path) -> None:
        cleaned = [text.strip() for text in examples if text.strip()]
        if not cleaned:
            raise ValueError("Semantic mode requires at least one example phrase.")

        self._rules[intent_name] = IntentRule(
            name=intent_name,
            mode="semantic",
            examples=cleaned,
            sound_path=sound_path,
        )
        self._rebuild_semantic_index()

    def add_llm_rule(self, intent_name: str, examples: Sequence[str], sound_path: Path) -> None:
        cleaned = [text.strip() for text in examples if text.strip()]
        if not cleaned:
            raise ValueError("LLM mode requires example phrases for intent grounding.")

        self._rules[intent_name] = IntentRule(
            name=intent_name,
            mode="llm",
            examples=cleaned,
            sound_path=sound_path,
        )

    def _rebuild_semantic_index(self) -> None:
        semantic_pairs: List[Tuple[str, str]] = []
        for rule in self._rules.values():
            if rule.mode == "semantic":
                semantic_pairs.extend((rule.name, sample) for sample in rule.examples)

        self._semantic_examples = semantic_pairs
        if not semantic_pairs:
            self._vectorizer = None
            self._semantic_matrix = None
            return

        corpus = [sample for _, sample in semantic_pairs]
        self._vectorizer = TfidfVectorizer(ngram_range=(1, 2), lowercase=True)
        self._semantic_matrix = self._vectorizer.fit_transform(corpus)

    def evaluate(self, text: str) -> Optional[IntentRule]:
        text = text.strip()
        if not text:
            return None

        regex_match = self._regex_match(text)
        if regex_match:
            return regex_match

        semantic_match = self._semantic_match_result(text)
        if semantic_match:
            return semantic_match

        llm_match = self._llm_match_result(text)
        if llm_match:
            return llm_match

        return None

    def _regex_match(self, text: str) -> Optional[IntentRule]:
        for rule in self._rules.values():
            if rule.mode == "regex" and rule.pattern and rule.pattern.search(text):
                if self._is_on_cooldown(rule.name):
                    return None
                self._last_trigger[rule.name] = time.time()
                return rule
        return None

    def _semantic_match_result(self, text: str) -> Optional[IntentRule]:
        result = self._semantic_match(text)
        if result is None:
            return None

        intent_name, score = result
        if score < self.semantic_threshold:
            return None
        if self._is_on_cooldown(intent_name):
            return None

        self._last_trigger[intent_name] = time.time()
        return self._rules[intent_name]

    def _semantic_match(self, text: str) -> Optional[Tuple[str, float]]:
        if not self._vectorizer or self._semantic_matrix is None or not self._semantic_examples:
            return None

        text_vec = self._vectorizer.transform([text])
        sims = cosine_similarity(text_vec, self._semantic_matrix).ravel()
        if sims.size == 0:
            return None

        best_index = int(sims.argmax())
        intent_name, _ = self._semantic_examples[best_index]
        return intent_name, float(sims[best_index])

    def _llm_match_result(self, text: str) -> Optional[IntentRule]:
        if not self._llm_classifier:
            return None

        candidates: Dict[str, List[str]] = {
            rule.name: rule.examples
            for rule in self._rules.values()
            if rule.mode == "llm"
        }
        if not candidates:
            return None

        result = self._llm_classifier.classify(text, candidates)
        if not result:
            return None

        intent_name, _ = result
        if self._is_on_cooldown(intent_name):
            return None

        self._last_trigger[intent_name] = time.time()
        return self._rules[intent_name]

    def _is_on_cooldown(self, intent_name: str) -> bool:
        return (time.time() - self._last_trigger.get(intent_name, 0)) < self.cooldown_seconds

    @staticmethod
    def play(rule: IntentRule) -> None:
        if not rule.sound_path.exists():
            raise FileNotFoundError(f"Missing sound file: {rule.sound_path}")
        playsound(str(rule.sound_path), block=False)


class LiveSpeechRecognizer:
    def __init__(self, model_path: Path, sample_rate: int = 16000) -> None:
        if not model_path.exists():
            raise FileNotFoundError(f"Model folder not found at {model_path}")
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
        self.intent_name = tk.StringVar(value="alert")
        self.mode = tk.StringVar(value="semantic")
        self.pattern_text = tk.StringVar(value=r"(alert|warning|danger)")
        self.example_text = tk.StringVar(value="this is dangerous, warning situation, emergency alert")
        self.sound_file = tk.StringVar(value="./sounds/alert.wav")
        self.llm_endpoint = tk.StringVar(value="http://127.0.0.1:11434/v1/chat/completions")
        self.llm_model = tk.StringVar(value="llama3.1:8b")
        self.status = tk.StringVar(value="Idle")
        self.transcript = tk.StringVar(value="")

        self._build_ui()

    def _build_ui(self) -> None:
        frame = ttk.Frame(self.root, padding=12)
        frame.grid(sticky="nsew")

        ttk.Label(frame, text="Vosk model folder").grid(row=0, column=0, sticky="w")
        ttk.Entry(frame, textvariable=self.model_path, width=52).grid(row=0, column=1, columnspan=2, sticky="ew")

        ttk.Label(frame, text="Intent name").grid(row=1, column=0, sticky="w")
        ttk.Entry(frame, textvariable=self.intent_name).grid(row=1, column=1, columnspan=2, sticky="ew")

        ttk.Label(frame, text="Detection mode").grid(row=2, column=0, sticky="w")
        mode_box = ttk.Combobox(frame, textvariable=self.mode, values=["semantic", "regex", "llm"], state="readonly")
        mode_box.grid(row=2, column=1, columnspan=2, sticky="ew")

        ttk.Label(frame, text="Regex pattern (regex mode)").grid(row=3, column=0, sticky="w")
        ttk.Entry(frame, textvariable=self.pattern_text).grid(row=3, column=1, columnspan=2, sticky="ew")

        ttk.Label(frame, text="Example phrases (semantic/llm)").grid(row=4, column=0, sticky="w")
        ttk.Entry(frame, textvariable=self.example_text).grid(row=4, column=1, columnspan=2, sticky="ew")

        ttk.Label(frame, text="LLM endpoint").grid(row=5, column=0, sticky="w")
        ttk.Entry(frame, textvariable=self.llm_endpoint).grid(row=5, column=1, columnspan=2, sticky="ew")

        ttk.Label(frame, text="LLM model").grid(row=6, column=0, sticky="w")
        ttk.Entry(frame, textvariable=self.llm_model).grid(row=6, column=1, columnspan=2, sticky="ew")

        ttk.Label(frame, text="Sound file").grid(row=7, column=0, sticky="w")
        ttk.Entry(frame, textvariable=self.sound_file, width=52).grid(row=7, column=1, sticky="ew")
        ttk.Button(frame, text="Browse", command=self._select_sound).grid(row=7, column=2, padx=5)

        ttk.Button(frame, text="Add mapping", command=self._add_rule).grid(row=8, column=0, pady=10)
        ttk.Button(frame, text="Start listening", command=self.start).grid(row=8, column=1, sticky="w")
        ttk.Button(frame, text="Stop", command=self.stop).grid(row=8, column=2, sticky="e")

        ttk.Label(frame, textvariable=self.status, foreground="blue").grid(row=9, column=0, columnspan=3, sticky="w")
        ttk.Label(frame, text="Last transcript").grid(row=10, column=0, sticky="w")
        ttk.Label(frame, textvariable=self.transcript, wraplength=560).grid(row=10, column=1, columnspan=2, sticky="w")

        frame.columnconfigure(1, weight=1)

    def _select_sound(self) -> None:
        path = filedialog.askopenfilename(title="Choose sound effect", filetypes=[("Audio", "*.wav *.mp3")])
        if path:
            self.sound_file.set(path)

    def _add_rule(self) -> None:
        intent_name = self.intent_name.get().strip()
        sound_path = Path(self.sound_file.get().strip())
        if not intent_name:
            messagebox.showerror("Invalid mapping", "Intent name is required.")
            return

        try:
            mode = self.mode.get()
            if mode == "regex":
                self.engine.add_regex_rule(intent_name, self.pattern_text.get().strip(), sound_path)
            elif mode == "semantic":
                examples = [part.strip() for part in self.example_text.get().split(",")]
                self.engine.add_semantic_rule(intent_name, examples, sound_path)
            else:
                examples = [part.strip() for part in self.example_text.get().split(",")]
                self.engine.add_llm_rule(intent_name, examples, sound_path)
                self.engine.configure_llm(self.llm_endpoint.get(), self.llm_model.get())
        except re.error as exc:
            messagebox.showerror("Invalid regex", str(exc))
            return
        except ValueError as exc:
            messagebox.showerror("Invalid rule", str(exc))
            return

        self.status.set(f"Rule added ({mode}): {intent_name} -> {sound_path}")

    def _on_text(self, text: str) -> None:
        self.root.after(0, self.transcript.set, text)
        match = self.engine.evaluate(text)
        if not match:
            return

        def _play() -> None:
            try:
                SemanticSoundEngine.play(match)
                self.root.after(0, self.status.set, f"Triggered: {match.name} [{match.mode}]")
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
