"""Voice I/O — STT + TTS. 오프라인 우선, 온라인 폴백."""
import importlib.util
import os
import platform
import shutil
import subprocess


def _has_module(name):
    return importlib.util.find_spec(name) is not None


def check_voice_capabilities():
    has_sr = _has_module("speech_recognition")
    has_vosk = _has_module("vosk")
    has_pyaudio = _has_module("pyaudio")
    has_pyttsx3 = _has_module("pyttsx3")
    has_gtts = _has_module("gtts")
    return {
        "stt": {
            "speech_recognition": has_sr,
            "vosk": has_vosk,
            "pyaudio": has_pyaudio,
            "install": "pip install SpeechRecognition pyaudio  # 또는 pip install vosk",
        },
        "tts": {
            "pyttsx3": has_pyttsx3,
            "gtts": has_gtts,
            "install": "pip install pyttsx3  # 또는 pip install gTTS",
        },
        "ready": (has_sr or has_vosk) and (has_pyttsx3 or has_gtts),
    }


def listen(timeout=5, phrase_time_limit=10, lang="ko-KR"):
    # 1. speech_recognition (온라인 Google)
    if _has_module("speech_recognition") and _has_module("pyaudio"):
        try:
            import speech_recognition as sr
            r = sr.Recognizer()
            with sr.Microphone() as source:
                r.adjust_for_ambient_noise(source, duration=0.5)
                audio = r.listen(
                    source, timeout=timeout,
                    phrase_time_limit=phrase_time_limit,
                )
            try:
                return r.recognize_google(audio, language=lang)
            except sr.UnknownValueError:
                return None
            except sr.RequestError:
                return None
        except Exception:
            pass

    # 2. vosk (오프라인)
    if _has_module("vosk") and _has_module("pyaudio"):
        try:
            import json
            from vosk import Model, KaldiRecognizer
            import pyaudio

            model_path = os.environ.get("VOSK_MODEL_PATH", "vosk-model-small-ko")
            if not os.path.exists(model_path):
                return None
            model = Model(model_path)
            rec = KaldiRecognizer(model, 16000)
            p = pyaudio.PyAudio()
            stream = p.open(
                format=pyaudio.paInt16, channels=1, rate=16000,
                input=True, frames_per_buffer=8000,
            )
            stream.start_stream()
            try:
                while True:
                    data = stream.read(4000, exception_on_overflow=False)
                    if rec.AcceptWaveform(data):
                        result = json.loads(rec.Result())
                        return result.get("text", "") or None
            finally:
                stream.stop_stream()
                stream.close()
                p.terminate()
        except Exception:
            return None

    return None


def speak(text, lang="ko", rate=180):
    if not text:
        return False

    # 1. pyttsx3 (오프라인, 시스템 음성)
    if _has_module("pyttsx3"):
        try:
            import pyttsx3
            engine = pyttsx3.init()
            engine.setProperty("rate", rate)
            voices = engine.getProperty("voices")
            for v in voices:
                vid = (v.id or "").lower()
                vname = (v.name or "").lower()
                if "ko" in vid or "korean" in vname:
                    engine.setProperty("voice", v.id)
                    break
            engine.say(text)
            engine.runAndWait()
            return True
        except Exception:
            pass

    # 2. gTTS (온라인)
    if _has_module("gtts"):
        try:
            from gtts import gTTS
            import tempfile
            tts = gTTS(text=text, lang=lang)
            with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as f:
                tmp = f.name
            tts.save(tmp)
            sys_name = platform.system().lower()
            if sys_name == "darwin":
                subprocess.run(["afplay", tmp], check=False)
            elif sys_name == "linux":
                if shutil.which("mpg123"):
                    subprocess.run(["mpg123", "-q", tmp], check=False)
                elif shutil.which("ffplay"):
                    subprocess.run(
                        ["ffplay", "-nodisp", "-autoexit", tmp],
                        check=False,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
            elif sys_name == "windows":
                os.startfile(tmp)
            try:
                os.unlink(tmp)
            except OSError:
                pass
            return True
        except Exception:
            return False

    return False