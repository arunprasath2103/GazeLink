"""
tts_engine.py
─────────────
Text-to-Speech helper for Gazelink.
Uses Google TTS (gTTS) to synthesise speech and returns it
as a Streamlit-compatible audio bytes object.

Requirements: pip install gtts
"""

import os
import tempfile
import streamlit as st
from gtts import gTTS


# Languages supported by gTTS (label → code)
LANGUAGES = {
    "English":    "en",
    "Tamil":      "ta",
    "Hindi":      "hi",
    "Telugu":     "te",
    "Kannada":    "kn",
    "Malayalam":  "ml",
    "French":     "fr",
    "Spanish":    "es",
    "German":     "de",
    "Japanese":   "ja",
}


def speak(text: str, lang_code: str = "en", slow: bool = False) -> None:
    """
    Convert `text` to speech and play it inside the Streamlit app.

    Args:
        text      : The text to speak.
        lang_code : BCP-47 language code (e.g. "en", "ta", "hi").
        slow      : If True, speak more slowly (useful for clarity).
    """
    text = text.strip()
    if not text:
        return

    try:
        tts = gTTS(text=text, lang=lang_code, slow=slow)

        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp:
            tts.save(tmp.name)
            tmp_path = tmp.name

        with open(tmp_path, "rb") as f:
            audio_bytes = f.read()

        os.unlink(tmp_path)   # Clean up temp file

        # Streamlit plays the audio — autoplay=True so it plays immediately
        st.audio(audio_bytes, format="audio/mp3", autoplay=True)

    except Exception as err:
        st.warning(f"⚠️ TTS error: {err}\n\nCheck your internet connection "
                   f"(gTTS needs internet) or try a different language.")


def get_audio_bytes(text: str, lang_code: str = "en", slow: bool = False) -> bytes | None:
    """
    Return raw MP3 bytes for `text` without playing it.
    Useful for caching or downloading.

    Returns None on failure.
    """
    text = text.strip()
    if not text:
        return None
    try:
        tts = gTTS(text=text, lang=lang_code, slow=slow)
        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp:
            tts.save(tmp.name)
            tmp_path = tmp.name
        with open(tmp_path, "rb") as f:
            data = f.read()
        os.unlink(tmp_path)
        return data
    except Exception:
        return None
