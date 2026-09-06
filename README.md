# 👁️ Gazelink — Webcam-Based AAC System

> Low-cost, AI-powered Augmentative & Alternative Communication using your webcam.

---

## ✨ What It Does

| Feature | Description |
|---|---|
| 👁️ Eye Tracking | Detects your iris in real time using MediaPipe Face Mesh |
| 💬 Symbol Board | 6 categories × 8 symbols — tap to queue phrases |
| ⌨️ Keyboard | On-screen QWERTY keyboard for custom text |
| 🔊 Voice Output | Google TTS reads text aloud in 10+ languages |
| 📊 Analytics | Tracks most-used symbols and session stats |

---

## 🖥️ Requirements

- Python **3.11 or 3.12** (⚠️ MediaPipe does **not** support Python 3.14 — and 3.9/3.10 are untested. Stick to 3.11/3.12 for a smooth install.)
- A working **webcam** (built-in or USB)
- Internet connection (for Google TTS)
- Good lighting

---

## 🚀 Setup & Run (step by step)

### Step 1 — Download / clone this project

If you have git:
```bash
git clone "https://github.com/arunprasath2103/GazeLink"
cd GazeLink
```

Or just put all the `.py` files in one folder.

---

### Step 2 — Create a virtual environment (recommended)

```bash
python -m venv venv

# Windows:
venv\Scripts\activate

# Mac / Linux:
source venv/bin/activate
```

---

### Step 3 — Install dependencies

```bash
pip install -r requirements.txt
```

This installs:
- `streamlit` — the web interface
- `streamlit-webrtc` — real-time webcam in the browser
- `mediapipe` — AI face mesh & iris tracking
- `opencv-python-headless` — video processing
- `gtts` — Google Text-to-Speech
- `av` + `aiortc` — WebRTC support

> ⏳ First install may take 2–3 minutes. mediapipe is large.

---

### Step 4 — Run the app

```bash
streamlit run app.py
```

Your browser will open automatically at `http://localhost:8501`.

---

## 📁 File Structure

```
gazelink/
├── app.py                  ← Main Streamlit app (start here)
├── gaze_engine.py          ← Eye tracking with MediaPipe
├── tts_engine.py           ← Text-to-speech (Google TTS)
├── communication_data.py   ← All symbols and phrases
├── requirements.txt        ← Python dependencies
└── README.md               ← You are here
```

---

## 🗂️ Pages

| Page | What it does |
|---|---|
| 🏠 Home | Overview, features, quick start |
| 👁️ Eye Tracking | Live webcam with iris & gaze overlay |
| 💬 Communicate | Symbol board + TTS |
| ⌨️ Keyboard | On-screen keyboard for typing |
| ⚙️ Settings | Language, dwell time, camera index |

---

## 🔧 Troubleshooting

**Webcam not detected**
- Check that no other app is using the camera
- Try changing Camera Index in Settings (0, 1, 2…)

**No face detected in Eye Tracking**
- Sit closer (40–70 cm from camera)
- Improve lighting — face a window or lamp
- Check that your face is fully in frame

**TTS not speaking**
- gTTS requires internet — check your connection
- Try the "Test TTS" button in Settings

**streamlit-webrtc not working**
- The app falls back to OpenCV mode automatically
- In OpenCV mode, tick the "Start Camera" checkbox

---

## 🛠️ Customising Symbols

Edit `communication_data.py`:

```python
SYMBOL_CATEGORIES = {
    "🙋 Greetings": [
        {"symbol": "👋", "label": "Hello", "phrase": "Hello! How are you?"},
        # Add more here ↓
        {"symbol": "😎", "label": "Cool", "phrase": "That is really cool!"},
    ],
    # Add new categories here ↓
    "🏠 Home": [
        {"symbol": "🛋️", "label": "Living room", "phrase": "I want to go to the living room."},
    ],
}
```

---

## 📦 Tech Stack

| Component | Library | Purpose |
|---|---|---|
| UI | Streamlit | Web interface |
| Eye tracking | MediaPipe Face Mesh | 468 landmarks + iris |
| Image processing | OpenCV | Frame reading & annotation |
| TTS | gTTS | Google Text-to-Speech |
| WebRTC | streamlit-webrtc + aiortc | Real-time webcam stream |

---

## 🔮 Future Enhancements

- [ ] Dwell-based gaze click (auto-select on stare)
- [ ] Calibration wizard (map gaze → screen coordinates)
- [ ] Offline TTS (Coqui / pyttsx3)
- [ ] Mobile app (Kivy / Flutter)
- [ ] Smart home control via MQTT/IoT
- [ ] User profile save/load

---

## 🙏 Use Cases

- ALS (Amyotrophic Lateral Sclerosis)
- Spinal cord injury / paralysis
- Cerebral palsy
- Stroke recovery
- Autism spectrum (non-verbal communication)

---

*Built with ❤️ for accessibility — Gazelink makes communication a right, not a luxury.*
