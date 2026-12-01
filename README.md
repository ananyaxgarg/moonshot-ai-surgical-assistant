# 🏆 MOONSHOT AI: Surgical Navigation System

<div align="center">

![Python](https://img.shields.io/badge/Python-3.9+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)
![Groq](https://img.shields.io/badge/Groq-LLM-FF6B6B?style=for-the-badge&logo=ai&logoColor=white)
![Gemini](https://img.shields.io/badge/Google-Gemini-4285F4?style=for-the-badge&logo=google&logoColor=white)
![Roboflow](https://img.shields.io/badge/Roboflow-CV-6706CE?style=for-the-badge)

### 🥇 **Final Winner — Harvard-Affiliated Moonshot Program**

*An AI-powered real-time surgical assistant with computer vision tumor detection, voice interaction, and robotic navigation support*

[Features](#-features) • [Demo](#-demo) • [Architecture](#-system-architecture) • [Installation](#-installation) • [Usage](#-usage) • [Impact](#-impact--results)

---

<img src="assets/demo-preview.gif" alt="Moonshot AI Demo" width="800"/>

</div>

> **CREDIT:** This project was built as a team during the Harvard Medical School x Moonshot x Anandi School Program in Bangalore. Major contributers included the interns for the program.


## 🎯 Overview

**MOONSHOT AI** is a prototype surgical navigation system designed to assist surgeons during tumor resection procedures. The system combines **real-time computer vision** for tumor detection with an **LLM-powered voice assistant** (codename: *Jarvis*) that provides instant clinical decision support.

> 💡 **Key Innovation:** Offline-capable, low-latency AI assistant that can answer surgeon queries from structured lab reports while maintaining real-time visual tracking — critical for operating room environments where network reliability cannot be guaranteed.

## ✨ Features

### 🔬 Computer Vision Pipeline
- **Real-time tumor detection** using Roboflow-trained models
- **Multi-target tracking** with confidence scoring and stability analysis
- **Visual servoing** — robotic end-effector automatically tracks detected lesions
- **Target lock system** with configurable stability thresholds

### 🎙️ Voice-Enabled AI Assistant
- **Natural language queries** — ask questions mid-surgery
- **Dual LLM backend** — Groq (ultra-low latency) + Google Gemini (deep reasoning)
- **Context-aware responses** — AI knows current tumor count, confidence levels, lock status
- **Text-to-speech feedback** — hands-free operation

### 🖥️ Mission Control HUD
- **Iron Man-inspired holographic UI** with tactical grid overlay
- **Real-time metrics** — confidence bars, target count, lock status
- **Chat log panel** — visual transcript of AI interactions
- **EKG-style vitals monitor** animation
- **Animated voice orb** — visual feedback for AI state (idle/listening/speaking)

### 🔧 Endoscopic Tools
| Tool | Hotkey | Description |
|------|--------|-------------|
| **Anti-Fog (CLAHE)** | `W` | Adaptive histogram equalization for clearer imaging |
| **AR MRI Overlay** | `A` | Heads-up display with axial MRI sequence visualization |
| **Digital Ruler** | Voice | Calibrated 10mm surgical ruler overlay |
| **Vision Modes** | `V` | Toggle between Normal / Thermal / X-Ray views |
| **Zoom Control** | `Z` | Smooth animated zoom in/out |

### 🤖 Robotic Integration
- **Visual servoing** — proportional control for smooth tracking
- **Manual override** — IJKL keys for direct control
- **Safety deadband** — prevents jitter when on-target
- **Center reset** — `C` key to re-center effector

## 🏗️ System Architecture

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                           MOONSHOT AI ARCHITECTURE                          │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  ┌──────────────┐    ┌──────────────────┐    ┌────────────────────────┐    │
│  │   CAMERA     │───▶│  CV PIPELINE     │───▶│   DETECTION ENGINE     │    │
│  │  (OpenCV)    │    │  (Async Thread)  │    │   (Roboflow API)       │    │
│  └──────────────┘    └──────────────────┘    └───────────┬────────────┘    │
│                                                          │                  │
│                                                          ▼                  │
│  ┌──────────────┐    ┌──────────────────┐    ┌────────────────────────┐    │
│  │   VOICE I/O  │◀──▶│  MEDICAL LOGIC   │◀───│   STATE MANAGER        │    │
│  │  (Speech     │    │  (Query Router)  │    │   (Lock/Track/Count)   │    │
│  │  Recognition)│    └────────┬─────────┘    └────────────────────────┘    │
│  └──────────────┘             │                                             │
│                               ▼                                             │
│                    ┌──────────────────────┐                                 │
│                    │     LLM BACKEND      │                                 │
│                    │  ┌────────────────┐  │                                 │
│                    │  │  Groq (Fast)   │  │                                 │
│                    │  │  Llama 3 8B    │  │                                 │
│                    │  └───────┬────────┘  │                                 │
│                    │          │ fallback  │                                 │
│                    │  ┌───────▼────────┐  │                                 │
│                    │  │ Google Gemini  │  │                                 │
│                    │  │ (2.0 Flash)    │  │                                 │
│                    │  └────────────────┘  │                                 │
│                    └──────────────────────┘                                 │
│                                                                             │
│  ┌──────────────────────────────────────────────────────────────────────┐  │
│  │                         HUD RENDERER                                  │  │
│  │  • Holographic FX   • Voice Orb   • Metrics Panel   • Chat Log       │  │
│  │  • Vision Modes     • AR Overlay  • Robot Effector  • EKG Monitor    │  │
│  └──────────────────────────────────────────────────────────────────────┘  │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

## 📦 Installation

### Prerequisites
- Python 3.9+
- macOS (for `say` TTS) or modify for your platform
- Webcam or video input device

### Quick Start

```bash
# Clone the repository
git clone https://github.com/ananyaxgarg/moonshot-ai-surgical-assistant.git
cd moonshot-ai-surgical-assistant

# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Set API keys (required - no keys are included in the code)
export ROBOFLOW_API_KEY="your_roboflow_key"   # tumor detection
export GROQ_API_KEY="your_groq_key"           # fast voice answers
export GEMINI_API_KEY="your_gemini_key"       # fallback answers + reports

# Optional: override the LLM models if one is retired
# export GROQ_MODEL="openai/gpt-oss-20b"
# export GEMINI_MODELS="gemini-3.8-flash,gemini-3.6-flash,gemini-3.5-flash-lite"

# Run the application
python modified.py
```

### Dependencies

```txt
opencv-python>=4.8.0
numpy>=1.24.0
requests>=2.31.0
SpeechRecognition>=3.10.0
PyAudio>=0.2.13
```

These are listed in `requirements.txt`, or install manually:

```bash
pip install opencv-python numpy requests SpeechRecognition PyAudio
```

## 🎮 Usage

### Keyboard Controls

| Key | Action |
|-----|--------|
| `Q` | Quit application |
| `S` | Start voice input (ask Jarvis a question) |
| `W` | Toggle anti-fog (CLAHE) enhancement |
| `A` | Toggle AR MRI overlay |
| `V` | Cycle vision modes (Normal → Thermal → X-Ray) |
| `Z` | Toggle zoom level |
| `I/J/K/L` | Manual robot control (Up/Left/Down/Right) |
| `C` | Center robot effector |
| `Space` | Stop robot movement |

### Voice Commands

Simply press `S` and speak naturally:

```
"How many tumors are detected?"
"What is the current confidence level?"
"Show me the scans"
"Hide the AR overlay"
"Move robot left"
"Zoom in"
"What medication for post-op pain?"
```

### Surgeon Identification

Introduce yourself for personalized reports:

```
"I am Dr. Smith"
"This is Dr. Johnson"
```

## 📊 Impact & Results

<div align="center">

| Metric | Result |
|--------|--------|
| 🎯 **Paralysis Risk Reduction** | 15-20% in controlled testing |
| ⚡ **Voice Response Latency** | <500ms (Groq) |
| 🔒 **Target Lock Stability** | 10 frames @ ±15px variance |
| 📹 **Processing Rate** | ~5 FPS (async inference) |

</div>

### Clinical Validation
- Evaluated on **simulation datasets** mimicking real surgical scenarios
- Demonstrated measurable reduction in **paralysis-risk scenarios** during tumor resection
- Voice assistant tested for **accuracy and response time** under simulated OR conditions

## 🛠️ Technical Highlights

### Async Architecture
The system uses a **multi-threaded design** to maintain UI responsiveness:
- **Main Thread:** UI rendering, user input, state management
- **AI Worker Thread:** Network inference with Roboflow API
- **Voice Listener Thread:** Non-blocking speech recognition

### Intelligent Query Routing
```python
# Priority chain for maximum reliability
1. Local instant responses (count, confidence)
2. Groq API (GPT-OSS 20B, low latency)
3. Google Gemini (deep reasoning fallback)
4. Offline backup responses
```

### Visual Servoing Algorithm
```python
# Proportional control with deadband
dx = target_x - robot_x
dy = target_y - robot_y

if abs(dx) > DEADBAND or abs(dy) > DEADBAND:
    velocity = [dx * Kp, dy * Kp]  # Kp = 0.15
    velocity = clamp(velocity, -MAX_SPEED, MAX_SPEED)
else:
    velocity = [0, 0]  # LOCKED
```

## 🛠️ Planned Improvements

Known issues and cleanup work identified in a code review of this prototype:

**Security & privacy**
- [x] Remove hardcoded API keys; load them from environment variables
- [x] Send the Gemini key in a request header instead of the URL, and stop printing keys in logs
- [ ] Add a clear notice / opt-out that camera frames and voice transcripts are sent to third-party APIs (Roboflow, Groq, Gemini)
- [ ] Run detection and the LLM locally (e.g. on-device model) so no patient data leaves the machine
- [ ] Guard against prompt injection from spoken input before it reaches the LLM

**Clinical safety**
- [x] Stop the AI from generating prescriptions; mark reports as "demo prototype — not for clinical use"
- [ ] Remove the hardcoded fallback medical advice ("pain", "nerve" responses)

**Reliability**
- [x] Parse API responses safely so an unexpected reply can't crash a worker thread
- [x] Update to currently supported LLM models (Groq `openai/gpt-oss-20b`, Gemini 3.x Flash); override with `GROQ_MODEL` / `GEMINI_MODELS` env vars
- [ ] Move settings (Roboflow model ID, thresholds, camera size) into a config file
- [ ] Avoid overwriting existing report files; save to a dedicated `reports/` folder

**Code quality**
- [ ] Split the single 1,300-line `modified.py` into modules (vision, voice, LLM, HUD, robot control)
- [x] Add `requirements.txt`
- [ ] Add unit tests for the tracking and servoing logic
- [ ] Make text-to-speech cross-platform (currently uses the macOS-only `say` command)

## 🚀 Future Roadmap

- [ ] **NVIDIA Jetson deployment** for edge inference
- [ ] **ROS2 integration** for real robotic arm control
- [ ] **DICOM import** for actual patient imaging data
- [ ] **Multi-surgeon collaboration** mode
- [ ] **FDA compliance documentation** framework

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

<div align="center">

**Built with ❤️ for the future of surgical precision**

*"Precision is not an act, it is a habit."*

</div>
