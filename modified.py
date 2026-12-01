#!/usr/bin/env python3
"""
MOONSHOT AI: Surgical Assistant Client
Professional Grade • Voice-Enabled • Real-Time • Mission Control UI
"""

import cv2
import time
import sys
import threading
import queue
import subprocess
import random
import numpy as np
import requests
import base64
import os
import math
from datetime import datetime
import speech_recognition as sr

# ================================
#      CONFIG & CONSTANTS
# ================================

# -- Detection Settings --
RF_MODEL_ID       = "my-first-project-s3pmu/5"
RF_API_KEY        = os.getenv("ROBOFLOW_API_KEY", "")
TRACK_CLASS       = "vertebral-body-tumor"
VERTEBRAL_CLASS   = "vertebral-body-tumor"
CONFIDENCE_THRESH = 0.40 # Lowered slightly for reliability

# -- Stability Settings --
LOCK_FRAMES       = 10      # Increased for stability
STABILITY_PIXELS  = 15.0    # Max variance in pixels allowed for lock

# -- Neural Settings --
GEMINI_API_KEY    = os.getenv("GEMINI_API_KEY", "")


# Model names (override with env vars if a model is retired)
GROQ_MODEL    = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
GEMINI_MODELS = os.getenv("GEMINI_MODELS", "gemini-3.8-flash,gemini-3.6-flash,gemini-3.5-flash-lite").split(",")


def gemini_headers():
    """Send the Gemini key in a header so it never appears in URLs or logs."""
    return {"Content-Type": "application/json", "x-goog-api-key": GEMINI_API_KEY}


def extract_text(data, *path):
    """Walk a nested API response safely; return None if any part is missing."""
    try:
        for key in path:
            data = data[key]
        return data if isinstance(data, str) else None
    except (KeyError, IndexError, TypeError):
        return None

# -- UI Settings --
CAMERA_W, CAMERA_H = 1500, 1500
PANEL_W            = 600
WINDOW_W           = CAMERA_W + PANEL_W
WINDOW_H           = CAMERA_H

COLOR_BG      = (30, 30, 30)      # Dark Grey
COLOR_PANEL   = (40, 44, 52)      # Slate
COLOR_PRIMARY = (255, 191, 0)     # Amber/Gold
COLOR_ACCENT  = (0, 255, 217)     # Cyan
COLOR_SUCCESS = (0, 255, 0)       # Green
COLOR_ALERT   = (0, 0, 255)       # Red
COLOR_CYAN    = (255, 255, 0)     # BGR Cyan
COLOR_TEXT    = (220, 220, 220)
FONT          = cv2.FONT_HERSHEY_SIMPLEX

# -- Robot Simulator --
ROBOT_HOST        = "moonshot5.local"

# ================================
#   MEDICAL KNOWLEDGE BASE (LLM)
# ================================

class MedicalLogic:
    TUMOR_QUOTES = [
        "Stability is key. Proceeding with robotic precision.",
        "Target lock confirmed. Maintain visual alignment.",
        "A steady hand ensures the best outcome. Robot is synced.",
        "Precision is not an act, it is a habit. Tracking optimal.",
    ]
    
    @staticmethod
    def get_assessment(confidence, count):
        if confidence >= 0.85:
            risk = "LOW RISK"
            robot_conf = "98%"
        elif confidence >= 0.70:
            risk = "MODERATE"
            robot_conf = "94%"
        else:
            risk = "CAUTION"
            robot_conf = "89%"
            
        lesion_text = "Single Lesion" if count == 1 else f"{count} Lesions"
        return f"{lesion_text} identified. {risk}. Robot Sync: {robot_conf}."

    @staticmethod
    def get_comfort_quote():
        return random.choice(MedicalLogic.TUMOR_QUOTES)

    @staticmethod
    def answer_query(query_text, state_context):
        """
        Routes queries to Groq (Priority) or Google Gemini API.
        """
        q = query_text.lower()
        
        # 1. Instant Local Checks
        if "how many" in q or "count" in q:
            c = state_context.get('count', 0)
            return f"Tracking {c} {'lesion' if c==1 else 'lesions'}."
        elif "confidence" in q or "sure" in q:
            conf = state_context.get('conf', 0)
            return f"{int(conf*100)} percent confidence."
            
        # 2. Try GROQ API (Ultra-Low Latency)
        groq_key = os.environ.get("GROQ_API_KEY")
        if groq_key:
            try:
                print("(!) DIAG: Trying Groq...")
                url = "https://api.groq.com/openai/v1/chat/completions"
                system_context = (
                    f"You are Jarvis, a high-speed AI Surgical Assistant. "
                    f"Telemetry: {state_context['count']} tumors. "
                    "Be concise, clinical, and immediate."
                )
                payload = {
                    "messages": [
                        {"role": "system", "content": system_context},
                        {"role": "user", "content": query_text}
                    ],
                    "model": GROQ_MODEL,
                    "temperature": 0.5,
                    "reasoning_effort": "low",
                    "max_tokens": 300
                }
                headers = {"Authorization": f"Bearer {groq_key}", "Content-Type": "application/json"}
                resp = requests.post(url, json=payload, headers=headers, timeout=4)
                print(f"(!) DIAG: Groq Status: {resp.status_code}")
                if resp.status_code == 200:
                    answer = extract_text(resp.json(), 'choices', 0, 'message', 'content')
                    if answer:
                        return answer
                else:
                    print(f"(!) DIAG: Groq Error: {resp.text}")
            except Exception as e:
                print(f"(!) DIAG: Groq Exception: {e}") 

        # 3. Try Gemini API (Real Intelligence)
        if GEMINI_API_KEY:
            print("(!) DIAG: Trying Gemini...")
            models_to_try = [m.strip() for m in GEMINI_MODELS if m.strip()]
            
            system_context = (
                f"You are Jarvis, a highly advanced AI Surgical Assistant. "
                f"Telemetry: {state_context['count']} tumors. "
                "Answer as a professional medical assistant. Brief."
            )
            full_prompt = f"{system_context}\n\nSurgeon asks: {query_text}"
            payload = {"contents": [{"parts": [{"text": full_prompt}]}]}
            
            for model in models_to_try:
                try:
                    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
                    resp = requests.post(url, json=payload, headers=gemini_headers(), timeout=5)
                    print(f"(!) DIAG: Gemini {model} Status: {resp.status_code}")
                    if resp.status_code == 200:
                        answer = extract_text(resp.json(), 'candidates', 0, 'content', 'parts', 0, 'text')
                        if answer:
                            return answer
                    else:
                         print(f"(!) DIAG: Gemini {model} Error: {resp.text}")
                except Exception as e:
                    print(f"(!) DIAG: Gemini {model} Exception: {e}")
                    continue 

        # 3. Fallback ONLY if API fails
        # Local responses as last resort
        local_responses = {}
        if "pain" in q: local_responses["backup"] = "Recommendation: Multimodal analgesia with Acetaminophen."
        if "nerve" in q: local_responses["backup"] = "Warning: Femoral Nerve in proximity. Caution."
        
        if "backup" in local_responses:
            return local_responses["backup"]

        return "Network unstable. Reconnecting."

# ================================
#   VOICE IO IMPL 
# ================================

class BioVoice:
    def __init__(self, chat_log_ref):
        self.queue = queue.Queue()
        self.worker = threading.Thread(target=self._speech_worker, daemon=True)
        self.worker.start()
        self.last_spoken_time = 0
        self.min_interval = 2.0
        self.chat_log = chat_log_ref # Reference to main app's chat log list
        
        # Identity State (Idle, Speaking, Listening)
        self.state = "IDLE" 
        
    def _speech_worker(self):
        while True:
            item = self.queue.get()
            text, force = "", False
            if isinstance(item, tuple):
                text, force = item
            else:
                text = item

            if text:
                self.state = "SPEAKING"
                try:
                    subprocess.run(["say", "-r", "205", text]) # Turbo Speech
                except Exception:
                    pass
                self.state = "IDLE"
            self.queue.task_done()
    
    def speak(self, text, force=False):
        now = time.time()
        # "Force" allows warnings to override the chatter delay
        if force or (now - self.last_spoken_time > self.min_interval):
            # Add to Visual Log
            timestamp = datetime.now().strftime("%H:%M:%S")
            self.chat_log.append(f"[{timestamp}] AI: {text}")
            if len(self.chat_log) > 12: self.chat_log.pop(0) # Keep last 12 lines
            
            # Speak Audio
            self.queue.put((text, force))
            self.last_spoken_time = now

# ================================
#   CORE SYSTEM
# ================================

class SurgicalAssistant:
    def __init__(self):
        self.chat_log = []
        self.voice = BioVoice(self.chat_log)
        self.logic = MedicalLogic()
        
        # Camera
        if sys.platform == "darwin":
            self.cap = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)
        else:
            self.cap = cv2.VideoCapture(0)
            
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_W)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_H)
        
        # API 
        self.api_url = f"https://detect.roboflow.com/{RF_MODEL_ID.split('/')[0]}/{RF_MODEL_ID.split('/')[1]}"
        self.api_params = {
            "api_key": RF_API_KEY,
            "confidence": 40,
            "overlap": 30
        }
        
        # Check for Gemini Key
        global GEMINI_API_KEY
        if not GEMINI_API_KEY:
            # Fallback prompt (should be covered by hardcoded key now)
            pass

        # State
        self.running = True
        self.ai_active = True # Default ON (User Request) 
        self.lock_counter = 0
        self.is_locked = False
        self.last_state = {'count': 0, 'conf': 0.0, 'locked': False}
        self.fps = 0
        self.frame_count = 0
        self.fps_start = time.time()
        
        # Metadata
        self.surgeon_name = "Guest Surgeon"

        # Stability Tracking
        self.centroid_history = []
        
        # UI State
        self.scan_y = 0
        self.scan_dir = 2 # Speed
        
        # New UI Polish
        self.ekg_pts = [0] * PANEL_W 
        self.logo_angle = 0

        # Safety/Danger State
        self.last_warning_time = 0
        self.warning_cooldown = 6.0 
        
        # Animation State
        self.anim_frame = 0
        
        # Async AI State
        self.latest_preds = []
        self.current_frame = None
        self.frame_lock = threading.Lock()
        
        # Async Voice State
        self.voice_result = None
        self.is_listening = False
        
        # Robotic State
        self.robot_pos = [CAMERA_W // 2, CAMERA_H // 2]
        self.robot_vel = [0, 0]
        
        # Endoscopic Features
        self.defog_active = False
        self.ruler_active = False
        self.ar_active = False
        self.vision_mode = "NORMAL" # NORMAL, THERMAL, XRAY
        self.is_locked = False
        
        # Animation State (Smooth Zoom)
        self.ar_zoom_target = 1.0
        self.ar_zoom_current = 1.0
        
        # Start AI Thread
        self.thread_running = True
        self.ai_thread = threading.Thread(target=self._ai_worker, daemon=True)
        self.ai_thread.start()

    def _voice_listener(self):
        """Runs in background to capture audio without freezing video"""
        self.is_listening = True
        self.voice.state = "LISTENING"
        print("(!) VOICE: Listening...")
        try:
            r = sr.Recognizer()
            r.energy_threshold = 1000 # More sensitive
            r.dynamic_energy_threshold = True
            
            with sr.Microphone() as source:
                # Listen (Blocking in this thread only)
                audio = r.listen(source, timeout=4, phrase_time_limit=5)
                print("(!) VOICE: Audio Captured. Transcribing...")
                
                # Transcribe
                q = r.recognize_google(audio)
                print(f"(!) VOICE: Heard '{q}'")
                self.voice_result = q
        except sr.UnknownValueError:
            print("(!) VOICE: Could not understand audio")
        except sr.RequestError as e:
            print(f"(!) VOICE: API Error: {e}")
        except Exception as e:
            print(f"(!) VOICE: Error: {e}")
        finally:
            self.is_listening = False
            # If no result found, reset state immediately
            if not self.voice_result:
                self.voice.state = "IDLE"

    def _ai_worker(self):
        """Background thread for Network AI Inference"""
        import time
        while self.thread_running:
            if self.current_frame is not None:
                # Grab latest frame safely
                # Grab latest frame safely
                with self.frame_lock:
                     # Resize for speed - CRITICAL FIX
                     # Use 0.5x scaling to preserve Aspect Ratio (1500x900 -> 750x450)
                     img_to_send = cv2.resize(self.current_frame, (0,0), fx=0.5, fy=0.5)
                
                try:
                    # 1. Encode
                    _, img_encoded = cv2.imencode('.jpg', img_to_send)
                    img_b64 = base64.b64encode(img_encoded).decode("utf-8")
                    
                    # 2. Request
                    resp = requests.post(
                        self.api_url, 
                        params=self.api_params, 
                        data=img_b64,
                        headers={"Content-Type": "application/x-www-form-urlencoded"},
                        timeout=5.0 # Maximum stability for demo
                    )
                    
                    # 3. Update State
                    if resp.status_code == 200:
                        raw_preds = resp.json().get("predictions", [])
                        
                        # Scale Back to Screen Coords
                        # We used 0.5x scaling, so we multiply by 2.0
                        scale_x = 2.0
                        scale_y = 2.0
                        
                        adjusted_preds = []
                        for p in raw_preds:
                            p['x'] *= scale_x
                            p['y'] *= scale_y
                            p['width'] *= scale_x
                            p['height'] *= scale_y
                            if 'points' in p:
                                for point in p['points']:
                                    point['x'] *= scale_x
                                    point['y'] *= scale_y
                            adjusted_preds.append(p)
                            
                        self.latest_preds = adjusted_preds
                    else:
                        print(f"(!) AI API FAIL: {resp.status_code} - {resp.text}")
                except Exception as e:
                    print(f"(!) AI API ERROR: {e}")
            
            # Rate limit AI to ~5 FPS to prevent network congestion
            time.sleep(0.2)

    def process_ai(self, frame):
        # Superseded by worker, but kept for legacy if needed
        # Just returns latest cached predictions now
        return self.latest_preds

    def draw_voice_orb(self, canvas, center_x, center_y):
        """Draws a pulsating assistant orb"""
        self.anim_frame += 1
        
        # Base Radius
        base_r = 40
        
        # Pulse Logic
        if self.voice.state == "SPEAKING":
            # Fast, high amplitude pulse
            pulse = math.sin(self.anim_frame * 0.3) * 10
            color = COLOR_ACCENT # Cyan when speaking
            glow_r = int(base_r + 15 + pulse)
            # Draw Glow
            cv2.circle(canvas, (center_x, center_y), glow_r, color, -1)
            # Draw Core
            cv2.circle(canvas, (center_x, center_y), base_r - 5, (20,20,20), -1)
            # Label
            state_txt = self.voice.state
            (tw, th), _ = cv2.getTextSize(state_txt, FONT, 0.5, 1)
            cv2.putText(canvas, state_txt, (center_x - tw//2, center_y + 5), FONT, 0.5, color, 1)
        elif self.voice.state == "LISTENING":
            self.draw_listening_orb(canvas, center_x, center_y)
        else:
            # Slow breathe
            pulse = math.sin(self.anim_frame * 0.05) * 4
            color = (100, 100, 100) # Grey when idle
            glow_r = int(base_r + pulse)
            # Draw Glow
            cv2.circle(canvas, (center_x, center_y), glow_r, color, -1)
            # Draw Core
            cv2.circle(canvas, (center_x, center_y), base_r - 5, (20,20,20), -1)
            # Label
            state_txt = self.voice.state
            (tw, th), _ = cv2.getTextSize(state_txt, FONT, 0.5, 1)
            cv2.putText(canvas, state_txt, (center_x - tw//2, center_y + 5), FONT, 0.5, color, 1)

    def draw_holographic_fx(self, frame):
        """Draws Iron-Man style holographic grid and scan line"""
        h, w, _ = frame.shape
        
        # 1. Active Scan Line (Moving Up/Down)
        self.scan_y += self.scan_dir
        if self.scan_y > h: self.scan_dir = -2
        if self.scan_y < 0: self.scan_dir = 2
        
        # Draw Beam
        cv2.line(frame, (0, self.scan_y), (w, self.scan_y), (0, 255, 0), 2)
        # Draw Beam Glow (Faint rectangle)
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, self.scan_y - 20), (w, self.scan_y + 20), (0, 255, 0), -1)
        cv2.addWeighted(overlay, 0.1, frame, 0.9, 0, frame)
        
        # 2. Tactical Grid
        grid_space = 100
        for x in range(0, w, grid_space):
            cv2.line(frame, (x, 0), (x, h), (0, 50, 0), 1)
        for y in range(0, h, grid_space):
            cv2.line(frame, (0, y), (w, y), (0, 50, 0), 1)
            
        # 3. Corner Brackets (HUD Frame)
        c_len = 50
        c_col = (0, 255, 255) # Yellow corners
        # Top Left
        cv2.line(frame, (20, 20), (20 + c_len, 20), c_col, 3)
        cv2.line(frame, (20, 20), (20, 20 + c_len), c_col, 3)
        # Top Right
        cv2.line(frame, (w-20, 20), (w-20-c_len, 20), c_col, 3)
        cv2.line(frame, (w-20, 20), (w-20, 20 + c_len), c_col, 3)
        # Bottom Left
        cv2.line(frame, (20, h-20), (20 + c_len, h-20), c_col, 3)
        cv2.line(frame, (20, h-20), (20, h-20-c_len), c_col, 3)
        # Bottom Right
        cv2.line(frame, (w-20, h-20), (w-20-c_len, h-20), c_col, 3)
        cv2.line(frame, (w-20, h-20), (w-20, h-20-c_len), c_col, 3)

    def draw_listening_orb(self, canvas, cx, cy):
        """
        Draws a colorful, rotating 'Sci-Fi' orb for the listening state.
        """
        import math
        t = self.anim_frame * 0.2  # Time factor
        
        # 1. Pulsing Core (Red/White)
        pulse = 50 + int(5 * math.sin(t * 2))
        color_core = (0, 0, 255) if self.voice.state == "LISTENING" else (200, 200, 200)
        cv2.circle(canvas, (cx, cy), pulse, color_core, 2)
        
        # 2. Rotating Outer Ring (Cyan) - 'Wheeling'
        radius_outer = 65
        angle_start = int(t * 50) % 360
        cv2.ellipse(canvas, (cx, cy), (radius_outer, radius_outer), 0, angle_start, angle_start + 60, (255, 255, 0), 3)
        cv2.ellipse(canvas, (cx, cy), (radius_outer, radius_outer), 0, angle_start + 120, angle_start + 180, (255, 255, 0), 3)
        cv2.ellipse(canvas, (cx, cy), (radius_outer, radius_outer), 0, angle_start + 240, angle_start + 300, (255, 255, 0), 3)

        # 3. Counter-Rotating Inner Ring (Magenta)
        radius_inner = 55
        angle_start_inner = int(-t * 80) % 360
        cv2.ellipse(canvas, (cx, cy), (radius_inner, radius_inner), 0, angle_start_inner, angle_start_inner + 90, (255, 0, 255), 2)
        cv2.ellipse(canvas, (cx, cy), (radius_inner, radius_inner), 0, angle_start_inner + 180, angle_start_inner + 270, (255, 0, 255), 2)

        # 4. Status Text
        status_text = self.voice.state
        text_size = cv2.getTextSize(status_text, FONT, 0.6, 1)[0]
        cv2.putText(canvas, status_text, (cx - text_size[0]//2, cy + 90), FONT, 0.6, (255, 255, 255), 1)

    def draw_hud_overlay(self, frame):
        h, w, _ = frame.shape
        cx, cy = w // 2, h // 2
        
        # HUD Rings
        cv2.circle(frame, (cx, cy), 40, (100, 100, 100), 1)
        cv2.circle(frame, (cx, cy), 150, (50, 50, 50), 1)
        
        # Crosshair
        color = COLOR_SUCCESS if self.is_locked else COLOR_PRIMARY
        gap = 20
        length = 40
        cv2.line(frame, (cx - gap - length, cy), (cx - gap, cy), color, 2)
        cv2.line(frame, (cx + gap, cy), (cx + gap + length, cy), color, 2)
        cv2.line(frame, (cx, cy - gap - length), (cx, cy - gap), color, 2)
        cv2.line(frame, (cx, cy + gap), (cx, cy + gap + length), color, 2)

    def draw_panel(self, canvas):
        """Draws the High-Tech Mission Control side panel"""
        # 1. Background (Card Style)
        cv2.rectangle(canvas, (CAMERA_W, 0), (WINDOW_W, WINDOW_H), (15, 15, 15), -1)
        # Left Border (Neon)
        cv2.line(canvas, (CAMERA_W, 0), (CAMERA_W, WINDOW_H), COLOR_ACCENT, 2)
        
        # 2. LOGO AREA (Rotating Hexagon)
        orb_y = 120
        orb_x = CAMERA_W + (PANEL_W // 2)
        
        # Hexagon Animation
        import math
        self.logo_angle = (self.logo_angle + 2) % 360
        hex_r = 75
        hex_pts = []
        for i in range(6):
            deg = self.logo_angle + (i * 60)
            rad = math.radians(deg)
            pt_x = int(orb_x + hex_r * math.cos(rad))
            pt_y = int(orb_y + hex_r * math.sin(rad))
            hex_pts.append([pt_x, pt_y])
        pts_np = np.array(hex_pts, np.int32)
        cv2.polylines(canvas, [pts_np], True, (50, 50, 50), 2)
        
        # Inner Triangle (Counter-rotate)
        tri_pts = []
        for i in range(3):
            deg = -self.logo_angle + (i * 120)
            rad = math.radians(deg)
            pt_x = int(orb_x + (hex_r-10) * math.cos(rad))
            pt_y = int(orb_y + (hex_r-10) * math.sin(rad))
            tri_pts.append([pt_x, pt_y])
        tri_np = np.array(tri_pts, np.int32)
        cv2.polylines(canvas, [tri_np], True, COLOR_PANEL, 1)

        # Draw Orb in Center
        self.draw_voice_orb(canvas, orb_x, orb_y)
        
        # Title "Badge"
        cv2.rectangle(canvas, (orb_x - 80, 20), (orb_x + 80, 50), COLOR_ACCENT, -1)
        cv2.putText(canvas, "MOONSHOT AI", (orb_x - 65, 42), FONT, 0.6, (0,0,0), 2)

        # 3. METRICS BLOCK
        y = 230
        
        # Status Box
        status_color = COLOR_SUCCESS if self.is_locked else COLOR_PRIMARY
        status_txt = " STATUS: LOCKED " if self.is_locked else " STATUS: SCAN "
        # Tech Brackets
        cv2.putText(canvas, "[", (CAMERA_W + 30, y), FONT, 1.0, status_color, 2)
        cv2.putText(canvas, status_txt, (CAMERA_W + 50, y), FONT, 0.8, (255, 255, 255), 2)
        cv2.putText(canvas, "]", (WINDOW_W - 50, y), FONT, 1.0, status_color, 2)
        
        y += 40
        # New: Vision Mode Display
        cv2.putText(canvas, f"MODE: {self.vision_mode}", (CAMERA_W + 20, y), FONT, 0.7, COLOR_ACCENT, 2)
        
        y += 50
        # Segmented Confidence Bar
        conf_val = int(self.last_state['conf'] * 10) # 0-10 scale
        cv2.putText(canvas, "CONFIDENCE:", (CAMERA_W + 20, y), FONT, 0.5, (150,150,150), 1)
        y += 15
        
        block_w = 20
        gap = 5
        start_x = CAMERA_W + 20
        for i in range(10):
            bx = start_x + i * (block_w + gap)
            col = (40, 40, 40)
            if i < conf_val:
                col = status_color if i > 5 else COLOR_ACCENT
            cv2.rectangle(canvas, (bx, y), (bx + block_w, y + 15), col, -1)
            
        # Targets Count
        y += 45
        cv2.putText(canvas, f"TARGETS: {self.last_state['count']}", (CAMERA_W + 20, y), FONT, 0.8, COLOR_TEXT, 1)

        # 4. CHAT LOG
        y += 30
        cv2.line(canvas, (CAMERA_W + 20, y), (WINDOW_W - 20, y), (50,50,50), 1)
        y += 20
        
        for msg in self.chat_log[-8:]: 
            clean_msg = msg
            if len(clean_msg) > 35: clean_msg = clean_msg[:32] + "..."
            color = COLOR_TEXT
            if "AI:" in clean_msg: color = COLOR_ACCENT
            if "Dr" in clean_msg or "DOCTOR" in clean_msg: color = COLOR_PRIMARY
            
            cv2.putText(canvas, clean_msg, (CAMERA_W + 20, y), FONT, 0.45, color, 1)
            y += 25
            
        # 5. EKG VISUALIZATION (Bottom)
        ekg_base_y = WINDOW_H - 40
        
        # Shift EKG points
        import random
        new_val = 0
        if random.random() > 0.9: 
            new_val = random.randint(-30, 30) # Pulse
        elif random.random() > 0.6:
            new_val = random.randint(-5, 5)   # Noise
            
        self.ekg_pts.pop(0)
        self.ekg_pts.append(new_val)
        
        # Draw Polyline
        pts = []
        for i, val in enumerate(self.ekg_pts):
            # Skip every 2nd point for speed? No, draw all.
            # Scale x to fit panel
            px = CAMERA_W + i
            py = ekg_base_y + val
            pts.append([px, py])
            
        cv2.polylines(canvas, [np.array(pts, np.int32)], False, (0, 100, 0), 1)
        cv2.putText(canvas, "VITALS MONITOR", (CAMERA_W + 10, WINDOW_H - 10), FONT, 0.4, (0, 150, 0), 1)

    def apply_clahe(self, frame):
        """Applies Contrast Limited Adaptive Histogram Equalization (Anti-Fog)"""
        try:
            lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
            clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
            cl = clahe.apply(l)
            limg = cv2.merge((cl, a, b))
            final = cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)
            return final
        except:
            return frame

    def draw_ruler(self, frame):
        """Draws a calibrated surgical ruler (10mm scale)"""
        cx = CAMERA_W // 2
        y_pos = CAMERA_H - 40
        
        # Scale: Arbitrary assumption 100px = 10mm for demo
        px_10mm = 100 
        
        # Color: Medical White
        c_white = (255, 255, 255)
        
        # Main Line
        start_x = cx - (px_10mm // 2)
        end_x = cx + (px_10mm // 2)
        cv2.line(frame, (start_x, y_pos), (end_x, y_pos), c_white, 2)
        
        # Ticks
        cv2.line(frame, (start_x, y_pos-5), (start_x, y_pos+5), c_white, 2)
        cv2.line(frame, (end_x, y_pos-5), (end_x, y_pos+5), c_white, 2)
        cv2.line(frame, (cx, y_pos-3), (cx, y_pos+3), c_white, 1) # Mid point
        
        # Label
        cv2.putText(frame, "10 mm", (cx - 20, y_pos - 10), FONT, 0.5, c_white, 1)

    def draw_ar_overlay(self, frame):
        """Draws 'Heads-Up AR' overlay with Dynamic Floating Animation"""
        # Fix: Use actual frame dimensions, not assumed constant
        fh, fw = frame.shape[:2]
        
        # Interpolation Logic (Smooth Zoom Transition)
        # t goes from 0.0 (Normal) to 1.0 (Full Zoom)
        t = (self.ar_zoom_current - 1.0) / 2.0 
        t = max(0, min(1, t))
        
        # Define Keyframes
        # State A: Corner HUD
        # Position relative to actual frame width
        start_x, start_y = fw - 220, 20
        start_w, start_h = 200, 150
        
        # State B: Center Focus (Theater Mode)
        end_w, end_h = 500, 375
        end_x = (fw // 2) - (end_w // 2)
        end_y = (fh // 2) - (end_h // 2)
        
        # Lerp
        x = int(start_x + (end_x - start_x) * t)
        y = int(start_y + (end_y - start_y) * t)
        w = int(start_w + (end_w - start_w) * t)
        h = int(start_h + (end_h - start_h) * t)
        
        # 1. Background Platform
        overlay = frame.copy()
        cv2.rectangle(overlay, (x, y), (x+w, y+h), (10, 10, 30), -1) 
        alpha = 0.85
        cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
        
        # 2. Border & Grid
        c_cyan = (255, 255, 0) # Cyan (BGR)
        cv2.rectangle(frame, (x, y), (x+w, y+h), c_cyan, 2 if t > 0.5 else 1)
        
        # Dynamic Grid Steps
        step = int(20 + 20 * t) 
        for i in range(x, x+w, step):
            cv2.line(frame, (i, y), (i, y+h), (50, 50, 50), 1)
        for i in range(y, y+h, step):
            cv2.line(frame, (x, i), (x+w, i), (50, 50, 50), 1)

        # 3. Medical Data Header
        font_s = 0.4 + (0.3 * t) # Scale Text
        cv2.putText(frame, "AXIAL MRI SEQUENCE", (x+10, y+20+int(10*t)), FONT, font_s, c_cyan, 1)
        cv2.putText(frame, "PATIENT: J. DOE", (x+10, y+35+int(15*t)), FONT, font_s*0.9, (200, 200, 200), 1)
        cv2.putText(frame, "DEPTH: 14.5mm", (x+w-int(90+50*t), y+h-10), FONT, font_s, (0, 0, 255), 1)
        
        # 4. The Scan (Brain Slice) - Sized to Box
        cx, cy = x + w//2, y + h//2
        scale_x = w / 200.0
        scale_y = h / 150.0
        s = min(scale_x, scale_y) # Uniform scale factor
        
        # Skull
        cv2.ellipse(frame, (cx, cy), (int(60*s), int(50*s)), 0, 0, 360, (220, 220, 220), int(2*s))
        # Brain Tissue (Grey fill)
        cv2.ellipse(frame, (cx, cy), (int(55*s), int(45*s)), 0, 0, 360, (50, 50, 50), -1)
        # Ventricles
        cv2.ellipse(frame, (cx-int(10*s), cy-int(5*s)), (int(10*s), int(20*s)), -20, 0, 360, (10, 10, 10), -1)
        cv2.ellipse(frame, (cx+int(10*s), cy-int(5*s)), (int(10*s), int(20*s)), 20, 0, 360, (10, 10, 10), -1)
        
        # 5. Tumor Target
        r_val = int(127 + 127 * abs(math.sin(time.time() * 5)))
        cv2.circle(frame, (cx + int(25*s), cy - int(10*s)), int(6*s), (0, 0, r_val), -1)
        cv2.circle(frame, (cx + int(25*s), cy - int(10*s)), int(8*s), (0, 0, 255), 1)
        
        if t > 0.8:
            cv2.putText(frame, "HIGH RESOLUTION MODE", (cx-60, cy+int(60*s)), FONT, 0.5, (0, 255, 0), 1)

    def draw_robot_effector(self, frame):
        """Draws the Robotic End-Effector (Virtual Surgeon)"""
        rx, ry = int(self.robot_pos[0]), int(self.robot_pos[1])
        c_orange = (0, 165, 255)
        
        # Crosshair center
        cv2.line(frame, (rx-10, ry), (rx+10, ry), c_orange, 2)
        cv2.line(frame, (rx, ry-10), (rx, ry+10), c_orange, 2)
        
        # Outer Brackets
        br = 30
        # Top Left
        cv2.line(frame, (rx-br, ry-br), (rx-br+10, ry-br), c_orange, 2)
        cv2.line(frame, (rx-br, ry-br), (rx-br, ry-br+10), c_orange, 2)
        # Top Right
        cv2.line(frame, (rx+br, ry-br), (rx+br-10, ry-br), c_orange, 2)
        cv2.line(frame, (rx+br, ry-br), (rx+br, ry-br+10), c_orange, 2)
        # Bottom Left
        cv2.line(frame, (rx-br, ry+br), (rx-br+10, ry+br), c_orange, 2)
        cv2.line(frame, (rx-br, ry+br), (rx-br, ry+br-10), c_orange, 2)
        # Bottom Right
        cv2.line(frame, (rx+br, ry+br), (rx+br-10, ry+br), c_orange, 2)
        cv2.line(frame, (rx+br, ry+br), (rx+br, ry+br-10), c_orange, 2)
        
        cv2.putText(frame, "ROBOT EFFECTOR", (rx-50, ry+br+15), FONT, 0.4, c_orange, 1)

    def draw_holographic_fx(self, frame):
        """Draws Iron-Man style holographic grid and scan line"""
        h, w, _ = frame.shape
        
        # 1. Active Scan Line (Moving Up/Down)
        self.scan_y += self.scan_dir
        if self.scan_y > h: self.scan_dir = -2
        if self.scan_y < 0: self.scan_dir = 2
        
        # Disabled as per user request
        # cv2.line(frame, (0, self.scan_y), (w, self.scan_y), (0, 255, 0), 2)
        # 
        # overlay = frame.copy()
        # cv2.rectangle(overlay, (0, self.scan_y - 20), (w, self.scan_y + 20), (0, 255, 0), -1)
        # cv2.addWeighted(overlay, 0.1, frame, 0.9, 0, frame)
        
        # 2. Tactical Grid
        grid_space = 100
        for x in range(0, w, grid_space):
            cv2.line(frame, (x, 0), (x, h), (0, 50, 0), 1)
        for y in range(0, h, grid_space):
            cv2.line(frame, (0, y), (w, y), (0, 50, 0), 1)
            
        # 3. Corner Brackets (HUD Frame)
        c_len = 50
        c_col = (0, 255, 255) # Yellow corners
        # Top Left
        cv2.line(frame, (20, 20), (20 + c_len, 20), c_col, 3)
        cv2.line(frame, (20, 20), (20, 20 + c_len), c_col, 3)
        # Top Right
        cv2.line(frame, (w-20, 20), (w-20-c_len, 20), c_col, 3)
        cv2.line(frame, (w-20, 20), (w-20, 20 + c_len), c_col, 3)
        # Bottom Left
        cv2.line(frame, (20, h-20), (20 + c_len, h-20), c_col, 3)
        cv2.line(frame, (20, h-20), (20, h-20-c_len), c_col, 3)
        # Bottom Right
        cv2.line(frame, (w-20, h-20), (w-20-c_len, h-20), c_col, 3)
        cv2.line(frame, (w-20, h-20), (w-20, h-20-c_len), c_col, 3)

    def draw_hud_overlay(self, frame):
        h, w, _ = frame.shape
        cx, cy = w // 2, h // 2
        
        # 1. HOLOGRAPHIC FX
        try:
             self.draw_holographic_fx(frame)
        except:
             pass

        # HUD Rings
        cv2.circle(frame, (cx, cy), 40, (100, 100, 100), 1)
        cv2.circle(frame, (cx, cy), 150, (50, 50, 50), 1)
        
        # Crosshair
        color = COLOR_SUCCESS if self.is_locked else COLOR_PRIMARY
        gap = 20
        length = 40
        cv2.line(frame, (cx - gap - length, cy), (cx - gap, cy), color, 2)
        cv2.line(frame, (cx + gap, cy), (cx + gap + length, cy), color, 2)
        cv2.line(frame, (cx, cy - gap - length), (cx, cy - gap), color, 2)
        cv2.line(frame, (cx, cy + gap), (cx, cy + gap + length), color, 2)

    def generate_professional_report(self, filename):
        """
        Generates a high-quality medical report using Gemini to summarize the session,
        infer prescriptions, and catalog medications.
        """
        print("\n" + "="*50)
        print("📝  GENERATING PROFESSIONAL SURGICAL REPORT...")
        print("="*50)
        
        # 1. Formatting Data
        transcript = "\n".join(self.chat_log)
        stats = f"Lesions: {self.last_state.get('count', 0)} | Stability: {self.lock_counter}"
        
        report_content = ""
        
        # 2. Try Generating AI Report
        if GEMINI_API_KEY:
             try:
                system_prompt = (
                    "You are an AI Medical Scribe. convert the following surgical transcript into a "
                    "FORMAL OPERATIVE REPORT. \n"
                    "Structure:\n"
                    "1. PATIENT ID: (Generate a random ID)\n"
                    f"2. SURGEON: {self.surgeon_name}\n"
                    "3. PROCEDURE: Tumor Resection (Assisted)\n"
                    "4. MEDICATIONS ADMINISTERED: (Extract from text)\n"
                    "5. OPERATIVE NOTES: (Summary of events)\n"
                    "6. POST-OP PRESCRIPTIONS: (Write only 'To be determined by the attending physician')\n"
                    "7. TRANSCRIPT LOG: (Attach full log)\n\n"
                    "Context: " + stats
                )
                
                url = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODELS[0].strip()}:generateContent"
                payload = {"contents": [{"parts": [{"text": system_prompt + "\n\nTRANSCRIPT:\n" + transcript}]}]}
                
                print("... Synthesizing Clinical Data  ...")
                resp = requests.post(url, json=payload, headers=gemini_headers(), timeout=8)
                
                if resp.status_code == 200:
                    report_content = extract_text(resp.json(), 'candidates', 0, 'content', 'parts', 0, 'text') or ""
                    if report_content:
                        print("✅  Report Generated Successfully.")
                else:
                     print(f"⚠️ AI Generation Failed ({resp.status_code}). Using Fallback Template.")
             except Exception as e:
                 print(f"⚠️ Report Gen Error: {e}")

        # 3. Fallback (If AI fails)
        if not report_content:
             report_content = f"""# MOONSHOT SURGICAL: OPERATIVE REPORT
**Date:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
**Surgeon:** {self.surgeon_name}
**Procedure:** Tumor Detection & Resection

## 1. MEDICATIONS & FLUIDS
*(Manual Entry Required - AI Offline)*

## 2. POST-OP PRESCRIPTION PLAN
*(Demo placeholder: to be determined by the attending physician)*

## 3. OPERATIVE LOG
{transcript}

## 4. METRICS
- Lesions Tracked: {self.last_state.get('count', 0)}
- Stability Score: {self.lock_counter}
"""

        # 4. Save to Disk (prototype output: not for clinical use)
        report_content = "> **DEMO PROTOTYPE: NOT FOR CLINICAL USE**\n\n" + report_content
        with open(filename, "w") as f:
            f.write(report_content)
        
        return report_content

    def upload_to_hospital_cloud(self):
        """Simulates secure upload to Hospital Management System"""
        import time
        import sys
        print("\n" + "-"*50)
        print("☁️  CONNECTING TO HOSPITAL MANAGEMENT SYSTEM (HMS)...")
        time.sleep(1.0)
        print(">>  Encrypting Patient Data [AES-256]...")
        time.sleep(0.8)
        print(f">>  Uploading Report ({os.path.getsize(self.report_filename)} bytes)...")
        time.sleep(1.2)
        print("✅  UPLOAD COMPLETE. Case ID: #MS-{:04d}".format(random.randint(1000,9999)))
        print("-"*50 + "\n")

    def run(self):
        print("SYSTEM STARTING...")
        self.voice.speak(f"Hello, Doctor. I am Jarvis, your Surgical Assistant.")
        
        while self.running:
            ret, frame = self.cap.read()
            if not ret: break
            
            # Animation Tick (Smooth Zoom)
            # Ease-out interpolation
            diff = self.ar_zoom_target - self.ar_zoom_current
            if abs(diff) > 0.01:
                self.ar_zoom_current += diff * 0.1
            else:
                self.ar_zoom_current = self.ar_zoom_target
            
            # --- ENDOSCOPIC PRE-PROCESSING ---
            if self.defog_active:
                frame = self.apply_clahe(frame)
            
            # Create Main Canvas
            canvas = np.zeros((WINDOW_H, WINDOW_W, 3), dtype=np.uint8)
            
            # Process AI (Async)
            if self.ai_active:
                with self.frame_lock:
                    self.current_frame = frame.copy()
            
            preds = self.latest_preds # Instant read
            
            # Draw AI Detections on Camera Frame
            if preds:
                print(f"Loop PRED Count: {len(preds)}")
                self._handle_detections(frame, preds)
            else:
                 # Reset lock if empty
                 if self.is_locked:
                    self.lock_counter -= 1
                    if self.lock_counter <= 0:
                        self.is_locked = False
                        self.centroid_history = [] # Reset history
                        self.voice.speak("Target lost.")

            # 3. Endoscopic Tools
            if self.ruler_active:
                self.draw_ruler(frame)
            if self.ar_active:
                self.draw_ar_overlay(frame)
                
            # Draw HUD Overlay on Camera Frame
            self.draw_hud_overlay(frame)
            
            # Copy Camera Frame to Canvas (Left Side)
            frame_resized = cv2.resize(frame, (CAMERA_W, CAMERA_H))
            canvas[0:CAMERA_H, 0:CAMERA_W] = frame_resized
            
            # Draw Side Panel (Right Side)
            self.draw_panel(canvas)
            
            cv2.imshow("Moonshot Mission Control", canvas)
            
            # Controls (Case-Insensitive)
            key = cv2.waitKey(1) & 0xFF
            
            if key in [ord('q'), ord('Q')]:
                self.running = False
            elif key in [ord('w'), ord('W')]:
                self.defog_active = not self.defog_active
                status = "ENABLED" if self.defog_active else "DISABLED"
                self.voice.speak(f"Anti-fog {status}")
            elif key in [ord('a'), ord('A')]:
                self.ar_active = not self.ar_active
                status = "SHOWN" if self.ar_active else "HIDDEN"
                self.voice.speak(f"MRI Scans {status}")
            elif key in [ord('s'), ord('S')]:
                if not self.is_listening:
                    # Trigger Async Listener
                    threading.Thread(target=self._voice_listener, daemon=True).start()
            
            # --- MANUAL ROBOT CONTROLS (Low Latency Offline) ---
            elif key in [ord('i'), ord('I')]: # Up
                self.robot_vel = [0, -4] 
            elif key in [ord('k'), ord('K')]: # Down
                self.robot_vel = [0, 4]
            elif key in [ord('j'), ord('J')]: # Left
                self.robot_vel = [-4, 0]
            elif key in [ord('l'), ord('L')]: # Right
                self.robot_vel = [4, 0]
            elif key == 32: # SPACE (Stop)
                self.robot_vel = [0, 0]
            elif key in [ord('c'), ord('C')]: # Center Robot
                self.robot_pos = [CAMERA_W // 2, CAMERA_H // 2]
                self.robot_vel = [0, 0]
            elif key in [ord('z'), ord('Z')]: # Zoom / Center AR
                # Toggle Zoom (1.0 <-> 3.0)
                target = 3.0 if self.ar_zoom_target == 1.0 else 1.0
                self.ar_zoom_target = target
                msg = "Zooming In" if target > 1 else "Zooming Out"
                self.voice.speak(msg)
            elif key in [ord('v'), ord('V')]: # Vision Mode
                modes = ["NORMAL", "THERMAL", "XRAY"]
                curr_idx = modes.index(self.vision_mode)
                next_idx = (curr_idx + 1) % len(modes)
                self.vision_mode = modes[next_idx]
                self.voice.speak(f"Visual Mode: {self.vision_mode}")
            
            # Check for Async Voice Results
            if self.voice_result:
                q = self.voice_result.lower()
                self.voice_result = None # Clear immediately
                
                timestamp = datetime.now().strftime("%H:%M:%S")
                print(f"\nHeard: {q}")
                
                command_handled = False
                
                # ROBOTIC CONTROL LOGIC
                if "move" in q:
                    if "left" in q:
                        self.robot_vel = [-2, 0]
                    elif "right" in q:
                        self.robot_vel = [2, 0]
                    elif "up" in q:
                        self.robot_vel = [0, -2]
                    elif "down" in q:
                        self.robot_vel = [0, 2]
                    command_handled = True
                elif "stop" in q or "hold" in q:
                    self.robot_vel = [0, 0]
                    command_handled = True
                
                # ENDOSCOPIC CONTROLS
                # 1. Global Clear
                if "clear" in q or "hide" in q or "remove" in q or "close" in q:
                    if "screen" in q or "all" in q:
                         self.ar_active = False
                         self.ruler_active = False
                         self.defog_active = False
                         self.voice.speak("Screen Cleared")
                    elif "scan" in q or "ar" in q:
                         self.ar_active = False
                         self.voice.speak("Hiding Scans")
                    elif "ruler" in q:
                         self.ruler_active = False
                         self.voice.speak("Hiding Ruler")
                    elif "defog" in q:
                         self.defog_active = False
                         self.voice.speak("Anti-Fog Disabled")
                    command_handled = True
                    
                # 2. Activation commands (Explicit)
                elif "show" in q or "activate" in q or "scan" in q or "ruler" in q or "defog" in q:
                    if "scan" in q or "ar" in q:
                        self.ar_active = True
                        self.voice.speak("Showing Scans")
                        command_handled = True
                    if "ruler" in q or "measure" in q:
                        self.ruler_active = True
                        self.voice.speak("Ruler Active")
                        command_handled = True
                    if "defog" in q:
                        self.defog_active = True
                        self.voice.speak("Anti-Fog Enabled")
                        command_handled = True

                # 3. Zoom Controls
                if "zoom" in q:
                    if "in" in q:
                        self.ar_zoom_target = min(self.ar_zoom_target + 1.0, 3.0) 
                        self.voice.speak("Zooming In")
                    elif "out" in q:
                        self.ar_zoom_target = max(self.ar_zoom_target - 1.0, 1.0)
                        self.voice.speak("Zooming Out")
                    command_handled = True
                
                 # 1. Check for Name Introduction
                if "i am dr" in q or "this is dr" in q:
                    try:
                        import re
                        clean_q = re.sub(r'[^\w\s]', '', q)
                        parts = re.split(r'dr\.? ', clean_q, flags=re.IGNORECASE)
                        if len(parts) > 1:
                            name_part = parts[-1].strip().split()[0]
                            self.surgeon_name = f"Dr. {name_part.capitalize()}"
                            self.chat_log.append(f"[{timestamp}] SYSTEM: Surgeon identified as {self.surgeon_name}")
                            self.voice.speak(f"Welcome, {self.surgeon_name}.")
                            command_handled = True
                    except:
                        pass

                # Log to chat
                self.chat_log.append(f"[{timestamp}] {self.surgeon_name.upper()}: {q}")
                
                # Process Intelligence (ONLY IF NOT A SYSTEM COMMAND)
                if not command_handled:
                    ans = self.logic.answer_query(q, self.last_state)
                    self.voice.speak(ans, force=True)
                
                # Reset state
                self.voice.state = "IDLE"

            # Tick Animation
            self.anim_frame += 1
            
            # Draw Robot Effectors
            # Update Position
            self.robot_pos[0] += self.robot_vel[0]
            self.robot_pos[1] += self.robot_vel[1]
            # Bounds Check
            self.robot_pos[0] = max(50, min(CAMERA_W-50, self.robot_pos[0]))
            self.robot_pos[1] = max(50, min(CAMERA_H-50, self.robot_pos[1]))
            # Draw
            self.draw_robot_effector(frame)

    def _apply_vision_fx(self, frame):
        """Applies Shark Tank Visual Modes (SHARP 3D)"""
        if self.vision_mode == "THERMAL":
            # Sharp Relief 3D (Topography)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            
            # Sobel Gradients (No Blur = Sharp)
            sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
            sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
            
            # Light Source (Top-Left diagonal)
            lighting = cv2.addWeighted(sobelx, 0.5, sobely, 0.5, 0)
            
            # Combine Original + Lighting for Height Map
            relief = cv2.addWeighted(gray.astype(float), 1.0, lighting, 0.5, 0)
            relief = np.clip(relief, 0, 255).astype(np.uint8)
            
            # Inferno (Medical Heatmap)
            heatmap = cv2.applyColorMap(relief, cv2.COLORMAP_INFERNO)
            frame[:] = heatmap 
            
        elif self.vision_mode == "XRAY":
            # Deep Tissue Density (Volumetric)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            inv = cv2.bitwise_not(gray)
            
            # Gamma Correction via LUT (Power 1.5 -> Thicker/Denser Bones)
            if not hasattr(self, '_gamma_lut'):
                self._gamma_lut = np.array([((i / 255.0) ** 1.5) * 255 
                                          for i in np.arange(0, 256)]).astype("uint8")
            
            dense = cv2.LUT(inv, self._gamma_lut)
            
            # Subtle Edge Pop (20%)
            edges = cv2.Canny(dense, 50, 150)
            dense = cv2.addWeighted(dense, 1.0, edges, 0.2, 0)
            
            # Bone Map
            xray = cv2.applyColorMap(dense, cv2.COLORMAP_BONE)
            frame[:] = xray

    def _handle_detections(self, frame, preds):
        # 1. Apply Vision FX First
        self._apply_vision_fx(frame)
        
        # print(f"DEBUG PREDS: {preds}") # Debugging
        targets = [d for d in preds if d['class'].lower() == TRACK_CLASS.lower()]
        if not targets: 
            # Fallback check
            if len(preds) > 0:
                 print(f"(!) IGNORING: {[p['class'] for p in preds]}")
            return

        # Sort by confidence (Track the best one)
        targets.sort(key=lambda x: x['confidence'], reverse=True)
        primary_target = targets[0]

        conf_sum = 0
        all_pts = []
        
        # Batch Rendering Optimization (Create Overlay ONCE)
        overlay = None 
        if self.vision_mode == "NORMAL" and targets:
            overlay = frame.copy()

        for i, t in enumerate(targets):
            conf_sum += t['confidence']
            if 'points' in t:
                pts_np = np.array([[int(p['x']), int(p['y'])] for p in t['points']])
                
                # --- VISUALS OMITTED IN FX MODES ---
                if self.vision_mode == "NORMAL":
                    cv2.polylines(frame, [pts_np], True, COLOR_ACCENT, 2)
                    
                    # Highlight if Locked
                    if self.is_locked and t == primary_target:
                         cv2.polylines(frame, [pts_np], True, COLOR_SUCCESS, 3)

                    if overlay is not None:
                        cv2.fillPoly(overlay, [pts_np], COLOR_ACCENT)
                
                # Draw Label at Centroid (Normal Mode Only)
                M = cv2.moments(pts_np)
                if M["m00"] != 0:
                    cx = int(M["m10"] / M["m00"])
                    cy = int(M["m01"] / M["m00"])
                    
                    if self.vision_mode == "NORMAL":
                        # Confidence Threshold Label
                        label = f"CONF: {int(t['confidence']*100)}%" 
                        (lw, lh), _ = cv2.getTextSize(label, FONT, 0.6, 1) # Smaller font for data
                        
                        rx_label, ry_label = cx - lw//2, cy - lh//2
                        # Background (Gold/Amber)
                        cv2.rectangle(frame, (rx_label-5, ry_label-15), (rx_label+lw+5, ry_label+5), COLOR_PRIMARY, -1)
                        # Text (Black)
                        cv2.putText(frame, label, (rx_label, ry_label), FONT, 0.8, (0,0,0), 2)

                    # --- VISUAL SERVOING (AUTO-PILOT) ---
                    # ONLY TRACK PRIMARY TARGET
                    if t == primary_target:
                        rx, ry = self.robot_pos
                        dx = cx - rx
                        dy = cy - ry
                        dist_px = math.sqrt(dx*dx + dy*dy)
                        
                        # --- SMART VECTOR HUD (IRON MAN) ---
                        if dist_px > 20:
                            # Draw Vector Line (Only Normal)
                            if self.vision_mode == "NORMAL":
                                cv2.line(frame, (int(rx), int(ry)), (int(cx), int(cy)), COLOR_CYAN, 1, cv2.LINE_AA)
                                # Draw Distance Counter
                                mid_x = int((rx + cx) / 2)
                                mid_y = int((ry + cy) / 2)
                                cv2.putText(frame, f"{int(dist_px)}mm", (mid_x, mid_y), FONT, 0.5, COLOR_CYAN, 1, cv2.LINE_AA)
                        
                        # Proportional Control (Kp = 0.15 -> Faster)
                        if abs(dx) > 10 or abs(dy) > 10: # Deadband
                            self.robot_vel[0] = dx * 0.15 
                            self.robot_vel[1] = dy * 0.15
                            
                            # Max Speed Clamp (Increased to 25 for Dynamic Feel)
                            self.robot_vel[0] = max(-25, min(25, self.robot_vel[0]))
                            self.robot_vel[1] = max(-25, min(25, self.robot_vel[1]))
                            
                            self.is_locked = False
                        else:
                            # Success: Locked!
                            self.robot_vel = [0, 0]
                            self.is_locked = True
                            
                            if self.vision_mode == "NORMAL":
                                cv2.circle(frame, (int(rx), int(ry)), 60, COLOR_SUCCESS, 2)
                                cv2.putText(frame, "TARGET LOCKED", (int(rx)-50, int(ry)+80), FONT, 0.5, COLOR_SUCCESS, 1)

                    # Proximity Warning logic
                    # if dist < 60: 
                    #     cv2.line(frame, (screen_cx, screen_cy), (nerve_x, nerve_y), COLOR_ALERT, 2)
                    #     curr_time = time.time()
                    #     if curr_time - self.last_warning_time > self.warning_cooldown:
                    #         self.voice.speak("Caution. Approaching critical nerve structure.", force=True)
        
        # Apply Batch Overlay Blend (O(1) Operation)
        if overlay is not None:
             cv2.addWeighted(overlay, 0.3, frame, 0.7, 0, frame)
                    #         self.last_warning_time = curr_time
                
        avg_conf = conf_sum / len(targets)
        count = len(targets)
        
        # Stability Check
        is_stable = False
        if all_pts:
            # Avg centroid of all targets
            mean_cx = np.mean([p[0] for p in all_pts])
            mean_cy = np.mean([p[1] for p in all_pts])
            
            self.centroid_history.append((mean_cx, mean_cy))
            if len(self.centroid_history) > 10:
                self.centroid_history.pop(0)
            
            if len(self.centroid_history) >= 5:
                # Calculate variance
                var_x = np.std([p[0] for p in self.centroid_history])
                var_y = np.std([p[1] for p in self.centroid_history])
                if var_x < STABILITY_PIXELS and var_y < STABILITY_PIXELS:
                    is_stable = True

        # Lock Logic
        if avg_conf > CONFIDENCE_THRESH and is_stable:
            self.lock_counter += 1
            if self.lock_counter >= LOCK_FRAMES and not self.is_locked:
                self.is_locked = True
                self.voice.speak("Target Lock Confirmed.")
                self.voice.speak(self.logic.get_assessment(avg_conf, count))
        else:
            # Decay lock if unstable or low confidence
            self.lock_counter = max(0, self.lock_counter - 1)
            
        self.last_state = {'count': count, 'conf': avg_conf, 'locked': self.is_locked}

if __name__ == "__main__":
    app = SurgicalAssistant()
    
    try:
        app.run()
    except KeyboardInterrupt:
        print("\n(!) Emergency Stop Triggered")
    finally:
        # Clean Shutdown
        if app.cap.isOpened():
            app.cap.release()
        cv2.destroyAllWindows()
        
        # GENERATE REPORT
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        app.report_filename = f"surgery_report_{timestamp}.md"
        
        # app.generate_professional_report(app.report_filename)
        # app.upload_to_hospital_cloud()
        
        # print(f"Session ended. Local copy saved to {app.report_filename}")
