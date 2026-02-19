from flask import Flask, render_template, Response, jsonify, request
from flask_cors import CORS
import cv2
from ultralytics import YOLO
import time
import threading
import pyttsx3
import pytesseract
from PIL import Image
import numpy as np
# NEW (no error):
try:
    import speech_recognition as sr
    VOICE_AVAILABLE = True
except:
    VOICE_AVAILABLE = False
    print("⚠️ Voice commands disabled (requires Python 3.11 or lower)")

app = Flask(__name__, 
            template_folder='../frontend',
            static_folder='../frontend')
CORS(app)

# ---------------- TESSERACT PATH (UPDATE IF NEEDED) ----------------
pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'

# ---------------- CONFIGURATION ----------------
MIN_WIDTH = 80
MAX_WIDTH = 600
MIN_CONF = 0.45
COOLDOWN = 3

# Feature flags
audio_enabled = True
voice_control_active = False

# Detection storage
last_spoken_object = ""
last_spoken_time = 0
current_detection = {"object": None, "confidence": 0, "distance": "", "direction": "", "color": ""}
all_detections = []

# Priority system
PRIORITY_OBJECTS = {
    "high": ["person", "door", "stairs", "chair", "car", "bicycle", "bench", "stop sign"],
    "medium": ["cup", "bottle", "phone", "book", "laptop", "keyboard", "mouse", "bag"],
    "low": ["plant", "vase", "picture", "clock"]
}

HAZARDS = ["stairs", "chair", "person", "bicycle", "car", "bench", "fire hydrant"]

# ---------------- LOAD YOLO MODEL ----------------
print("Loading YOLO model...")
model = YOLO("yolov8n.pt")
print("✅ YOLO model loaded!")

# ---------------- CAMERA SETUP ----------------
print("Opening camera...")
camera = cv2.VideoCapture(0)
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
camera.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

if camera.isOpened():
    ret, test_frame = camera.read()
    if ret:
        print(f"✅ Camera working! Frame size: {test_frame.shape}")
    else:
        print("⚠️ Camera opened but can't read frames")
else:
    print("❌ Camera failed to open")

# ---------------- TEXT TO SPEECH ----------------
speech_lock = threading.Lock()

def speak(text, priority="normal"):
    global audio_enabled
    if not audio_enabled:
        return
    
    def _speak():
        with speech_lock:
            try:
                engine = pyttsx3.init('sapi5')
                if priority == "urgent":
                    engine.setProperty('rate', 200)  # Faster for warnings
                    engine.setProperty('volume', 1.0)
                else:
                    engine.setProperty('rate', 170)
                    engine.setProperty('volume', 0.9)
                engine.say(text)
                engine.runAndWait()
                engine.stop()
            except Exception as e:
                print(f"Speech error: {e}")
    
    t = threading.Thread(target=_speak)
    t.daemon = True
    t.start()

# ---------------- DISTANCE ESTIMATION ----------------
def estimate_distance(width, object_name):
    """Estimate distance based on bounding box width"""
    # Approximate known widths in cm
    KNOWN_WIDTHS = {
        "person": 45,
        "bottle": 8,
        "cup": 8,
        "phone": 7,
        "laptop": 35,
        "chair": 50,
        "car": 180,
        "default": 15
    }
    
    known_width = KNOWN_WIDTHS.get(object_name, KNOWN_WIDTHS["default"])
    FOCAL_LENGTH = 600  # Calibrated focal length
    
    if width == 0:
        return "unknown distance", 999
    
    distance_cm = (known_width * FOCAL_LENGTH) / width
    distance_feet = distance_cm / 30.48
    
    if distance_feet < 2:
        return "very close, less than 2 feet", distance_feet
    elif distance_feet < 4:
        return f"about {int(distance_feet)} feet away", distance_feet
    elif distance_feet < 7:
        return f"approximately {int(distance_feet)} feet away", distance_feet
    else:
        return "far, more than 7 feet", distance_feet

# ---------------- DIRECTION DETECTION ----------------
def get_direction(x_center, frame_width):
    """Determine if object is left, center, or right"""
    left_boundary = frame_width * 0.33
    right_boundary = frame_width * 0.67
    
    if x_center < left_boundary:
        return "on your left"
    elif x_center > right_boundary:
        return "on your right"
    else:
        return "in front of you"

# ---------------- COLOR DETECTION ----------------
def get_dominant_color(frame, x1, y1, x2, y2):
    """Detect dominant color in bounding box"""
    try:
        roi = frame[y1:y2, x1:x2]
        if roi.size == 0:
            return "unknown"
        
        avg_color = roi.mean(axis=0).mean(axis=0)
        b, g, r = avg_color
        
        # Color classification
        if r > 150 and g < 100 and b < 100:
            return "red"
        elif r < 100 and g > 150 and b < 100:
            return "green"
        elif r < 100 and g < 100 and b > 150:
            return "blue"
        elif r > 200 and g > 200 and b > 200:
            return "white"
        elif r < 50 and g < 50 and b < 50:
            return "black"
        elif r > 150 and g > 150 and b < 100:
            return "yellow"
        elif r > 150 and g < 100 and b > 150:
            return "pink"
        elif r < 100 and g > 100 and b > 100:
            return "cyan"
        else:
            return "colored"
    except:
        return "unknown"

# ---------------- PRIORITY SYSTEM ----------------
def get_priority(object_name):
    """Get object priority level"""
    for level, objects in PRIORITY_OBJECTS.items():
        if object_name in objects:
            return level
    return "low"

# ---------------- VIDEO GENERATION ----------------
def generate_frames():
    global last_spoken_object, last_spoken_time, current_detection, all_detections
    
    while True:
        success, frame = camera.read()
        
        if not success:
            print("❌ Failed to grab frame")
            time.sleep(0.1)
            continue
        
        results = model(frame, verbose=False)
        current_time = time.time()
        detected_object = None
        max_conf = 0
        best_detection = None
        all_detections = []
        
        for r in results:
            for box in r.boxes:
                cls = int(box.cls[0])
                name = model.names[cls]
                conf = float(box.conf[0])
                
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                width = x2 - x1
                height = y2 - y1
                x_center = (x1 + x2) / 2
                
                if conf > 0.35:  # Show all objects above 35% confidence
                    # Calculate distance and direction
                    distance_text, distance_feet = estimate_distance(width, name)
                    direction = get_direction(x_center, frame.shape[1])
                    color = get_dominant_color(frame, x1, y1, x2, y2)
                    
                    # Check if in range
                    in_range = MIN_WIDTH < width < MAX_WIDTH and conf > MIN_CONF
                    priority = get_priority(name)
                    
                    # Store all detections
                    all_detections.append({
                        "name": name,
                        "confidence": round(conf, 2),
                        "distance": distance_text,
                        "direction": direction,
                        "color": color,
                        "priority": priority
                    })
                    
                    # Color coding: Red=Hazard, Green=InRange, Yellow=OutOfRange
                    if name in HAZARDS and distance_feet < 4:
                        color_box = (0, 0, 255)  # Red for hazards
                        is_hazard = True
                    elif in_range:
                        color_box = (0, 255, 0)  # Green for in range
                        is_hazard = False
                    else:
                        color_box = (0, 255, 255)  # Yellow for out of range
                        is_hazard = False
                    
                    # Draw box
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color_box, 2)
                    
                    # Draw label with priority indicator
                    priority_symbol = "⚠️" if is_hazard else ("🔴" if priority == "high" else "")
                    label = f"{priority_symbol}{name} ({conf:.2f}) {distance_text}"
                    
                    # Background for text
                    (text_width, text_height), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                    cv2.rectangle(frame, (x1, y1 - text_height - 10), (x1 + text_width, y1), color_box, -1)
                    cv2.putText(frame, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
                    
                    # Track best detection (highest priority in range)
                    if in_range and priority in ["high", "medium"]:
                        if conf > max_conf:
                            detected_object = name
                            max_conf = conf
                            best_detection = {
                                "name": name,
                                "distance": distance_text,
                                "distance_feet": distance_feet,
                                "direction": direction,
                                "color": color,
                                "is_hazard": is_hazard,
                                "priority": priority
                            }
        
        # Update current detection
        if best_detection:
            current_detection = {
                "object": best_detection["name"],
                "confidence": round(max_conf, 2),
                "distance": best_detection["distance"],
                "direction": best_detection["direction"],
                "color": best_detection["color"]
            }
            
            # Speak important detections
            if audio_enabled and (current_time - last_spoken_time > COOLDOWN):
                # Check if it's a new object or position changed significantly
                if detected_object != last_spoken_object:
                    # Hazard warning (urgent)
                    if best_detection["is_hazard"]:
                        speak(f"Warning! {detected_object} ahead, {best_detection['distance']}", priority="urgent")
                    # High priority object
                    elif best_detection["priority"] == "high":
                        speak(f"{detected_object}, {best_detection['direction']}, {best_detection['distance']}")
                    # Medium priority with color
                    else:
                        speak(f"{best_detection['color']} {detected_object}, {best_detection['direction']}")
                    
                    last_spoken_object = detected_object
                    last_spoken_time = current_time
        else:
            current_detection = {"object": None, "confidence": 0, "distance": "", "direction": "", "color": ""}
        
        # Encode frame
        ret, buffer = cv2.imencode('.jpg', frame)
        frame_bytes = buffer.tobytes()
        
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

# ---------------- TEXT READING (OCR) ----------------
@app.route('/read_text', methods=['POST'])
def read_text():
    try:
        ret, frame = camera.read()
        if not ret:
            return jsonify({"success": False, "text": "Camera error"})
        
        # Convert to grayscale for better OCR
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Apply thresholding
        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # Convert to PIL Image
        pil_img = Image.fromarray(thresh)
        
        # Extract text
        text = pytesseract.image_to_string(pil_img, lang='eng')
        text = text.strip()
        
        if text:
            speak(f"The text reads: {text}")
            return jsonify({"success": True, "text": text})
        else:
            speak("No text detected in the image")
            return jsonify({"success": False, "text": "No text found"})
    
    except Exception as e:
        print(f"OCR Error: {e}")
        speak("Error reading text")
        return jsonify({"success": False, "text": f"Error: {str(e)}"})

# ---------------- SCENE DESCRIPTION ----------------
@app.route('/describe_scene', methods=['POST'])
def describe_scene():
    try:
        if len(all_detections) == 0:
            description = "No objects detected in the scene"
            speak(description)
            return jsonify({"description": description})
        
        # Group by priority
        high_priority = [d for d in all_detections if d["priority"] == "high"]
        medium_priority = [d for d in all_detections if d["priority"] == "medium"]
        
        # Build description
        parts = []
        
        if high_priority:
            items = ", ".join([d["name"] for d in high_priority[:3]])
            parts.append(f"Important objects: {items}")
        
        if medium_priority:
            items = ", ".join([d["name"] for d in medium_priority[:3]])
            parts.append(f"Other items: {items}")
        
        parts.append(f"Total {len(all_detections)} objects detected")
        
        description = ". ".join(parts)
        speak(description)
        
        return jsonify({"description": description, "details": all_detections})
    
    except Exception as e:
        print(f"Scene description error: {e}")
        return jsonify({"description": "Error describing scene"})

# ---------------- VOICE COMMANDS ----------------
@app.route('/voice_command', methods=['POST'])
def voice_command():
    @app.route('/voice_command', methods=['POST'])
def voice_command():
    # Add this check at the beginning
    if not VOICE_AVAILABLE:
        speak("Voice commands not available")
        return jsonify({"success": False, "error": "Voice recognition unavailable"})
    
    # ... rest of the function stays the same
    try:
        recognizer = sr.Recognizer()
        with sr.Microphone() as source:
            speak("Listening for command")
            recognizer.adjust_for_ambient_noise(source, duration=0.5)
            audio = recognizer.listen(source, timeout=5, phrase_time_limit=5)
        
        command = recognizer.recognize_google(audio).lower()
        print(f"Voice command: {command}")
        
        response = process_voice_command(command)
        return jsonify({"success": True, "command": command, "response": response})
    
    except sr.WaitTimeoutError:
        return jsonify({"success": False, "error": "No speech detected"})
    except sr.UnknownValueError:
        speak("Sorry, I didn't understand that")
        return jsonify({"success": False, "error": "Could not understand audio"})
    except Exception as e:
        print(f"Voice command error: {e}")
        return jsonify({"success": False, "error": str(e)})

def process_voice_command(command):
    """Process voice commands"""
    global audio_enabled
    
    if "what do you see" in command or "describe" in command:
        return describe_scene_sync()
    
    elif "read text" in command or "read this" in command:
        return read_text_sync()
    
    elif "what's in front" in command or "what is in front" in command:
        if current_detection["object"]:
            response = f"{current_detection['object']}, {current_detection['direction']}, {current_detection['distance']}"
            speak(response)
            return response
        else:
            speak("Nothing detected in front")
            return "Nothing detected"
    
    elif "stop talking" in command or "be quiet" in command or "mute" in command:
        audio_enabled = False
        return "Audio muted"
    
    elif "start talking" in command or "unmute" in command or "speak" in command:
        audio_enabled = True
        speak("Audio enabled")
        return "Audio enabled"
    
    elif "help" in command:
        help_text = "You can say: what do you see, read text, what's in front, stop talking, or start talking"
        speak(help_text)
        return help_text
    
    else:
        speak("Unknown command. Say help for options")
        return "Unknown command"

def describe_scene_sync():
    """Synchronous scene description for voice commands"""
    if len(all_detections) == 0:
        speak("No objects detected")
        return "No objects"
    
    items = ", ".join([d["name"] for d in all_detections[:5]])
    response = f"I see {len(all_detections)} objects: {items}"
    speak(response)
    return response

def read_text_sync():
    """Synchronous text reading for voice commands"""
    try:
        ret, frame = camera.read()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        text = pytesseract.image_to_string(gray).strip()
        
        if text:
            speak(f"Text reads: {text}")
            return text
        else:
            speak("No text found")
            return "No text"
    except Exception as e:
        speak("Error reading text")
        return "Error"

# ---------------- ROUTES ----------------
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/detection')
def detection():
    return jsonify(current_detection)

@app.route('/toggle_audio', methods=['POST'])
def toggle_audio():
    global audio_enabled
    audio_enabled = not audio_enabled
    print(f"🔊 Audio {'enabled' if audio_enabled else 'disabled'}")
    return jsonify({"audio_enabled": audio_enabled})

if __name__ == '__main__':
    print("\n" + "="*60)
    print("🚀 SMART VISION - Enhanced for Visually Impaired")
    print("="*60)
    print("✅ Distance Estimation")
    print("✅ Directional Guidance")
    print("✅ Obstacle Warnings")
    print("✅ Text Reading (OCR)")
    print("✅ Voice Commands")
    print("✅ Color Detection")
    print("✅ Scene Description")
    print("="*60)
    print("🌐 Open: http://localhost:5000")
    print("="*60 + "\n")
    app.run(debug=True, host='0.0.0.0', port=5000, threaded=True, use_reloader=False)