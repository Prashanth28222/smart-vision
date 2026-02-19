# 🔍 Smart Vision - AI-Powered Assistive Technology

> An innovative object detection system designed to help visually impaired individuals navigate their environment with confidence using real-time AI, audio feedback, and advanced computer vision.

![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)
![Flask](https://img.shields.io/badge/Flask-3.0-green.svg)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-red.svg)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)

---

## 🌟 Features

### Core Capabilities
- **📏 Distance Estimation** - Calculates object distance in feet/meters
- **🧭 Directional Guidance** - Tells user if object is left, center, or right
- **⚠️ Obstacle Warning System** - Urgent audio alerts for hazards
- **🎨 Color Detection** - Identifies object colors for better context
- **📖 Text Reading (OCR)** - Reads signs, labels, and documents aloud
- **🗣️ Scene Description** - Describes all visible objects in environment
- **🔊 Priority-Based Announcements** - Focuses on important objects

### Smart Detection
- Real-time object detection using **YOLOv8**
- Detects **80+ object classes** (people, furniture, vehicles, etc.)
- Color-coded visual feedback:
  - 🔴 **Red boxes** - Hazards/obstacles
  - 🟢 **Green boxes** - Objects in detection range
  - 🟡 **Yellow boxes** - Objects out of range

---

## 🎯 Use Cases

### For Visually Impaired Users
- Navigate indoor/outdoor environments safely
- Identify objects and their locations
- Read printed text without assistance
- Avoid obstacles and hazards
- Understand surroundings through audio descriptions

### Accessibility Features
- Hands-free operation with voice commands
- Keyboard shortcuts for quick access
- Clear, natural text-to-speech feedback
- Customizable audio settings

---

## 🖼️ Screenshots

![Smart Vision Interface](https://via.placeholder.com/800x400?text=Smart+Vision+Interface)

*Main interface showing real-time object detection with distance and direction information*

---

## 🚀 Quick Start

### Prerequisites
- Python 3.10 or 3.11 (recommended)
- Webcam/Camera
- Windows 10/11 (Mac/Linux compatible with minor changes)

### Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/Prashanth28222/smart-vision.git
   cd smart-vision
   ```

2. **Create virtual environment**
   ```bash
   python -m venv venv
   
   # Windows
   venv\Scripts\activate
   
   # Mac/Linux
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Install Tesseract OCR** (for text reading)
   
   **Windows:**
   - Download: [Tesseract OCR](https://github.com/UB-Mannheim/tesseract/wiki)
   - Install to: `C:\Program Files\Tesseract-OCR\`
   - Update path in `backend/app.py` line 14 if needed
   
   **Mac:**
   ```bash
   brew install tesseract
   ```
   
   **Linux:**
   ```bash
   sudo apt-get install tesseract-ocr
   ```

5. **Run the application**
   ```bash
   python backend/app.py
   ```

6. **Open in browser**
   ```
   http://localhost:5000
   ```

---

## ��� Project Structure

```
smart-vision/
├── backend/
│   ├── app.py                 # Main Flask application
│   └── yolov8n.pt            # YOLO model (auto-downloads)
│
├── frontend/
│   ├── index.html            # Web interface
│   └── style.css             # Styling
│
├── requirements.txt          # Python dependencies
├── .gitignore               # Git ignore rules
└── README.md                # This file
```

---

## 🎮 Usage Guide

### Web Interface Controls

**Basic Controls:**
- 🔊 **Toggle Audio** - Enable/disable voice announcements
- 🔄 **Refresh Stream** - Restart video feed

**Smart Features:**
- 🗣️ **Describe Scene** - Get full description of all visible objects
- 📖 **Read Text** - Activate OCR to read visible text
- 🎤 **Voice Command** - Use voice to control the app (Python 3.11 only)

### Keyboard Shortcuts

| Shortcut | Action |
|----------|--------|
| `Ctrl + D` | Describe Scene |
| `Ctrl + R` | Read Text |
| `Ctrl + V` | Voice Command |
| `Ctrl + M` | Mute/Unmute Audio |

### Voice Commands (Python 3.11 only)

Say these commands when voice mode is active:
- *"What do you see?"* - Full scene description
- *"Read text"* - Activate text reading
- *"What's in front?"* - Describe center object
- *"Stop talking"* - Mute audio
- *"Start talking"* - Unmute audio
- *"Help"* - List available commands

---

## 🛠️ Technical Details

### Technologies Used

**Backend:**
- **Flask** - Web framework
- **YOLOv8** (Ultralytics) - Object detection
- **OpenCV** - Computer vision
- **Tesseract OCR** - Text recognition
- **pyttsx3** - Text-to-speech

**Frontend:**
- **HTML5/CSS3** - Interface
- **JavaScript** - Interactive controls
- **MJPEG Streaming** - Real-time video

### Detection Algorithm

1. **Frame Capture** - Grabs frame from camera
2. **YOLO Inference** - Detects objects with bounding boxes
3. **Distance Calculation** - Estimates distance using box width
4. **Direction Analysis** - Determines object position (left/center/right)
5. **Color Extraction** - Analyzes dominant color in bounding box
6. **Priority Filtering** - Ranks objects by importance
7. **Audio Announcement** - Speaks relevant information

---

## ⚙️ Configuration

### Adjust Detection Settings

Edit `backend/app.py`:

```python
# Detection range (bounding box width in pixels)
MIN_WIDTH = 80          # Minimum object size
MAX_WIDTH = 600         # Maximum object size

# Confidence threshold
MIN_CONF = 0.45         # Minimum confidence (0-1)

# Audio cooldown (seconds between announcements)
COOLDOWN = 3
```

### Customize Priority Objects

```python
PRIORITY_OBJECTS = {
    "high": ["person", "door", "stairs", "chair", "car"],
    "medium": ["cup", "bottle", "phone", "book"],
    "low": ["plant", "vase", "picture"]
}
```

### Hazard Detection

```python
HAZARDS = ["stairs", "chair", "person", "bicycle", "car"]
```

---

## 🐛 Troubleshooting

### Camera Not Working
```python
# In backend/app.py, line 65, try:
camera = cv2.VideoCapture(1)  # Change 0 to 1
```

### Black Screen
- Close other apps using camera (Zoom, Teams, etc.)
- Check camera permissions in Windows Settings
- Try different browser (Chrome/Edge/Firefox)

### No Audio
- Check Windows Speech settings
- Verify speakers are connected
- Test with: Settings → Accessibility → Narrator

### Text Reading Not Working
- Verify Tesseract is installed
- Check path in `app.py` line 14
- Ensure text is clear and well-lit

### Voice Commands Disabled
- Requires Python 3.11 or lower
- PyAudio installation needed
- Use button controls instead

---

## 📊 Performance

- **Detection Speed:** 15-30 FPS (depending on hardware)
- **Objects Supported:** 80+ classes
- **Accuracy:** 85%+ (YOLO v8n)
- **Latency:** <100ms for audio feedback

---

## 🔮 Future Enhancements

### Planned Features
- [ ] Mobile app (Android/iOS)
- [ ] Offline mode with TensorFlow Lite
- [ ] GPS integration for outdoor navigation
- [ ] Currency recognition
- [ ] Medicine identifier
- [ ] Face recognition for familiar people
- [ ] Barcode/QR code scanner
- [ ] Multi-language support
- [ ] Haptic feedback (vibration)
- [ ] Raspberry Pi portable version

### Advanced Features
- [ ] 3D depth sensing (with depth cameras)
- [ ] Indoor navigation mapping
- [ ] Cloud-based custom object training
- [ ] Smart shopping assistant
- [ ] Integration with smart glasses

---

## 🤝 Contributing

Contributions are welcome! Here's how you can help:

1. **Fork the repository**
2. **Create a feature branch**
   ```bash
   git checkout -b feature/amazing-feature
   ```
3. **Commit your changes**
   ```bash
   git commit -m "Add amazing feature"
   ```
4. **Push to branch**
   ```bash
   git push origin feature/amazing-feature
   ```
5. **Open a Pull Request**

### Areas for Contribution
- Mobile app development
- Additional language support
- Hardware integration (Arduino, Raspberry Pi)
- Custom object training
- UI/UX improvements
- Documentation
- Bug fixes

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 👨‍💻 Author

**Prashanth M**
- GitHub: [@Prashanth28222](https://github.com/Prashanth28222)
- Project: [Smart Vision](https://github.com/Prashanth28222/smart-vision)

---

## 🙏 Acknowledgments

- **YOLOv8** by Ultralytics for object detection
- **Tesseract OCR** for text recognition
- **OpenCV** community for computer vision tools
- **Flask** for the web framework
- Inspired by the need to make technology accessible to all

---

## 📞 Support

If you find this project helpful, please ⭐ star the repository!

For issues and questions:
- Open an [Issue](https://github.com/Prashanth28222/smart-vision/issues)
- Read the [Documentation](https://github.com/Prashanth28222/smart-vision/wiki)

---

## 🌍 Impact

This project aims to improve the quality of life for visually impaired individuals by providing:
- **Independence** - Navigate without assistance
- **Safety** - Avoid obstacles and hazards
- **Accessibility** - Access printed information
- **Confidence** - Understand surroundings better

**Together, we can make technology accessible to everyone!** 🌟

---

Made with ❤️ for a more accessible world