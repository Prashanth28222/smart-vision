import cv2
from ultralytics import YOLO
import pyttsx3
import threading
import time

# ---------------- TEXT TO SPEECH ----------------
def speak(text):
    engine = pyttsx3.init('sapi5')
    engine.setProperty('rate', 170)
    engine.say(text)
    engine.runAndWait()
    engine.stop()

# ---------------- LOAD YOLO MODEL ----------------
model = YOLO("yolov8n.pt")

# ---------------- CAMERA (FIXED BACKEND) ----------------
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not cap.isOpened():
    print("❌ Camera not detected. Try changing index to 1.")
    exit()

# ---------------- AUDIO CONTROL ----------------
last_spoken_object = ""
last_spoken_time = 0
cooldown = 3

# ---------------- DISTANCE CONTROL ----------------
MIN_WIDTH = 180
MAX_WIDTH = 500
MIN_CONF = 0.60

while True:
    ret, frame = cap.read()
    if not ret:
        print("❌ Failed to grab frame")
        break

    results = model(frame, verbose=False)

    current_time = time.time()
    detected_object = None

    for r in results:
        for box in r.boxes:
            cls = int(box.cls[0])
            name = model.names[cls]
            conf = float(box.conf[0])

            x1, y1, x2, y2 = map(int, box.xyxy[0])
            width = x2 - x1

            if MIN_WIDTH < width < MAX_WIDTH and conf > MIN_CONF:

                detected_object = name

                cv2.rectangle(frame, (x1, y1), (x2, y2),
                              (0, 255, 0), 2)

                cv2.putText(frame,
                            f"{name} ({conf:.2f})",
                            (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.8,
                            (0, 255, 0),
                            2)

    # ---------------- AUDIO CONTROL ----------------
    if detected_object:
        if (detected_object != last_spoken_object) and \
           (current_time - last_spoken_time > cooldown):

            t = threading.Thread(
                target=speak,
                args=(f"This is {detected_object}",)
            )
            t.daemon = True
            t.start()

            last_spoken_object = detected_object
            last_spoken_time = current_time

    cv2.imshow("Smart Vision – 5 Feet Only", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()