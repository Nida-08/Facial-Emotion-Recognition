
import cv2
import numpy as np
import os
import urllib.request

# Model settings
MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "emotion-ferplus-8.onnx")

MODEL_URL = (
    "https://huggingface.co/onnxmodelzoo/emotion-ferplus-8/"
    "resolve/main/emotion-ferplus-8.onnx"
)

# Download model automatically if missing
os.makedirs(MODEL_DIR, exist_ok=True)

if not os.path.exists(MODEL_PATH):
    print("Downloading emotion recognition model...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    print("Model downloaded successfully!")

# Load face detector and emotion model
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)
emotion_model = cv2.dnn.readNetFromONNX(MODEL_PATH)

EMOTIONS = ["Neutral", "Happy", "Surprised", "Sad", "Angry"]


def predict_emotion(face):
    face = cv2.resize(face, (64, 64))

    blob = cv2.dnn.blobFromImage(
        face, 1.0, (64, 64), (0, 0, 0),
        swapRB=False, crop=False
    )

    emotion_model.setInput(blob)
    predictions = emotion_model.forward().flatten()

    # Select the five required emotion categories
    scores = predictions[:5]

    # Calculate confidence percentages
    scores = scores - np.max(scores)
    probabilities = np.exp(scores) / np.sum(np.exp(scores))

    index = np.argmax(probabilities)
    return EMOTIONS[index], probabilities[index] * 100


# Start webcam
camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("Unable to access webcam.")
    exit()

print("Emotion Recognition Started. Press ESC to exit.")

while True:
    success, frame = camera.read()

    if not success:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(
        gray, scaleFactor=1.3, minNeighbors=5
    )

    for (x, y, w, h) in faces:
        face = gray[y:y+h, x:x+w]
        emotion, confidence = predict_emotion(face)

        label = f"{emotion}: {confidence:.2f}%"

        cv2.rectangle(
            frame, (x, y), (x+w, y+h), (0, 255, 0), 2
        )

        cv2.putText(
            frame, label, (x, y-10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8, (0, 255, 0), 2
        )

    cv2.imshow("Facial Emotion Recognition", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

camera.release()
cv2.destroyAllWindows()
