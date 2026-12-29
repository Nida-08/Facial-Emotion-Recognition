
# Facial Emotion Recognition System

## Project Overview
This project is a Python-based facial emotion recognition system that uses a webcam to detect faces and predict facial emotions using a pretrained deep learning model.

## Features
- Real-time face detection.
- Recognizes Happy, Sad, Angry, Surprised, and Neutral emotions.
- Displays emotion labels with confidence percentages.
- Uses a pretrained FER+ model.
- Shows bounding boxes around detected faces.

## Technologies Used
- Python
- OpenCV
- NumPy
- Haar Cascade
- FER+ Deep Learning Model

## Project Structure

Facial-Emotion-Recognition/
- main.py
- requirements.txt
- README.md
- .gitignore
- models/

## Installation

Install the required libraries:

    pip install -r requirements.txt

## How to Run

Run the application:

    python main.py

The pretrained emotion model downloads automatically when the application is started for the first time.

Allow webcam access to begin emotion recognition.

Press ESC to exit.

## How It Works
1. The webcam captures live video.
2. Haar Cascade detects faces.
3. The detected face is processed by the pretrained FER+ model.
4. The model predicts an emotion.
5. The predicted emotion and confidence percentage are displayed on the video.

## Note
A working webcam and internet connection are required for the first model download.

## Author
Nida Khan
