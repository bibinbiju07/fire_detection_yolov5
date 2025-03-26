from flask import Flask, render_template, Response, request
import torch
import cv2
import numpy as np
from PIL import Image
import pygame
import threading
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart

app = Flask(__name__)

# Load YOLOv5 model
model = torch.hub.load('ultralytics/yolov5', 'custom', path='runs/train/exp2/weights/best.pt', force_reload=True)
model.eval()

# Initialize pygame for alarm sound
pygame.mixer.init()
alarm_sound = "fire_alarm.mp3"  # Replace with actual alarm sound file path
alarm_active = False
fire_detected_once = False
video_streaming = False

# Email Configuration
EMAIL_ADDRESS = "fire.detector.danger@gmail.com"  # Replace with your email
EMAIL_PASSWORD = "pjyqehmgmdbviose"  # Replace with your email password
TO_EMAIL = "bibinbiju0247@gmail.com"  # Replace with recipient email
SMTP_SERVER = "smtp.gmail.com"
SMTP_PORT = 587

def send_email():
    try:
        msg = MIMEMultipart()
        msg['From'] = EMAIL_ADDRESS
        msg['To'] = TO_EMAIL
        msg['Subject'] = "🔥 Fire Detected! 🔥"
        body = "Alert! Fire has been detected. Please take immediate action."
        msg.attach(MIMEText(body, 'plain'))
        
        server = smtplib.SMTP(SMTP_SERVER, SMTP_PORT)
        server.starttls()
        server.login(EMAIL_ADDRESS, EMAIL_PASSWORD)
        server.sendmail(EMAIL_ADDRESS, TO_EMAIL, msg.as_string())
        server.quit()
        print("Email notification sent!")
    except Exception as e:
        print("Failed to send email:", e)

def play_alarm():
    global alarm_active, fire_detected_once
    if not pygame.mixer.music.get_busy():
        pygame.mixer.music.load(alarm_sound)
        pygame.mixer.music.play(-1)
        alarm_active = True
        fire_detected_once = True
        threading.Thread(target=send_email).start()  # Run send_email in a separate thread

def stop_alarm():
    global alarm_active, fire_detected_once
    pygame.mixer.music.stop()
    alarm_active = False
    fire_detected_once = False

def generate_frames():
    global alarm_active, fire_detected_once
    cap = cv2.VideoCapture(0)
    while True:
        success, frame = cap.read()
        if not success:
            continue

        image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        results = model(image)
        df = results.pandas().xyxy[0]
        fire_detected = False

        for _, row in df.iterrows():
            confidence = row['confidence']
            class_name = row['name'].lower()
            if confidence > 0.5 and class_name == 'fire':
                fire_detected = True
                x1, y1, x2, y2 = int(row['xmin']), int(row['ymin']), int(row['xmax']), int(row['ymax'])
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                cv2.putText(frame, f"{class_name} {confidence:.2f}", (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

        if fire_detected and not fire_detected_once:
            play_alarm()

        ret, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()
        yield (b'--frame\r\n' b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
    cap.release()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/stop_alarm', methods=['POST'])
def stop_alarm_route():
    stop_alarm()
    return "Alarm stopped"

if __name__ == '__main__':
    app.run(debug=True)
