import cv2
import numpy as np
import dlib
from imutils import face_utils
import time
import pygame

# Initialize the camera
cap = cv2.VideoCapture(0)

# Initialize the face detector and landmark predictor
detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")

# Initialize pygame mixer for sound alerts
pygame.mixer.init()
beep_sound = pygame.mixer.Sound("alert-33762.wav")

# Status variables
sleep = 0
drowsy = 0
active = 0
status = ""
color = (0, 0, 0)

# Timer for drowsy/sleep states
drowsy_start_time = None
sleep_start_time = None
last_played_state = None  # Track the last state to control beeping

def compute(ptA, ptB):
    dist = np.linalg.norm(ptA - ptB)
    return dist

def blinked(a, b, c, d, e, f):
    up = compute(b, d) + compute(c, e)
    down = compute(a, f)
    ratio = up / (2.0 * down)
    
    # Checking if it is blinked
    if ratio > 0.25:
        return 2  # Eyes open
    elif 0.21 < ratio <= 0.25:
        return 1  # Partially open
    else:
        return 0  # Eyes closed

while True:
    _, frame = cap.read()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = detector(gray)
    face_frame = frame.copy()

    # Detect face in faces array
    for face in faces:
        x1, y1 = face.left(), face.top()
        x2, y2 = face.right(), face.bottom()
        cv2.rectangle(face_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

        landmarks = predictor(gray, face)
        landmarks = face_utils.shape_to_np(landmarks)

        # Eye blinking detection
        left_blink = blinked(landmarks[36], landmarks[37], landmarks[38], landmarks[41], landmarks[40], landmarks[39])
        right_blink = blinked(landmarks[42], landmarks[43], landmarks[44], landmarks[47], landmarks[46], landmarks[45])

        # Determine state based on eye blinking
        if left_blink == 0 or right_blink == 0:
            # If sleep state starts, note the time
            if sleep == 0:
                sleep_start_time = time.time()
            sleep += 1
            drowsy = 0
            active = 0
            if sleep > 6:
                status = "SLEEPING !!!"
                color = (255, 0, 0)
                # Check if sleep has been ongoing for 2 seconds
                if time.time() - sleep_start_time >= 1 and last_played_state != "sleep":
                    beep_sound.play()
                    last_played_state = "sleep"

        elif left_blink == 1 or right_blink == 1:
            # If drowsy state starts, note the time
            if drowsy == 0:
                drowsy_start_time = time.time()
            sleep = 0
            active = 0
            drowsy += 1
            if drowsy > 6:
                status = "Drowsy !"
                color = (0, 0, 255)
                # Check if drowsy has been ongoing for 2 seconds
                if time.time() - drowsy_start_time >= 1 and last_played_state != "drowsy":
                    beep_sound.play()
                    last_played_state = "drowsy"

        else:
            # Reset the counters and start times in active state
            drowsy = 0
            sleep = 0
            active += 1
            drowsy_start_time = None
            sleep_start_time = None
            if active > 6:
                status = "Active :)"
                color = (0, 255, 0)
                # Stop the beep when user becomes active
                beep_sound.stop()
                last_played_state = "active"

        # Display the status on the screen
        cv2.putText(frame, status, (100, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)

        # Draw landmarks
        for n in range(0, 68):
            (x, y) = landmarks[n]
            cv2.circle(face_frame, (x, y), 1, (255, 255, 255), -1)

    # Show the frames
    cv2.imshow("Frame", frame)
    cv2.imshow("Result of detector", face_frame)
    key = cv2.waitKey(1)
    if key == 27:  # Press Esc to exit
        break

# Release the resources
cap.release()
cv2.destroyAllWindows()

