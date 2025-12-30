import cv2
import pyglet.media
from cvzone.FaceMeshModule import FaceMeshDetector
import csv
from datetime import datetime

cap = cv2.VideoCapture(0)
cap.set(3, 1280)
cap.set(4, 720)

detector = FaceMeshDetector(maxFaces=1)

breakcount_s, breakcount_y = 0, 0
counter_s, counter_y = 0, 0
state_s, state_y = False, False

# Load alarm sound
try:
    sound = pyglet.media.load("alarm.wav", streaming=False)
except Exception:
    sound = None

def alert(img):
    cv2.rectangle(img, (700, 20), (1250, 80), (0, 0, 255), cv2.FILLED)
    cv2.putText(img, "DROWSINESS ALERT!!!", (710, 60),
                cv2.FONT_HERSHEY_PLAIN, 3, (255, 255, 255), 2)

def recordData(condition):
    now = datetime.now()
    dtString = now.strftime("%d-%m-%Y %H:%M:%S")
    with open("database.csv", "a", newline="") as file:
        writer = csv.writer(file)
        writer.writerow((dtString, condition))

while True:
    success, img = cap.read()
    if not success:
        break

    img = cv2.flip(img, 1)
    img, faces = detector.findFaceMesh(img, draw=False)

    if faces:
        face = faces[0]
        eyeLeft = [27, 23, 130, 243]
        eyeRight = [257, 253, 463, 359]
        mouth = [11, 16, 57, 287]
        faceId = eyeLeft + eyeRight + mouth

        # Calculate ratios
        l_ver, _ = detector.findDistance(face[eyeLeft[0]], face[eyeLeft[1]])
        l_hor, _ = detector.findDistance(face[eyeLeft[2]], face[eyeLeft[3]])
        r_ver, _ = detector.findDistance(face[eyeRight[0]], face[eyeRight[1]])
        r_hor, _ = detector.findDistance(face[eyeRight[2]], face[eyeRight[3]])
        m_ver, _ = detector.findDistance(face[mouth[0]], face[mouth[1]])
        m_hor, _ = detector.findDistance(face[mouth[2]], face[mouth[3]])

        eyeLeft_ratio = int((l_ver / l_hor) * 100)
        eyeRight_ratio = int((r_ver / r_hor) * 100)
        mouth_ratio = int((m_ver / m_hor) * 100)

        # Display data on screen
        cv2.rectangle(img, (30, 20), (400, 150), (0, 255, 255), cv2.FILLED)
        cv2.putText(img, f'Eye Left Ratio: {eyeLeft_ratio}', (50, 60),
                    cv2.FONT_HERSHEY_PLAIN, 2, (255, 0, 0), 2)
        cv2.putText(img, f'Eye Right Ratio: {eyeRight_ratio}', (50, 100),
                    cv2.FONT_HERSHEY_PLAIN, 2, (255, 0, 0), 2)
        cv2.putText(img, f'Mouth Ratio: {mouth_ratio}', (50, 140),
                    cv2.FONT_HERSHEY_PLAIN, 2, (255, 0, 0), 2)

        cv2.rectangle(img, (30, 200), (350, 300), (255, 0, 0), cv2.FILLED)
        cv2.putText(img, f'Sleep Count: {counter_s}', (40, 240),
                    cv2.FONT_HERSHEY_PLAIN, 2, (255, 255, 255), 2)
        cv2.putText(img, f'Yawn Count: {counter_y}', (40, 280),
                    cv2.FONT_HERSHEY_PLAIN, 2, (255, 255, 255), 2)

        # Sleep Detection
        if eyeLeft_ratio <= 50 and eyeRight_ratio <= 50:
            breakcount_s += 1
            if breakcount_s >= 30:
                alert(img)
                if not state_s:
                    counter_s += 1
                    if sound: sound.play()
                    recordData("Sleep")
                    state_s = True
        else:
            breakcount_s = 0
            state_s = False

        # Yawn Detection
        if mouth_ratio > 60:
            breakcount_y += 1
            if breakcount_y >= 30:
                alert(img)
                if not state_y:
                    counter_y += 1
                    if sound: sound.play()
                    recordData("Yawn")
                    state_y = True
        else:
            breakcount_y = 0
            state_y = False

        # Draw facial landmarks
        for id in faceId:
            cv2.circle(img, face[id], 5, (0, 0, 255), cv2.FILLED)

    cv2.imshow("Drowsiness Detection", img)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
