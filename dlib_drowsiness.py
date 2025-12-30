import cv2
import dlib
from scipy.spatial import distance
import time

# Load the pre-trained face detector and shape predictor for landmark detection
detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor('shape_predictor_68_face_landmarks.dat')  # Download from: http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2

# Define the eye aspect ratio (EAR) threshold for drowsiness detection
EAR_THRESHOLD = 0.25
EAR_CONSEC_FRAMES = 48  # Consecutive frames with EAR below threshold to trigger drowsiness warning

# Function to calculate the Eye Aspect Ratio (EAR)
def eye_aspect_ratio(eye):
    # Compute the Euclidean distances between the vertical and horizontal eye landmarks
    A = distance.euclidean(eye[1], eye[5])
    B = distance.euclidean(eye[2], eye[4])
    C = distance.euclidean(eye[0], eye[3])
    
    # Compute the Eye Aspect Ratio
    ear = (A + B) / (2.0 * C)
    return ear

# Initialize variables
frame_count = 0
drowsy = False
alarm_on = False

# Start video capture (webcam)
cap = cv2.VideoCapture(0)

while True:
    # Read a frame from the webcam
    ret, frame = cap.read()
    if not ret:
        break
    
    # Convert frame to grayscale for face detection
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    # Detect faces in the frame
    faces = detector(gray)
    
    for face in faces:
        # Get facial landmarks
        landmarks = predictor(gray, face)
        
        # Get the coordinates for the left and right eyes
        left_eye = [(landmarks.part(i).x, landmarks.part(i).y) for i in range(36, 42)]
        right_eye = [(landmarks.part(i).x, landmarks.part(i).y) for i in range(42, 48)]
        
        # Compute the eye aspect ratio (EAR) for both eyes
        left_ear = eye_aspect_ratio(left_eye)
        right_ear = eye_aspect_ratio(right_eye)
        
        # Average EAR for both eyes
        ear = (left_ear + right_ear) / 2.0
        
        # Check if EAR is below the threshold
        if ear < EAR_THRESHOLD:
            frame_count += 1
            if frame_count >= EAR_CONSEC_FRAMES:
                # Trigger the alarm if the person is drowsy
                if not alarm_on:
                    alarm_on = True
                    print("Drowsiness detected! Please stay awake.")
                    # Add any alarm sound or system alert here
        else:
            frame_count = 0
            alarm_on = False
        
        # Print drowsiness status
        if frame_count >= EAR_CONSEC_FRAMES:
            print("Drowsiness detected!")
        else:
            print("Status: Awake")
        
        # Draw the eye landmarks on the frame
        for (x, y) in left_eye + right_eye:
            cv2.circle(frame, (x, y), 1, (0, 255, 0), -1)
        
    # Display the frame
    cv2.imshow("Drowsiness Detection", frame)

    # Exit the loop if 'q' is pressed
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release the webcam and close the OpenCV window
cap.release()
cv2.destroyAllWindows()
