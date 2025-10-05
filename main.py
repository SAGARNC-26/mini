import cv2
import os
import time
from face_recognition import FaceRecognizer

def main():
    # Initialize the face recognizer
    recognizer = FaceRecognizer()
    
    # Initialize video capture
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Error: Could not open camera.")
        return
    
    print("Face Recognition System Started!")
    print("Press 'q' to quit")
    print("Press 'a' to add a new face")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame")
            break
        
        # Detect faces in the frame
        faces = recognizer.detect_faces(frame)
        
        for (x, y, w, h) in faces:
            # Extract the face ROI
            face_roi = frame[y:y+h, x:x+w]
            
            # Recognize the face
            is_recognized, name = recognizer.recognize_face(face_roi)
            
            # Draw rectangle and label
            if is_recognized:
                color = (0, 255, 0)  # Green for recognized
                label = f"Access Granted: {name}"
            else:
                color = (0, 0, 255)  # Red for unknown
                label = "Access Denied"
                # Save unknown face
                recognizer.save_unknown_face(face_roi)
            
            # Draw rectangle around the face
            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
            
            # Add label
            cv2.putText(frame, label, (x, y-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
        
        # Display the resulting frame
        cv2.imshow('Face Recognition', frame)
        
        # Check for key presses
        key = cv2.waitKey(1) & 0xFF
        
        # Quit if 'q' is pressed
        if key == ord('q'):
            break
            
        # Add new face if 'a' is pressed
        elif key == ord('a') and len(faces) == 1:
            # Get the first (and hopefully only) face
            x, y, w, h = faces[0]
            face_roi = frame[y:y+h, x:x+w]
            
            # Ask for the person's name
            name = input("Enter the person's name: ").strip()
            if name:
                saved_path = recognizer.add_known_face(face_roi, name)
                print(f"Face saved as {saved_path}")
    
    # Clean up
    cap.release()
    cv2.destroyAllWindows()
    print("Face Recognition System Stopped")

if __name__ == "__main__":
    main()
