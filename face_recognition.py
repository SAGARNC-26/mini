import os
import cv2
import numpy as np
from deepface import DeepFace
from datetime import datetime

class FaceRecognizer:
    def __init__(self, known_faces_dir='known_faces', unknown_faces_dir='unknown_faces'):
        self.known_faces_dir = known_faces_dir
        self.unknown_faces_dir = unknown_faces_dir
        
        # Create directories if they don't exist
        os.makedirs(self.known_faces_dir, exist_ok=True)
        os.makedirs(self.unknown_faces_dir, exist_ok=True)
        
        # Initialize face detection model
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
    
    def detect_faces(self, frame):
        """Detect faces in a frame using Haar Cascade."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30)
        )
        return faces
    
    def recognize_face(self, face_img):
        """Recognize a single face using DeepFace."""
        try:
            # Check if there are any known faces to compare with
            if not os.listdir(self.known_faces_dir):
                return False, 0
                
            # Use DeepFace to verify against known faces
            result = DeepFace.find(
                img_path=face_img,
                db_path=self.known_faces_dir,
                enforce_detection=False,
                silent=True
            )
            
            # If we have matches and the distance is below threshold
            if isinstance(result, list) and len(result) > 0 and not result[0].empty:
                best_match = result[0].iloc[0]
                # Threshold for face recognition confidence (adjust as needed)
                if best_match['distance'] < 0.6:
                    return True, best_match['identity'].split('/')[-1].split('.')[0]
            
            return False, 0
            
        except Exception as e:
            print(f"Error in face recognition: {e}")
            return False, 0
    
    def save_unknown_face(self, face_img):
        """Save an unknown face with timestamp."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = os.path.join(self.unknown_faces_dir, f"unknown_{timestamp}.jpg")
        cv2.imwrite(filename, face_img)
        return filename
    
    def add_known_face(self, face_img, name):
        """Add a new face to the known faces directory."""
        # Clean the name to use as filename
        safe_name = "".join([c if c.isalnum() else "_" for c in name]).rstrip('_')
        filename = os.path.join(self.known_faces_dir, f"{safe_name}.jpg")
        cv2.imwrite(filename, face_img)
        return filename
