import time
import cv2
import numpy as np
from PySide6.QtCore import QThread, Signal

class CameraManager(QThread):
    frame_ready = Signal(np.ndarray)
    status_message = Signal(str)

    def __init__(self, camera_index: int = 0):
        super().__init__()
        self.camera_index = camera_index
        self.running = False
        self.cap = None

    def run(self):
        """Thread capture loop."""
        self.cap = cv2.VideoCapture(self.camera_index)
        if not self.cap.isOpened():
            self.status_message.emit(f"Error: Could not open camera {self.camera_index}")
            return

        # Try to set resolution (optional but good practice)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        
        self.status_message.emit("Camera started successfully")
        self.running = True

        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                self.status_message.emit("Error: Failed to grab frame from camera")
                time.sleep(0.1)
                continue
            
            # Flip horizontally to match correct orientation
            frame = cv2.flip(frame, 1)
            
            # Emit raw frame (BGR numpy array)
            self.frame_ready.emit(frame)
            
            # Target ~30 FPS (approx 33ms interval)
            time.sleep(0.033)

        self.cap.release()
        self.cap = None
        self.status_message.emit("Camera stopped")

    def stop(self):
        """Stop the camera capture thread."""
        self.running = False
        self.wait()
