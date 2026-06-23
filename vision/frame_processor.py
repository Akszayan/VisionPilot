import cv2
import numpy as np
from PIL import Image
from PySide6.QtGui import QImage, QPixmap

def bgr_to_qimage(frame: np.ndarray) -> QImage:
    """Converts an OpenCV BGR numpy array to a PySide6 QImage."""
    if frame is None:
        return QImage()
    
    # Convert BGR to RGB
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    height, width, channels = rgb_frame.shape
    bytes_per_line = channels * width
    
    q_img = QImage(
        rgb_frame.data,
        width,
        height,
        bytes_per_line,
        QImage.Format_RGB888
    )
    
    # We copy the image data so it persists safely even if the numpy array changes
    return q_img.copy()

def bgr_to_qpixmap(frame: np.ndarray) -> QPixmap:
    """Converts an OpenCV BGR numpy array to a PySide6 QPixmap."""
    q_img = bgr_to_qimage(frame)
    if q_img.isNull():
        return QPixmap()
    return QPixmap.fromImage(q_img)

def bgr_to_pil(frame: np.ndarray) -> Image.Image:
    """Converts an OpenCV BGR numpy array to a PIL Image."""
    if frame is None:
        return None
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb_frame)
