import numpy as np
from PySide6.QtWidgets import QWidget, QVBoxLayout, QLabel
from PySide6.QtCore import Qt
from PySide6.QtGui import QPixmap, QPainter
from vision.frame_processor import bgr_to_qpixmap

from PySide6.QtCore import Qt, QRect
from PySide6.QtGui import QColor, QFont

class CameraLabel(QLabel):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.pix = QPixmap()
        self.overlay_text = ""
        self.setMinimumSize(1, 1)

    def set_frame_pixmap(self, pixmap):
        self.pix = pixmap
        self.update()

    def set_overlay_text(self, text):
        self.overlay_text = text
        self.update()

    def clear_frame(self):
        self.pix = QPixmap()
        self.overlay_text = ""
        self.update()

    def paintEvent(self, event):
        if not self.pix.isNull():
            painter = QPainter(self)
            # Scale maintaining aspect ratio to fit the label bounds
            scaled_pix = self.pix.scaled(
                self.size(),
                Qt.KeepAspectRatio,
                Qt.SmoothTransformation
            )
            # Center the pixmap
            x = (self.width() - scaled_pix.width()) // 2
            y = (self.height() - scaled_pix.height()) // 2
            painter.drawPixmap(x, y, scaled_pix)
            
            # Draw overlay box if text is present
            if self.overlay_text:
                padding = 10
                height = 100
                box_x = x + padding
                box_y = y + scaled_pix.height() - height - padding
                box_w = scaled_pix.width() - 2 * padding
                box_h = height
                
                # Draw semi-transparent background
                painter.fillRect(box_x, box_y, box_w, box_h, QColor(0, 0, 0, 160))
                
                # Draw text
                painter.setPen(QColor(255, 255, 255))
                font = QFont("Arial", 11)
                font.setBold(True)
                painter.setFont(font)
                
                text_rect = QRect(box_x + 10, box_y + 10, box_w - 20, box_h - 20)
                painter.drawText(text_rect, Qt.TextWordWrap, self.overlay_text)
                
            painter.end()
        else:
            super().paintEvent(event)


class CameraWidget(QWidget):
    def __init__(self):
        super().__init__()
        self.layout = QVBoxLayout(self)
        self.layout.setContentsMargins(0, 0, 0, 0)
        
        # Custom frame rendering label
        self.lbl_frame = CameraLabel(self)
        self.lbl_frame.setAlignment(Qt.AlignCenter)
        self.lbl_frame.setText("Camera Feed Stopped")
        self.lbl_frame.setStyleSheet("""
            QLabel {
                background-color: #1a1a1a;
                color: #888888;
                font-size: 16px;
                border: 2px solid #333333;
                border-radius: 8px;
            }
        """)
        
        self.layout.addWidget(self.lbl_frame)

    def update_frame(self, frame: np.ndarray):
        """Processes OpenCV frame and renders it in the label."""
        pixmap = bgr_to_qpixmap(frame)
        if not pixmap.isNull():
            self.lbl_frame.set_frame_pixmap(pixmap)

    def set_overlay_text(self, text: str):
        """Set the overlay text drawn on top of the camera frame."""
        self.lbl_frame.set_overlay_text(text)

    def clear(self):
        """Reset frame view to default stopped view."""
        self.lbl_frame.clear_frame()
        self.lbl_frame.setText("Camera Feed Stopped")
