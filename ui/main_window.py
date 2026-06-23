from PySide6.QtWidgets import QMainWindow, QWidget, QHBoxLayout
from ui.model_panel import ModelPanel
from ui.camera_widget import CameraWidget
from ui.analysis_panel import AnalysisPanel

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("VisionPilot (Phase 1)")
        self.resize(1200, 720)
        
        # Apply modern dark stylesheet
        self.setStyleSheet("""
            QMainWindow {
                background-color: #121212;
            }
            QGroupBox {
                color: #ffffff;
                font-weight: bold;
                border: 1px solid #2d2d2d;
                border-radius: 6px;
                margin-top: 12px;
                padding-top: 8px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                subcontrol-position: top left;
                left: 10px;
                padding: 0 3px;
            }
            QLabel {
                color: #e0e0e0;
                font-size: 13px;
            }
        """)

        # Central Widget & Layout
        self.central_widget = QWidget(self)
        self.setCentralWidget(self.central_widget)
        
        self.layout = QHBoxLayout(self.central_widget)
        self.layout.setContentsMargins(10, 10, 10, 10)
        self.layout.setSpacing(10)

        # Instantiate panel components
        self.model_panel = ModelPanel()
        self.camera_widget = CameraWidget()
        self.analysis_panel = AnalysisPanel()

        # Arrange layout panels (Left, Center, Right)
        self.layout.addWidget(self.model_panel)
        self.layout.addWidget(self.camera_widget, stretch=1)
        self.layout.addWidget(self.analysis_panel)
        
        # Cleanup callbacks list
        self.on_close_callbacks = []

    def register_close_callback(self, callback):
        self.on_close_callbacks.append(callback)

    def closeEvent(self, event):
        """Invoke cleanup hooks before shutting down window."""
        for callback in self.on_close_callbacks:
            try:
                callback()
            except Exception:
                pass
        super().closeEvent(event)
