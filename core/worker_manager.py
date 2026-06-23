import time
import numpy as np
from PySide6.QtCore import QObject, QThread, Signal, Slot

class ModelLoadWorker(QThread):
    """Background thread to load the VLM once without blocking UI."""
    finished = Signal(bool, str) # (success, status_message)

    def __init__(self, manager, model_path: str):
        super().__init__()
        self.manager = manager
        self.model_path = model_path

    def run(self):
        try:
            self.manager.load_model(self.model_path)
            self.finished.emit(True, "Model loaded successfully!")
        except Exception as e:
            import traceback
            error_msg = traceback.format_exc()
            self.finished.emit(False, f"Failed to load model: {str(e)}\n{error_msg}")


class DetectorLoadWorker(QThread):
    """Background thread to load the YOLO Detector without blocking UI."""
    finished = Signal(bool, str, object) # (success, status_message, detector_instance)

    def __init__(self, model_path: str):
        super().__init__()
        self.model_path = model_path

    def run(self):
        try:
            from detection.yolo_detector import YOLODetector
            detector = YOLODetector(self.model_path)
            self.finished.emit(True, "Detector loaded successfully!", detector)
        except Exception as e:
            import traceback
            error_msg = traceback.format_exc()
            self.finished.emit(False, f"Failed to load detector: {str(e)}\n{error_msg}", None)


class YoloInferenceWorker(QObject):
    """Background worker for YOLO object detection running on its own thread."""
    detections_completed = Signal(list, np.ndarray)  # (detections_list, frame_copy)

    def __init__(self):
        super().__init__()
        self.detector = None
        self._is_busy = False

    def is_busy(self) -> bool:
        return self._is_busy

    @Slot(np.ndarray)
    def process_frame(self, frame: np.ndarray):
        """Runs object detection on a frame copy."""
        if self._is_busy or self.detector is None:
            return
            
        self._is_busy = True
        try:
            frame_copy = frame.copy()
            detections = self.detector.detect(frame_copy)
            self.detections_completed.emit(detections, frame_copy)
        except Exception as e:
            self.detections_completed.emit([], frame)
        finally:
            self._is_busy = False


class QwenInferenceWorker(QObject):
    """Persistent inference worker designed to run in a background thread."""
    inference_completed = Signal(bool, str, dict) # (success, response_text, profile_dict)

    def __init__(self, manager):
        super().__init__()
        self.manager = manager
        self._is_busy = False

    @Slot(np.ndarray, str, float)
    def process_frame(self, frame: np.ndarray, prompt: str, capture_time: float):
        """Slot triggered to run VLM inference on a frame in the worker thread."""
        if self._is_busy:
            self.inference_completed.emit(False, "Worker is busy", {})
            return
            
        self._is_busy = True
        try:
            from models.qwen_manager import log_qwen_diagnostics
            log_qwen_diagnostics("[Qwen] Generation Started")
            
            if frame is None:
                self.inference_completed.emit(False, "Error: Stored frame is empty", {})
                return
                
            response, profile_data = self.manager.analyze_frame(frame, prompt, capture_time)
            self.inference_completed.emit(True, response, profile_data)
        except Exception as e:
            import traceback
            error_msg = traceback.format_exc()
            self.inference_completed.emit(False, f"Inference error: {str(e)}\n{error_msg}", {})
        finally:
            self._is_busy = False


class SchedulerThread(QThread):
    """Scheduler thread that periodically emits analysis triggers.
    Runs independently of camera and GUI threads.
    """
    trigger_analysis = Signal()

    def __init__(self, interval_sec: int = 3):
        super().__init__()
        self.interval_sec = interval_sec
        self.running = False

    def set_interval(self, interval_sec: int):
        self.interval_sec = interval_sec

    def run(self):
        self.running = True
        while self.running:
            # Sleep in short increments to allow rapid thread stopping/shutdown response
            slept = 0.0
            while self.running and slept < self.interval_sec:
                time.sleep(0.1)
                slept += 0.1
                
            if self.running:
                self.trigger_analysis.emit()

    def stop(self):
        self.running = False
        self.wait()
