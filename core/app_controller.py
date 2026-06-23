import time
import numpy as np
import torch
import cv2
from PySide6.QtCore import QObject, Slot, QThread, Signal
from models.qwen_manager import QwenManager
from models.model_registry import ModelRegistry
from vision.camera_manager import CameraManager
from core.frame_buffer import FrameBufferManager
from core.worker_manager import ModelLoadWorker, DetectorLoadWorker, YoloInferenceWorker, QwenInferenceWorker, SchedulerThread
from core.system_monitor import SystemMonitor
from core.memory_manager import SessionMemoryManager

class AppController(QObject):
    # Signals to pass frames to persistent workers in background threads
    submit_inference = Signal(np.ndarray, str, float)
    submit_yolo_inference = Signal(np.ndarray)

    def __init__(self, main_window):
        super().__init__()
        self.window = main_window
        
        # Managers, Registry & Session Memory
        self.model_registry = ModelRegistry()
        self.qwen_manager = QwenManager()
        self.detector = None
        self.camera_manager = CameraManager()
        self.frame_buffer = FrameBufferManager()
        self.memory_manager = SessionMemoryManager()
        
        # Keep track of last detected objects
        self.last_detections = []
        self.latest_changes = []
        self.last_valid_scene_state = {
            "scene_summary": "No valid observations recorded yet.",
            "objects": [],
            "relations": [],
            "interactions": [],
            "changes": [],
            "confidence": 0.0
        }
        
        # 1. Parallel Qwen Inference Thread
        self.qwen_thread = QThread()
        self.qwen_worker = QwenInferenceWorker(self.qwen_manager)
        self.qwen_worker.moveToThread(self.qwen_thread)
        self.qwen_thread.start()
        
        # 2. Parallel YOLO Inference Thread
        self.yolo_thread = QThread()
        self.yolo_worker = YoloInferenceWorker()
        self.yolo_worker.moveToThread(self.yolo_thread)
        self.yolo_thread.start()
        
        # 3. System Hardware Monitor Service
        self.system_monitor = SystemMonitor()
        self.system_monitor.metrics_updated.connect(self.on_system_metrics_updated)
        self.system_monitor.start()
        
        # Performance state tracking
        self.fps_frame_count = 0
        self.fps_start_time = time.time()
        self.render_frame_count = 0
        self.render_start_time = time.time()
        self.inference_durations = []
        
        # Workers & Scheduler state
        self.load_worker = None
        self.detector_load_worker = None
        self.scheduler_thread = None
        self.inference_in_progress = False
        
        # Initialize UI dropdowns & states
        self.setup_ui_states()
        
        # Connect UI controls to Controller slots
        self.connect_signals()

    def setup_ui_states(self):
        """Populate initial models and state values."""
        # VLM Configuration
        vlm_info = self.model_registry.get_model_info("qwen2.5-vl-3b-4bit")
        if vlm_info:
            self.window.model_panel.set_vlm_path(vlm_info.get("default_path", ""))
        
        # Detector Configuration
        detector_info = self.model_registry.get_model_info("yolo26")
        if detector_info:
            self.window.model_panel.set_detector_path(detector_info.get("default_path", ""))

        self.window.model_panel.btn_stop_camera.setEnabled(False)
        self.window.model_panel.btn_analyze.setEnabled(False)
        self.window.model_panel.chk_live_mode.setEnabled(False)
        self.window.model_panel.spin_interval.setEnabled(False)
        
        # Initialize system labels
        self.window.model_panel.lbl_cuda.setText("CUDA: Querying PyTorch...")
        self.window.model_panel.lbl_state_camera.setText("Camera: [Stopped]")
        self.window.model_panel.lbl_state_camera.setStyleSheet("color: #c62828;")
        self.window.model_panel.lbl_state_worker.setText("Worker: [Idle]")
        self.window.model_panel.lbl_state_worker.setStyleSheet("color: #00ff00;")
        
        self.log("System initialized. Enter model paths and click Load to begin.")

    def connect_signals(self):
        """Bind view events and camera callbacks."""
        panel = self.window.model_panel
        
        # Tab 1: Models Connects
        panel.btn_load_vlm.clicked.connect(self.on_load_vlm_clicked)
        panel.btn_load_detector.clicked.connect(self.on_load_detector_clicked)
        
        # Tab 2: Vision Connects
        panel.btn_start_camera.clicked.connect(self.on_start_camera_clicked)
        panel.btn_stop_camera.clicked.connect(self.on_stop_camera_clicked)
        panel.btn_analyze.clicked.connect(self.on_analyze_clicked)
        panel.chk_live_mode.stateChanged.connect(self.on_live_mode_toggled)
        panel.spin_interval.valueChanged.connect(self.on_interval_changed)
        
        # Tab 3: Fusion Connects
        panel.chk_enable_fusion.stateChanged.connect(self.on_fusion_toggled)
        
        # Tab 5: Memory Connects
        panel.chk_enable_memory.stateChanged.connect(self.on_memory_toggled)
        panel.btn_clear_memory.clicked.connect(self.on_clear_memory_clicked)
        panel.btn_export_memory.clicked.connect(self.on_export_memory_clicked)
        panel.btn_memory_stats.clicked.connect(self.on_memory_stats_clicked)
        
        # Camera signals
        self.camera_manager.frame_ready.connect(self.on_frame_ready)
        self.camera_manager.status_message.connect(self.log)
        
        # Connect Qwen worker signals
        self.submit_inference.connect(self.qwen_worker.process_frame)
        self.qwen_worker.inference_completed.connect(self.on_analysis_finished)
        
        # Connect YOLO worker signals
        self.submit_yolo_inference.connect(self.yolo_worker.process_frame)
        self.yolo_worker.detections_completed.connect(self.on_yolo_detections_completed)

    def log(self, message: str):
        """Appends system logs to UI panel."""
        self.window.analysis_panel.append_log(message)

    def draw_predictions(self, frame, detections):
        """Draws premium styled bounding boxes and labels on the frame."""
        colors = {
            "person": (255, 128, 0),      # Bright Blue/Orange depending on channel order (BGR)
            "monitor": (0, 204, 102),     # Emerald Green
            "laptop": (0, 204, 102),
            "keyboard": (204, 0, 204),    # Magenta
            "cup": (0, 165, 255),         # Orange/Amber
            "mouse": (102, 255, 255),     # Yellow
            "chair": (153, 76, 0),        # Dark Brown
            "desk": (128, 128, 128)       # Gray
        }
        default_color = (0, 0, 255)       # Red default

        for det in detections:
            name = det["class_name"]
            conf = det["confidence"]
            box = [int(val) for val in det["box"]]
            
            color = colors.get(name.lower(), default_color)
            cv2.rectangle(frame, (box[0], box[1]), (box[2], box[3]), color, 2)
            
            label = f"{name} ({conf:.2f})"
            (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            
            cv2.rectangle(
                frame, 
                (box[0], box[1] - 25 if box[1] - 25 > 0 else box[1]), 
                (box[0] + w + 10, box[1]), 
                color, 
                -1
            )
            
            text_y = box[1] - 7 if box[1] - 25 > 0 else box[1] + 18
            cv2.putText(
                frame, 
                label, 
                (box[0] + 5, text_y), 
                cv2.FONT_HERSHEY_SIMPLEX, 
                0.5, 
                (255, 255, 255), 
                1, 
                cv2.LINE_AA
            )
            
        return frame

    @Slot(np.ndarray)
    def on_frame_ready(self, frame: np.ndarray):
        """Handles incoming frame, triggers background YOLO detect, and renders immediately."""
        panel = self.window.model_panel
        is_detector_enabled = panel.chk_enable_detector.isChecked()
        now = time.time()

        # Update thread-safe latest frame buffer
        self.frame_buffer.set_frame(frame)
        panel.lbl_buffer_status.setText(f"Buffer Status: {frame.shape[1]}x{frame.shape[0]} BGR")

        # Track Camera Capture FPS
        self.fps_frame_count += 1
        if now - self.fps_start_time >= 1.0:
            fps = self.fps_frame_count / (now - self.fps_start_time)
            panel.lbl_fps.setText(f"Camera FPS: {fps:.1f}")
            self.fps_frame_count = 0
            self.fps_start_time = now

        # Run background YOLO inference on a copy if enabled and worker is idle
        if is_detector_enabled and self.detector is not None:
            if not self.yolo_worker.is_busy():
                self.submit_yolo_inference.emit(frame.copy())
            
            # Keep display smooth: immediately draw the cached detections on the current frame
            rendered_frame = self.draw_predictions(frame.copy(), self.last_detections)
        else:
            rendered_frame = frame

        # Render frame to UI immediately (keeps camera feed smooth at full FPS)
        self.window.camera_widget.update_frame(rendered_frame)
        
        # Track UI Render FPS
        self.render_frame_count += 1
        if now - self.render_start_time >= 1.0:
            render_fps = self.render_frame_count / (now - self.render_start_time)
            panel.lbl_render_fps.setText(f"UI Render FPS: {render_fps:.1f}")
            self.render_frame_count = 0
            self.render_start_time = now
            
        # Update worker busy diagnostics
        qwen_busy = "Busy" if self.inference_in_progress else "Idle"
        yolo_busy = "Busy" if self.yolo_worker.is_busy() else "Idle"
        panel.lbl_worker_busy.setText(f"Workers: Qwen [{qwen_busy}] | YOLO [{yolo_busy}]")

    @Slot(list, np.ndarray)
    def on_yolo_detections_completed(self, detections: list, frame: np.ndarray):
        """Callback for background YOLO detection finish."""
        self.last_detections = detections
        panel = self.window.model_panel
        
        # Update Fusion tab preview if enabled
        if panel.chk_enable_fusion.isChecked():
            panel.lbl_detection_count.setText(f"Detection Count: {len(detections)} Objects")
            if detections:
                det_text = "Detected Objects:\n"
                for d in detections:
                    box_str = ", ".join(f"{v:.0f}" for v in d["box"])
                    det_text += f"- {d['class_name']} ({d['confidence']:.2f}) at [{box_str}]\n"
            else:
                det_text = "Detected Objects: None\n"
            
            prompt_preview = f"{det_text}\nQuestion:\nDescribe the scene using the detected objects."
            panel.txt_fused_preview.setPlainText(prompt_preview)

    @Slot()
    def on_load_vlm_clicked(self):
        """Triggers Qwen VLM loading in a background thread."""
        model_path = self.window.model_panel.get_vlm_path()
        if not model_path:
            self.log("Error: VLM model path is empty")
            return

        self.log(f"Loading VLM from {model_path}... Please wait.")
        self.window.model_panel.btn_load_vlm.setEnabled(False)
        self.window.model_panel.lbl_vlm_status.setText("Status: Loading...")
        self.window.model_panel.lbl_vlm_status.setStyleSheet("color: #e65100; font-family: monospace;")
        
        self.load_worker = ModelLoadWorker(self.qwen_manager, model_path)
        self.load_worker.finished.connect(self.on_vlm_loaded)
        self.load_worker.start()

    @Slot(bool, str)
    def on_vlm_loaded(self, success: bool, message: str):
        """Callback for VLM model load finished."""
        self.log(message)
        self.window.model_panel.btn_load_vlm.setEnabled(True)
        
        if success:
            self.window.model_panel.btn_load_vlm.setText("VLM Loaded ✓")
            self.window.model_panel.btn_load_vlm.setStyleSheet("background-color: #2e7d32; color: white;")
            
            # Update status labels
            self.window.model_panel.lbl_vlm_status.setText("Status: Loaded")
            self.window.model_panel.lbl_vlm_status.setStyleSheet("color: #00ff00; font-family: monospace;")
            
            if torch.cuda.is_available():
                self.window.model_panel.lbl_vlm_device.setText("Device: GPU")
            else:
                self.window.model_panel.lbl_vlm_device.setText("Device: CPU")
            
            # Enable inference toggles/buttons
            self.window.model_panel.chk_live_mode.setEnabled(True)
            self.window.model_panel.spin_interval.setEnabled(True)
            if not self.window.model_panel.chk_live_mode.isChecked():
                self.window.model_panel.btn_analyze.setEnabled(True)
        else:
            self.window.model_panel.btn_load_vlm.setText("Load VLM")
            self.window.model_panel.btn_load_vlm.setStyleSheet("")
            self.window.model_panel.lbl_vlm_status.setText("Status: Failed")
            self.window.model_panel.lbl_vlm_status.setStyleSheet("color: #c62828; font-family: monospace;")

    @Slot()
    def on_load_detector_clicked(self):
        """Triggers YOLO detector loading in a background thread."""
        model_path = self.window.model_panel.get_detector_path()
        if not model_path:
            self.log("Error: Detector model path is empty")
            return

        self.log(f"Loading Detector from {model_path}... Please wait.")
        self.window.model_panel.btn_load_detector.setEnabled(False)
        self.window.model_panel.lbl_detector_status.setText("Status: Loading...")
        self.window.model_panel.lbl_detector_status.setStyleSheet("color: #e65100; font-family: monospace;")
        
        self.detector_load_worker = DetectorLoadWorker(model_path)
        self.detector_load_worker.finished.connect(self.on_detector_loaded)
        self.detector_load_worker.start()

    @Slot(bool, str, object)
    def on_detector_loaded(self, success: bool, message: str, detector: object):
        """Callback for detector model load finished."""
        self.log(message)
        self.window.model_panel.btn_load_detector.setEnabled(True)
        
        if success:
            self.detector = detector
            self.yolo_worker.detector = detector
            self.window.model_panel.btn_load_detector.setText("Detector Loaded ✓")
            self.window.model_panel.btn_load_detector.setStyleSheet("background-color: #2e7d32; color: white;")
            
            # Update status labels
            self.window.model_panel.lbl_detector_status.setText("Status: Loaded")
            self.window.model_panel.lbl_detector_status.setStyleSheet("color: #00ff00; font-family: monospace;")
            
            # Read CPU/GPU info from detector
            device_info = self.detector.get_gpu_info()
            if device_info["cuda_enabled"]:
                self.window.model_panel.lbl_detector_device.setText("Device: GPU")
            else:
                self.window.model_panel.lbl_detector_device.setText("Device: CPU")
            
            # Auto-enable detector checkbox once successfully loaded
            self.window.model_panel.chk_enable_detector.setChecked(True)
        else:
            self.window.model_panel.btn_load_detector.setText("Load Detector")
            self.window.model_panel.btn_load_detector.setStyleSheet("")
            self.window.model_panel.lbl_detector_status.setText("Status: Failed")
            self.window.model_panel.lbl_detector_status.setStyleSheet("color: #c62828; font-family: monospace;")

    @Slot()
    def on_start_camera_clicked(self):
        """Starts camera stream thread."""
        self.log("Starting camera thread...")
        self.window.model_panel.btn_start_camera.setEnabled(False)
        self.window.model_panel.btn_stop_camera.setEnabled(True)
        self.window.model_panel.lbl_state_camera.setText("Camera: [Running]")
        self.window.model_panel.lbl_state_camera.setStyleSheet("color: #00ff00;")
        self.camera_manager.start()

    @Slot()
    def on_stop_camera_clicked(self):
        """Stops camera stream thread."""
        self.log("Stopping camera...")
        self.camera_manager.stop()
        self.window.model_panel.btn_start_camera.setEnabled(True)
        self.window.model_panel.btn_stop_camera.setEnabled(False)
        self.window.model_panel.lbl_state_camera.setText("Camera: [Stopped]")
        self.window.model_panel.lbl_state_camera.setStyleSheet("color: #c62828;")
        self.frame_buffer.clear()
        self.window.camera_widget.clear()
        self.window.model_panel.lbl_fps.setText("Camera FPS: 0.0")
        self.window.model_panel.lbl_render_fps.setText("UI Render FPS: 0.0")

    def build_inference_prompt(self):
        """Helper to build a structured Scene State Extractor prompt for Qwen, incorporating fusion/memory context."""
        panel = self.window.model_panel
        
        # 1. Base prompt with role and instructions
        prompt = (
            "You are VisionPilot's Scene State Extractor.\n"
            "Analyze the image and return ONLY a valid JSON object matching the schema below. "
            "Do NOT include any markdown code blocks, do NOT include ```json, do NOT include explanations, "
            "do NOT include conversational text, and do NOT include any text outside the JSON structure. "
            "Be concise and extract only the facts.\n\n"
            "JSON Schema:\n"
            "{\n"
            '  "scene_summary": "concise description of the scene",\n'
            '  "objects": [\n'
            "    {\n"
            '      "type": "person" | "laptop" | "phone" | "chair" | etc,\n'
            '      "posture": "standing" | "sitting" | "walking" | "lying" | "unknown",\n'
            '      "actions": [string],\n'
            '      "attributes": {},\n'
            '      "relations": [string]\n'
            "    }\n"
            "  ],\n"
            '  "relations": [string],\n'
            '  "interactions": [string],\n'
            '  "changes": [string],\n'
            '  "confidence": float\n'
            "}\n"
        )
        
        # 2. Inject YOLO detections if Fusion is active
        if panel.chk_enable_fusion.isChecked():
            det_text = ""
            if self.last_detections:
                det_text = "The object detector detected the following objects in the current frame:\n"
                for d in self.last_detections:
                    box_str = ", ".join(f"{v:.0f}" for v in d["box"])
                    det_text += f"- {d['class_name']} (conf: {d['confidence']:.2f}) at box [{box_str}]\n"
            else:
                det_text = "The object detector found no objects in the current frame.\n"
            
            prompt += f"\nFusion Context (use these detections if helpful):\n{det_text}\n"

        # 3. Inject memory summary if Memory is active
        if panel.chk_enable_memory.isChecked():
            summary = self.memory_manager.get_summary()
            prompt += f"\n{summary}\n"

        return prompt

    @Slot()
    def on_analyze_clicked(self):
        """Manual trigger: Submits latest frame copy to Qwen worker."""
        if not self.qwen_manager.is_loaded():
            self.log("Error: Model not loaded yet")
            return
            
        frame, capture_time = self.frame_buffer.get_frame()  # Returns thread-safe copy and timestamp
        if frame is None:
            self.log("Error: No frame captured in buffer (is camera started?)")
            return

        if self.inference_in_progress:
            self.log("Inference in progress. Skipping request.")
            return

        panel = self.window.model_panel
        is_yolo_active = panel.chk_enable_detector.isChecked() and self.detector is not None

        # Capture YOLO detections at trigger time for the pipeline
        if is_yolo_active:
            self.analysis_detections = self.detector.detect(frame)
        else:
            self.analysis_detections = []

        self.latest_changes = []

        self.log("Submitting frame to Qwen2.5-VL...")
        self.window.model_panel.btn_analyze.setEnabled(False)
        self.inference_in_progress = True
        
        # Update thread state in monitor sidebar
        self.window.model_panel.lbl_state_worker.setText("Worker: [Running]")
        self.window.model_panel.lbl_state_worker.setStyleSheet("color: #e65100;")
        
        prompt = self.build_inference_prompt()
        self.submit_inference.emit(frame, prompt, capture_time)

    @Slot(int)
    def on_live_mode_toggled(self, state: int):
        """Handles enabling/disabling of the live response scheduler thread."""
        is_live = (state == 2) # Qt.Checked is 2
        
        if is_live:
            # Disable manual analysis and interval changes
            self.window.model_panel.btn_analyze.setEnabled(False)
            self.window.model_panel.spin_interval.setEnabled(False)
            
            # Start scheduler thread
            interval = self.window.model_panel.spin_interval.value()
            self.log(f"Starting Live Response Mode (Interval: {interval}s)...")
            self.scheduler_thread = SchedulerThread(interval)
            self.scheduler_thread.trigger_analysis.connect(self.trigger_scheduled_analysis)
            self.scheduler_thread.start()
            
            # Update status labels
            self.window.model_panel.lbl_state_live.setText("Live Scheduler: [Active]")
            self.window.model_panel.lbl_state_live.setStyleSheet("color: #00ff00;")
        else:
            self.log("Stopping Live Response Mode...")
            if self.scheduler_thread:
                self.scheduler_thread.stop()
                self.scheduler_thread = None
                
            self.window.model_panel.btn_analyze.setEnabled(True)
            self.window.model_panel.spin_interval.setEnabled(True)
            self.window.camera_widget.set_overlay_text("")
            
            # Update status labels
            self.window.model_panel.lbl_state_live.setText("Live Scheduler: [Inactive]")
            self.window.model_panel.lbl_state_live.setStyleSheet("color: #888888;")
            self.log("Live Response Mode stopped.")

    @Slot(int)
    def on_interval_changed(self, value: int):
        """Updates scheduler interval if scheduler is active."""
        if self.scheduler_thread:
            self.scheduler_thread.set_interval(value)
            self.log(f"Live interval updated to {value}s")

    @Slot()
    def trigger_scheduled_analysis(self):
        """Scheduler callback: fetches latest frame copy and triggers worker."""
        if self.inference_in_progress:
            self.log("Inference worker busy. Skipping this scheduled analysis cycle.")
            return

        frame, capture_time = self.frame_buffer.get_frame()  # Returns thread-safe copy and timestamp
        if frame is None:
            self.log("Frame buffer empty. Skipping scheduled analysis.")
            return

        panel = self.window.model_panel
        is_yolo_active = panel.chk_enable_detector.isChecked() and self.detector is not None

        # Capture YOLO detections at trigger time for the pipeline
        if is_yolo_active:
            self.analysis_detections = self.detector.detect(frame)
        else:
            self.analysis_detections = []

        self.latest_changes = []

        self.log("Triggering scheduled analysis...")
        self.inference_in_progress = True
        self.window.model_panel.lbl_state_worker.setText("Worker: [Running]")
        self.window.model_panel.lbl_state_worker.setStyleSheet("color: #e65100;")
        
        prompt = self.build_inference_prompt()
        self.submit_inference.emit(frame, prompt, capture_time)

    @Slot(int)
    def on_fusion_toggled(self, state: int):
        """Fusion toggled handler."""
        enabled = (state == 2)
        status_str = "Enabled" if enabled else "Disabled"
        self.window.model_panel.lbl_fusion_status.setText(f"Fusion Status: {status_str}")
        self.window.model_panel.lbl_state_fusion.setText(f"Vision Fusion: [{status_str}]")
        self.window.model_panel.lbl_state_fusion.setStyleSheet(f"color: {'#00ff00' if enabled else '#888888'};")
        self.window.model_panel.lbl_fusion_status.setStyleSheet(f"color: {'#00ff00' if enabled else '#888888'};")
        
        if enabled:
            self.log("Vision Fusion Context pipeline activated.")
        else:
            self.window.model_panel.txt_fused_preview.clear()
            self.window.model_panel.lbl_detection_count.setText("Detection Count: 0 Objects")
            self.log("Vision Fusion Context pipeline deactivated.")

    # ----------------------------------------------------
    # SESSION MEMORY UI HANDLERS
    # ----------------------------------------------------

    @Slot(int)
    def on_memory_toggled(self, state: int):
        """Memory toggled slot."""
        enabled = (state == 2)
        status_str = "Enabled" if enabled else "Disabled"
        panel = self.window.model_panel
        panel.lbl_memory_status.setText(f"Memory Status: {status_str}")
        panel.lbl_memory_status.setStyleSheet(f"color: {'#00ff00' if enabled else '#888888'}; font-family: monospace; font-size: 11px;")
        self.log(f"Session Memory has been {status_str.lower()}.")
        self.update_memory_ui()

    @Slot()
    def on_clear_memory_clicked(self):
        """Clears all session memory content."""
        self.memory_manager.clear()
        self.latest_changes = []
        self.window.model_panel.txt_scene_json.clear()
        self.window.model_panel.txt_raw_observations.clear()
        self.window.model_panel.txt_world_state.clear()
        self.window.model_panel.txt_visibility_counters.clear()
        self.window.model_panel.txt_recent_changes.clear()
        self.window.model_panel.txt_memory_stats.clear()
        self.log("Session memory cleared successfully.")
        self.update_memory_ui()

    @Slot()
    def on_export_memory_clicked(self):
        """Exports the active session logs to a text file."""
        try:
            file_path = "session_memory.txt"
            saved_path = self.memory_manager.export_to_file(file_path)
            self.log(f"Memory log successfully exported to: {saved_path}")
        except Exception as e:
            self.log(f"Failed to export memory log: {e}")

    @Slot()
    def on_memory_stats_clicked(self):
        """Appends memory usage statistics to system logs."""
        stats = self.memory_manager.get_statistics()
        stats_str = (
            f"[System Memory Statistics]\n"
            f"- Memory entries: {stats['total_entries']}/100\n"
            f"- Entities tracked: {stats['objects_tracked']}\n"
            f"- Scene changes detected: {stats['changes_detected']}\n"
            f"- Active Session duration: {stats['duration']}"
        )
        self.log(stats_str)

    def update_memory_ui(self):
        """Syncs session memory manager content to the redesigned MEMORY tab display."""
        panel = self.window.model_panel
        stats = self.memory_manager.get_statistics()
        
        # 1. Update Memory Status Label Style based on current state
        if not panel.chk_enable_memory.isChecked():
            panel.lbl_memory_status.setText("Memory Status: Disabled")
            panel.lbl_memory_status.setStyleSheet("color: #888888; font-family: monospace; font-size: 11px;")
        else:
            state = self.memory_manager.state
            panel.lbl_memory_status.setText(f"Memory Status: {state}")
            color = "#00ff00" if state == "Active" else ("#e65100" if state == "Baseline Established" else "#aaaaaa")
            panel.lbl_memory_status.setStyleSheet(f"color: {color}; font-family: monospace; font-size: 11px; font-weight: bold;")
        
        # 2. Display Last Memory Update
        last_update = self.memory_manager.last_update_time
        panel.lbl_last_memory_update.setText(f"Last Memory Update: {last_update}")
        
        # 3. Raw Observations (YOLO)
        raw_lines = []
        for d in getattr(self, "analysis_detections", []):
            raw_lines.append(f"{d['class_name']} ({d['confidence']:.2f})")
        panel.txt_raw_observations.setPlainText(", ".join(raw_lines) if raw_lines else "None")
        
        # 4. Current World State (Visible / Temporarily Hidden / Lost)
        world_lines = []
        for target in self.memory_manager.targets:
            state = self.memory_manager.world_state.get(target, "Absent")
            if state != "Absent":
                world_lines.append(f"{target.capitalize()}: {state}")
        panel.txt_world_state.setPlainText("\n".join(world_lines))
        
        # 5. Visibility Counters & Object Persistence Status
        persistence_lines = []
        for target in self.memory_manager.targets:
            state = self.memory_manager.world_state.get(target, "Absent")
            if state != "Absent":
                vis_count = self.memory_manager.visibility_counters.get(target, 0)
                miss_count = self.memory_manager.persistence_counters.get(target, 0)
                persistence_lines.append(f"{target.capitalize()}: visible {vis_count} frames | missing {miss_count} cycles [{state}]")
        panel.txt_visibility_counters.setPlainText("\n".join(persistence_lines))
        
        # 6. Recent Changes / Detected Events
        changes_lines = []
        for change in self.memory_manager.recent_changes:
            changes_lines.append(change)
        panel.txt_recent_changes.setPlainText("\n".join(changes_lines))
        
        # Scroll to bottom of recent changes
        scrollbar_changes = panel.txt_recent_changes.verticalScrollBar()
        scrollbar_changes.setValue(scrollbar_changes.maximum())

        # 7. Memory Statistics
        stats_text = (
            f"Memory Entries: {stats['total_entries']}\n"
            f"Unique Entities: {stats['objects_tracked']}\n"
            f"Changes Logged: {stats['changes_detected']}\n"
            f"Elapsed: {stats['duration']}"
        )
        panel.txt_memory_stats.setPlainText(stats_text)

    # ----------------------------------------------------
    # QWEN ANALYSIS & MONITOR SLOTS
    # ----------------------------------------------------

    def clean_and_parse_json(self, raw_text: str) -> tuple[dict, str]:
        """Loads and normalizes the JSON text returned by the worker."""
        import json
        cleaned = raw_text.strip()
        try:
            parsed = json.loads(cleaned)
            if not isinstance(parsed, dict):
                parsed = {}
            return parsed, cleaned
        except Exception as e:
            default_state = {
                "scene_summary": "Error: Failed to parse Qwen JSON output.",
                "objects": [],
                "relations": [],
                "interactions": [],
                "changes": [],
                "confidence": 0.0
            }
            return default_state, cleaned

    def validate_and_normalize_scene_state(self, state: dict) -> dict:
        """Validates and normalizes scene state to prevent malformed data from reaching the UI/Perception layers."""
        if not isinstance(state, dict):
            state = {}
            
        normalized = {
            "scene_summary": "",
            "objects": [],
            "relations": [],
            "interactions": [],
            "changes": [],
            "confidence": 0.0
        }
        
        try:
            normalized["scene_summary"] = str(state.get("scene_summary") or state.get("summary") or "unknown")
        except Exception:
            normalized["scene_summary"] = "unknown"
            
        try:
            normalized["confidence"] = float(state.get("confidence") or 0.0)
        except Exception:
            normalized["confidence"] = 0.0
            
        for key in ["relations", "interactions", "changes"]:
            val = state.get(key)
            if isinstance(val, list):
                normalized[key] = [str(x) for x in val]
            elif val is not None:
                normalized[key] = [str(val)]
                
        # Populate objects from objects or entities key
        raw_objects = state.get("objects") or state.get("entities") or []
        if not isinstance(raw_objects, list):
            if isinstance(raw_objects, dict):
                raw_objects = [raw_objects]
            else:
                raw_objects = []
                
        for obj in raw_objects:
            if isinstance(obj, dict):
                obj_normalized = {
                    "type": "unknown",
                    "posture": "unknown",
                    "actions": [],
                    "attributes": {},
                    "relations": []
                }
                
                try:
                    obj_normalized["type"] = str(obj.get("type") or "unknown")
                except Exception:
                    pass
                    
                try:
                    obj_normalized["posture"] = str(obj.get("posture") or "unknown")
                except Exception:
                    pass
                    
                # actions
                actions_val = obj.get("actions")
                if isinstance(actions_val, list):
                    obj_normalized["actions"] = [str(x) for x in actions_val]
                elif actions_val is not None:
                    obj_normalized["actions"] = [str(actions_val)]
                    
                # relations/relationships inside object
                rel_val = obj.get("relations") or obj.get("relationships")
                if isinstance(rel_val, list):
                    obj_normalized["relations"] = [str(x) for x in rel_val]
                elif rel_val is not None:
                    obj_normalized["relations"] = [str(rel_val)]
                    
                # attributes
                attr_val = obj.get("attributes")
                if isinstance(attr_val, dict):
                    obj_normalized["attributes"] = {str(k): v for k, v in attr_val.items()}
                
                normalized["objects"].append(obj_normalized)
                
        return normalized

    @Slot(bool, str, dict)
    def on_analysis_finished(self, success: bool, response: str, profile_data: dict):
        """Triggered when background inference completes in worker thread."""
        self.inference_in_progress = False
        panel = self.window.model_panel
        
        # Reset worker status label
        panel.lbl_state_worker.setText("Worker: [Idle]")
        panel.lbl_state_worker.setStyleSheet("color: #00ff00;")
        
        # If not in live mode, re-enable manual button
        if not panel.chk_live_mode.isChecked():
            panel.btn_analyze.setEnabled(True)

        from models.qwen_manager import log_qwen_diagnostics
        
        # Log Worker Completed debug message
        log_qwen_diagnostics("[Worker] Completed")
        
        parsed_json = {}
        cleaned_json = ""
        extract_time_ms = 0.0
        
        try:
            if success:
                raw_response = response.strip()
                log_qwen_diagnostics("[Qwen] Response Received")
                
                # 8. JSON / Scene-State Extraction Time
                start_extract = time.time()
                parsed_json, cleaned_json = self.clean_and_parse_json(raw_response)
                extract_time_ms = (time.time() - start_extract) * 1000.0
                
                metadata = profile_data.get("metadata", {})
                status_log = metadata.get("parse_status", "Failed")
                
                # Update diagnostic labels on model_panel
                panel.lbl_diag_tokens.setText(f"Raw Token Count: {metadata.get('raw_token_count', 'N/A')}")
                panel.lbl_diag_length.setText(f"Response Length: {metadata.get('response_length', 'N/A')}")
                panel.lbl_diag_status.setText(f"Parse Status: {status_log}")
                panel.lbl_diag_retries.setText(f"Retry Count: {metadata.get('retry_count', 0)}")
                panel.lbl_diag_error.setText(f"Last Parsing Error: {metadata.get('last_parsing_error', 'None')}")
                
                if status_log == "Failed" or not parsed_json or (parsed_json.get("scene_summary") == "Error: Failed to parse Qwen JSON output."):
                    log_qwen_diagnostics("[Qwen Status] Using Last Valid State")
                    parsed_json = self.last_valid_scene_state
                    # Show warning banner
                    self.window.analysis_panel.lbl_warning_banner.setVisible(True)
                else:
                    log_qwen_diagnostics("[Parser] JSON Valid")
                    # Normal path: validation & normalization
                    parsed_json = self.validate_and_normalize_scene_state(parsed_json)
                    self.last_valid_scene_state = parsed_json
                    # Hide warning banner
                    self.window.analysis_panel.lbl_warning_banner.setVisible(False)
            else:
                self.log(f"Inference failed: {response}")
                log_qwen_diagnostics(f"Inference failed: {response}")
                log_qwen_diagnostics("[Qwen Status] Using Last Valid State")
                
                # Update diagnostic labels to reflect failure
                panel.lbl_diag_tokens.setText("Raw Token Count: N/A")
                panel.lbl_diag_length.setText("Response Length: N/A")
                panel.lbl_diag_status.setText("Parse Status: Failed")
                panel.lbl_diag_retries.setText("Retry Count: 0")
                panel.lbl_diag_error.setText(f"Last Parsing Error: {response}")
                
                parsed_json = self.last_valid_scene_state
                cleaned_json = "{}"
                # Show warning banner
                self.window.analysis_panel.lbl_warning_banner.setVisible(True)
                
            # 9. Memory Manager Update Time
            start_mem = time.time()
            memory_summary_str = "Memory Disabled"
            changes_str = "Memory Disabled"
            try:
                if panel.chk_enable_memory.isChecked():
                    self.latest_changes = self.memory_manager.update_pipeline(parsed_json)
                    self.update_memory_ui()
                    
                    world_state_summary = []
                    for target in self.memory_manager.targets:
                        state = self.memory_manager.world_state.get(target, "Absent")
                        if state in ("Visible", "Temporarily Hidden"):
                            details = self.memory_manager._entity_states.get(target, {})
                            ent_posture = details.get("posture")
                            if ent_posture and ent_posture != "unknown":
                                world_state_summary.append(f"* {target.capitalize()}: {state} ({ent_posture})")
                            else:
                                world_state_summary.append(f"* {target.capitalize()}: {state}")
                    if not world_state_summary:
                        world_state_summary = ["* No active entities visible"]
                    memory_summary_str = "\n".join(world_state_summary[:5])
                    
                    if self.latest_changes:
                        changes_str = "\n".join(f"* {c}" for c in self.latest_changes)
                    else:
                        changes_str = "No changes"
            except Exception as e:
                log_qwen_diagnostics(f"Memory update error: {e}")
            mem_time_ms = (time.time() - start_mem) * 1000.0

            # 10. UI Update Time
            start_ui = time.time()
            
            # Print Scene State JSON in txt_scene_json widget
            import json
            panel.txt_scene_json.setPlainText(json.dumps(parsed_json, indent=2))
            
            # Format objects, relations, interactions, changes from the parsed JSON
            objects_list = []
            for obj in parsed_json.get("objects", []):
                name = obj.get("type", "unknown")
                posture = obj.get("posture")
                actions = obj.get("actions") or []
                actions_str = f" (actions: {', '.join(actions)})" if actions else ""
                posture_str = f" [{posture}]" if posture and posture != "unknown" else ""
                objects_list.append(f"- {name.capitalize()}{posture_str}{actions_str}")
            objects_str = "\n".join(objects_list) if objects_list else "- None detected"

            relations_list = [f"- {r}" for r in parsed_json.get("relations", [])]
            relations_str = "\n".join(relations_list) if relations_list else "- None detected"

            interactions_list = [f"- {i}" for i in parsed_json.get("interactions", [])]
            interactions_str = "\n".join(interactions_list) if interactions_list else "- None detected"

            changes_list = []
            # Extract scene changes from Qwen
            for c in parsed_json.get("changes", []):
                changes_list.append(str(c))
            # If memory manager detected changes, combine them
            if panel.chk_enable_memory.isChecked() and self.latest_changes:
                for c in self.latest_changes:
                    if c not in changes_list:
                        changes_list.append(c)
            changes_str = "\n".join(f"- {c}" for c in changes_list) if changes_list else "- None detected"

            scene_summary = parsed_json.get("scene_summary") or "No scene summary."

            # Verify current thread is main thread
            from PySide6.QtCore import QThread
            from PySide6.QtWidgets import QApplication
            is_main = QThread.currentThread() == QApplication.instance().thread()
            log_qwen_diagnostics(f"[UI] Updating Analysis Output (on main GUI thread: {is_main})")

            # Human-readable formatted output matching requirement 3
            formatted_output = (
                f"=== SCENE ANALYSIS ===\n"
                f"Scene Summary:\n{scene_summary}\n\n"
                f"Detected Objects:\n{objects_str}\n\n"
                f"Spatial Relations:\n{relations_str}\n\n"
                f"Interactions:\n{interactions_str}\n\n"
                f"Scene Changes:\n{changes_str}\n"
            )
            
            # Display format in central response box (updates txt_analysis plaintext directly)
            self.window.analysis_panel.set_response(formatted_output)
            
            # Log structured response to scroll history log
            source = "Fusion" if panel.chk_enable_fusion.isChecked() else "Qwen"
            self.window.analysis_panel.append_entry(source, formatted_output)
            
            # If live mode is active, paint it directly onto the video overlay
            if panel.chk_live_mode.isChecked():
                self.window.camera_widget.set_overlay_text(scene_summary)
            ui_time_ms = (time.time() - start_ui) * 1000.0

        except Exception as e:
            import traceback
            error_trace = traceback.format_exc()
            log_qwen_diagnostics(f"UI update failed: {e}\n{error_trace}")
            ui_time_ms = 0.0

        # Calculate timings & Compile Report
        timings = profile_data.get("timings", {}) if success else {}
        metadata = profile_data.get("metadata", {}) if success else {}
        verification = profile_data.get("verification", {}) if success else {}
        
        f_capture = timings.get("frame_capture", 0.0)
        f_resize = timings.get("resize", 0.0)
        f_pil = timings.get("pil_conversion", 0.0)
        f_proc = timings.get("processor", 0.0)
        f_gpu = timings.get("gpu_transfer", 0.0)
        f_gen = timings.get("generate", 0.0)
        f_dec = timings.get("decode", 0.0)
        
        total_end_to_end = f_capture + f_resize + f_pil + f_proc + f_gpu + f_gen + f_dec + extract_time_ms + mem_time_ms + ui_time_ms
        
        profile_report = (
            "=================================================\n"
            "VISIONPILOT INFERENCE PROFILE\n"
            "=============================\n\n"
            f"Frame Capture:      {f_capture:.1f} ms\n"
            f"Resize:             {f_resize:.1f} ms\n"
            f"PIL Conversion:     {f_pil:.1f} ms\n"
            f"Processor:          {f_proc:.1f} ms\n"
            f"GPU Transfer:       {f_gpu:.1f} ms\n"
            f"Generate:           {f_gen:.1f} ms\n"
            f"Decode:             {f_dec:.1f} ms\n"
            f"State Extraction:   {extract_time_ms:.1f} ms\n"
            f"Memory Update:      {mem_time_ms:.1f} ms\n"
            f"UI Update:          {ui_time_ms:.1f} ms\n\n"
            f"TOTAL:              {total_end_to_end:.1f} ms\n\n"
            "=================================================\n"
            f"Model Device:\n{metadata.get('model_device', 'N/A')}\n\n"
            f"Torch CUDA Available:\n{metadata.get('cuda_available', False)}\n\n"
            f"GPU Name:\n{metadata.get('gpu_name', 'N/A')}\n\n"
            f"Current Frame Resolution:\n{metadata.get('orig_resolution', 'N/A')}\n\n"
            f"Input Resolution Sent To Qwen:\n{metadata.get('resized_resolution', 'N/A')}\n\n"
            f"Generated Tokens:\n{metadata.get('generated_tokens', 0)}\n\n"
            f"Max New Tokens:\n{metadata.get('max_new_tokens', 0)}\n\n"
            f"Quantization:\n{metadata.get('quantization', 'N/A')}\n"
            "=================================================\n"
            "Verification:\n"
            f"1. Model loaded once: {verification.get('model_loaded_once', False)}\n"
            f"2. Processor loaded once: {verification.get('processor_loaded_once', False)}\n"
            f"3. No model reloads: {verification.get('no_model_reloads', False)}\n"
            f"4. No processor reloads: {verification.get('no_processor_reloads', False)}\n"
            f"5. model.generate() on CUDA: {verification.get('generate_on_cuda', False)}\n"
            f"6. Input tensors on CUDA: {verification.get('tensors_on_cuda', False)}\n"
            "================================================="
        )
        
        # Print to stdout/console
        print(profile_report)
        
        # Append report to system logs in GUI
        self.log(profile_report)
        
        # Update benchmark displays in UI
        duration_sec = total_end_to_end / 1000.0
        self.inference_durations.append(duration_sec)
        avg_dur = sum(self.inference_durations) / len(self.inference_durations)
        panel.lbl_inf_time.setText(f"Last Inference: {duration_sec:.2f}s")
        panel.lbl_avg_inf.setText(f"Avg Inference: {avg_dur:.2f}s")

    @Slot(dict)
    def on_system_metrics_updated(self, metrics: dict):
        """Triggered periodically by SystemMonitor thread to update hardware states."""
        panel = self.window.model_panel
        
        # 1. CUDA Availability & Device name
        panel.lbl_cuda.setText(f"CUDA Available: {metrics['cuda_available']}")
        panel.lbl_cuda.setStyleSheet(f"font-weight: bold; color: {'#00ff00' if metrics['cuda_available'] else '#c62828'};")
        panel.lbl_gpu_name.setText(f"Device: {metrics['gpu_name']}")
        
        # 2. VRAM Progress Bar
        vram_total = metrics["vram_total_gb"]
        vram_used = metrics["vram_used_gb"]
        if vram_total > 0:
            panel.lbl_vram_usage.setText(f"VRAM: {vram_used:.2f} / {vram_total:.2f} GB")
            panel.bar_vram.setValue(int((vram_used / vram_total) * 100))
        else:
            panel.lbl_vram_usage.setText("VRAM: N/A (CPU Mode)")
            panel.bar_vram.setValue(0)

        # 3. System RAM Progress Bar
        ram_total = metrics["ram_total_gb"]
        ram_used = metrics["ram_used_gb"]
        if ram_total > 0:
            panel.lbl_ram_usage.setText(f"System RAM: {ram_used:.2f} / {ram_total:.2f} GB (CPU: {metrics['cpu_usage_pct']:.0f}%)")
            panel.bar_ram.setValue(int((ram_used / ram_total) * 100))

    def cleanup(self):
        """Release camera and shut down background QThreads safely."""
        self.log("Cleaning up threads before exit...")
        self.camera_manager.stop()
        self.system_monitor.stop()
        if self.scheduler_thread:
            self.scheduler_thread.stop()
            
        # Quit persistent YOLO inference thread
        self.yolo_thread.quit()
        self.yolo_thread.wait()

        # Quit persistent Qwen inference worker thread
        self.qwen_thread.quit()
        self.qwen_thread.wait()
        self.log("All threads stopped safely.")
