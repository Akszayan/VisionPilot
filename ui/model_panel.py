from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QLabel, QComboBox, QLineEdit, QPushButton, 
    QGroupBox, QFormLayout, QTabWidget, QCheckBox, QSpinBox, QHBoxLayout, 
    QProgressBar, QTextEdit, QScrollArea
)
from PySide6.QtCore import Qt

class ModelPanel(QWidget):
    def __init__(self):
        super().__init__()
        self.init_ui()

    def init_ui(self):
        self.main_layout = QVBoxLayout(self)
        self.main_layout.setContentsMargins(5, 5, 5, 5)
        self.main_layout.setSpacing(5)

        # Tab Widget Initialization
        self.tabs = QTabWidget(self)
        self.tabs.setStyleSheet("""
            QTabWidget::panel {
                border: 1px solid #2d2d2d;
                background-color: #121212;
                border-radius: 4px;
            }
            QTabBar::tab {
                background-color: #1a1a1a;
                color: #888888;
                padding: 8px 12px;
                border-top-left-radius: 4px;
                border-top-right-radius: 4px;
                border: 1px solid #2d2d2d;
                border-bottom: none;
                margin-right: 2px;
                font-size: 11px;
                font-weight: bold;
            }
            QTabBar::tab:selected {
                background-color: #121212;
                color: #007acc;
                border-bottom: 2px solid #007acc;
            }
            QTabBar::tab:hover {
                color: #ffffff;
                background-color: #222222;
            }
        """)

        # Tab 1: Models
        self.tab_models = QWidget()
        self.setup_models_tab()
        self.tabs.addTab(self.tab_models, "MODELS")

        # Tab 2: Vision
        self.tab_vision = QWidget()
        self.setup_vision_tab()
        self.tabs.addTab(self.tab_vision, "VISION")

        # Tab 3: Fusion
        self.tab_fusion = QWidget()
        self.setup_fusion_tab()
        self.tabs.addTab(self.tab_fusion, "FUSION")

        # Tab 4: System
        self.tab_system = QWidget()
        self.setup_system_tab()
        self.tabs.addTab(self.tab_system, "SYSTEM")

        # Tab 5: Memory
        self.tab_memory = QWidget()
        self.setup_memory_tab()
        self.tabs.addTab(self.tab_memory, "MEMORY")

        self.main_layout.addWidget(self.tabs)
        self.setFixedWidth(290)

    # ----------------------------------------------------
    # TAB SETUPS
    # ----------------------------------------------------
    
    def setup_models_tab(self):
        layout = QVBoxLayout(self.tab_models)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(12)

        # SECTION 1: Vision Language Models (VLM)
        grp_vlm = QGroupBox("Vision Language Models (VLM)")
        vlm_layout = QVBoxLayout(grp_vlm)
        vlm_desc = QLabel("Scene understanding, image analysis, reasoning.")
        vlm_desc.setStyleSheet("color: #888888; font-size: 11px;")
        vlm_desc.setWordWrap(True)
        
        self.chk_enable_vlm = QCheckBox("Enable Qwen2.5-VL", self)
        self.chk_enable_vlm.setChecked(True)
        self.chk_enable_vlm.setStyleSheet("color: #007acc; font-weight: bold; font-size: 12px;")
        
        status_vlm_layout = QHBoxLayout()
        self.lbl_vlm_status = QLabel("Status: Not Loaded")
        self.lbl_vlm_status.setStyleSheet("color: #c62828; font-family: monospace; font-size: 11px;")
        self.lbl_vlm_device = QLabel("Device: GPU")
        self.lbl_vlm_device.setStyleSheet("color: #aaaaaa; font-family: monospace; font-size: 11px;")
        status_vlm_layout.addWidget(self.lbl_vlm_status)
        status_vlm_layout.addWidget(self.lbl_vlm_device)
        
        form_vlm = QFormLayout()
        self.edit_vlm_path = QLineEdit(self)
        self.edit_vlm_path.setPlaceholderText("Enter Qwen folder path...")
        self.edit_vlm_path.setStyleSheet("padding: 4px; background-color: #222222; color: white; font-size: 11px;")
        
        self.btn_load_vlm = QPushButton("Load VLM", self)
        self.btn_load_vlm.setStyleSheet("""
            QPushButton {
                background-color: #007acc; color: white; font-weight: bold; padding: 6px; border-radius: 4px; font-size: 12px;
            }
            QPushButton:hover { background-color: #0098ff; }
            QPushButton:disabled { background-color: #444444; color: #888888; }
        """)
        form_vlm.addRow(QLabel("Path:"), self.edit_vlm_path)
        
        vlm_layout.addWidget(vlm_desc)
        vlm_layout.addWidget(self.chk_enable_vlm)
        vlm_layout.addLayout(status_vlm_layout)
        vlm_layout.addLayout(form_vlm)
        vlm_layout.addWidget(self.btn_load_vlm)
        layout.addWidget(grp_vlm)

        # SECTION 2: Object Detection Engines
        grp_det = QGroupBox("Object Detection Engines")
        det_layout = QVBoxLayout(grp_det)
        det_desc = QLabel("Real-time object detection and tracking.")
        det_desc.setStyleSheet("color: #888888; font-size: 11px;")
        det_desc.setWordWrap(True)
        
        self.chk_enable_detector = QCheckBox("Enable YOLO26", self)
        self.chk_enable_detector.setChecked(False)
        self.chk_enable_detector.setStyleSheet("color: #888888; font-weight: bold; font-size: 12px;")
        
        status_det_layout = QHBoxLayout()
        self.lbl_detector_status = QLabel("Status: Not Loaded")
        self.lbl_detector_status.setStyleSheet("color: #c62828; font-family: monospace; font-size: 11px;")
        self.lbl_detector_device = QLabel("Device: CPU")
        self.lbl_detector_device.setStyleSheet("color: #aaaaaa; font-family: monospace; font-size: 11px;")
        status_det_layout.addWidget(self.lbl_detector_status)
        status_det_layout.addWidget(self.lbl_detector_device)
        
        form_det = QFormLayout()
        self.edit_detector_path = QLineEdit(self)
        self.edit_detector_path.setPlaceholderText("Enter YOLO folder path...")
        self.edit_detector_path.setStyleSheet("padding: 4px; background-color: #222222; color: white; font-size: 11px;")
        
        self.btn_load_detector = QPushButton("Load Detector", self)
        self.btn_load_detector.setStyleSheet("""
            QPushButton {
                background-color: #2e7d32; color: white; font-weight: bold; padding: 6px; border-radius: 4px; font-size: 12px;
            }
            QPushButton:hover { background-color: #388e3c; }
            QPushButton:disabled { background-color: #444444; color: #888888; }
        """)
        form_det.addRow(QLabel("Path:"), self.edit_detector_path)
        
        det_layout.addWidget(det_desc)
        det_layout.addWidget(self.chk_enable_detector)
        det_layout.addLayout(status_det_layout)
        det_layout.addLayout(form_det)
        det_layout.addWidget(self.btn_load_detector)
        layout.addWidget(grp_det)

        layout.addStretch()

    def setup_vision_tab(self):
        layout = QVBoxLayout(self.tab_vision)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(12)

        # Stream Control Group
        grp_stream = QGroupBox("Webcam Stream Control")
        stream_layout = QVBoxLayout(grp_stream)
        
        self.btn_start_camera = QPushButton("Start Camera", self)
        self.btn_start_camera.setStyleSheet("background-color: #2e7d32; color: white; font-weight: bold; padding: 8px; border-radius: 4px;")
        self.btn_stop_camera = QPushButton("Stop Camera", self)
        self.btn_stop_camera.setStyleSheet("background-color: #c62828; color: white; font-weight: bold; padding: 8px; border-radius: 4px;")
        self.btn_stop_camera.setEnabled(False)
        
        stream_layout.addWidget(self.btn_start_camera)
        stream_layout.addWidget(self.btn_stop_camera)
        layout.addWidget(grp_stream)

        # Analysis Trigger Group
        grp_trigger = QGroupBox("Scene Inference")
        trigger_layout = QVBoxLayout(grp_trigger)
        trigger_layout.setSpacing(8)

        self.btn_analyze = QPushButton("Analyze Current Frame", self)
        self.btn_analyze.setStyleSheet("""
            QPushButton { background-color: #e65100; color: white; font-weight: bold; padding: 10px; border-radius: 4px; }
            QPushButton:hover { background-color: #f57c00; }
            QPushButton:disabled { background-color: #444444; color: #888888; }
        """)
        self.btn_analyze.setEnabled(False)
        
        self.chk_live_mode = QCheckBox("Live Response Mode", self)
        self.chk_live_mode.setEnabled(False)
        self.chk_live_mode.setStyleSheet("color: white; font-weight: bold;")
        
        interval_layout = QHBoxLayout()
        interval_label = QLabel("Interval:")
        self.spin_interval = QSpinBox(self)
        self.spin_interval.setRange(1, 60)
        self.spin_interval.setValue(3)
        self.spin_interval.setSuffix(" sec")
        self.spin_interval.setEnabled(False)
        self.spin_interval.setStyleSheet("padding: 2px; background-color: #222222; color: white;")
        interval_layout.addWidget(interval_label)
        interval_layout.addWidget(self.spin_interval)
        
        trigger_layout.addWidget(self.btn_analyze)
        trigger_layout.addWidget(self.chk_live_mode)
        trigger_layout.addLayout(interval_layout)
        layout.addWidget(grp_trigger)

        # Camera Settings Placeholder Group
        grp_settings = QGroupBox("Camera Settings")
        settings_layout = QFormLayout(grp_settings)
        combo_res = QComboBox(self)
        combo_res.addItems(["1280x720 (HD)", "1920x1080 (FHD)"])
        combo_res.setEnabled(False)
        settings_layout.addRow(QLabel("Resolution:"), combo_res)
        layout.addWidget(grp_settings)

        layout.addStretch()

    def setup_fusion_tab(self):
        layout = QVBoxLayout(self.tab_fusion)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(12)

        grp_fusion_ctrl = QGroupBox("YOLO → Qwen Fusion")
        fusion_layout = QVBoxLayout(grp_fusion_ctrl)
        
        # Pipeline logic details
        pipeline_lbl = QLabel(
            "Pipeline:\n"
            "Camera Frame → YOLO26 → Detection Results\n"
            "→ Fusion Layer → Qwen2.5-VL → Response"
        )
        pipeline_lbl.setStyleSheet("color: #888888; font-family: monospace; font-size: 10px; margin-bottom: 5px;")
        pipeline_lbl.setWordWrap(True)
        
        self.chk_enable_fusion = QCheckBox("Enable Fusion", self)
        self.chk_enable_fusion.setStyleSheet("color: #007acc; font-weight: bold; font-size: 12px;")
        
        self.lbl_fusion_status = QLabel("Fusion Status: Disabled")
        self.lbl_fusion_status.setStyleSheet("color: #888888; font-family: monospace; font-size: 11px;")
        
        self.lbl_detection_count = QLabel("Detection Count: 0 Objects")
        self.lbl_detection_count.setStyleSheet("color: #888888; font-family: monospace; font-size: 11px;")
        
        fusion_layout.addWidget(pipeline_lbl)
        fusion_layout.addWidget(self.chk_enable_fusion)
        fusion_layout.addWidget(self.lbl_fusion_status)
        fusion_layout.addWidget(self.lbl_detection_count)
        layout.addWidget(grp_fusion_ctrl)

        grp_preview = QGroupBox("Last Fused Prompt Preview")
        preview_layout = QVBoxLayout(grp_preview)
        
        self.txt_fused_preview = QTextEdit(self)
        self.txt_fused_preview.setReadOnly(True)
        self.txt_fused_preview.setPlaceholderText(
            "Detected Objects:\n"
            "* Bottle (0.94)\n"
            "* Person (0.98)\n\n"
            "Question:\n"
            "Describe the scene using the detected objects."
        )
        self.txt_fused_preview.setStyleSheet("background-color: #1a1a1a; color: #aaaaaa; border: 1px solid #333333; font-family: monospace; font-size: 11px;")
        
        preview_layout.addWidget(self.txt_fused_preview)
        layout.addWidget(grp_preview)

        layout.addStretch()

    def setup_system_tab(self):
        layout = QVBoxLayout(self.tab_system)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(12)

        # PyTorch Diagnostics
        grp_gpu = QGroupBox("GPU & CUDA Diagnostics")
        gpu_layout = QFormLayout(grp_gpu)
        
        self.lbl_cuda = QLabel("CUDA Available: Checking...")
        self.lbl_cuda.setStyleSheet("font-weight: bold; color: #00ff00;")
        
        self.lbl_gpu_name = QLabel("Device: N/A")
        self.lbl_gpu_name.setStyleSheet("font-family: monospace; font-size: 11px;")
        
        gpu_layout.addRow(self.lbl_cuda)
        gpu_layout.addRow(self.lbl_gpu_name)
        layout.addWidget(grp_gpu)

        # Resource Utilization
        grp_resources = QGroupBox("Resource Utilization")
        res_layout = QVBoxLayout(grp_resources)
        
        self.lbl_vram_usage = QLabel("VRAM: 0.00 / 0.00 GB")
        self.bar_vram = QProgressBar(self)
        self.bar_vram.setRange(0, 100)
        self.bar_vram.setStyleSheet("QProgressBar { background-color: #1a1a1a; border: 1px solid #333333; text-align: center; } QProgressBar::chunk { background-color: #e65100; }")
        
        self.lbl_ram_usage = QLabel("System RAM: 0.00 / 0.00 GB")
        self.bar_ram = QProgressBar(self)
        self.bar_ram.setRange(0, 100)
        self.bar_ram.setStyleSheet("QProgressBar { background-color: #1a1a1a; border: 1px solid #333333; text-align: center; } QProgressBar::chunk { background-color: #007acc; }")
        
        res_layout.addWidget(self.lbl_vram_usage)
        res_layout.addWidget(self.bar_vram)
        res_layout.addWidget(self.lbl_ram_usage)
        res_layout.addWidget(self.bar_ram)
        layout.addWidget(grp_resources)

        # Thread Monitor Status
        grp_threads = QGroupBox("Execution Thread States")
        threads_layout = QFormLayout(grp_threads)
        
        self.lbl_state_camera = QLabel("Camera: [Stopped]")
        self.lbl_state_camera.setStyleSheet("color: #c62828;")
        
        self.lbl_state_worker = QLabel("Worker: [Idle]")
        self.lbl_state_worker.setStyleSheet("color: #00ff00;")
        
        self.lbl_state_live = QLabel("Live Scheduler: [Inactive]")
        self.lbl_state_live.setStyleSheet("color: #888888;")
        
        self.lbl_state_fusion = QLabel("Vision Fusion: [Disabled]")
        self.lbl_state_fusion.setStyleSheet("color: #888888;")
        
        threads_layout.addRow(self.lbl_state_camera)
        threads_layout.addRow(self.lbl_state_worker)
        threads_layout.addRow(self.lbl_state_live)
        threads_layout.addRow(self.lbl_state_fusion)
        layout.addWidget(grp_threads)

        # Performance Panel Metrics
        grp_perf = QGroupBox("Performance Benchmarks")
        perf_layout = QFormLayout(grp_perf)
        
        self.lbl_fps = QLabel("Camera FPS: 0.0")
        self.lbl_render_fps = QLabel("UI Render FPS: 0.0")
        self.lbl_inf_time = QLabel("Last Inference: 0.00s")
        self.lbl_avg_inf = QLabel("Avg Inference: 0.00s")
        self.lbl_worker_busy = QLabel("Workers: Qwen [Idle] | YOLO [Idle]")
        self.lbl_buffer_status = QLabel("Buffer Status: Empty")
        
        # Style metrics to make them look like workstation diagnostic logs
        for lbl in [self.lbl_fps, self.lbl_render_fps, self.lbl_inf_time, self.lbl_avg_inf, self.lbl_worker_busy, self.lbl_buffer_status]:
            lbl.setStyleSheet("font-family: monospace; font-size: 11px; color: #aaaaaa;")
        
        perf_layout.addRow(self.lbl_fps)
        perf_layout.addRow(self.lbl_render_fps)
        perf_layout.addRow(self.lbl_inf_time)
        perf_layout.addRow(self.lbl_avg_inf)
        perf_layout.addRow(self.lbl_worker_busy)
        perf_layout.addRow(self.lbl_buffer_status)
        layout.addWidget(grp_perf)

        layout.addStretch()

    # ----------------------------------------------------
    # CONTROLLER SETTERS
    # ----------------------------------------------------

    def get_vlm_path(self) -> str:
        return self.edit_vlm_path.text().strip()

    def set_vlm_path(self, path: str):
        self.edit_vlm_path.setText(path)

    def get_detector_path(self) -> str:
        return self.edit_detector_path.text().strip()

    def set_detector_path(self, path: str):
        self.edit_detector_path.setText(path)

    def setup_memory_tab(self):
        # Create a scroll area for the memory tab
        scroll = QScrollArea(self.tab_memory)
        scroll.setWidgetResizable(True)
        scroll.setStyleSheet("QScrollArea { border: none; background-color: transparent; }")
        
        scroll_content = QWidget()
        scroll_content.setStyleSheet("background-color: transparent;")
        layout = QVBoxLayout(scroll_content)
        layout.setContentsMargins(5, 5, 5, 5)
        layout.setSpacing(6)

        # Config & Status Group
        grp_mem_ctrl = QGroupBox("Memory Status & Controls")
        mem_layout = QVBoxLayout(grp_mem_ctrl)
        mem_layout.setSpacing(4)

        self.chk_enable_memory = QCheckBox("Enable Session Memory", self)
        self.chk_enable_memory.setStyleSheet("color: #007acc; font-weight: bold; font-size: 12px;")
        self.chk_enable_memory.setChecked(False)

        self.lbl_memory_status = QLabel("Memory Status: Disabled")
        self.lbl_memory_status.setStyleSheet("color: #888888; font-family: monospace; font-size: 11px;")

        self.lbl_last_memory_update = QLabel("Last Memory Update: N/A")
        self.lbl_last_memory_update.setStyleSheet("color: #888888; font-family: monospace; font-size: 11px;")

        mem_layout.addWidget(self.chk_enable_memory)
        mem_layout.addWidget(self.lbl_memory_status)
        mem_layout.addWidget(self.lbl_last_memory_update)
        layout.addWidget(grp_mem_ctrl)

        # Qwen Reasoning Diagnostics
        grp_diag = QGroupBox("Qwen Reasoning Diagnostics")
        diag_layout = QFormLayout(grp_diag)
        diag_layout.setSpacing(4)
        
        self.lbl_diag_tokens = QLabel("Raw Token Count: N/A")
        self.lbl_diag_length = QLabel("Response Length: N/A")
        self.lbl_diag_status = QLabel("Parse Status: N/A")
        self.lbl_diag_retries = QLabel("Retry Count: 0")
        self.lbl_diag_error = QLabel("Last Parsing Error: None")
        self.lbl_diag_error.setWordWrap(True)
        
        for lbl in [self.lbl_diag_tokens, self.lbl_diag_length, self.lbl_diag_status, self.lbl_diag_retries, self.lbl_diag_error]:
            lbl.setStyleSheet("font-family: monospace; font-size: 11px; color: #ffab00;")
            
        diag_layout.addRow(self.lbl_diag_tokens)
        diag_layout.addRow(self.lbl_diag_length)
        diag_layout.addRow(self.lbl_diag_status)
        diag_layout.addRow(self.lbl_diag_retries)
        diag_layout.addRow(self.lbl_diag_error)
        
        layout.addWidget(grp_diag)

        # Scene State JSON (Raw Qwen output)
        grp_scene_json = QGroupBox("Scene State JSON")
        json_layout = QVBoxLayout(grp_scene_json)
        self.txt_scene_json = QTextEdit(self)
        self.txt_scene_json.setReadOnly(True)
        self.txt_scene_json.setFixedHeight(120)
        self.txt_scene_json.setPlaceholderText("No Scene State JSON received yet...")
        self.txt_scene_json.setStyleSheet("background-color: #1a1a1a; color: #00e5ff; border: 1px solid #333333; font-family: monospace; font-size: 10px;")
        json_layout.addWidget(self.txt_scene_json)
        layout.addWidget(grp_scene_json)

        # Raw Observations (YOLO detections list)
        grp_raw_obs = QGroupBox("Raw Observations (YOLO)")
        raw_layout = QVBoxLayout(grp_raw_obs)
        self.txt_raw_observations = QTextEdit(self)
        self.txt_raw_observations.setReadOnly(True)
        self.txt_raw_observations.setFixedHeight(50)
        self.txt_raw_observations.setPlaceholderText("No raw YOLO detections yet...")
        self.txt_raw_observations.setStyleSheet("background-color: #1a1a1a; color: #888888; border: 1px solid #333333; font-family: monospace; font-size: 10px;")
        raw_layout.addWidget(self.txt_raw_observations)
        layout.addWidget(grp_raw_obs)

        # Current World State
        grp_world_state = QGroupBox("Current World State")
        world_layout = QVBoxLayout(grp_world_state)
        self.txt_world_state = QTextEdit(self)
        self.txt_world_state.setReadOnly(True)
        self.txt_world_state.setFixedHeight(60)
        self.txt_world_state.setPlaceholderText("No world state details yet...")
        self.txt_world_state.setStyleSheet("background-color: #1a1a1a; color: #00ff00; border: 1px solid #333333; font-family: monospace; font-size: 10px;")
        world_layout.addWidget(self.txt_world_state)
        layout.addWidget(grp_world_state)

        # Visibility Counters & Object Persistence Status
        grp_persistence = QGroupBox("Visibility Counters & Persistence")
        persistence_layout = QVBoxLayout(grp_persistence)
        self.txt_visibility_counters = QTextEdit(self)
        self.txt_visibility_counters.setReadOnly(True)
        self.txt_visibility_counters.setFixedHeight(60)
        self.txt_visibility_counters.setPlaceholderText("No persistence states tracked yet...")
        self.txt_visibility_counters.setStyleSheet("background-color: #1a1a1a; color: #aaaaaa; border: 1px solid #333333; font-family: monospace; font-size: 10px;")
        persistence_layout.addWidget(self.txt_visibility_counters)
        layout.addWidget(grp_persistence)

        # Recent Changes / Detected Events
        grp_changes = QGroupBox("Detected Events")
        changes_layout = QVBoxLayout(grp_changes)
        self.txt_recent_changes = QTextEdit(self)
        self.txt_recent_changes.setReadOnly(True)
        self.txt_recent_changes.setFixedHeight(60)
        self.txt_recent_changes.setPlaceholderText("No events detected...")
        self.txt_recent_changes.setStyleSheet("background-color: #1a1a1a; color: #ffab40; border: 1px solid #333333; font-family: monospace; font-size: 10px;")
        changes_layout.addWidget(self.txt_recent_changes)
        layout.addWidget(grp_changes)

        # Memory Statistics & Persistence Status
        grp_stats = QGroupBox("Memory Statistics")
        stats_layout = QVBoxLayout(grp_stats)
        self.txt_memory_stats = QTextEdit(self)
        self.txt_memory_stats.setReadOnly(True)
        self.txt_memory_stats.setFixedHeight(50)
        self.txt_memory_stats.setPlaceholderText("No stats compiled...")
        self.txt_memory_stats.setStyleSheet("background-color: #1a1a1a; color: #aaaaaa; border: 1px solid #333333; font-family: monospace; font-size: 10px;")
        stats_layout.addWidget(self.txt_memory_stats)
        layout.addWidget(grp_stats)

        # Action Buttons Layout
        btn_layout = QHBoxLayout()
        self.btn_clear_memory = QPushButton("Clear Memory", self)
        self.btn_clear_memory.setStyleSheet("background-color: #c62828; color: white; font-weight: bold; padding: 6px; border-radius: 4px; font-size: 11px; border: 1px solid #444444;")
        
        self.btn_export_memory = QPushButton("Export Log", self)
        self.btn_export_memory.setStyleSheet("background-color: #007acc; color: white; font-weight: bold; padding: 6px; border-radius: 4px; font-size: 11px; border: 1px solid #444444;")
        
        self.btn_memory_stats = QPushButton("Stats", self)
        self.btn_memory_stats.setStyleSheet("background-color: #333333; color: white; font-weight: bold; padding: 6px; border-radius: 4px; font-size: 11px; border: 1px solid #444444;")

        btn_layout.addWidget(self.btn_clear_memory)
        btn_layout.addWidget(self.btn_export_memory)
        btn_layout.addWidget(self.btn_memory_stats)
        layout.addLayout(btn_layout)

        layout.addStretch()

        scroll.setWidget(scroll_content)
        
        # Set the scroll area as the main layout of the tab
        main_tab_layout = QVBoxLayout(self.tab_memory)
        main_tab_layout.setContentsMargins(0, 0, 0, 0)
        main_tab_layout.addWidget(scroll)
