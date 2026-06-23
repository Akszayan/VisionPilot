# VisionPilot

VisionPilot is a premium, production-grade perception-action workstation that combines real-time **YOLOv8** object detection with **Qwen2.5-VL** visual language modeling (VLM) reasoning. It constructs a structured, persistent semantic memory of the physical environment, tracks state transitions, and displays detailed scene insights in a modern dark-themed dashboard.

## 🔬 Edge Computing, Telemetry & VLM Experimentation

VisionPilot is designed as an experimental workstation to measure, profile, and evaluate the feasibility of running Visual Language Models (VLMs) on resource-constrained edge computing devices for physical AI.

Running large-scale visual models at the edge introduces substantial latency challenges (often several seconds per reasoning step). This project serves as a telemetry platform to:
- **Profile VLM Overhead**: Capture the exact millisecond breakdown of VLM inference stages (image prep, token generation, model decoding, and JSON repair latencies).
- **Evaluate Semantic Utility**: Analyze whether the high semantic reasoning capability of VLMs (detecting posture transitions, human-object actions, and spatial relations) is genuinely helpful and worth the computational tradeoff compared to lightweight, bounding-box-only object detection (YOLO).
- **Optimize Edge Performance**: Experiment with token constraints, model quantization (e.g. 4-bit vs fp16), and prompt structure to optimize edge throughput for real-time physical AI agents.

---

## 🌟 Key Features

### 1. Dual-Model Perception & Fusion
- **YOLOv8 Real-time Detection**: Captures fast bounding-box detections (coordinates and confidence scores) of objects.
- **Qwen2.5-VL Scene Reasoning**: Analyzes visual contexts for high-level semantic understanding.
- **Sensor Fusion**: Injects YOLO real-time detections into the Qwen context to enhance visual classification accuracy and locate entities.

### 2. Structured Scene State Extraction
- Prompts Qwen to output a strict, machine-readable JSON structure detailing:
  - **Scene Summary**: A concise description of the frame.
  - **Objects**: Entities present with attributes, posture (`sitting`, `standing`, `walking`, `lying`), actions, and local relationships.
  - **Spatial Relations**: Delineates objects' positions relative to each other.
  - **Interactions**: Identifies human-object activities (e.g. `person holding phone`).
  - **Scene Changes**: Captures dynamic activities.

### 3. Robust JSON Recovery & Repair Pipeline
- **Auto-Cleaning**: Strips markdown wrappers (` ```json `), trailing explanations, or leading text.
- **Brace Balancing**: Automatically detects truncated outputs and closes open braces/brackets.
- **Backtrack Pruning**: Backtracks line-by-line or char-by-char to find the largest valid sub-JSON block.
- **Automatic Retry**: If the output is truncated or invalid, the pipeline triggers an automatic retry with stricter instructions, logging the occurrence and maintaining the last valid scene state as a safe fallback.

### 4. Perception Session Memory Manager
- Tracks entity visibility and persistence using missing cycle counters to prevent noise.
- Logs factual occurrences (e.g., `Person entered`, `Phone picked up`, `Posture changed from sitting to standing`).
- Generates rolling event logs and token-friendly memory summaries.

### 5. Diagnostics & Workstation Monitoring
- Visualizes real-time CUDA/VRAM usage, Camera FPS, UI Render FPS, and step-by-step inference profiles.
- Displays token diagnostics: **Raw Token Count**, **Response Length**, **Parse Status** (Valid/Repaired/Failed), **Retry Count**, and **Last Parsing Error**.

---

## 🏗️ Project Architecture

```mermaid
graph TD
    Frame[Camera Frame] --> YOLO[YOLOv8 Detector]
    Frame --> Qwen[Qwen2.5-VL VLM]
    YOLO -->|Detections Context| Qwen
    Qwen -->|Raw Response| Parser[JSON Extraction & Repair]
    Parser -->|Stricter Prompt Retry| Qwen
    Parser -->|Normalized JSON| Memory[Session Memory Manager]
    Parser -->|Fallback to Last Valid| Memory
    Memory -->|World State & Changes| UI[Analysis & Diagnostics Panel]
```

---

## 🚀 Setup & Installation

### Prerequisites
- Python 3.10+
- PyTorch (CUDA recommended)
- NVIDIA GPU (compatible with HuggingFace transformers and bitsandbytes quantization)

### Installation
1. Clone this repository:
   ```bash
   git clone https://github.com/Akszayan/VisionPilot.git
   cd VisionPilot
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Install PySide6 and OpenCV dependencies if not present.

### Running the Workstation
Launch the main application dashboard:
```bash
python main.py
```

1. **Load Models**: Go to the **MODELS** tab, enter the paths to your local YOLOv8 weights and your quantized Qwen2.5-VL directory, then click **Load**.
2. **Start Camera**: Go to the **VISION** tab and click **Start Camera**.
3. **Run Analysis**: Use **Analyze Frame** for manual reasoning, or enable **Live Mode** to trigger the scheduler at configurable intervals.
4. **Monitor Memory**: Observe semantic world-state changes and diagnostic details on the **MEMORY** tab.
