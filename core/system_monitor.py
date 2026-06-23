import time
import torch
import psutil
from PySide6.QtCore import QThread, Signal

class SystemMonitor(QThread):
    """Background service thread that periodically monitors GPU, CPU, VRAM, and RAM utilization."""
    metrics_updated = Signal(dict)

    def __init__(self, interval_sec: float = 1.5):
        super().__init__()
        self.interval_sec = interval_sec
        self.running = False

    def run(self):
        self.running = True
        
        # Determine GPU Model Name statically once
        cuda_available = torch.cuda.is_available()
        gpu_name = "N/A"
        if cuda_available:
            try:
                gpu_name = torch.cuda.get_device_name(0)
            except Exception:
                gpu_name = "CUDA GPU (Unknown)"
        else:
            gpu_name = "None (Using CPU)"

        while self.running:
            try:
                # 1. System RAM Utilization
                virtual_mem = psutil.virtual_memory()
                ram_total = virtual_mem.total / (1024 ** 3)
                ram_used = virtual_mem.used / (1024 ** 3)
                cpu_usage = psutil.cpu_percent()

                # 2. VRAM Utilization (using torch native calls)
                vram_total = 0.0
                vram_used = 0.0
                if cuda_available:
                    try:
                        free_vram, total_vram = torch.cuda.mem_get_info()
                        vram_total = total_vram / (1024 ** 3)
                        vram_used = (total_vram - free_vram) / (1024 ** 3)
                    except Exception:
                        pass

                # Emit dictionary payload
                metrics = {
                    "cuda_available": cuda_available,
                    "gpu_name": gpu_name,
                    "cpu_usage_pct": cpu_usage,
                    "ram_total_gb": ram_total,
                    "ram_used_gb": ram_used,
                    "vram_total_gb": vram_total,
                    "vram_used_gb": vram_used
                }
                self.metrics_updated.emit(metrics)

            except Exception:
                pass

            # Sleep in increments to react quickly to stop signal
            slept = 0.0
            while self.running and slept < self.interval_sec:
                time.sleep(0.1)
                slept += 0.1

    def stop(self):
        self.running = False
        self.wait()
