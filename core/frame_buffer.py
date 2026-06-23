import threading
import time
import numpy as np

class FrameBufferManager:
    """A thread-safe frame buffer that holds exactly one frame (the latest)
    and its capture timestamp. Older frames are discarded automatically.
    """
    def __init__(self):
        self._lock = threading.Lock()
        self._latest_frame = None
        self._timestamp = 0.0

    def set_frame(self, frame: np.ndarray):
        """Thread-safe update of the latest frame and its capture timestamp."""
        if frame is None:
            return
        with self._lock:
            # Copy the frame array to avoid shared memory mutation issues
            self._latest_frame = frame.copy()
            self._timestamp = time.time()

    def get_frame(self) -> tuple[np.ndarray, float]:
        """Thread-safe retrieval of the latest frame copy and its capture timestamp."""
        with self._lock:
            if self._latest_frame is None:
                return None, 0.0
            return self._latest_frame.copy(), self._timestamp

    def clear(self):
        """Thread-safe clear of the buffer."""
        with self._lock:
            self._latest_frame = None
            self._timestamp = 0.0
