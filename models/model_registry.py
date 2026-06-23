class ModelRegistry:
    def __init__(self):
        # A dictionary mapping model identifiers to metadata
        self._registry = {}
        self._active_model_id = None
        self._active_manager = None
        
        # Populate defaults
        self.register_model(
            model_id="qwen2.5-vl-3b-4bit",
            display_name="Qwen2.5-VL-3B-Instruct (4-Bit)",
            model_type="vlm",
            default_path=r"D:\AI\models\Qwen2.5-VL-3B-4bit"
        )
        self.register_model(
            model_id="yolo26",
            display_name="YOLO26 Object Detector",
            model_type="detector",
            default_path=r"D:\OneDrive\Documents\VS Code Projects\Python Programming\computer vision\yolo projects\models\yolo26.pt"
        )

    def register_model(self, model_id: str, display_name: str, model_type: str, default_path: str):
        self._registry[model_id] = {
            "id": model_id,
            "display_name": display_name,
            "type": model_type,
            "default_path": default_path
        }

    def get_available_models(self) -> list[dict]:
        """Returns metadata list of all registered models."""
        return list(self._registry.values())

    def get_model_info(self, model_id: str) -> dict:
        return self._registry.get(model_id, {})
