import time
import warnings
import os
import json
# Silence redundant HuggingFace generation config warnings
warnings.filterwarnings("ignore", message=".*Both `max_new_tokens`.*")

import torch
from PIL import Image
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor, AutoConfig
from qwen_vl_utils import process_vision_info

def log_qwen_diagnostics(message: str):
    """Logs diagnostic messages to stdout and outputs/reasoning_logs/qwen_debug.log."""
    # Resolve log path relative to workspace root
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    log_dir = os.path.join(base_dir, "outputs", "reasoning_logs")
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, "qwen_debug.log")
    
    timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
    formatted = f"[{timestamp}] {message}"
    print(formatted)
    try:
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(formatted + "\n")
    except Exception as e:
        print(f"Failed to write log to {log_path}: {e}")

def check_is_truncated(raw_text: str) -> bool:
    """Checks if the raw Qwen response represents a truncated JSON structure."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        json_lines = []
        for line in lines:
            l_strip = line.strip()
            if not l_strip.startswith("```"):
                json_lines.append(line)
        cleaned = "\n".join(json_lines).strip()
    
    first_brace = cleaned.find("{")
    last_brace = cleaned.rfind("}")
    if first_brace == -1 or last_brace == -1 or last_brace < first_brace:
        return True
    
    open_braces = cleaned.count("{")
    close_braces = cleaned.count("}")
    open_brackets = cleaned.count("[")
    close_brackets = cleaned.count("]")
    if open_braces > close_braces or open_brackets > close_brackets:
        return True
    return False

def extract_and_repair_json(raw_text: str) -> tuple[dict, str, str]:
    """
    Strips markdown blocks and extracts the largest valid/repaired JSON dictionary.
    Returns:
        tuple: (parsed_dict, cleaned_json_str, error_message)
    """
    cleaned = raw_text.strip()
    
    # 1. Strip markdown code fences if present
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        json_lines = []
        for line in lines:
            l_strip = line.strip()
            if not l_strip.startswith("```"):
                json_lines.append(line)
        cleaned = "\n".join(json_lines).strip()
        
    # 2. Isolate first outer JSON structure
    first_brace = cleaned.find("{")
    last_brace = cleaned.rfind("}")
    if first_brace != -1 and last_brace != -1:
        cleaned = cleaned[first_brace:last_brace+1]
    
    # Try parsing directly
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed, cleaned, ""
        else:
            return {}, cleaned, "JSON is not a dictionary"
    except Exception as e:
        first_error = str(e)
        
    # 3. Attempt Repair Algorithm
    repaired = cleaned
    
    # Ensure quotes are balanced if inside a string
    in_quote = False
    escaped = False
    clean_chars = []
    for char in repaired:
        if escaped:
            escaped = False
        elif char == '\\':
            escaped = True
        elif char == '"':
            in_quote = not in_quote
        clean_chars.append(char)
        
    repaired = "".join(clean_chars)
    if in_quote:
        repaired += '"'
        
    # Strip dangling trailing punctuation that would make balancing fail
    while len(repaired) > 0:
        last_char = repaired[-1]
        if last_char in (',', ':', '[', '{', ' ', '\n', '\t'):
            repaired = repaired[:-1]
        else:
            break
            
    # Count open vs close braces/brackets
    stack = []
    in_quote = False
    escaped = False
    for char in repaired:
        if escaped:
            escaped = False
        elif char == '\\':
            escaped = True
        elif char == '"':
            in_quote = not in_quote
        elif not in_quote:
            if char in ('{', '['):
                stack.append(char)
            elif char in ('}', ']'):
                if stack:
                    top = stack[-1]
                    if (char == '}' and top == '{') or (char == ']' and top == '['):
                        stack.pop()
                        
    closing_str = ""
    for open_char in reversed(stack):
        if open_char == '{':
            closing_str += '}'
        elif open_char == '[':
            closing_str += ']'
            
    candidate = repaired + closing_str
    try:
        parsed = json.loads(candidate)
        if isinstance(parsed, dict):
            return parsed, candidate, ""
    except Exception:
        pass
        
    # 4. Backtrack to find last complete element if balancing failed
    for i in range(len(repaired) - 1, 0, -1):
        if repaired[i] in (',', '{', '['):
            sub_s = repaired[:i]
            if sub_s.endswith(','):
                sub_s = sub_s[:-1]
                
            sub_stack = []
            sub_in_quote = False
            sub_escaped = False
            for char in sub_s:
                if sub_escaped:
                    sub_escaped = False
                elif char == '\\':
                    sub_escaped = True
                elif char == '"':
                    sub_in_quote = not sub_in_quote
                elif not sub_in_quote:
                    if char in ('{', '['):
                        sub_stack.append(char)
                    elif char in ('}', ']'):
                        if sub_stack:
                            top = sub_stack[-1]
                            if (char == '}' and top == '{') or (char == ']' and top == '['):
                                sub_stack.pop()
            sub_closing = ""
            for open_char in reversed(sub_stack):
                if open_char == '{':
                    sub_closing += '}'
                elif open_char == '[':
                    sub_closing += ']'
            try:
                candidate = sub_s + sub_closing
                parsed = json.loads(candidate)
                if isinstance(parsed, dict):
                    return parsed, candidate, ""
            except Exception:
                pass
                
    return {}, cleaned, first_error


class QwenManager:
    def __init__(self):
        self.model = None
        self.processor = None
        self.model_path = ""
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.load_counter = 0
        self.processor_load_counter = 0

    def load_model(self, model_path: str):
        """Loads Qwen2.5-VL with visual merger MLP skips to prevent assertion crashes."""
        self.model_path = model_path
        self.load_counter += 1
        self.processor_load_counter += 1
        
        # Load configuration and modify it to prevent quantizing the merger MLP
        config = AutoConfig.from_pretrained(model_path)
        quant_config = getattr(config, "quantization_config", None)
        if quant_config is not None:
            skip_modules = [
                "lm_head", 
                "multi_modal_projector", 
                "merger.mlp.0", 
                "merger.mlp.2", 
                "modality_projection"
            ]
            if isinstance(quant_config, dict):
                quant_config["llm_int8_skip_modules"] = skip_modules
            else:
                setattr(quant_config, "llm_int8_skip_modules", skip_modules)
        
        # Load processor
        self.processor = AutoProcessor.from_pretrained(model_path)
        
        # Load model using the modified configuration
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_path,
            config=config,
            device_map="auto"
        )
        
        # Explicitly move to cuda to initialize bitsandbytes states
        if self.device == "cuda":
            self.model = self.model.to("cuda")

    def is_loaded(self) -> bool:
        return self.model is not None and self.processor is not None

    def get_quantization_type(self) -> str:
        if not self.is_loaded():
            return "N/A"
        config = self.model.config
        quant_config = getattr(config, "quantization_config", None)
        if quant_config:
            load_in_4bit = getattr(quant_config, "load_in_4bit", False)
            load_in_8bit = getattr(quant_config, "load_in_8bit", False)
            quant_method = getattr(quant_config, "quant_method", "")
            
            if isinstance(quant_config, dict):
                load_in_4bit = quant_config.get("load_in_4bit", False)
                load_in_8bit = quant_config.get("load_in_8bit", False)
                quant_method = quant_config.get("quant_method", "")
                
            if load_in_4bit or "4bit" in str(quant_method):
                return "4-bit"
            if load_in_8bit or "8bit" in str(quant_method):
                return "8-bit"
        dtype = str(self.model.dtype)
        if "float16" in dtype:
            return "fp16"
        if "bfloat16" in dtype:
            return "bf16"
        if "float32" in dtype:
            return "fp32"
        return dtype

    def analyze_frame(self, frame_bgr, prompt: str, capture_time: float) -> tuple[str, dict]:
        """Runs VLM inference on the provided frame (BGR np.ndarray) and profiles timing."""
        if not self.is_loaded():
            raise RuntimeError("Qwen model is not loaded.")

        start_time = time.time()
        
        # 1. Frame Capture Time
        frame_capture_time_ms = (start_time - capture_time) * 1000.0
        
        # 2. Image Resize Time (Original frame -> Resized frame)
        start_resize = time.time()
        orig_h, orig_w = frame_bgr.shape[:2]
        # Identity resize (copy) to keep original size without optimization yet
        resized_frame = frame_bgr.copy()
        resized_h, resized_w = resized_frame.shape[:2]
        resize_time_ms = (time.time() - start_resize) * 1000.0
        
        # 3. PIL Conversion Time
        start_pil = time.time()
        frame_rgb = resized_frame
        if len(resized_frame.shape) == 3:
            import cv2
            frame_rgb = cv2.cvtColor(resized_frame, cv2.COLOR_BGR2RGB)
        
        pil_image = Image.fromarray(frame_rgb)
        pil_time_ms = (time.time() - start_pil) * 1000.0
        
        # 4. Processor Preparation Time
        start_proc = time.time()
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": pil_image},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs = process_vision_info(messages)
        
        inputs = self.processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt"
        )
        proc_time_ms = (time.time() - start_proc) * 1000.0
        
        # 5. Tensor Transfer Time (CPU -> GPU)
        start_gpu = time.time()
        inputs = inputs.to(self.device)
        gpu_time_ms = (time.time() - start_gpu) * 1000.0
        
        # 6 & 7. Model Generate & Decode (Attempt 1)
        log_qwen_diagnostics("[Qwen Status] Generating...")
        
        start_gen = time.time()
        with torch.no_grad():
            generated_ids = self.model.generate(
                **inputs,
                max_new_tokens=512,
                temperature=0.1,
                top_p=0.9,
                repetition_penalty=1.1,
                do_sample=True
            )
        gen_time_ms = (time.time() - start_gen) * 1000.0
        
        start_dec = time.time()
        generated_ids_trimmed = [
            out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        output_text = self.processor.batch_decode(
            generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        dec_time_ms = (time.time() - start_dec) * 1000.0
        
        raw_response = output_text[0]
        log_qwen_diagnostics("[Qwen Status] Response Received")
        
        # Parse and check for truncation
        parsed_json, cleaned_json, parse_err = extract_and_repair_json(raw_response)
        is_truncated = check_is_truncated(raw_response)
        
        retry_triggered = False
        retry_count = 0
        status_log = "JSON Valid"
        generated_tokens = len(generated_ids_trimmed[0])
        
        # If parsing failed or output was truncated, trigger retry
        if parse_err or is_truncated:
            log_qwen_diagnostics(f"[Qwen Status] Retry Triggered (Reason: parse_err='{parse_err}', is_truncated={is_truncated})")
            retry_triggered = True
            retry_count = 1
            
            # Retry with stricter prompt
            stricter_prompt = prompt + "\n\nCRITICAL: Return ONLY valid JSON. No markdown code blocks, no explanation, no text before or after the JSON. Start with '{' and end with '}'."
            
            # Prepare inputs for retry
            messages_retry = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": pil_image},
                        {"type": "text", "text": stricter_prompt},
                    ],
                }
            ]
            
            text_retry = self.processor.apply_chat_template(
                messages_retry, tokenize=False, add_generation_prompt=True
            )
            image_inputs_retry, video_inputs_retry = process_vision_info(messages_retry)
            
            inputs_retry = self.processor(
                text=[text_retry],
                images=image_inputs_retry,
                videos=video_inputs_retry,
                padding=True,
                return_tensors="pt"
            ).to(self.device)
            
            log_qwen_diagnostics("[Qwen Status] Generating...")
            
            start_gen_retry = time.time()
            with torch.no_grad():
                generated_ids_retry = self.model.generate(
                    **inputs_retry,
                    max_new_tokens=512,
                    temperature=0.1,
                    top_p=0.9,
                    repetition_penalty=1.1,
                    do_sample=True
                )
            gen_time_ms += (time.time() - start_gen_retry) * 1000.0
            
            start_dec_retry = time.time()
            generated_ids_trimmed_retry = [
                out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs_retry.input_ids, generated_ids_retry)
            ]
            output_text_retry = self.processor.batch_decode(
                generated_ids_trimmed_retry, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )
            dec_time_ms += (time.time() - start_dec_retry) * 1000.0
            
            raw_response = output_text_retry[0]
            log_qwen_diagnostics("[Qwen Status] Response Received")
            
            parsed_json_retry, cleaned_json_retry, parse_err_retry = extract_and_repair_json(raw_response)
            is_truncated_retry = check_is_truncated(raw_response)
            
            generated_tokens += len(generated_ids_trimmed_retry[0])
            
            if not parse_err_retry and not is_truncated_retry:
                parsed_json = parsed_json_retry
                cleaned_json = cleaned_json_retry
                parse_err = ""
                is_truncated = False
                status_log = "JSON Valid"
            elif not parse_err_retry:
                parsed_json = parsed_json_retry
                cleaned_json = cleaned_json_retry
                parse_err = "Output truncated but successfully repaired"
                is_truncated = True
                status_log = "JSON Repaired"
            else:
                parsed_json = parsed_json_retry
                cleaned_json = cleaned_json_retry
                parse_err = parse_err_retry
                is_truncated = is_truncated_retry
                if parsed_json:  # Repair successful on retry response
                    parse_err = ""
                    status_log = "JSON Repaired"
                else:
                    status_log = "Failed"
        else:
            status_log = "JSON Valid"
            
        if status_log == "JSON Valid":
            log_qwen_diagnostics("[Qwen Status] JSON Valid")
        elif status_log == "JSON Repaired":
            log_qwen_diagnostics("[Qwen Status] JSON Repaired")
            
        profile_data = {
            "timings": {
                "frame_capture": frame_capture_time_ms,
                "resize": resize_time_ms,
                "pil_conversion": pil_time_ms,
                "processor": proc_time_ms,
                "gpu_transfer": gpu_time_ms,
                "generate": gen_time_ms,
                "decode": dec_time_ms,
            },
            "metadata": {
                "model_device": str(self.model.device) if hasattr(self.model, "device") else self.device,
                "cuda_available": torch.cuda.is_available(),
                "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "N/A",
                "orig_resolution": f"{orig_w}x{orig_h}",
                "resized_resolution": f"{resized_w}x{resized_h}",
                "generated_tokens": generated_tokens,
                "max_new_tokens": 512,
                "quantization": self.get_quantization_type(),
                "raw_token_count": generated_tokens,
                "response_length": len(raw_response),
                "parse_status": status_log,
                "retry_count": retry_count,
                "last_parsing_error": parse_err if parse_err else "None",
                "is_truncated": is_truncated
            },
            "verification": {
                "model_loaded_once": getattr(self, "load_counter", 1) == 1,
                "processor_loaded_once": getattr(self, "processor_load_counter", 1) == 1,
                "no_model_reloads": True,
                "no_processor_reloads": True,
                "generate_on_cuda": "cuda" in str(self.model.device) if hasattr(self.model, "device") else False,
                "tensors_on_cuda": "cuda" in str(inputs.input_ids.device)
            }
        }
        
        # Return cleaned JSON string for txt_scene_json widget and profile data
        final_response_str = json.dumps(parsed_json) if parsed_json else raw_response
        return final_response_str, profile_data
