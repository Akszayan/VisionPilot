import time
import os
import threading

class SessionMemoryManager:
    """Professional perception-memory manager that maintains world state,
    tracks entity visibility and persistence, and generates optimized summaries.
    """
    def __init__(self, max_entries: int = 100):
        self._max_entries = max_entries
        self._lock = threading.Lock()
        
        # Perception World State
        self.world_state = {}              # Dict tracking target state (Visible, Temporarily Hidden, Lost)
        self.persistence_counters = {}     # Missing cycle counters for each object class
        self.visibility_counters = {}      # Visible frame counters for each object class
        self._entity_states = {}           # Detailed posture, actions, relationships of tracked entities
        self.recent_changes = []           # List of detected factual changes
        self.entries = []                  # Chronological change logs
        self.environment = "Unknown"       # Indoor / Outdoor classification
        self.environment_lighting = "unknown"
        
        # Stabilization tracking
        self.env_type_history = []         # Rolling window of environment types
        self.env_lighting_history = []     # Rolling window of environment lighting
        
        self.total_scene_changes_detected = 0
        self.state = "Empty"
        self.last_update_time = "N/A"
        self.start_time = time.time()
        
        # Dynamic tracked target list (starts empty, populated dynamically)
        self.targets = []

    def add_entry(self, source: str, text: str, entry_type: str = "observation"):
        """Adds a compact entry to the rolling memory log."""
        timestamp = time.strftime("%H:%M:%S")
        entry = {
            "timestamp": timestamp,
            "source": source,
            "text": text,
            "type": entry_type
        }
        with self._lock:
            self.entries.append(entry)
            self.state = "Active"
            self.last_update_time = timestamp
            if len(self.entries) > self._max_entries:
                self.entries.pop(0)

    def update_pipeline(self, scene_state: dict) -> list[str]:
        """Perception & Memory Layers: Update persistence states and track environment/entity changes dynamically."""
        timestamp = time.strftime("%H:%M:%S")
        changes = []

        # Parse environment
        env_data = scene_state.get("environment") or {}
        new_env_type = env_data.get("type") or "unknown"
        new_env_lighting = env_data.get("lighting") or "unknown"
        
        # Parse entities (supporting both "objects" and "entities" keys)
        entities_list = scene_state.get("objects") or scene_state.get("entities") or []
        
        # Create dict of current entities mapping by dynamic key
        current_entities = {}
        type_counts = {}
        for ent in entities_list:
            ent_type = ent.get("type", "unknown").lower().strip()
            if not ent_type:
                ent_type = "unknown"
            type_counts[ent_type] = type_counts.get(ent_type, 0) + 1

        seen_counts = {}
        for ent in entities_list:
            ent_type = ent.get("type", "unknown").lower().strip()
            if not ent_type:
                ent_type = "unknown"
            if type_counts[ent_type] > 1:
                seen_counts[ent_type] = seen_counts.get(ent_type, 0) + 1
                key = f"{ent_type}_{seen_counts[ent_type]}"
            else:
                key = ent_type
            
            current_entities[key] = {
                "type": ent_type,
                "attributes": ent.get("attributes") or {},
                "posture": ent.get("posture") or "unknown",
                "actions": ent.get("actions") or [],
                "relationships": ent.get("relationships") or ent.get("relations") or []
            }

        with self._lock:
            self.last_update_time = timestamp
            
            # Establish baseline if state is Empty
            if self.state == "Empty":
                self.state = "Baseline Established"
                
                # Set environment baseline
                self.environment = new_env_type.capitalize()
                self.environment_lighting = new_env_lighting.lower()
                
                self.env_type_history.append(new_env_type.lower())
                self.env_lighting_history.append(new_env_lighting.lower())
                
                # Set entities baseline
                for key, ent in current_entities.items():
                    if key not in self.targets:
                        self.targets.append(key)
                    self.world_state[key] = "Visible"
                    self.visibility_counters[key] = 1
                    self.persistence_counters[key] = 0
                    
                    self._entity_states[key] = {
                        "posture": ent["posture"],
                        "actions": ent["actions"],
                        "relationships": ent["relationships"],
                        "attributes": ent["attributes"]
                    }
                
                # Mark other known targets as Absent
                for target in self.targets:
                    if target not in current_entities:
                        self.world_state[target] = "Absent"
                        self.visibility_counters[target] = 0
                        self.persistence_counters[target] = 0
                
                baseline_str = "Baseline observations established."
                self.entries.append({
                    "timestamp": timestamp,
                    "source": "Perception",
                    "text": baseline_str,
                    "type": "observation"
                })
                return [baseline_str]

            # Compare and detect changes with stabilization
            # 1. Update Environment with 3 consecutive confirmations
            if new_env_type != "unknown":
                self.env_type_history.append(new_env_type.lower())
                if len(self.env_type_history) > 3:
                    self.env_type_history.pop(0)
                
                if len(self.env_type_history) == 3 and len(set(self.env_type_history)) == 1:
                    stable_env_type = self.env_type_history[0]
                    old_env_type = self.environment.lower()
                    if old_env_type != stable_env_type:
                        changes.append(f"Environment changed from {old_env_type} to {stable_env_type}.")
                        self.environment = stable_env_type.capitalize()

            if new_env_lighting != "unknown":
                self.env_lighting_history.append(new_env_lighting.lower())
                if len(self.env_lighting_history) > 3:
                    self.env_lighting_history.pop(0)
                
                if len(self.env_lighting_history) == 3 and len(set(self.env_lighting_history)) == 1:
                    stable_lighting = self.env_lighting_history[0]
                    old_lighting = self.environment_lighting.lower()
                    if old_lighting != stable_lighting:
                        changes.append(f"Environment lighting changed from {old_lighting} to {stable_lighting}.")
                        self.environment_lighting = stable_lighting

            # 2. Track entity appearances, disappears and detail changes
            for key, ent in current_entities.items():
                if key not in self.targets:
                    self.targets.append(key)
                
                old_status = self.world_state.get(key, "Absent")
                is_person = key.startswith("person")
                
                if old_status in ("Absent", "Lost"):
                    if is_person:
                        changes.append("Person entered.")
                    else:
                        changes.append(f"{key.capitalize()} appeared.")
                    self.world_state[key] = "Visible"
                    self.persistence_counters[key] = 0
                    self.visibility_counters[key] = self.visibility_counters.get(key, 0) + 1
                    self._entity_states[key] = {
                        "posture": ent["posture"],
                        "actions": ent["actions"],
                        "relationships": ent["relationships"],
                        "attributes": ent["attributes"]
                    }
                else:
                    # Target was already visible or temporarily hidden
                    self.world_state[key] = "Visible"
                    self.persistence_counters[key] = 0
                    self.visibility_counters[key] = self.visibility_counters.get(key, 0) + 1
                    
                    prev_details = self._entity_states.get(key, {})
                    
                    # Posture Change (track only standing, sitting, walking, lying)
                    old_posture = prev_details.get("posture", "unknown").lower().strip()
                    new_posture = ent["posture"].lower().strip()
                    valid_postures = {"standing", "sitting", "walking", "lying"}
                    if old_posture in valid_postures and new_posture in valid_postures:
                        if old_posture != new_posture:
                            changes.append(f"{key.capitalize()} posture changed from {old_posture} to {new_posture}.")
                        
                    # Action Changes: Track actions independently, filter trivial ones, map holding_phone
                    old_actions = [a.lower().strip() for a in prev_details.get("actions", [])]
                    new_actions = [a.lower().strip() for a in ent["actions"]]
                    
                    trivial_actions = {"looking_at_camera", "in_front_of_camera", "camera_facing", "unknown", "null", ""}
                    filtered_old = {a for a in old_actions if a not in trivial_actions}
                    filtered_new = {a for a in new_actions if a not in trivial_actions}
                    
                    added_actions = filtered_new - filtered_old
                    removed_actions = filtered_old - filtered_new
                    
                    for action in added_actions:
                        if action == "holding_phone":
                            changes.append("Phone picked up.")
                        else:
                            changes.append(f"{key.capitalize()} started {action}.")
                            
                    for action in removed_actions:
                        if action == "holding_phone":
                            changes.append("Phone put down.")
                        else:
                            changes.append(f"{key.capitalize()} stopped {action}.")
                    
                    # Update details
                    self._entity_states[key] = {
                        "posture": ent["posture"],
                        "actions": ent["actions"],
                        "relationships": ent["relationships"],
                        "attributes": ent["attributes"]
                    }

            # 3. Track entities that are absent in current frame
            for target in list(self.targets):
                if target not in current_entities:
                    old_status = self.world_state.get(target, "Absent")
                    if old_status in ("Visible", "Temporarily Hidden"):
                        self.persistence_counters[target] = self.persistence_counters.get(target, 0) + 1
                        
                        if self.persistence_counters[target] >= 4:
                            self.world_state[target] = "Lost"
                            if target.startswith("person"):
                                changes.append("Person left.")
                            else:
                                changes.append(f"{target.capitalize()} disappeared.")
                        else:
                            self.world_state[target] = "Temporarily Hidden"

            if changes:
                self.state = "Active"
                self.total_scene_changes_detected += len(changes)
                for change in changes:
                    self.recent_changes.append(f"[{timestamp}] {change}")
                    self.entries.append({
                        "timestamp": timestamp,
                        "source": "Pipeline",
                        "text": change,
                        "type": "change"
                    })
                if len(self.recent_changes) > 20:
                    self.recent_changes.pop(0)
            else:
                changes = ["No significant changes"]

            if len(self.entries) > self._max_entries:
                self.entries.pop(0)

            return changes

    def get_summary(self) -> str:
        """Generates a highly optimized token-friendly summary of the current World State and Recent Changes."""
        with self._lock:
            if self.state == "Empty":
                return "Memory Summary: No observations recorded yet."

            summary = ["Memory Summary:"]
            active = []
            for target in self.targets:
                state = self.world_state.get(target, "Absent")
                if state in ("Visible", "Temporarily Hidden"):
                    details = self._entity_states.get(target, {})
                    ent_posture = details.get("posture")
                    if ent_posture and ent_posture != "unknown":
                        active.append(f"{target.capitalize()} ({state}, {ent_posture})")
                    else:
                        active.append(f"{target.capitalize()} ({state})")
            
            if active:
                summary.append(f"- World State: {', '.join(active)} (Environment: {self.environment})")
            else:
                summary.append(f"- World State: No active objects (Environment: {self.environment})")
            
            if self.recent_changes:
                summary.append("- Recent Changes:")
                for change in self.recent_changes[-3:]:
                    summary.append(f"  * {change}")
            else:
                summary.append("- Recent Changes: None")

            return "\n".join(summary)

    def clear(self):
        """Reset the session memory database."""
        with self._lock:
            self.entries.clear()
            self.world_state.clear()
            self.persistence_counters.clear()
            self.visibility_counters.clear()
            self.recent_changes.clear()
            self._entity_states.clear()
            self.targets.clear()
            self.env_type_history.clear()
            self.env_lighting_history.clear()
            self.environment = "Unknown"
            self.environment_lighting = "unknown"
            self.total_scene_changes_detected = 0
            self.state = "Empty"
            self.last_update_time = "N/A"
            self.start_time = time.time()

    def get_statistics(self) -> dict:
        """Returns statistics summary about the active session memory."""
        with self._lock:
            elapsed = time.time() - self.start_time
            mins = int(elapsed // 60)
            secs = int(elapsed % 60)
            
            unique_tracked = sum(1 for v in self.visibility_counters.values() if v > 0)
            
            return {
                "total_entries": len(self.entries),
                "duration": f"{mins}m {secs}s",
                "objects_tracked": unique_tracked,
                "changes_detected": self.total_scene_changes_detected
            }

    def export_to_file(self, file_path: str) -> str:
        """Exports the session memory to a text log file."""
        normalized_path = os.path.abspath(file_path)
        os.makedirs(os.path.dirname(normalized_path), exist_ok=True)
        
        with self._lock:
            with open(normalized_path, "w", encoding="utf-8") as f:
                f.write("=== VISIONPILOT PERCEPTION PIPELINE MEMORY LOG ===\n")
                f.write(f"Exported at: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write(f"Session Duration: {int((time.time() - self.start_time) // 60)}m\n")
                f.write(f"Total Entries: {len(self.entries)}\n")
                f.write(f"Changes Detected: {self.total_scene_changes_detected}\n")
                f.write("==================================================\n\n")
                
                f.write("CURRENT WORLD STATE:\n")
                for k, v in self.world_state.items():
                    f.write(f"- {k}: {v}\n")
                f.write("\n")
                
                f.write("CHRONOLOGICAL ENTRIES:\n")
                for e in self.entries:
                    f.write(f"[{e['timestamp']}] [{e['source']}] ({e['type']}) {e['text'].strip()}\n")
                    
        return normalized_path
