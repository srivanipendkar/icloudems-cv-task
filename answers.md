# Written Answers — Smart Campus CV Task

### 1. How would you scale this from one live camera to 500 cameras streaming at once? Where would it break first?

Move inference to the edge — run a small model (e.g. YOLOv8n, possibly quantized) on-site per camera or per NVR box, and only send compact events (counts, entry/exit, track IDs) to the cloud instead of raw video, over a message queue like MQTT or Kafka. The central service then just aggregates per-room state and can autoscale independently of camera count. It would break first on network bandwidth if raw video were streamed centrally, and on GPU/compute capacity if inference itself were centralized — so edge inference plus async event ingestion is the key architectural shift, not just "add more servers."

### 2. How would you avoid double-counting or losing track of a person if they briefly leave the camera's view?

Keep a track "alive" for a short grace period (a few seconds) after it disappears instead of instantly closing it, so brief occlusion (someone stepping behind another person, or just out of frame for a moment) doesn't spawn a new ID. For longer absences, pair the tracker with a lightweight appearance embedding (like DeepSORT/StrongSORT) so a person re-entering can be matched back to their earlier ID within a time window. Beyond that window, it's honestly treated as a new entry — a simple centroid/IoU tracker alone can't guarantee re-identification indefinitely.

### 3. How would you handle a camera feed that's consistently blurry or poor quality — flag it, skip it, or something else?

Flag it rather than silently skip it — dropping frames silently loses coverage and hides what's likely a hardware problem (dirty lens, focus drift, bad exposure). Tag the room's output as lower-confidence using a blur score (e.g. variance of Laplacian) and keep running detection anyway, since coarse presence/motion often still works even on blurry frames. If the blur persists over a sustained window (e.g. most frames over several minutes), raise a maintenance alert to IT/facilities, since that pattern usually indicates a camera fault rather than normal motion blur from people moving.

---

### Known limitations (be ready to say these out loud in the demo)
- Two people crossing paths or standing close together can cause box overlap or an ID swap — proper fix needs appearance-based re-identification (DeepSORT/StrongSORT), out of scope for this build.
- The seated/standing heuristic (bounding-box aspect ratio) is camera-angle dependent — a side-on chair looks different from a top-down one, and it can misfire on unusual poses (crouching, bending).
- "Talking" is not directly detected — the blue/red activity coloring is a motion-in-bounding-box proxy, not lip/mouth tracking, so it can't distinguish talking from other small movements like fidgeting.
- Entry/exit line crossing can flicker if someone lingers exactly on the line — not currently debounced.
