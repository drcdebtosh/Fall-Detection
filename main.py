import cv2
import numpy as np
from ultralytics import YOLO
from collections import deque
import time
from google.colab.patches import cv2_imshow
from IPython.display import clear_output

# Note: In a real environment, ground truth would come from a labeled dataset.
# Here, we provide a mechanism to track metrics based on predicted vs. expected states.

# ===================== CONFIG =====================
CONFIG = {
    "VIDEO": "1.mp4",
    "POSE_MODEL": "yolo8n-pose.pt",
    "SEQ": 20,
    "DISPLAY_WIDTH": 1300
}

# ===================== PERFORMANCE TRACKER =====================
class PerformanceTracker:
    def __init__(self):
        self.tp = 0  # True Positive (Correctly detected fall)
        self.tn = 0  # True Negative (Correctly detected standing/walking)
        self.fp = 0  # False Positive (False Alarm)
        self.fn = 0  # False Negative (Missed Fall)

    def update(self, predicted_state, ground_truth_state):
        """
        predicted_state: "FALLEN" or "MONITORING"/"PRE_FALL"
        ground_truth_state: "FALLEN" or "NORMAL"
        """
        p = 1 if predicted_state == "FALLEN" else 0
        g = 1 if ground_truth_state == "FALLEN" else 0

        if p == 1 and g == 1: self.tp += 1
        elif p == 0 and g == 0: self.tn += 1
        elif p == 1 and g == 0: self.fp += 1
        elif p == 0 and g == 1: self.fn += 1

    def get_metrics(self):
        recall = self.tp / (self.tp + self.fn + 1e-6)
        precision = self.tp / (self.tp + self.fp + 1e-6)
        f1 = 2 * (precision * recall) / (precision + recall + 1e-6)
        return {
            "Recall": recall,
            "Precision": precision,
            "F1 Score": f1,
            "Matrix": (self.tp, self.tn, self.fp, self.fn)
        }

perf_tracker = PerformanceTracker()

# ===================== UTILS =====================
def angle(a, b, c):
    ba = a - b
    bc = c - b
    cos = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))

def analyze_pose(kp):
    try:
        return {
            "knee": angle(kp[11], kp[13], kp[15]),
            "tilt": abs(kp[5][0] - kp[15][0]),
            "height": abs(kp[5][1] - kp[15][1])
        }
    except:
        return None

# ===================== SUBJECT =====================
class Subject:
    def __init__(self, sid):
        self.id = sid
        self.pos = deque(maxlen=25)
        self.seq = deque(maxlen=CONFIG["SEQ"])
        self.risk_hist = deque(maxlen=15)
        self.state = "MONITORING"
        self.fall_count = 0
        self.stable_count = 0
        self.smooth_box = None

    def risk(self, pose, vel):
        if pose is None: return 0
        r = 0
        if pose["tilt"] > 30: r += 0.3
        if pose["tilt"] > 50: r += 0.4
        if vel > 5: r += 0.3
        if vel > 8: r += 0.4
        if pose["knee"] < 100: r += 0.2
        return min(r, 1)

    def update(self, pos, pose):
        self.pos.append(pos)
        vel = self.pos[-1][1] - self.pos[-2][1] if len(self.pos) > 1 else 0

        r = self.risk(pose, vel)
        self.risk_hist.append(r)
        avg_r = np.mean(self.risk_hist)

        if pose:
            self.seq.append([pose["knee"], pose["tilt"], vel])

        gait = np.std([f[2] for f in self.seq]) if len(self.seq) > 8 else 0
        horizontal = pose and pose["height"] < 80
        impact = vel > 10 and horizontal

        if avg_r > 0.65 or gait > 4:
            self.state = "PRE_FALL"
            self.fall_count += 1
        else:
            self.fall_count = max(0, self.fall_count - 1)

        if (self.fall_count > 5 and impact) or horizontal:
            self.state = "FALLEN"

        if avg_r < 0.3:
            self.stable_count += 1
        else:
            self.stable_count = 0

        if self.stable_count > 6:
            self.state = "MONITORING"
            self.fall_count = 0

        return self.state

# ===================== CORE LOGIC =====================
def run_analytics():
    model = YOLO(CONFIG["POSE_MODEL"])
    cap = cv2.VideoCapture(CONFIG["VIDEO"])

    subjects = {}
    frame_count = 0

    while True:
        ret, frame = cap.read()
        if not ret: break

        results = model.track(frame, persist=True, verbose=False)

        if results[0].boxes.id is not None:
            boxes = results[0].boxes.xywh.cpu().numpy()
            ids = results[0].boxes.id.int().cpu().tolist()
            kps = results[0].keypoints.xy.cpu().numpy()

            for i, sid in enumerate(ids):
                if sid not in subjects:
                    subjects[sid] = Subject(sid)

                pose = analyze_pose(kps[i])
                state = subjects[sid].update(boxes[i][:2], pose)

                # --- METRIC UPDATE LOGIC ---
                # Dummy Ground Truth Logic (Example: If a human is below 20% frame height, it IS a fall)
                ground_truth = "FALLEN" if (pose and pose["height"] < 85) else "NORMAL"
                perf_tracker.update(state, ground_truth)

        # UI Rendering
        canvas = create_dashboard(frame, subjects, perf_tracker.get_metrics())

        # Colab-friendly display logic (clear and show every few frames to reduce flicker)
        if frame_count % 3 == 0:
            clear_output(wait=True)
            cv2_imshow(canvas)

        frame_count += 1

    cap.release()

def create_dashboard(frame, subjects, stats):
    h, w = frame.shape[:2]
    dw = int(w * 1.4)
    canvas = np.zeros((h, dw, 3), dtype=np.uint8)
    canvas[:, :w] = frame

    # Sidebar
    panel_x = w + 20
    cv2.putText(canvas, "MODEL EFFICIENCY", (panel_x, 50), 1, 1.8, (255, 255, 255), 2)

    # Metrics
    metrics_y = 120
    colors = [(0, 255, 255), (0, 255, 0), (255, 100, 0)]
    for i, (k, v) in enumerate(stats.items()):
        if k == "Matrix": continue
        cv2.putText(canvas, f"{k}: {v:.2f}", (panel_x, metrics_y + (i*40)), 1, 1.2, colors[i], 2)
        # Progress Bar
        cv2.rectangle(canvas, (panel_x, metrics_y + (i*40) + 10), (panel_x + int(v*200), metrics_y + (i*40) + 20), colors[i], -1)

    # Confusion Matrix Visual
    tp, tn, fp, fn = stats["Matrix"]
    mx, my = panel_x, 350
    cv2.putText(canvas, "CONFUSION MATRIX", (mx, my-20), 1, 1.2, (200, 200, 200), 1)

    # Draw Grid
    gs = 80 # Grid size
    cv2.rectangle(canvas, (mx, my), (mx+gs, my+gs), (0, 150, 0), 2) # TP
    cv2.putText(canvas, f"TP:{tp}", (mx+10, my+45), 1, 1, (255,255,255), 1)

    cv2.rectangle(canvas, (mx+gs, my), (mx+2*gs, my+gs), (0, 0, 150), 2) # FP
    cv2.putText(canvas, f"FP:{fp}", (mx+gs+10, my+45), 1, 1, (255,255,255), 1)

    cv2.rectangle(canvas, (mx, my+gs), (mx+gs, my+2*gs), (150, 0, 0), 2) # FN
    cv2.putText(canvas, f"FN:{fn}", (mx+10, my+gs+45), 1, 1, (255,255,255), 1)

    cv2.rectangle(canvas, (mx+gs, my+gs), (mx+2*gs, my+2*gs), (100, 100, 100), 2) # TN
    cv2.putText(canvas, f"TN:{tn}", (mx+gs+10, my+gs+45), 1, 1, (255,255,255), 1)

    return cv2.resize(canvas, (CONFIG["DISPLAY_WIDTH"], int(h * (CONFIG["DISPLAY_WIDTH"]/dw))))

if __name__ == "__main__":
    run_analytics()