from ultralytics import YOLO
from insightface.app import FaceAnalysis
import cv2
import numpy as np
import os
import subprocess
import re

# =========================
# Settings
# =========================
CAMERA_ID = 0

# Face recognition settings
KNOWN_DIR = "known_faces"
FACE_THRESHOLD = 0.45

# Posture settings
POSE_MODEL_PATH = "yolo11n-pose.pt"
DEVICE = "cpu"
IMG_SIZE = 320
CONF_THRES = 0.35
KPT_THRES = 0.30
TOO_NEAR_RATIO = 0.95

# Llama / Ollama settings
OLLAMA_MODEL = "llama3.2:1b"
OLLAMA_TIMEOUT = 40

# Debug
SAVE_DEBUG_FRAME = True
DEBUG_FRAME_PATH = "last_person_frame.jpg"


# =========================
# Common helpers
# =========================
def normalize_embedding(emb):
    norm = np.linalg.norm(emb)
    if norm == 0:
        return emb
    return emb / norm


def box_area(box):
    x1, y1, x2, y2 = box
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def iou(box_a, box_b):
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    inter = box_area([ix1, iy1, ix2, iy2])
    union = box_area(box_a) + box_area(box_b) - inter

    if union <= 0:
        return 0.0
    return inter / union


def nms_persons(person_items, iou_thres=0.55):
    """Remove duplicate YOLO-pose person detections."""
    if len(person_items) <= 1:
        return person_items

    person_items = sorted(person_items, key=lambda x: box_area(x["bbox"]), reverse=True)
    kept = []

    for item in person_items:
        duplicate = False
        for kept_item in kept:
            if iou(item["bbox"], kept_item["bbox"]) > iou_thres:
                duplicate = True
                break
        if not duplicate:
            kept.append(item)

    return kept


# =========================
# Face recognition functions
# =========================
def load_known_faces(known_dir):
    known_faces = {}

    if not os.path.isdir(known_dir):
        print(f"Known face folder not found: {known_dir}")
        print("Create known_faces/ and put kevin.npy, robert.npy, ... inside it.")
        return known_faces

    for file in os.listdir(known_dir):
        if file.endswith(".npy"):
            name = file[:-4]
            path = os.path.join(known_dir, file)
            emb = np.load(path)
            known_faces[name] = normalize_embedding(emb)

    return known_faces


def identify_face(face_embedding, known_faces, threshold=FACE_THRESHOLD):
    if len(known_faces) == 0:
        return "Unknown", -1.0

    current = normalize_embedding(face_embedding)
    best_name = "Unknown"
    best_score = -1.0

    for name, known_emb in known_faces.items():
        score = float(np.dot(current, known_emb))
        if score > best_score:
            best_score = score
            best_name = name

    if best_score < threshold:
        best_name = "Unknown"

    return best_name, best_score


# =========================
# Posture functions
# =========================
def get_point(kpts, idx):
    x, y, conf = kpts[idx]
    if conf < KPT_THRES:
        return None
    return np.array([x, y], dtype=np.float32)


def midpoint(p1, p2):
    if p1 is None and p2 is None:
        return None
    if p1 is None:
        return p2
    if p2 is None:
        return p1
    return (p1 + p2) / 2.0


def is_cropped_by_frame(box, frame, margin=8):
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = box
    return x1 <= margin or y1 <= margin or x2 >= w - margin or y2 >= h - margin


def check_too_near(box, frame):
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = box
    box_w = x2 - x1
    box_h = y2 - y1
    return box_h > h * TOO_NEAR_RATIO or box_w > w * TOO_NEAR_RATIO


def classify_posture(kpts):
    nose = get_point(kpts, 0)
    left_eye = get_point(kpts, 1)
    right_eye = get_point(kpts, 2)
    left_ear = get_point(kpts, 3)
    right_ear = get_point(kpts, 4)

    left_shoulder = get_point(kpts, 5)
    right_shoulder = get_point(kpts, 6)

    left_hip = get_point(kpts, 11)
    right_hip = get_point(kpts, 12)

    left_knee = get_point(kpts, 13)
    right_knee = get_point(kpts, 14)

    left_ankle = get_point(kpts, 15)
    right_ankle = get_point(kpts, 16)

    head_visible = any(p is not None for p in [nose, left_eye, right_eye, left_ear, right_ear])
    body_visible = any(p is not None for p in [left_shoulder, right_shoulder, left_hip, right_hip])
    leg_visible = any(p is not None for p in [left_knee, right_knee, left_ankle, right_ankle])

    if not body_visible:
        return "unknown"

    # User rule:
    # no head + only body = unknown
    # no head + body + leg = sit
    if not head_visible and body_visible and not leg_visible:
        return "unknown"
    if not head_visible and body_visible and leg_visible:
        return "sit"

    shoulder = midpoint(left_shoulder, right_shoulder)
    hip = midpoint(left_hip, right_hip)
    knee = midpoint(left_knee, right_knee)
    ankle = midpoint(left_ankle, right_ankle)

    if shoulder is None or hip is None:
        return "unknown"

    body_dx = abs(shoulder[0] - hip[0])
    body_dy = abs(shoulder[1] - hip[1])

    # lie: torso is mostly horizontal
    if body_dx > body_dy * 1.3:
        return "lie"

    # sit: check before stand
    if knee is not None:
        shoulder_hip_y = abs(shoulder[1] - hip[1])
        hip_knee_y = abs(hip[1] - knee[1])
        if hip_knee_y < shoulder_hip_y * 0.95:
            return "sit"

    # stand
    if knee is not None and ankle is not None:
        shoulder_ankle_y = abs(shoulder[1] - ankle[1])
        hip_knee_y = abs(hip[1] - knee[1])
        knee_ankle_y = abs(knee[1] - ankle[1])
        if shoulder_ankle_y > 120 and hip_knee_y > 25 and knee_ankle_y > 25:
            return "stand"

    return "unknown"


def classify_posture_with_near_rule(kpts, box, frame):
    posture = classify_posture(kpts)

    # Too_near should not override valid sit/stand/lie.
    if posture == "unknown" and check_too_near(box, frame) and is_cropped_by_frame(box, frame):
        return "too_near"

    return posture


def draw_skeleton(frame, kpts):
    edges = [
        (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
        (5, 11), (6, 12), (11, 12),
        (11, 13), (13, 15), (12, 14), (14, 16),
    ]

    for x, y, conf in kpts:
        if conf > KPT_THRES:
            cv2.circle(frame, (int(x), int(y)), 4, (0, 0, 255), -1)

    for a, b in edges:
        xa, ya, ca = kpts[a]
        xb, yb, cb = kpts[b]
        if ca > KPT_THRES and cb > KPT_THRES:
            cv2.line(frame, (int(xa), int(ya)), (int(xb), int(yb)), (255, 0, 0), 2)


# =========================
# Detection / matching
# =========================
def face_center(face_det):
    x1, y1, x2, y2 = face_det["bbox"]
    return np.array([(x1 + x2) / 2.0, (y1 + y2) / 2.0], dtype=np.float32)


def box_center(box):
    x1, y1, x2, y2 = box
    return np.array([(x1 + x2) / 2.0, (y1 + y2) / 2.0], dtype=np.float32)


def match_face_to_person(face_detections, person_box):
    if len(face_detections) == 0:
        return "Unknown", -1.0

    x1, y1, x2, y2 = person_box.astype(float)
    best = None
    best_dist = 1e18

    # First: face center inside person box.
    for fd in face_detections:
        fc_x, fc_y = face_center(fd)
        if x1 <= fc_x <= x2 and y1 <= fc_y <= y2:
            dist = np.linalg.norm(face_center(fd) - box_center(person_box))
            if dist < best_dist:
                best_dist = dist
                best = fd

    if best is not None:
        return best["name"], best["score"]

    # Fallback: nearest face center.
    for fd in face_detections:
        dist = np.linalg.norm(face_center(fd) - box_center(person_box))
        if dist < best_dist:
            best_dist = dist
            best = fd

    if best is None:
        return "Unknown", -1.0

    return best["name"], best["score"]


def merge_face_and_posture(face_detections, person_states):
    """
    Fix common one-camera case:
    - Face detector finds Kevin.
    - YOLO pose detects one person but face matching says Unknown.
    Then assign Kevin to that person.
    """
    if len(person_states) == 0:
        return person_states

    recognized_faces = [fd for fd in face_detections if fd["name"] != "Unknown"]

    if len(person_states) == 1 and len(recognized_faces) == 1:
        person_states[0]["name"] = recognized_faces[0]["name"]
        person_states[0]["face_score"] = recognized_faces[0]["score"]
        return person_states

    # If there are duplicate posture states for same single person, prefer valid posture and recognized name.
    if len(recognized_faces) == 1:
        valid = [p for p in person_states if p["posture"] in ["sit", "stand", "lie", "too_near"]]
        if len(valid) >= 1:
            best = valid[0]
            for p in valid:
                if p["posture"] in ["sit", "stand", "lie"]:
                    best = p
                    break
            best["name"] = recognized_faces[0]["name"]
            best["face_score"] = recognized_faces[0]["score"]
            return [best]

    return person_states


def analyze_frame(frame, face_app, pose_model, known_faces):
    annotated = frame.copy()

    # 1. Face recognition
    face_detections = []
    faces = face_app.get(frame)

    for face in faces:
        name, score = identify_face(face.embedding, known_faces)
        x1, y1, x2, y2 = face.bbox.astype(int)

        face_detections.append({
            "name": name,
            "score": score,
            "bbox": np.array([x1, y1, x2, y2], dtype=np.float32),
        })

        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 255), 2)
        cv2.putText(
            annotated,
            f"Face: {name} {score:.2f}",
            (x1, max(25, y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2,
        )

        if hasattr(face, "kps") and face.kps is not None:
            for px, py in face.kps.astype(int):
                cv2.circle(annotated, (px, py), 3, (0, 0, 255), -1)

    # 2. Posture recognition
    raw_persons = []
    results = pose_model(
        frame,
        device=DEVICE,
        imgsz=IMG_SIZE,
        conf=CONF_THRES,
        verbose=False,
    )

    for result in results:
        if result.keypoints is None:
            continue

        boxes = result.boxes.xyxy.cpu().numpy()
        keypoints = result.keypoints.data.cpu().numpy()

        for box, kpts in zip(boxes, keypoints):
            posture = classify_posture_with_near_rule(kpts, box, frame)
            raw_persons.append({
                "bbox": box.astype(np.float32),
                "kpts": kpts,
                "posture": posture,
            })

    raw_persons = nms_persons(raw_persons)

    person_states = []
    for item in raw_persons:
        box = item["bbox"]
        kpts = item["kpts"]
        posture = item["posture"]
        matched_name, matched_score = match_face_to_person(face_detections, box)
        x1, y1, x2, y2 = box.astype(int)

        state = {
            "name": matched_name,
            "face_score": matched_score,
            "posture": posture,
            "bbox": [int(x1), int(y1), int(x2), int(y2)],
        }
        person_states.append(state)

    person_states = merge_face_and_posture(face_detections, person_states)

    # Draw final merged states and skeletons from raw persons when possible.
    for state in person_states:
        x1, y1, x2, y2 = state["bbox"]
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(
            annotated,
            f"Person: {state['name']} | {state['posture']}",
            (x1, min(annotated.shape[0] - 10, y2 + 25)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2,
        )

    for item in raw_persons:
        draw_skeleton(annotated, item["kpts"])

    return person_states, face_detections, annotated


# =========================
# Text / Llama functions
# =========================
def simple_summary(person_states, face_detections=None):
    if len(person_states) == 0:
        if face_detections:
            names = [f["name"] for f in face_detections if f["name"] != "Unknown"]
            if names:
                return f"Face detected: {', '.join(names)}. No posture person detected."
        return "No person detected."

    parts = []
    for state in person_states:
        name = state["name"]
        posture = state["posture"]
        if name == "Unknown":
            parts.append(f"unknown person is {posture}")
        else:
            parts.append(f"{name} is {posture}")

    return "; ".join(parts) + "."


def ask_llama_raw(prompt, timeout=OLLAMA_TIMEOUT):
    try:
        completed = subprocess.run(
            ["ollama", "run", OLLAMA_MODEL, prompt],
            capture_output=True,
            text=True,
            timeout=timeout,
        )

        if completed.returncode != 0:
            return f"Llama error: {completed.stderr.strip()}"

        return completed.stdout.strip().replace("\n", " ").strip()

    except subprocess.TimeoutExpired:
        return "Llama timeout"
    except FileNotFoundError:
        return "Ollama not found. Install Ollama or check command path."


def decide_need_camera_with_llama(user_question):
    """
    This is intentionally decided by llama3.2:1b, not by keyword rules in Python.
    Output should be VISION or GENERAL.
    """
    prompt = f"""
You are a router for a camera assistant.
Decide whether the user's message needs current camera information about face name or posture.

Return exactly one word only:
VISION = the user asks about current camera, person, face, identity, name, posture, sitting, standing, lying, or what is visible.
GENERAL = normal conversation, greeting, asking who you are, coding question, explanation, or anything not needing the camera.

User message: {user_question}
Answer:
""".strip()

    answer = ask_llama_raw(prompt, timeout=15).strip().upper()

    if "VISION" in answer and "GENERAL" not in answer:
        return "VISION", answer
    if "GENERAL" in answer and "VISION" not in answer:
        return "GENERAL", answer

    # If llama returns a noisy answer, ask one more stricter time.
    retry_prompt = f"""
Classify this message. Answer with only GENERAL or VISION.
Message: {user_question}
Answer:
""".strip()
    retry = ask_llama_raw(retry_prompt, timeout=15).strip().upper()

    if "VISION" in retry and "GENERAL" not in retry:
        return "VISION", retry
    if "GENERAL" in retry and "VISION" not in retry:
        return "GENERAL", retry

    # Conservative fallback: do not use camera unless llama clearly requested it.
    return "GENERAL", answer


def build_general_prompt(user_question):
    return f"""
You are a helpful assistant.
Answer the user naturally.
Do not mention camera, face recognition, posture, or detection unless the user asks about them.
Use a short answer.

User: {user_question}
Assistant:
""".strip()


def build_vision_prompt(user_question, person_states, face_detections):
    detection_text = simple_summary(person_states, face_detections)

    prompt = f"""
You are a camera reasoning assistant.
Answer using the current camera detection result.
Do not contradict the detection result.
Do not invent people, names, or posture.
Use one short sentence only.

Detection result: {detection_text}

Meaning:
- A known face name such as kevin, robert, or alice is an identity class.
- A posture such as sit, stand, lie, too_near, or unknown is a posture class.
- If detection says "kevin is sit", then Kevin is detected and the posture is sit.
- If the user asks a general question inside vision mode, answer briefly using detection only.

User question: {user_question}
Answer:
""".strip()
    return prompt


def guard_vision_answer(answer, person_states, face_detections):
    """Prevent obvious contradiction while still letting llama produce the final wording."""
    lower = answer.lower()
    has_detection = len(person_states) > 0 or (face_detections and len(face_detections) > 0)

    if has_detection:
        bad_no_person = re.search(r"\bno\b.*\b(person|someone|face|human)\b.*\b(detected|seen|found)\b", lower)
        if bad_no_person:
            return simple_summary(person_states, face_detections)

    # If llama outputs too much, keep first sentence.
    parts = re.split(r"(?<=[.!?])\s+", answer.strip())
    if len(parts) > 0 and parts[0]:
        return parts[0]
    return answer


# =========================
# Main
# =========================
def main():
    print("Loading known faces...")
    known_faces = load_known_faces(KNOWN_DIR)

    print("Loaded faces:")
    for name in known_faces:
        print(" -", name)

    print("Loading InsightFace for face recognition on CPU...")
    face_app = FaceAnalysis(name="buffalo_l")
    face_app.prepare(ctx_id=-1)

    print("Loading YOLO-Pose on CPU...")
    pose_model = YOLO(POSE_MODEL_PATH)
    pose_model.to("cpu")

    cap = cv2.VideoCapture(CAMERA_ID)
    if not cap.isOpened():
        print("Cannot open /dev/video0")
        return

    print("person_llama.py started")
    print("Camera: /dev/video0")
    print("Mode: console input only")
    print("Routing: llama3.2:1b decides GENERAL or VISION from console input")
    print("VISION: one fresh camera frame is captured")
    print("GENERAL: no camera frame is used")
    print("Type 'exit', 'quit', or 'q' to stop.")

    try:
        while True:
            user_question = input("\nYou: ").strip()

            if user_question.lower() in ["exit", "quit", "q"]:
                break
            if not user_question:
                continue

            route, raw_route = decide_need_camera_with_llama(user_question)
            # print(f"Route: {route} ({raw_route})")  # Uncomment for debugging.

            if route == "GENERAL":
                prompt = build_general_prompt(user_question)
                answer = ask_llama_raw(prompt)
                print("Assistant:", answer)
                continue

            # VISION mode: capture fresh frame only after llama decides vision is needed.
            frame = None
            for _ in range(5):
                ret, temp = cap.read()
                if ret:
                    frame = temp

            if frame is None:
                print("Assistant: Cannot read camera frame.")
                continue

            person_states, face_detections, annotated = analyze_frame(
                frame, face_app, pose_model, known_faces
            )

            if SAVE_DEBUG_FRAME:
                cv2.imwrite(DEBUG_FRAME_PATH, annotated)

            print("Detected:", simple_summary(person_states, face_detections))

            prompt = build_vision_prompt(user_question, person_states, face_detections)
            answer = ask_llama_raw(prompt)

            if answer.startswith("Llama error") or answer.startswith("Llama timeout") or answer.startswith("Ollama not found"):
                print("Assistant:", simple_summary(person_states, face_detections))
                print(answer)
            else:
                answer = guard_vision_answer(answer, person_states, face_detections)
                print("Assistant:", answer)

    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
