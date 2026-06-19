from ultralytics import YOLO
from insightface.app import FaceAnalysis
import cv2
import numpy as np
import os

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
TOO_NEAR_RATIO = 0.95  # only mark too_near when person almost fills the frame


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
            emb = emb / np.linalg.norm(emb)
            known_faces[name] = emb

    return known_faces


def identify_face(face_embedding, known_faces, threshold=FACE_THRESHOLD):
    if len(known_faces) == 0:
        return "Unknown", -1.0

    current = face_embedding / np.linalg.norm(face_embedding)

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


def check_too_near(box, frame, kpts=None):
    """
    Too-near should mean the person is cropped by the camera, not just large.
    If head/body/leg keypoints are visible, we should still classify posture.
    """
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = box

    box_w = x2 - x1
    box_h = y2 - y1

    fills_frame = box_h > h * TOO_NEAR_RATIO or box_w > w * TOO_NEAR_RATIO

    # If keypoints show enough body structure, do not override with too_near.
    if kpts is not None:
        head = any(get_point(kpts, i) is not None for i in [0, 1, 2, 3, 4])
        body = any(get_point(kpts, i) is not None for i in [5, 6, 11, 12])
        leg = any(get_point(kpts, i) is not None for i in [13, 14, 15, 16])

        if head and body and leg:
            return False

    # Cropped by image border means truly too close.
    margin = 8
    cropped = x1 <= margin or y1 <= margin or x2 >= w - margin or y2 >= h - margin

    return fills_frame and cropped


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

    head_visible = (
        nose is not None or
        left_eye is not None or
        right_eye is not None or
        left_ear is not None or
        right_ear is not None
    )

    body_visible = (
        left_shoulder is not None or
        right_shoulder is not None or
        left_hip is not None or
        right_hip is not None
    )

    leg_visible = (
        left_knee is not None or
        right_knee is not None or
        left_ankle is not None or
        right_ankle is not None
    )

    # User-requested logic
    if not body_visible:
        return "unknown"

    # no head + only body, no leg
    if not head_visible and body_visible and not leg_visible:
        return "unknown"

    # no head + body + leg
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

    # lie: body direction is horizontal
    if body_dx > body_dy * 1.3:
        return "lie"

    # stand: shoulder, hip, knee, ankle have enough vertical distance
    if knee is not None and ankle is not None:
        shoulder_ankle_y = abs(shoulder[1] - ankle[1])
        hip_knee_y = abs(hip[1] - knee[1])
        knee_ankle_y = abs(knee[1] - ankle[1])

        if shoulder_ankle_y > 120 and hip_knee_y > 25 and knee_ankle_y > 25:
            return "stand"

    # sit: hip and knee are close vertically
    if knee is not None:
        shoulder_hip_y = abs(shoulder[1] - hip[1])
        hip_knee_y = abs(hip[1] - knee[1])

        if hip_knee_y < shoulder_hip_y * 0.9:
            return "sit"

    return "unknown"


def draw_skeleton(frame, kpts):
    edges = [
        (5, 6),
        (5, 7),
        (7, 9),
        (6, 8),
        (8, 10),
        (5, 11),
        (6, 12),
        (11, 12),
        (11, 13),
        (13, 15),
        (12, 14),
        (14, 16),
    ]

    for x, y, conf in kpts:
        if conf > KPT_THRES:
            cv2.circle(frame, (int(x), int(y)), 4, (0, 0, 255), -1)

    for a, b in edges:
        xa, ya, ca = kpts[a]
        xb, yb, cb = kpts[b]

        if ca > KPT_THRES and cb > KPT_THRES:
            cv2.line(
                frame,
                (int(xa), int(ya)),
                (int(xb), int(yb)),
                (255, 0, 0),
                2,
            )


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
    face_app.prepare(ctx_id=-1)  # CPU

    print("Loading YOLO-Pose on CPU...")
    pose_model = YOLO(POSE_MODEL_PATH)
    pose_model.to("cpu")

    cap = cv2.VideoCapture(CAMERA_ID)

    if not cap.isOpened():
        print("Cannot open /dev/video0")
        return

    print("person.py started")
    print("Camera: /dev/video0")
    print("Face: InsightFace/RetinaFace-style detection + 512 embedding recognition")
    print("Posture: YOLO-Pose sit / stand / lie / too_near / unknown")
    print("Device: CPU")
    print("Press q to quit")

    while True:
        ret, frame = cap.read()

        if not ret:
            print("Cannot read camera frame")
            break

        # -------------------------
        # 1. Face recognition
        # -------------------------
        faces = face_app.get(frame)

        for face in faces:
            name, score = identify_face(face.embedding, known_faces)
            x1, y1, x2, y2 = face.bbox.astype(int)

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 2)

            label = f"Face: {name} {score:.2f}"
            cv2.putText(
                frame,
                label,
                (x1, max(25, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2,
            )

            # draw face landmarks
            if hasattr(face, "kps") and face.kps is not None:
                for px, py in face.kps.astype(int):
                    cv2.circle(frame, (px, py), 3, (0, 0, 255), -1)

        # -------------------------
        # 2. Posture recognition
        # -------------------------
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
                x1, y1, x2, y2 = box.astype(int)

                posture = classify_posture(kpts)

                # too_near is checked after posture.
                # If enough keypoints exist for sit/stand/lie, keep posture result.
                if posture == "unknown" and check_too_near(box, frame, kpts):
                    posture = "too_near"

                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

                cv2.putText(
                    frame,
                    f"Posture: {posture}",
                    (x1, min(frame.shape[0] - 10, y2 + 25)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2,
                )

                draw_skeleton(frame, kpts)

        cv2.imshow("Person Recognition + Posture", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
