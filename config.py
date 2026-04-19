from dataclasses import dataclass

import cv2
import mediapipe as mp
import numpy as np

# Keep exactly same runtime constants
FRAMES = 24
THRESHOLD = 0.70

POSE_LANDMARKS = {
    "left_shoulder": 11,
    "right_shoulder": 12,
    "left_elbow": 13,
    "right_elbow": 14,
    "left_wrist": 15,
    "right_wrist": 16,
}

FACE_LANDMARKS = {
    "nose_tip": 1,
    "left_mouth_corner": 61,
    "right_mouth_corner": 291,
    "upper_lip_center": 13,
    "lower_lip_center": 14,
    "upper_lip_left": 37,
    "upper_lip_right": 267,
    "lower_lip_left": 84,
    "lower_lip_right": 314,
    "chin_center": 152,
    "left_cheek": 234,
    "right_cheek": 454,
    "left_eyebrow_inner": 70,
    "right_eyebrow_inner": 300,
    "philtrum": 0,
}

HAND_LANDMARKS_PER_HAND = 21
HAND_FEATURES_PER_HAND = HAND_LANDMARKS_PER_HAND * 3
TOTAL_HAND_FEATURES = HAND_FEATURES_PER_HAND * 2

POSE_FEATURES = len(POSE_LANDMARKS) * 4
FACE_FEATURES = len(FACE_LANDMARKS) * 3
FEATURES_PER_FRAME = TOTAL_HAND_FEATURES + POSE_FEATURES + FACE_FEATURES

mp_draw = mp.solutions.drawing_utils
mp_hands = mp.solutions.hands
mp_pose = mp.solutions.pose
mp_face_mesh = mp.solutions.face_mesh


def draw_hands(image, hands_results):
    if not hands_results.multi_hand_landmarks:
        return

    for hand_landmarks in hands_results.multi_hand_landmarks:
        mp_draw.draw_landmarks(
            image,
            hand_landmarks,
            mp_hands.HAND_CONNECTIONS,
        )


def draw_pose_subset(image, pose_results):
    if not pose_results.pose_landmarks:
        return

    pose_landmarks = pose_results.pose_landmarks.landmark
    h, w, _ = image.shape

    for landmark_name in POSE_LANDMARKS:
        idx = POSE_LANDMARKS[landmark_name]
        lm = pose_landmarks[idx]
        x = int(lm.x * w)
        y = int(lm.y * h)
        cv2.circle(image, (x, y), 5, (0, 200, 255), -1)

    pairs = [
        ("left_shoulder", "right_shoulder"),
        ("left_shoulder", "left_elbow"),
        ("left_elbow", "left_wrist"),
        ("right_shoulder", "right_elbow"),
        ("right_elbow", "right_wrist"),
    ]

    for a_name, b_name in pairs:
        a = pose_landmarks[POSE_LANDMARKS[a_name]]
        b = pose_landmarks[POSE_LANDMARKS[b_name]]
        ax, ay = int(a.x * w), int(a.y * h)
        bx, by = int(b.x * w), int(b.y * h)
        cv2.line(image, (ax, ay), (bx, by), (0, 180, 255), 2)


def draw_face_subset(image, face_results):
    if not face_results.multi_face_landmarks:
        return

    face_landmarks = face_results.multi_face_landmarks[0].landmark
    h, w, _ = image.shape

    for landmark_name in FACE_LANDMARKS:
        idx = FACE_LANDMARKS[landmark_name]
        lm = face_landmarks[idx]
        x = int(lm.x * w)
        y = int(lm.y * h)
        cv2.circle(image, (x, y), 2, (255, 120, 0), -1)


@dataclass
class MediaPipeBundle:
    hands_results: object
    pose_results: object
    face_results: object


class LandmarkExtractor:
    def __init__(self):
        self.hands = mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.7,
        )

        self.pose = mp_pose.Pose(
            static_image_mode=False,
            model_complexity=1,
            smooth_landmarks=True,
            enable_segmentation=False,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.7,
        )

        self.face_mesh = mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=False,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.7,
        )

    def process_frame(self, frame_bgr):
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

        hands_results = self.hands.process(rgb)
        pose_results = self.pose.process(rgb)
        face_results = self.face_mesh.process(rgb)

        return MediaPipeBundle(
            hands_results=hands_results,
            pose_results=pose_results,
            face_results=face_results,
        )

    def close(self):
        self.hands.close()
        self.pose.close()
        self.face_mesh.close()

    def _get_pose_anchor_and_scale(self, pose_results):
        if not pose_results.pose_landmarks:
            return None, None

        lm = pose_results.pose_landmarks.landmark
        left_shoulder = lm[POSE_LANDMARKS["left_shoulder"]]
        right_shoulder = lm[POSE_LANDMARKS["right_shoulder"]]

        anchor = np.array(
            [
                (left_shoulder.x + right_shoulder.x) / 2.0,
                (left_shoulder.y + right_shoulder.y) / 2.0,
                (left_shoulder.z + right_shoulder.z) / 2.0,
            ],
            dtype=np.float32,
        )

        shoulder_width = np.linalg.norm(
            np.array(
                [
                    left_shoulder.x - right_shoulder.x,
                    left_shoulder.y - right_shoulder.y,
                    left_shoulder.z - right_shoulder.z,
                ],
                dtype=np.float32,
            )
        )

        if shoulder_width < 1e-6:
            shoulder_width = 1.0

        return anchor, shoulder_width

    def _normalize_xyz(self, xyz, anchor, scale):
        if anchor is None or scale is None:
            return xyz.astype(np.float32)
        return ((xyz - anchor) / scale).astype(np.float32)

    def extract_hand_features(self, hands_results, anchor, scale):
        features = []

        if hands_results.multi_hand_landmarks:
            hand_list = hands_results.multi_hand_landmarks[:2]

            for hand_landmarks in hand_list:
                for lm in hand_landmarks.landmark:
                    xyz = np.array([lm.x, lm.y, lm.z], dtype=np.float32)
                    xyz = self._normalize_xyz(xyz, anchor, scale)
                    features.extend(xyz.tolist())

            while len(hand_list) < 2:
                features.extend([0.0] * 63)
                hand_list.append(None)
        else:
            features.extend([0.0] * 126)

        return features

    def extract_pose_features(self, pose_results, anchor, scale):
        features = []

        if pose_results.pose_landmarks:
            landmarks = pose_results.pose_landmarks.landmark

            for landmark_name in POSE_LANDMARKS:
                idx = POSE_LANDMARKS[landmark_name]
                lm = landmarks[idx]

                xyz = np.array([lm.x, lm.y, lm.z], dtype=np.float32)
                xyz = self._normalize_xyz(xyz, anchor, scale)

                features.extend(xyz.tolist())
                features.append(float(lm.visibility))
        else:
            features.extend([0.0] * (len(POSE_LANDMARKS) * 4))

        return features

    def extract_face_features(self, face_results, anchor, scale):
        features = []

        if face_results.multi_face_landmarks:
            face_landmarks = face_results.multi_face_landmarks[0].landmark

            for landmark_name in FACE_LANDMARKS:
                idx = FACE_LANDMARKS[landmark_name]
                lm = face_landmarks[idx]

                xyz = np.array([lm.x, lm.y, lm.z], dtype=np.float32)
                xyz = self._normalize_xyz(xyz, anchor, scale)

                features.extend(xyz.tolist())
        else:
            features.extend([0.0] * (len(FACE_LANDMARKS) * 3))

        return features

    def extract_features(self, mp_bundle):
        anchor, scale = self._get_pose_anchor_and_scale(mp_bundle.pose_results)

        hand_features = self.extract_hand_features(mp_bundle.hands_results, anchor, scale)
        pose_features = self.extract_pose_features(mp_bundle.pose_results, anchor, scale)
        face_features = self.extract_face_features(mp_bundle.face_results, anchor, scale)

        features = hand_features + pose_features + face_features
        features = np.asarray(features, dtype=np.float32)

        if features.shape[0] != FEATURES_PER_FRAME:
            raise RuntimeError(
                f"Feature size mismatch. Got {features.shape[0]}, expected {FEATURES_PER_FRAME}"
            )

        return features