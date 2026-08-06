"""Standalone winning ATLAS stack: static whole-face (A01) + regional temporal (A05) + late fusion.

Completely self-contained under ``win/``. Does not import from ``experiments/``.
"""

from __future__ import annotations

import random
import re
import subprocess
import tempfile
import wave
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from scipy.io import loadmat

# --------------------------------------------------------------------------- #
# Paths / constants
# --------------------------------------------------------------------------- #

WIN_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = WIN_ROOT.parent
DATASET_ROOT = PROJECT_ROOT / "AVEC2014"
FEATURES_ROOT = WIN_ROOT / "features"
ARTIFACTS_ROOT = WIN_ROOT / "artifacts"

SEED = 2014
TASK_ORDER = ("Freeform", "Northwind")
BDI_MIN, BDI_MAX = 0.0, 63.0
Z_CLIP = 10.0
LOW_VARIANCE_THRESHOLD = 1e-8
VIDEO_RE = re.compile(r"^(?P<sample_id>\d+_\d+)_(?P<task>Freeform|Northwind)_video\.mp4$")
PARTITIONS = {
    "Train": {"video_dir": "train", "mat_file": "train_label.mat"},
    "Dev": {"video_dir": "dev", "mat_file": "develop_label.mat"},
    "Test": {"video_dir": "test", "mat_file": "test_label.mat"},
}

# Canonical subject-wise 5-fold (seed 2014). Embedded here so win/ never reads experiments/.
FOLD_VAL_SUBJECTS = {
    0: (203, 219, 227, 232, 236, 238, 242, 243, 308, 312, 313, 326, 332),
    1: (206, 215, 217, 225, 234, 239, 317, 320, 365),
    2: (211, 222, 223, 228, 229, 230, 241, 318, 321, 329, 358),
    3: (207, 208, 216, 231, 233, 237, 244, 306, 319, 322, 323, 331, 333),
    4: (205, 209, 213, 214, 218, 220, 221, 226, 240, 310, 324, 351),
}

# Regional extraction (A05)
N_SEGMENTS = 32
FRAMES_PER_SEGMENT = 2
T_FRAMES = N_SEGMENTS * FRAMES_PER_SEGMENT
PAIR_GAP_S = 0.1
CROP_SIZE = 224
EYE_LEFT_TARGET = (72.0, 85.0)
EYE_RIGHT_TARGET = (152.0, 85.0)
EMBED_DIM = 576
REGION_NAMES = ("full", "eyes", "mouth", "cheek_left", "cheek_right")
REGION_BOXES = {
    "full": (0, CROP_SIZE, 0, CROP_SIZE),
    "eyes": (0, CROP_SIZE // 2, 0, CROP_SIZE),
    "mouth": (2 * CROP_SIZE // 3, CROP_SIZE, 0, CROP_SIZE),
    "cheek_left": (CROP_SIZE // 3, 2 * CROP_SIZE // 3, 0, CROP_SIZE // 2),
    "cheek_right": (CROP_SIZE // 3, 2 * CROP_SIZE // 3, CROP_SIZE // 2, CROP_SIZE),
}
A05_REGIONS = ("eyes", "mouth", "cheek_left", "cheek_right")
PCA_DIM = 48

# Static visual (A01)
MAX_SAMPLE_ERROR_S = (1 / 30) + 1e-6
FACE_TEMPLATE_224 = np.array(
    [
        [76.5892, 103.3926],
        [147.0636, 103.0034],
        [112.0504, 143.4732],
        [83.0986, 184.7310],
        [141.4598, 184.4082],
    ],
    dtype=np.float32,
)

IMAGENET_MEAN = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def seed_everything(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_sample_id(sample_id: str) -> tuple[int, int]:
    subject_id, session_index = str(sample_id).split("_", 1)
    return int(subject_id), int(session_index)


def atomic_npz(path: Path, arrays: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as handle:
        tmp = Path(handle.name)
    try:
        np.savez_compressed(tmp, **arrays)
        tmp.replace(path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


# --------------------------------------------------------------------------- #
# Dataset index (from raw AVEC2014 tree)
# --------------------------------------------------------------------------- #


def load_partition_labels(partition: str, expected: int) -> np.ndarray:
    mat_path = DATASET_ROOT / "label" / PARTITIONS[partition]["mat_file"]
    labels = np.asarray(loadmat(mat_path)["data"]).squeeze().astype(np.float64)
    if labels.shape != (expected,) or not np.isfinite(labels).all():
        raise ValueError(f"{mat_path}: expected {expected} finite labels")
    return labels


def build_partition_index(partition: str, *, with_labels: bool) -> pd.DataFrame:
    video_dir = DATASET_ROOT / PARTITIONS[partition]["video_dir"]
    tasks: dict[str, dict[str, Path]] = {}
    for path in sorted(video_dir.glob("*.mp4")):
        match = VIDEO_RE.match(path.name)
        if match:
            tasks.setdefault(match["sample_id"], {})[match["task"]] = path
    rows = []
    for sample_id in sorted(tasks, key=parse_sample_id):
        available = tasks[sample_id]
        if set(available) != set(TASK_ORDER):
            raise ValueError(f"{sample_id}: need Freeform and Northwind")
        subject_id, session_index = parse_sample_id(sample_id)
        rows.append(
            {
                "sample_id": sample_id,
                "subject_id": subject_id,
                "session_index": session_index,
                "official_partition": partition,
                "freeform_path": str(available["Freeform"]),
                "northwind_path": str(available["Northwind"]),
            }
        )
    index = pd.DataFrame(rows).sort_values(["subject_id", "session_index"]).reset_index(drop=True)
    if with_labels:
        index["bdi"] = load_partition_labels(partition, len(index))
    return index


def load_traindev_index() -> pd.DataFrame:
    parts = [build_partition_index(p, with_labels=True) for p in ("Train", "Dev")]
    index = pd.concat(parts, ignore_index=True)
    return index.sort_values(["subject_id", "session_index"]).reset_index(drop=True)


def load_test_index() -> pd.DataFrame:
    return build_partition_index("Test", with_labels=False)


def load_test_labels(test_index: pd.DataFrame) -> np.ndarray:
    return load_partition_labels("Test", len(test_index))


def make_folds(index: pd.DataFrame) -> list[dict]:
    """Outer + nested inner subject-wise folds from embedded FOLD_VAL_SUBJECTS."""
    folds = []
    for fold_id in range(5):
        val_subjects = set(FOLD_VAL_SUBJECTS[fold_id])
        outer_val = index.index[index.subject_id.isin(val_subjects)].to_numpy()
        outer_train = index.index[~index.subject_id.isin(val_subjects)].to_numpy()
        inner_id = (fold_id + 1) % 5
        inner_subjects = set(FOLD_VAL_SUBJECTS[inner_id])
        inner_val = index.index[
            index.subject_id.isin(inner_subjects) & ~index.subject_id.isin(val_subjects)
        ].to_numpy()
        inner_train = np.setdiff1d(outer_train, inner_val)
        folds.append(
            {
                "fold_id": fold_id,
                "inner_val_fold": inner_id,
                "outer_train": outer_train,
                "outer_val": outer_val,
                "inner_train": inner_train,
                "inner_val": inner_val,
            }
        )
    return folds


# --------------------------------------------------------------------------- #
# Metrics / preprocessing
# --------------------------------------------------------------------------- #


def metric_vector(y_true, y_pred) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=np.float64).ravel()
    y_pred = np.asarray(y_pred, dtype=np.float64).ravel()
    error = y_pred - y_true
    mae = float(np.mean(np.abs(error)))
    rmse = float(np.sqrt(np.mean(error**2)))
    y_bar, p_bar = float(np.mean(y_true)), float(np.mean(y_pred))
    var_y = float(np.mean((y_true - y_bar) ** 2))
    var_p = float(np.mean((y_pred - p_bar) ** 2))
    cov = float(np.mean((y_true - y_bar) * (y_pred - p_bar)))
    pcc = 0.0 if var_y <= 0 or var_p <= 0 else cov / float(np.sqrt(var_y * var_p))
    denom = var_y + var_p + (y_bar - p_bar) ** 2
    ccc = 0.0 if denom <= 0 else 2 * cov / denom
    return {"mae": mae, "rmse": rmse, "ccc": float(ccc), "pcc": float(pcc)}


class MissingAwareZScore:
    def fit(self, values: np.ndarray, missing: np.ndarray) -> "MissingAwareZScore":
        observed = ~missing
        counts = observed.sum(axis=0)
        dim = values.shape[1]
        self.mean_ = np.zeros(dim, np.float32)
        self.scale_ = np.ones(dim, np.float32)
        self.low_variance_ = np.ones(dim, bool)
        usable = counts > 0
        if usable.any():
            totals = np.where(observed[:, usable], values[:, usable], 0.0).sum(axis=0)
            mean = totals / counts[usable]
            self.mean_[usable] = mean.astype(np.float32)
            variance = (
                np.where(observed[:, usable], (values[:, usable] - mean) ** 2, 0.0).sum(axis=0)
                / counts[usable]
            )
            scale = np.sqrt(variance).astype(np.float32)
            low = scale < LOW_VARIANCE_THRESHOLD
            self.low_variance_[usable] = low
            self.scale_[usable] = np.where(low, 1.0, scale)
        return self

    def transform(self, values: np.ndarray, missing: np.ndarray) -> np.ndarray:
        out = np.zeros_like(values, dtype=np.float32)
        observed = ~missing
        out[observed] = ((values - self.mean_) / self.scale_)[observed]
        out[:, self.low_variance_] = 0.0
        return np.clip(out, -Z_CLIP, Z_CLIP).astype(np.float32)


class DeterministicPCA:
    def __init__(self, n_components: int):
        self.n_components = int(n_components)

    def fit(self, rows: np.ndarray) -> "DeterministicPCA":
        rows = np.asarray(rows, dtype=np.float64)
        k = min(self.n_components, rows.shape[0], rows.shape[1])
        if rows.shape[0] == 0 or k <= 0:
            self.components_ = np.zeros((max(self.n_components, 1), rows.shape[1]), np.float32)
            self.n_kept_ = 0
            return self
        _, _, vt = np.linalg.svd(rows, full_matrices=False)
        components = vt[:k]
        signs = np.sign(components[np.arange(k), np.abs(components).argmax(axis=1)])
        signs[signs == 0] = 1.0
        components = components * signs[:, None]
        if k < self.n_components:
            components = np.vstack([components, np.zeros((self.n_components - k, rows.shape[1]))])
        self.components_ = components.astype(np.float32)
        self.n_kept_ = int(k)
        return self

    def transform(self, rows: np.ndarray) -> np.ndarray:
        return (np.asarray(rows, dtype=np.float32) @ self.components_.T).astype(np.float32)


def target_stats(y: np.ndarray) -> tuple[float, float]:
    return float(np.mean(y)), float(max(np.std(y), 1e-6))


def count_parameters(module: nn.Module) -> dict[str, int]:
    trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
    total = sum(p.numel() for p in module.parameters())
    return {"trainable": int(trainable), "total": int(total)}


# --------------------------------------------------------------------------- #
# Face / backbone helpers
# --------------------------------------------------------------------------- #


def pick_face(boxes, probabilities) -> int | None:
    candidates = []
    for index, (box, probability) in enumerate(zip(boxes, probabilities)):
        if box is None or probability is None or not np.isfinite(float(probability)):
            continue
        x1, y1, x2, y2 = (float(v) for v in box)
        candidates.append((-float(probability), -max(0.0, x2 - x1) * max(0.0, y2 - y1), x1, y1, index))
    if not candidates:
        return None
    return sorted(candidates)[0][-1]


def load_backbone(device: torch.device):
    """Regional path: features+avgpool with manual ImageNet normalize."""
    from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

    weights = MobileNet_V3_Small_Weights.DEFAULT
    model = mobilenet_v3_small(weights=weights)
    backbone = nn.Sequential(model.features, model.avgpool).to(device).eval()
    for parameter in backbone.parameters():
        parameter.requires_grad_(False)
    return backbone, str(weights)


def load_static_backbone(device: torch.device):
    """A01-faithful static path: children()[:-1] + weights.transforms()."""
    from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

    weights = MobileNet_V3_Small_Weights.DEFAULT
    visual = mobilenet_v3_small(weights=weights).to(device).eval()
    backbone = nn.Sequential(*list(visual.children())[:-1]).to(device).eval()
    for parameter in backbone.parameters():
        parameter.requires_grad_(False)
    return backbone, weights, str(weights)


@torch.inference_mode()
def embed_uint8(backbone, batch_uint8: np.ndarray, device: torch.device, chunk: int = 160) -> np.ndarray:
    outputs = []
    for start in range(0, len(batch_uint8), chunk):
        block = batch_uint8[start : start + chunk].astype(np.float32) / 255.0
        block = (block - IMAGENET_MEAN) / IMAGENET_STD
        tensor = torch.from_numpy(np.ascontiguousarray(block.transpose(0, 3, 1, 2))).to(device)
        outputs.append(backbone(tensor).flatten(1).float().cpu().numpy())
    return (
        np.concatenate(outputs, axis=0).astype(np.float32)
        if outputs
        else np.zeros((0, EMBED_DIM), np.float32)
    )


# --------------------------------------------------------------------------- #
# Audio eGeMAPS
# --------------------------------------------------------------------------- #


def extract_egemaps(video_path: Path, smile) -> tuple[np.ndarray, bool]:
    with tempfile.TemporaryDirectory() as temp_dir:
        wav_path = Path(temp_dir) / "audio.wav"
        subprocess.run(
            [
                "ffmpeg", "-y", "-v", "error",
                "-i", str(video_path),
                "-vn", "-ac", "1", "-ar", "16000",
                str(wav_path),
            ],
            check=True,
        )
        frame = smile.process_file(str(wav_path))
    values = frame.to_numpy(dtype=np.float32).reshape(-1)
    ok = values.shape == (88,) and bool(np.isfinite(values).all())
    if not ok:
        return np.zeros(88, np.float32), False
    return values, True


def extract_audio_sample(sample_id: str, paths: dict[str, Path], smile) -> dict:
    feats, valid = [], []
    for task in TASK_ORDER:
        values, ok = extract_egemaps(paths[task], smile)
        feats.append(values)
        valid.append(ok)
    task_valid = np.asarray(valid, bool)
    task_features = np.stack(feats).astype(np.float32)
    return {
        "task_names": np.asarray(TASK_ORDER),
        "task_features": np.where(task_valid[:, None], task_features, 0.0),
        "task_feature_missing_mask": (~task_valid)[:, None].repeat(88, axis=1),
        "task_present": np.ones(2, bool),
        "task_valid": task_valid,
    }


# --------------------------------------------------------------------------- #
# Static visual (A01-style)
# --------------------------------------------------------------------------- #


def sample_frames_2fps(video_path: Path):
    cap = cv2.VideoCapture(str(video_path), cv2.CAP_FFMPEG)
    if not cap.isOpened():
        raise RuntimeError(f"cannot decode {video_path}")
    next_target, frames, previous, used_indices, decode_index = 0.0, [], None, set(), 0
    try:
        while True:
            ok, frame_bgr = cap.read()
            if not ok:
                break
            timestamp = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            current = (decode_index, timestamp, cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
            while timestamp + 1e-9 >= next_target:
                candidates = [current] if previous is None else [previous, current]
                candidate = min(candidates, key=lambda item: (abs(item[1] - next_target), item[1], item[0]))
                if candidate[0] not in used_indices and abs(candidate[1] - next_target) <= MAX_SAMPLE_ERROR_S:
                    frames.append(candidate[2])
                    used_indices.add(candidate[0])
                next_target += 0.5
            previous = current
            decode_index += 1
    finally:
        cap.release()
    return frames


def align_face_5point(frame_rgb: np.ndarray, detector) -> np.ndarray | None:
    boxes, probabilities, landmarks = detector.detect(frame_rgb, landmarks=True)
    if boxes is None or probabilities is None or landmarks is None:
        return None
    index = pick_face(boxes, probabilities)
    if index is None:
        return None
    matrix, _ = cv2.estimateAffinePartial2D(
        np.asarray(landmarks[index], dtype=np.float32), FACE_TEMPLATE_224, method=cv2.LMEDS
    )
    if matrix is None:
        return None
    return cv2.warpAffine(
        frame_rgb, matrix, (224, 224), flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT, borderValue=0,
    )


@torch.inference_mode()
def extract_static_task(video_path: Path, detector, backbone, weights, device) -> tuple[np.ndarray, bool]:
    """Match A01: weights.transforms() on the 5-point-aligned face crop."""
    transform = weights.transforms()
    embeddings = []
    for frame in sample_frames_2fps(video_path):
        face = align_face_5point(frame, detector)
        if face is None:
            continue
        tensor = transform(Image.fromarray(face)).unsqueeze(0).to(device)
        emb = backbone(tensor).flatten(1).float().cpu().numpy()[0]
        embeddings.append(emb)
    if not embeddings:
        return np.zeros(EMBED_DIM, np.float32), False
    return np.mean(np.stack(embeddings), axis=0).astype(np.float32), True


def extract_static_sample(sample_id: str, paths: dict[str, Path], detector, backbone, weights, device) -> dict:
    feats, valid = [], []
    for task in TASK_ORDER:
        values, ok = extract_static_task(paths[task], detector, backbone, weights, device)
        feats.append(values)
        valid.append(ok)
    task_valid = np.asarray(valid, bool)
    task_features = np.stack(feats).astype(np.float32)
    return {
        "task_names": np.asarray(TASK_ORDER),
        "task_features": np.where(task_valid[:, None], task_features, 0.0),
        "task_feature_missing_mask": (~task_valid)[:, None].repeat(EMBED_DIM, axis=1),
        "task_present": np.ones(2, bool),
        "task_valid": task_valid,
    }


# --------------------------------------------------------------------------- #
# Regional visual (A05-style)
# --------------------------------------------------------------------------- #


def frame_plan(n_frames: int, fps: float) -> tuple[np.ndarray, np.ndarray]:
    gap = max(1, int(round(PAIR_GAP_S * fps)))
    indices, segments = [], []
    for segment in range(N_SEGMENTS):
        start = segment * n_frames / N_SEGMENTS
        stop = (segment + 1) * n_frames / N_SEGMENTS
        anchor = int(np.floor((start + stop) / 2.0))
        for offset in range(FRAMES_PER_SEGMENT):
            index = min(max(anchor + offset * gap, 0), n_frames - 1)
            indices.append(index)
            segments.append(segment)
    return np.asarray(indices, np.int64), np.asarray(segments, np.int16)


def decode_planned_frames(video_path: Path):
    capture = cv2.VideoCapture(str(video_path), cv2.CAP_FFMPEG)
    if not capture.isOpened():
        raise RuntimeError(f"cannot decode {video_path}")
    try:
        n_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        indices, segments = frame_plan(n_frames, fps)
        wanted: dict[int, list[int]] = {}
        for slot, index in enumerate(indices):
            wanted.setdefault(int(index), []).append(slot)
        frames: list[np.ndarray | None] = [None] * len(indices)
        timestamps = np.full(len(indices), np.nan, np.float32)
        decoded = 0
        highest = max(wanted)
        while decoded <= highest:
            ok, frame_bgr = capture.read()
            if not ok:
                break
            if decoded in wanted:
                timestamp = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
                rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                for slot in wanted[decoded]:
                    frames[slot] = rgb
                    timestamps[slot] = timestamp
            decoded += 1
    finally:
        capture.release()
    return frames, timestamps, segments


def eye_similarity_matrix(left_eye, right_eye) -> np.ndarray | None:
    source = np.asarray([left_eye, right_eye], dtype=np.float64)
    target = np.asarray([EYE_LEFT_TARGET, EYE_RIGHT_TARGET], dtype=np.float64)
    source_delta = source[1] - source[0]
    target_delta = target[1] - target[0]
    source_norm = float(np.hypot(*source_delta))
    if not np.isfinite(source_norm) or source_norm < 1e-3:
        return None
    scale = float(np.hypot(*target_delta)) / source_norm
    angle = float(
        np.arctan2(target_delta[1], target_delta[0]) - np.arctan2(source_delta[1], source_delta[0])
    )
    cos, sin = np.cos(angle) * scale, np.sin(angle) * scale
    rotation = np.asarray([[cos, -sin], [sin, cos]], dtype=np.float64)
    translation = target[0] - rotation @ source[0]
    return np.hstack([rotation, translation.reshape(2, 1)]).astype(np.float64)


def align_crop_eyes(frame_rgb: np.ndarray, landmarks: np.ndarray) -> np.ndarray | None:
    matrix = eye_similarity_matrix(landmarks[0], landmarks[1])
    if matrix is None:
        return None
    return cv2.warpAffine(
        frame_rgb, matrix, (CROP_SIZE, CROP_SIZE), flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT, borderValue=0,
    )


def region_stack(crop: np.ndarray) -> np.ndarray:
    regions = np.empty((len(REGION_NAMES), CROP_SIZE, CROP_SIZE, 3), np.uint8)
    for i, name in enumerate(REGION_NAMES):
        y0, y1, x0, x1 = REGION_BOXES[name]
        patch = crop[y0:y1, x0:x1]
        if patch.shape[0] != CROP_SIZE or patch.shape[1] != CROP_SIZE:
            patch = cv2.resize(patch, (CROP_SIZE, CROP_SIZE), interpolation=cv2.INTER_LINEAR)
        regions[i] = patch
    return regions


def extract_regional_task(video_path: Path, detector, backbone, device, detect_batch: int = 16):
    frames, timestamps, segments = decode_planned_frames(video_path)
    features = np.zeros((T_FRAMES, len(REGION_NAMES), EMBED_DIM), np.float32)
    valid = np.zeros(T_FRAMES, bool)
    timestamps = np.nan_to_num(timestamps, nan=0.0).astype(np.float32)
    present = [slot for slot, frame in enumerate(frames) if frame is not None]
    crops: dict[int, np.ndarray] = {}
    for start in range(0, len(present), detect_batch):
        slots = present[start : start + detect_batch]
        batch = np.stack([frames[slot] for slot in slots])
        boxes, probabilities, landmarks = detector.detect(batch, landmarks=True)
        for slot, box, probability, landmark in zip(slots, boxes, probabilities, landmarks):
            if box is None or landmark is None:
                continue
            index = pick_face(box, probability)
            if index is None:
                continue
            crop = align_crop_eyes(frames[slot], np.asarray(landmark[index], dtype=np.float64))
            if crop is None:
                continue
            crops[slot] = crop
            valid[slot] = True
    if crops:
        slots = sorted(crops)
        stacked = np.concatenate([region_stack(crops[slot]) for slot in slots], axis=0)
        embeddings = embed_uint8(backbone, stacked, device)
        embeddings = embeddings.reshape(len(slots), len(REGION_NAMES), EMBED_DIM)
        for position, slot in enumerate(slots):
            features[slot] = embeddings[position]
    return features, valid, timestamps, segments


def extract_regional_sample(sample_id: str, paths: dict[str, Path], detector, backbone, device) -> dict:
    blocks, masks, times, segs, present, tvalid = [], [], [], [], [], []
    for task in TASK_ORDER:
        features, valid, timestamps, segments = extract_regional_task(
            paths[task], detector, backbone, device
        )
        blocks.append(features)
        masks.append(valid)
        times.append(timestamps)
        segs.append(segments)
        present.append(True)
        tvalid.append(bool(valid.any()))
    return {
        "task_names": np.asarray(TASK_ORDER),
        "region_names": np.asarray(REGION_NAMES),
        "region_features": np.stack(blocks).astype(np.float32),
        "frame_valid_mask": np.stack(masks),
        "frame_timestamps_s": np.stack(times).astype(np.float32),
        "segment_index": np.stack(segs).astype(np.int16),
        "task_present": np.asarray(present, bool),
        "task_valid": np.asarray(tvalid, bool),
    }


# --------------------------------------------------------------------------- #
# Feature loading
# --------------------------------------------------------------------------- #


@dataclass
class StaticBundle:
    sample_ids: np.ndarray
    visual: np.ndarray
    visual_missing: np.ndarray
    visual_avail: np.ndarray
    audio: np.ndarray
    audio_missing: np.ndarray
    audio_avail: np.ndarray


@dataclass
class RegionalBundle:
    sample_ids: np.ndarray
    region_features: np.ndarray
    frame_valid: np.ndarray
    segment_index: np.ndarray
    task_valid: np.ndarray
    region_names: tuple[str, ...]
    audio: np.ndarray
    audio_missing: np.ndarray
    audio_avail: np.ndarray


def _load_task_npz(root: Path, sample_id: str, key: str = "task_features"):
    path = root / f"{sample_id}.npz"
    with np.load(path, allow_pickle=False) as data:
        values = np.asarray(data[key], np.float32)
        missing = np.asarray(data["task_feature_missing_mask"], bool)
        avail = (np.asarray(data["task_present"], bool) & np.asarray(data["task_valid"], bool)).astype(
            np.float32
        )
    return values, missing, avail


def load_static_bundle(index: pd.DataFrame) -> StaticBundle:
    visual_root = FEATURES_ROOT / "static_visual"
    audio_root = FEATURES_ROOT / "audio"
    visuals, vmiss, vavail, audios, amiss, aavail = [], [], [], [], [], []
    for sample_id in index.sample_id.astype(str):
        v, vm, va = _load_task_npz(visual_root, sample_id)
        a, am, aa = _load_task_npz(audio_root, sample_id)
        visuals.append(v)
        vmiss.append(vm)
        vavail.append(va)
        audios.append(a)
        amiss.append(am)
        aavail.append(aa)
    return StaticBundle(
        index.sample_id.astype(str).to_numpy(),
        np.stack(visuals),
        np.stack(vmiss),
        np.stack(vavail),
        np.stack(audios),
        np.stack(amiss),
        np.stack(aavail),
    )


def load_regional_bundle(index: pd.DataFrame) -> RegionalBundle:
    region_root = FEATURES_ROOT / "regions"
    audio_root = FEATURES_ROOT / "audio"
    features, valid, segments, task_valid = [], [], [], []
    audios, amiss, aavail = [], [], []
    region_names = None
    for sample_id in index.sample_id.astype(str):
        path = region_root / f"{sample_id}.npz"
        with np.load(path, allow_pickle=False) as data:
            names = tuple(str(r) for r in data["region_names"])
            if region_names is None:
                region_names = names
            block = np.asarray(data["region_features"], np.float32)
            mask = np.asarray(data["frame_valid_mask"], bool)
            segment = np.asarray(data["segment_index"], np.int16)
            present = np.asarray(data["task_present"], bool)
            available = present & np.asarray(data["task_valid"], bool)
        mask = mask & available[:, None]
        features.append(np.where(mask[:, :, None, None], block, 0.0))
        valid.append(mask)
        segments.append(segment)
        task_valid.append(available)
        a, am, aa = _load_task_npz(audio_root, sample_id)
        audios.append(a)
        amiss.append(am)
        aavail.append(aa)
    return RegionalBundle(
        index.sample_id.astype(str).to_numpy(),
        np.stack(features).astype(np.float32),
        np.stack(valid),
        np.stack(segments),
        np.stack(task_valid),
        region_names or REGION_NAMES,
        np.stack(audios),
        np.stack(amiss),
        np.stack(aavail),
    )


# --------------------------------------------------------------------------- #
# Static model (A01)
# --------------------------------------------------------------------------- #


class StaticPreprocessor:
    def fit(self, bundle: StaticBundle, fit_rows: np.ndarray) -> "StaticPreprocessor":
        self.scalers_ = {}
        for key, values, missing in [
            ("visual", bundle.visual, bundle.visual_missing),
            ("audio", bundle.audio, bundle.audio_missing),
        ]:
            flat = values[fit_rows].reshape(-1, values.shape[2])
            miss = missing[fit_rows].reshape(-1, values.shape[2])
            self.scalers_[key] = MissingAwareZScore().fit(flat, miss)
        return self

    def transform(self, bundle: StaticBundle, rows: np.ndarray) -> tuple[torch.Tensor, int]:
        columns = []
        for task in range(2):
            for key, values, missing in [
                ("visual", bundle.visual, bundle.visual_missing),
                ("audio", bundle.audio, bundle.audio_missing),
            ]:
                block = self.scalers_[key].transform(values[rows][:, task], missing[rows][:, task])
                columns.append(block)
        avail = np.concatenate(
            [bundle.visual_avail[rows], bundle.audio_avail[rows]], axis=1
        ).astype(np.float32)
        columns.append(avail)
        matrix = np.concatenate(columns, axis=1).astype(np.float32)
        return torch.from_numpy(matrix), int(matrix.shape[1])


class ConcatMLP(nn.Module):
    def __init__(self, input_dim: int, hidden=(256, 64), dropout: float = 0.2):
        super().__init__()
        layers, width = [], int(input_dim)
        for size in hidden:
            layers += [nn.Linear(width, size), nn.GELU(), nn.Dropout(dropout)]
            width = size
        layers.append(nn.Linear(width, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


STATIC_CONFIG = {
    "learning_rate": 1e-4,
    "weight_decay": 1e-5,
    "batch_size": 32,
    "max_epochs": 200,
    "patience": 20,
    "warmup_epochs": 10,
    "min_delta": 0.01,
    "grad_clip": 1.0,
    "dropout": 0.2,
    "hidden": (256, 64),
}


def train_static_epochs(model, x, y, config, generator, epochs, *, validation, early_stop):
    # A01 / atlas_core uses AdamW, not Adam.
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"]
    )
    selected_state = selected_metrics = None
    selected_epoch = stale = 0
    stopping_mae = None
    stop_now = False
    epoch = 0
    for epoch in range(1, int(epochs) + 1):
        model.train()
        perm = torch.randperm(len(x), generator=generator)
        for start in range(0, len(x), config["batch_size"]):
            rows = perm[start : start + config["batch_size"]].to(y.device)
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.l1_loss(model(x[rows]), y[rows])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), config["grad_clip"])
            optimizer.step()
        if validation is not None:
            x_val, y_val = validation
            model.eval()
            with torch.inference_mode():
                pred = model(x_val).detach().cpu().numpy()
            metrics = metric_vector(y_val, pred)
            rank = (metrics["mae"], metrics["rmse"], epoch)
            current = None if selected_metrics is None else (
                selected_metrics["mae"], selected_metrics["rmse"], selected_epoch
            )
            if current is None or rank < current:
                selected_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                selected_epoch, selected_metrics = epoch, metrics
            if stopping_mae is None or metrics["mae"] < stopping_mae - config["min_delta"]:
                stopping_mae, stale = metrics["mae"], 0
            else:
                stale += 1
            stop_now = early_stop and epoch >= config["warmup_epochs"] and stale >= config["patience"]
        if stop_now:
            break
    return selected_state, selected_epoch, selected_metrics


def run_cv_static(bundle: StaticBundle, index: pd.DataFrame, folds: list[dict], config=None):
    config = {**STATIC_CONFIG, **(config or {})}
    y_np = index.bdi.to_numpy(np.float32)
    oof = np.full(len(index), np.nan, np.float64)
    fold_details = []
    for fold in folds:
        pre = StaticPreprocessor().fit(bundle, fold["inner_train"])
        x_tr, dim = pre.transform(bundle, fold["inner_train"])
        x_va, _ = pre.transform(bundle, fold["inner_val"])
        x_tr, x_va = x_tr.to(DEVICE), x_va.to(DEVICE)
        y_tr = torch.from_numpy(y_np[fold["inner_train"]]).to(DEVICE)
        seed_everything(SEED)
        model = ConcatMLP(dim, config["hidden"], config["dropout"]).to(DEVICE)
        gen = torch.Generator(device="cpu").manual_seed(SEED)
        state, epoch, metrics = train_static_epochs(
            model, x_tr, y_tr, config, gen, config["max_epochs"],
            validation=(x_va, y_np[fold["inner_val"]]), early_stop=True,
        )
        pre = StaticPreprocessor().fit(bundle, fold["outer_train"])
        x_out, dim = pre.transform(bundle, fold["outer_train"])
        x_val, _ = pre.transform(bundle, fold["outer_val"])
        x_out, x_val = x_out.to(DEVICE), x_val.to(DEVICE)
        y_out = torch.from_numpy(y_np[fold["outer_train"]]).to(DEVICE)
        seed_everything(SEED)
        model = ConcatMLP(dim, config["hidden"], config["dropout"]).to(DEVICE)
        gen = torch.Generator(device="cpu").manual_seed(SEED)
        train_static_epochs(
            model, x_out, y_out, config, gen, max(int(epoch), 1),
            validation=None, early_stop=False,
        )
        model.eval()
        with torch.inference_mode():
            pred = model(x_val).detach().cpu().numpy()
        oof[fold["outer_val"]] = pred
        fold_details.append({"fold_id": fold["fold_id"], "inner_best_epoch": int(epoch), "inner_metrics": metrics})
        print(f"  static fold {fold['fold_id']}: inner MAE {metrics['mae']:.3f} @ epoch {epoch}")
    return {"oof": oof, "metrics": metric_vector(y_np, oof), "fold_details": fold_details, "config": config}


def fit_static_final(bundle: StaticBundle, index: pd.DataFrame, epochs: int, config=None):
    config = {**STATIC_CONFIG, **(config or {})}
    y_np = index.bdi.to_numpy(np.float32)
    rows = np.arange(len(index))
    pre = StaticPreprocessor().fit(bundle, rows)
    x, dim = pre.transform(bundle, rows)
    x = x.to(DEVICE)
    y = torch.from_numpy(y_np).to(DEVICE)
    seed_everything(SEED)
    model = ConcatMLP(dim, config["hidden"], config["dropout"]).to(DEVICE)
    gen = torch.Generator(device="cpu").manual_seed(SEED)
    train_static_epochs(model, x, y, config, gen, max(int(epochs), 1), validation=None, early_stop=False)
    return model, pre, dim


# --------------------------------------------------------------------------- #
# Regional model (A05)
# --------------------------------------------------------------------------- #


@dataclass
class SeqTensors:
    seq: torch.Tensor
    seq_mask: torch.Tensor
    motion: torch.Tensor
    task_avail: torch.Tensor
    audio: torch.Tensor
    audio_avail: torch.Tensor

    def __len__(self):
        return int(self.seq.shape[0])

    def select(self, rows):
        return SeqTensors(
            self.seq[rows], self.seq_mask[rows], self.motion[rows], self.task_avail[rows],
            self.audio[rows], self.audio_avail[rows],
        )

    @property
    def spec(self):
        return {
            "n_regions": int(self.seq.shape[3]),
            "region_dim": int(self.seq.shape[4]),
            "audio_dim": int(self.audio.shape[2]),
        }


class SeqPreprocessor:
    def __init__(self, region_names=A05_REGIONS, pca_dim=PCA_DIM):
        self.region_names = tuple(region_names)
        self.pca_dim = int(pca_dim)

    def fit(self, bundle: RegionalBundle, fit_rows: np.ndarray) -> "SeqPreprocessor":
        self.region_indices_ = [bundle.region_names.index(n) for n in self.region_names]
        self.scalers_ = []
        self.pcas_ = []
        for region in self.region_indices_:
            block = bundle.region_features[fit_rows][:, :, :, region, :].reshape(-1, EMBED_DIM)
            mask = bundle.frame_valid[fit_rows]
            observed = np.repeat(mask.reshape(-1)[:, None], EMBED_DIM, axis=1)
            scaler = MissingAwareZScore().fit(block, ~observed)
            standardized = scaler.transform(block, ~observed)
            pca = DeterministicPCA(self.pca_dim).fit(standardized[mask.reshape(-1)])
            self.scalers_.append(scaler)
            self.pcas_.append(pca)
        eg = bundle.audio[fit_rows].reshape(-1, 88)
        eg_m = bundle.audio_missing[fit_rows].reshape(-1, 88)
        self.audio_scaler_ = MissingAwareZScore().fit(eg, eg_m)
        return self

    def transform(self, bundle: RegionalBundle, rows: np.ndarray) -> SeqTensors:
        n = len(rows)
        mask = bundle.frame_valid[rows]
        projected = np.zeros((n, 2, T_FRAMES, len(self.region_indices_), self.pca_dim), np.float32)
        for slot, region in enumerate(self.region_indices_):
            block = bundle.region_features[rows][:, :, :, region, :].reshape(-1, EMBED_DIM)
            observed = np.repeat(mask.reshape(-1)[:, None], EMBED_DIM, axis=1)
            standardized = self.scalers_[slot].transform(block, ~observed)
            reduced = self.pcas_[slot].transform(standardized)
            reduced[~mask.reshape(-1)] = 0.0
            projected[:, :, :, slot, :] = reduced.reshape(n, 2, T_FRAMES, self.pca_dim)
        motion = self._segment_motion(projected, mask, bundle.segment_index[rows])
        audio = self.audio_scaler_.transform(
            bundle.audio[rows].reshape(-1, 88), bundle.audio_missing[rows].reshape(-1, 88)
        ).reshape(n, 2, 88)
        return SeqTensors(
            torch.from_numpy(projected).to(DEVICE),
            torch.from_numpy(mask.astype(np.float32)).to(DEVICE),
            torch.from_numpy(motion).to(DEVICE),
            torch.from_numpy(bundle.task_valid[rows].astype(np.float32)).to(DEVICE),
            torch.from_numpy(audio.astype(np.float32)).to(DEVICE),
            torch.from_numpy(bundle.audio_avail[rows].astype(np.float32)).to(DEVICE),
        )

    @staticmethod
    def _segment_motion(projected, mask, segments):
        n, _, n_frames, n_regions, pca_dim = projected.shape
        expected = np.repeat(np.arange(N_SEGMENTS), FRAMES_PER_SEGMENT).astype(np.int16)
        if n_frames != len(expected) or not np.array_equal(segments, np.broadcast_to(expected, segments.shape)):
            raise ValueError("segment_index does not match locked frame plan")
        grouped = projected.reshape(n, 2, N_SEGMENTS, FRAMES_PER_SEGMENT, n_regions, pca_dim)
        grouped_mask = mask.reshape(n, 2, N_SEGMENTS, FRAMES_PER_SEGMENT)
        complete = grouped_mask.all(axis=3)
        deltas = np.abs(grouped[:, :, :, 1] - grouped[:, :, :, 0])
        weights = complete[:, :, :, None, None].astype(np.float32)
        totals = weights.sum(axis=2)
        return ((deltas * weights).sum(axis=2) / np.maximum(totals, 1.0)).astype(np.float32)


class AttentionPool(nn.Module):
    def __init__(self, dim: int, hidden: int = 64):
        super().__init__()
        self.score = nn.Sequential(nn.Linear(dim, hidden), nn.Tanh(), nn.Linear(hidden, 1))

    def forward(self, seq: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        logits = self.score(seq).squeeze(-1)
        keep = mask.unsqueeze(-1) > 0
        logits = logits.masked_fill(~keep, float("-inf"))
        dead = ~keep.any(dim=2, keepdim=True)
        logits = torch.where(dead.expand_as(logits), torch.zeros_like(logits), logits)
        weights = torch.softmax(logits, dim=2).unsqueeze(-1)
        return torch.nan_to_num((seq * weights).sum(dim=2), nan=0.0)


class RegionalAttentionFusion(nn.Module):
    def __init__(self, spec: dict, config: dict, target_mean=0.0, target_std=1.0):
        super().__init__()
        self.register_buffer("target_mean", torch.tensor(float(target_mean)))
        self.register_buffer("target_std", torch.tensor(max(float(target_std), 1e-6)))
        self.n_regions = spec["n_regions"]
        self.region_dim = spec["region_dim"]
        d_model = int(config["d_model"])
        dropout = float(config["dropout"])
        self.token_dropout = float(config.get("token_dropout", 0.0))
        self.pool = AttentionPool(self.region_dim)
        self.region_projection = nn.Linear(self.region_dim, d_model)
        self.motion_projection = nn.Linear(self.region_dim, d_model)
        self.audio_projection = nn.Linear(spec["audio_dim"], d_model)
        self.task_embedding = nn.Parameter(torch.zeros(2, d_model))
        self.region_embedding = nn.Parameter(torch.zeros(self.n_regions, d_model))
        self.stream_embedding = nn.Parameter(torch.zeros(3, d_model))
        for p in (self.task_embedding, self.region_embedding, self.stream_embedding):
            nn.init.normal_(p, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=int(config["n_heads"]),
            dim_feedforward=int(config.get("dim_feedforward", d_model)),
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=int(config["n_layers"]), enable_nested_tensor=False)
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, int(config.get("head_hidden", 32))),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(int(config.get("head_hidden", 32)), 1),
        )
        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, batch: SeqTensors) -> torch.Tensor:
        pooled = self.pool(batch.seq, batch.seq_mask)
        b = pooled.shape[0]
        appearance = (
            self.region_projection(pooled)
            + self.task_embedding[None, :, None, :]
            + self.region_embedding[None, None, :, :]
            + self.stream_embedding[0]
        )
        motion = (
            self.motion_projection(batch.motion)
            + self.task_embedding[None, :, None, :]
            + self.region_embedding[None, None, :, :]
            + self.stream_embedding[1]
        )
        audio = (
            self.audio_projection(batch.audio)
            + self.task_embedding[None, :, :]
            + self.stream_embedding[2]
        )
        frames_present = (batch.seq_mask.sum(dim=2) > 0).float()
        region_avail = (frames_present * batch.task_avail).unsqueeze(-1).expand(-1, -1, self.n_regions)
        motion_present = (batch.motion.abs().sum(dim=-1).sum(dim=-1) > 0).float()
        motion_avail = (motion_present * batch.task_avail).unsqueeze(-1).expand(-1, -1, self.n_regions)
        tokens = torch.cat(
            [
                appearance.reshape(b, 2 * self.n_regions, -1),
                motion.reshape(b, 2 * self.n_regions, -1),
                audio,
            ],
            dim=1,
        )
        availability = torch.cat(
            [region_avail.reshape(b, -1), motion_avail.reshape(b, -1), batch.audio_avail], dim=1
        )
        if self.training and self.token_dropout > 0:
            draw = torch.rand(availability.shape, device=availability.device) < self.token_dropout
            kept = availability * (~draw).float()
            empty = (kept.sum(dim=1) == 0) & (availability.sum(dim=1) > 0)
            if empty.any():
                first = availability[empty].argmax(dim=1)
                kept[torch.nonzero(empty).squeeze(1), first] = 1.0
            availability = kept
        pad_mask = availability <= 0
        all_pad = pad_mask.all(dim=1)
        if all_pad.any():
            pad_mask = pad_mask.clone()
            pad_mask[all_pad, 0] = False
        encoded = self.encoder(tokens * availability.unsqueeze(-1), src_key_padding_mask=pad_mask)
        weights = (~pad_mask).float().unsqueeze(-1)
        pooled = (encoded * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)
        standardized = self.head(pooled).squeeze(-1) + self.bias
        return standardized * self.target_std + self.target_mean


REGIONAL_CONFIG = {
    "d_model": 64,
    "n_heads": 4,
    "n_layers": 1,
    "dim_feedforward": 64,
    "dropout": 0.5,
    "head_hidden": 32,
    "token_dropout": 0.15,
    "learning_rate": 3e-4,
    "weight_decay": 0.05,
    "batch_size": 16,
    "loss_name": "huber",
    "huber_beta": 1.0,
    "grad_clip": 1.0,
    "max_epochs": 300,
    "patience": 40,
    "warmup_epochs": 30,
    "min_delta": 1e-4,
    "clip_output": True,
}


def train_regional_epochs(model, tensors, y, config, generator, epochs, *, validation, early_stop):
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"]
    )
    selected_state = selected_metrics = None
    selected_epoch = stale = 0
    stopping_mae = None
    stop_now = False
    epoch = 0
    for epoch in range(1, int(epochs) + 1):
        model.train()
        perm = torch.randperm(len(tensors), generator=generator).to(y.device)
        for start in range(0, len(tensors), config["batch_size"]):
            rows = perm[start : start + config["batch_size"]]
            optimizer.zero_grad(set_to_none=True)
            pred = model(tensors.select(rows))
            loss = nn.functional.smooth_l1_loss(pred, y[rows], beta=float(config["huber_beta"]))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), config["grad_clip"])
            optimizer.step()
        if validation is not None:
            val_tensors, y_val = validation
            model.eval()
            with torch.inference_mode():
                pred = model(val_tensors).detach().cpu().numpy()
            if config.get("clip_output", False):
                pred = np.clip(
                    pred,
                    config.get("clip_min", BDI_MIN),
                    config.get("clip_max", BDI_MAX),
                )
            metrics = metric_vector(y_val, pred)
            rank = (metrics["mae"], metrics["rmse"], epoch)
            current = None if selected_metrics is None else (
                selected_metrics["mae"], selected_metrics["rmse"], selected_epoch
            )
            if current is None or rank < current:
                selected_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                selected_epoch, selected_metrics = epoch, metrics
            if stopping_mae is None or metrics["mae"] < stopping_mae - config["min_delta"]:
                stopping_mae, stale = metrics["mae"], 0
            else:
                stale += 1
            stop_now = early_stop and epoch >= config["warmup_epochs"] and stale >= config["patience"]
        if stop_now:
            break
    return selected_state, selected_epoch, selected_metrics


def run_cv_regional(bundle: RegionalBundle, index: pd.DataFrame, folds: list[dict], config=None):
    config = {**REGIONAL_CONFIG, **(config or {})}
    y_np = index.bdi.to_numpy(np.float32)
    oof = np.full(len(index), np.nan, np.float64)
    fold_details = []
    for fold in folds:
        pre = SeqPreprocessor().fit(bundle, fold["inner_train"])
        tr = pre.transform(bundle, fold["inner_train"])
        va = pre.transform(bundle, fold["inner_val"])
        y_tr = torch.from_numpy(y_np[fold["inner_train"]]).to(DEVICE)
        mean, std = target_stats(y_np[fold["inner_train"]])
        seed_everything(SEED)
        model = RegionalAttentionFusion(tr.spec, config, mean, std).to(DEVICE)
        gen = torch.Generator(device="cpu").manual_seed(SEED)
        state, epoch, metrics = train_regional_epochs(
            model, tr, y_tr, config, gen, config["max_epochs"],
            validation=(va, y_np[fold["inner_val"]]), early_stop=True,
        )
        pre = SeqPreprocessor().fit(bundle, fold["outer_train"])
        tr = pre.transform(bundle, fold["outer_train"])
        va = pre.transform(bundle, fold["outer_val"])
        y_tr = torch.from_numpy(y_np[fold["outer_train"]]).to(DEVICE)
        mean, std = target_stats(y_np[fold["outer_train"]])
        seed_everything(SEED)
        model = RegionalAttentionFusion(tr.spec, config, mean, std).to(DEVICE)
        gen = torch.Generator(device="cpu").manual_seed(SEED)
        train_regional_epochs(
            model, tr, y_tr, config, gen, max(int(epoch), 1),
            validation=None, early_stop=False,
        )
        model.eval()
        with torch.inference_mode():
            pred = model(va).detach().cpu().numpy()
        if config.get("clip_output", False):
            pred = np.clip(
                pred,
                config.get("clip_min", BDI_MIN),
                config.get("clip_max", BDI_MAX),
            )
        oof[fold["outer_val"]] = pred
        fold_details.append({"fold_id": fold["fold_id"], "inner_best_epoch": int(epoch), "inner_metrics": metrics})
        print(f"  regional fold {fold['fold_id']}: inner MAE {metrics['mae']:.3f} @ epoch {epoch}")
    return {"oof": oof, "metrics": metric_vector(y_np, oof), "fold_details": fold_details, "config": config}


def fit_regional_final(bundle: RegionalBundle, index: pd.DataFrame, epochs: int, config=None):
    config = {**REGIONAL_CONFIG, **(config or {})}
    y_np = index.bdi.to_numpy(np.float32)
    rows = np.arange(len(index))
    pre = SeqPreprocessor().fit(bundle, rows)
    tensors = pre.transform(bundle, rows)
    y = torch.from_numpy(y_np).to(DEVICE)
    mean, std = target_stats(y_np)
    seed_everything(SEED)
    model = RegionalAttentionFusion(tensors.spec, config, mean, std).to(DEVICE)
    gen = torch.Generator(device="cpu").manual_seed(SEED)
    train_regional_epochs(
        model, tensors, y, config, gen, max(int(epochs), 1),
        validation=None, early_stop=False,
    )
    return model, pre, tensors.spec


# --------------------------------------------------------------------------- #
# Late fusion
# --------------------------------------------------------------------------- #


def search_blend_weight(primary: np.ndarray, secondary: np.ndarray, y_true: np.ndarray, grid: int = 1001):
    best_w, best_metrics, best_key = 0.5, None, None
    for index in range(grid):
        weight = index / (grid - 1)
        pred = weight * primary + (1.0 - weight) * secondary
        metrics = metric_vector(y_true, pred)
        key = (metrics["mae"], metrics["rmse"], -metrics["ccc"], -metrics["pcc"])
        if best_key is None or key < best_key:
            best_w, best_metrics, best_key = weight, metrics, key
    return best_w, best_metrics


def median_epoch(fold_details: list[dict]) -> int:
    epochs = sorted(int(d["inner_best_epoch"]) for d in fold_details)
    return int(epochs[len(epochs) // 2])
