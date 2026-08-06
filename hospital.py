"""Hospital / HAMD interview dataset adapter for the win/ extract stack.

Keeps AVEC2014 paths in ``lib.py`` untouched. Hospital features go under
``win/features_hospital/``. Each sample is one long interview MP4; the 2-task
NPZ schema is preserved by filling Freeform and marking Northwind absent.
"""

from __future__ import annotations

import re
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image

import lib as W

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #

HOSPITAL_ROOT = Path(r"E:/Depression/Dataset")
FEATURES_HOSPITAL_ROOT = W.WIN_ROOT / "features_hospital"
ARTIFACTS_HOSPITAL_ROOT = W.WIN_ROOT / "artifacts_hospital"
SMOKE_DIR_NAME = "@Dataset"
PARTITION_DIRS = ("train", "dev", "test")
LABEL_CSV_NAME = "label.csv"
DETECT_SCALE = 0.5
VIDEO_STEM_RE = re.compile(r"^(?P<stem>\d+)$", re.IGNORECASE)
# HAMD-17 style range (dataset observed max ~44); used for regional clip_output.
HAMD_MIN, HAMD_MAX = 0.0, 52.0
REGIONAL_CONFIG = {
    **W.REGIONAL_CONFIG,
    "clip_min": HAMD_MIN,
    "clip_max": HAMD_MAX,
}


def normalize_sample_id(stem: str | int) -> str:
    """Canonical zero-padded id used as NPZ stem (e.g. 1 -> '0001')."""
    return f"{int(stem):04d}"


def _find_video(folder: Path, sample_id: str) -> Path | None:
    for suffix in (".mp4", ".MP4", ".avi", ".AVI"):
        path = folder / f"{sample_id}{suffix}"
        if path.is_file():
            return path
    # tolerate unpadded stems on disk
    bare = str(int(sample_id))
    for suffix in (".mp4", ".MP4", ".avi", ".AVI"):
        path = folder / f"{bare}{suffix}"
        if path.is_file():
            return path
    return None


def load_hamd_table(root: Path | None = None) -> pd.DataFrame:
    """Load master ``label.csv`` (序号,性别,年龄,HAMD). Ignore split CSVs."""
    root = Path(root or HOSPITAL_ROOT)
    path = root / LABEL_CSV_NAME
    if not path.is_file():
        raise FileNotFoundError(f"missing master labels: {path}")
    frame = pd.read_csv(path, encoding="utf-8-sig")
    rename = {}
    for col in frame.columns:
        key = str(col).strip().lower()
        if key in {"序号", "filename", "id", "sample_id"}:
            rename[col] = "raw_id"
        elif key == "hamd":
            rename[col] = "hamd"
        elif "性别" in str(col) or key == "sex" or key == "gender":
            rename[col] = "sex"
        elif "年龄" in str(col) or key == "age":
            rename[col] = "age"
    frame = frame.rename(columns=rename)
    if "raw_id" not in frame.columns or "hamd" not in frame.columns:
        raise ValueError(f"{path}: need id + HAMD columns, got {list(frame.columns)}")
    frame["sample_id"] = frame["raw_id"].map(normalize_sample_id)
    frame["subject_id"] = frame["sample_id"].map(lambda s: int(s))
    frame["hamd"] = pd.to_numeric(frame["hamd"], errors="coerce")
    if frame["hamd"].isna().any():
        raise ValueError(f"{path}: non-numeric HAMD values")
    return frame.drop_duplicates("sample_id", keep="first").reset_index(drop=True)


def build_hospital_index(root: Path | None = None, *, require_labels: bool = True) -> pd.DataFrame:
    """Index from train/dev/test folders + master label.csv. Ignores splits/."""
    root = Path(root or HOSPITAL_ROOT)
    labels = load_hamd_table(root) if require_labels or (root / LABEL_CSV_NAME).is_file() else None
    label_map = {}
    if labels is not None:
        label_map = labels.set_index("sample_id")["hamd"].to_dict()

    rows = []
    for partition in PARTITION_DIRS:
        folder = root / partition
        if not folder.is_dir():
            continue
        for path in sorted(folder.iterdir()):
            if not path.is_file() or path.suffix.lower() not in {".mp4", ".avi"}:
                continue
            match = VIDEO_STEM_RE.match(path.stem)
            if not match:
                continue
            sample_id = normalize_sample_id(match["stem"])
            row = {
                "sample_id": sample_id,
                "subject_id": int(sample_id),
                "session_index": 0,
                "official_partition": partition,
                "video_path": str(path.resolve()),
                "freeform_path": str(path.resolve()),
                "northwind_path": "",
            }
            if sample_id in label_map:
                row["hamd"] = float(label_map[sample_id])
            elif require_labels:
                raise KeyError(f"{sample_id}: video in {partition}/ but missing from {LABEL_CSV_NAME}")
            rows.append(row)

    if not rows:
        raise FileNotFoundError(f"no videos under {root}/{{train,dev,test}}")

    index = pd.DataFrame(rows).sort_values(["official_partition", "subject_id"]).reset_index(drop=True)
    return index


def build_smoke_index(root: Path | None = None) -> pd.DataFrame:
    """Optional ``@Dataset`` smoke folder (labels not required)."""
    root = Path(root or HOSPITAL_ROOT)
    folder = root / SMOKE_DIR_NAME
    if not folder.is_dir():
        raise FileNotFoundError(f"smoke folder missing: {folder}")
    rows = []
    for i, path in enumerate(sorted(folder.iterdir())):
        if not path.is_file() or path.suffix.lower() not in {".mp4", ".avi"}:
            continue
        stem = path.stem
        if VIDEO_STEM_RE.match(stem):
            sample_id = normalize_sample_id(stem)
        else:
            # e.g. vid_001
            digits = re.sub(r"\D+", "", stem) or str(i + 1)
            sample_id = f"smoke_{normalize_sample_id(digits)}"
        rows.append(
            {
                "sample_id": sample_id,
                "subject_id": i + 1,
                "session_index": 0,
                "official_partition": "smoke",
                "video_path": str(path.resolve()),
                "freeform_path": str(path.resolve()),
                "northwind_path": "",
            }
        )
    if not rows:
        raise FileNotFoundError(f"no videos in {folder}")
    return pd.DataFrame(rows).reset_index(drop=True)


def ensure_feature_dirs(features_root: Path | None = None) -> Path:
    root = Path(features_root or FEATURES_HOSPITAL_ROOT)
    for sub in ("static_visual", "regions", "audio"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    return root


def ensure_artifact_dirs(artifact_root: Path | None = None) -> Path:
    root = Path(artifact_root or ARTIFACTS_HOSPITAL_ROOT)
    root.mkdir(parents=True, exist_ok=True)
    return root


# --------------------------------------------------------------------------- #
# Train-side index / folds / feature loaders (features_hospital/)
# --------------------------------------------------------------------------- #


def _with_bdi_alias(index: pd.DataFrame) -> pd.DataFrame:
    """lib.py trainers read ``index.bdi``; alias HAMD into that column."""
    out = index.copy()
    if "hamd" not in out.columns:
        raise KeyError("hospital index missing hamd")
    out["bdi"] = out["hamd"].astype(np.float64)
    return out.reset_index(drop=True)


def load_traindev_index(root: Path | None = None) -> pd.DataFrame:
    """Train ∪ Dev rows with HAMD (+ bdi alias for lib trainers)."""
    full = build_hospital_index(root, require_labels=True)
    traindev = full[full.official_partition.isin(["train", "dev"])].copy()
    if traindev.empty:
        raise ValueError("no train/dev videos found under HOSPITAL_ROOT")
    return _with_bdi_alias(traindev.sort_values(["subject_id", "sample_id"]))


def load_test_index(root: Path | None = None) -> pd.DataFrame:
    full = build_hospital_index(root, require_labels=True)
    test = full[full.official_partition == "test"].copy()
    if test.empty:
        raise ValueError("no test videos found under HOSPITAL_ROOT")
    return _with_bdi_alias(test.sort_values(["subject_id", "sample_id"]))


def load_test_labels(test_index: pd.DataFrame) -> np.ndarray:
    return test_index.hamd.to_numpy(np.float64)


def make_folds(index: pd.DataFrame, n_folds: int = 5, seed: int = W.SEED) -> list[dict]:
    """Subject-wise 5-fold with nested inner val (same shape as lib.make_folds)."""
    subjects = np.asarray(sorted(int(s) for s in index.subject_id.unique()), dtype=np.int64)
    if len(subjects) < n_folds:
        raise ValueError(f"need at least {n_folds} subjects for CV, got {len(subjects)}")
    rng = np.random.default_rng(int(seed))
    subjects = rng.permutation(subjects)
    fold_of = {int(subject): int(i % n_folds) for i, subject in enumerate(subjects)}
    folds = []
    for fold_id in range(n_folds):
        val_subjects = {s for s, f in fold_of.items() if f == fold_id}
        outer_val = index.index[index.subject_id.isin(val_subjects)].to_numpy()
        outer_train = index.index[~index.subject_id.isin(val_subjects)].to_numpy()
        inner_id = (fold_id + 1) % n_folds
        inner_subjects = {s for s, f in fold_of.items() if f == inner_id}
        inner_val = index.index[
            index.subject_id.isin(inner_subjects) & ~index.subject_id.isin(val_subjects)
        ].to_numpy()
        inner_train = np.setdiff1d(outer_train, inner_val)
        if len(inner_train) == 0 or len(inner_val) == 0 or len(outer_val) == 0:
            raise ValueError(
                f"degenerate hospital fold {fold_id}: "
                f"inner_train={len(inner_train)} inner_val={len(inner_val)} outer_val={len(outer_val)}"
            )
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


def load_static_bundle(index: pd.DataFrame, features_root: Path | None = None) -> W.StaticBundle:
    root = Path(features_root or FEATURES_HOSPITAL_ROOT)
    visual_root = root / "static_visual"
    audio_root = root / "audio"
    visuals, vmiss, vavail, audios, amiss, aavail = [], [], [], [], [], []
    for sample_id in index.sample_id.astype(str):
        for path in (visual_root / f"{sample_id}.npz", audio_root / f"{sample_id}.npz"):
            if not path.is_file():
                raise FileNotFoundError(
                    f"missing Hospital feature {path} — run 01_extract_hospital.ipynb first"
                )
        v, vm, va = W._load_task_npz(visual_root, sample_id)
        a, am, aa = W._load_task_npz(audio_root, sample_id)
        visuals.append(v)
        vmiss.append(vm)
        vavail.append(va)
        audios.append(a)
        amiss.append(am)
        aavail.append(aa)
    return W.StaticBundle(
        index.sample_id.astype(str).to_numpy(),
        np.stack(visuals),
        np.stack(vmiss),
        np.stack(vavail),
        np.stack(audios),
        np.stack(amiss),
        np.stack(aavail),
    )


def load_regional_bundle(index: pd.DataFrame, features_root: Path | None = None) -> W.RegionalBundle:
    root = Path(features_root or FEATURES_HOSPITAL_ROOT)
    region_root = root / "regions"
    audio_root = root / "audio"
    features, valid, segments, task_valid = [], [], [], []
    audios, amiss, aavail = [], [], []
    region_names = None
    for sample_id in index.sample_id.astype(str):
        path = region_root / f"{sample_id}.npz"
        if not path.is_file():
            raise FileNotFoundError(
                f"missing Hospital feature {path} — run 01_extract_hospital.ipynb first"
            )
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
        a, am, aa = W._load_task_npz(audio_root, sample_id)
        audios.append(a)
        amiss.append(am)
        aavail.append(aa)
    return W.RegionalBundle(
        index.sample_id.astype(str).to_numpy(),
        np.stack(features).astype(np.float32),
        np.stack(valid),
        np.stack(segments),
        np.stack(task_valid),
        region_names or W.REGION_NAMES,
        np.stack(audios),
        np.stack(amiss),
        np.stack(aavail),
    )


# --------------------------------------------------------------------------- #
# Long-video decode / detect helpers
# --------------------------------------------------------------------------- #


def detect_faces_scaled(frame_rgb: np.ndarray, detector, *, scale: float = DETECT_SCALE):
    """Run MTCNN on a downscaled copy; return boxes/landmarks in full-res coords."""
    if scale >= 0.999:
        return detector.detect(frame_rgb, landmarks=True)
    height, width = frame_rgb.shape[:2]
    small = cv2.resize(
        frame_rgb,
        (max(1, int(round(width * scale))), max(1, int(round(height * scale)))),
        interpolation=cv2.INTER_AREA,
    )
    boxes, probabilities, landmarks = detector.detect(small, landmarks=True)
    if boxes is None:
        return boxes, probabilities, landmarks
    inv = 1.0 / float(scale)
    boxes = np.asarray(boxes, dtype=np.float64) * inv
    if landmarks is not None:
        landmarks = np.asarray(landmarks, dtype=np.float64) * inv
    return boxes, probabilities, landmarks


def detect_faces_scaled_batch(frames_rgb: list[np.ndarray], detector, *, scale: float = DETECT_SCALE):
    if not frames_rgb:
        return [], [], []
    if scale >= 0.999:
        batch = np.stack(frames_rgb)
        return detector.detect(batch, landmarks=True)
    smalls = []
    for frame in frames_rgb:
        height, width = frame.shape[:2]
        smalls.append(
            cv2.resize(
                frame,
                (max(1, int(round(width * scale))), max(1, int(round(height * scale)))),
                interpolation=cv2.INTER_AREA,
            )
        )
    boxes, probabilities, landmarks = detector.detect(np.stack(smalls), landmarks=True)
    inv = 1.0 / float(scale)
    if boxes is None:
        return boxes, probabilities, landmarks
    scaled_boxes = []
    scaled_landmarks = []
    for i in range(len(frames_rgb)):
        box = boxes[i]
        landmark = None if landmarks is None else landmarks[i]
        if box is None:
            scaled_boxes.append(None)
            scaled_landmarks.append(None)
            continue
        scaled_boxes.append(np.asarray(box, dtype=np.float64) * inv)
        scaled_landmarks.append(
            None if landmark is None else np.asarray(landmark, dtype=np.float64) * inv
        )
    return scaled_boxes, probabilities, scaled_landmarks


def align_face_5point_scaled(frame_rgb: np.ndarray, detector, *, scale: float = DETECT_SCALE):
    boxes, probabilities, landmarks = detect_faces_scaled(frame_rgb, detector, scale=scale)
    if boxes is None or probabilities is None or landmarks is None:
        return None
    index = W.pick_face(boxes, probabilities)
    if index is None:
        return None
    matrix, _ = cv2.estimateAffinePartial2D(
        np.asarray(landmarks[index], dtype=np.float32),
        W.FACE_TEMPLATE_224,
        method=cv2.LMEDS,
    )
    if matrix is None:
        return None
    return cv2.warpAffine(
        frame_rgb,
        matrix,
        (224, 224),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )


def sample_frames_2fps_seek(video_path: Path) -> list[np.ndarray]:
    """2 fps sampling for long interviews via ffmpeg (OpenCV seeks are too slow on these MP4s)."""
    video_path = Path(video_path)
    frames: list[np.ndarray] = []
    with tempfile.TemporaryDirectory() as temp_dir:
        pattern = Path(temp_dir) / "frame_%06d.jpg"
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-i",
                str(video_path),
                "-vf",
                "fps=2",
                "-q:v",
                "2",
                str(pattern),
            ],
            check=True,
        )
        for path in sorted(Path(temp_dir).glob("frame_*.jpg")):
            bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if bgr is None:
                continue
            frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    return frames


def decode_planned_frames_seek(video_path: Path):
    """Regional frame plan with per-index seeks (avoids full sequential decode)."""
    capture = cv2.VideoCapture(str(video_path), cv2.CAP_FFMPEG)
    if not capture.isOpened():
        raise RuntimeError(f"cannot decode {video_path}")
    try:
        n_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        if n_frames <= 0 or fps <= 1e-6:
            empty = [None] * W.T_FRAMES
            return (
                empty,
                np.zeros(W.T_FRAMES, np.float32),
                np.zeros(W.T_FRAMES, np.int16),
            )
        indices, segments = W.frame_plan(n_frames, fps)
        frames: list[np.ndarray | None] = [None] * len(indices)
        timestamps = np.full(len(indices), np.nan, np.float32)
        by_index: dict[int, list[int]] = {}
        for slot, index in enumerate(indices):
            by_index.setdefault(int(index), []).append(slot)
        for index, slots in sorted(by_index.items()):
            capture.set(cv2.CAP_PROP_POS_FRAMES, float(index))
            ok, frame_bgr = capture.read()
            if not ok:
                # fallback: seek by time
                capture.set(cv2.CAP_PROP_POS_MSEC, (index / fps) * 1000.0)
                ok, frame_bgr = capture.read()
            if not ok:
                continue
            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            timestamp = float(capture.get(cv2.CAP_PROP_POS_MSEC) / 1000.0)
            for slot in slots:
                frames[slot] = rgb
                timestamps[slot] = timestamp
        return frames, timestamps, segments
    finally:
        capture.release()


# --------------------------------------------------------------------------- #
# Single-video → 2-slot extract (Freeform filled, Northwind absent)
# --------------------------------------------------------------------------- #


def _absent_audio_slot() -> np.ndarray:
    return np.zeros(88, np.float32)


def _absent_static_slot() -> np.ndarray:
    return np.zeros(W.EMBED_DIM, np.float32)


def extract_hospital_audio_sample(sample_id: str, video_path: Path, smile) -> dict:
    values, ok = W.extract_egemaps(Path(video_path), smile)
    task_valid = np.asarray([ok, False], bool)
    task_present = np.asarray([True, False], bool)
    task_features = np.stack([values, _absent_audio_slot()]).astype(np.float32)
    task_features = np.where(task_valid[:, None], task_features, 0.0)
    return {
        "task_names": np.asarray(W.TASK_ORDER),
        "task_features": task_features,
        "task_feature_missing_mask": (~task_valid)[:, None].repeat(88, axis=1),
        "task_present": task_present,
        "task_valid": task_valid,
        "sample_id": str(sample_id),
    }


@torch.inference_mode()
def extract_hospital_static_task(video_path: Path, detector, backbone, weights, device) -> tuple[np.ndarray, bool]:
    transform = weights.transforms()
    embeddings = []
    for frame in sample_frames_2fps_seek(Path(video_path)):
        face = align_face_5point_scaled(frame, detector, scale=DETECT_SCALE)
        if face is None:
            continue
        tensor = transform(Image.fromarray(face)).unsqueeze(0).to(device)
        emb = backbone(tensor).flatten(1).float().cpu().numpy()[0]
        embeddings.append(emb)
    if not embeddings:
        return _absent_static_slot(), False
    return np.mean(np.stack(embeddings), axis=0).astype(np.float32), True


def extract_hospital_static_sample(
    sample_id: str, video_path: Path, detector, backbone, weights, device
) -> dict:
    values, ok = extract_hospital_static_task(video_path, detector, backbone, weights, device)
    task_valid = np.asarray([ok, False], bool)
    task_present = np.asarray([True, False], bool)
    task_features = np.stack([values, _absent_static_slot()]).astype(np.float32)
    task_features = np.where(task_valid[:, None], task_features, 0.0)
    return {
        "task_names": np.asarray(W.TASK_ORDER),
        "task_features": task_features,
        "task_feature_missing_mask": (~task_valid)[:, None].repeat(W.EMBED_DIM, axis=1),
        "task_present": task_present,
        "task_valid": task_valid,
        "sample_id": str(sample_id),
    }


def extract_hospital_regional_task(video_path: Path, detector, backbone, device, detect_batch: int = 8):
    frames, timestamps, segments = decode_planned_frames_seek(Path(video_path))
    features = np.zeros((W.T_FRAMES, len(W.REGION_NAMES), W.EMBED_DIM), np.float32)
    valid = np.zeros(W.T_FRAMES, bool)
    timestamps = np.nan_to_num(timestamps, nan=0.0).astype(np.float32)
    present = [slot for slot, frame in enumerate(frames) if frame is not None]
    crops: dict[int, np.ndarray] = {}
    for start in range(0, len(present), detect_batch):
        slots = present[start : start + detect_batch]
        batch_frames = [frames[slot] for slot in slots]
        boxes, probabilities, landmarks = detect_faces_scaled_batch(
            batch_frames, detector, scale=DETECT_SCALE
        )
        if boxes is None:
            continue
        for slot, box, probability, landmark in zip(slots, boxes, probabilities, landmarks):
            if box is None or landmark is None:
                continue
            index = W.pick_face(box, probability)
            if index is None:
                continue
            crop = W.align_crop_eyes(frames[slot], np.asarray(landmark[index], dtype=np.float64))
            if crop is None:
                continue
            crops[slot] = crop
            valid[slot] = True
    if crops:
        slots = sorted(crops)
        stacked = np.concatenate([W.region_stack(crops[slot]) for slot in slots], axis=0)
        embeddings = W.embed_uint8(backbone, stacked, device)
        embeddings = embeddings.reshape(len(slots), len(W.REGION_NAMES), W.EMBED_DIM)
        for position, slot in enumerate(slots):
            features[slot] = embeddings[position]
    return features, valid, timestamps, segments


def extract_hospital_regional_sample(sample_id: str, video_path: Path, detector, backbone, device) -> dict:
    features, valid, timestamps, segments = extract_hospital_regional_task(
        video_path, detector, backbone, device
    )
    empty_features = np.zeros_like(features)
    empty_valid = np.zeros_like(valid)
    empty_times = np.zeros_like(timestamps)
    empty_segs = np.asarray(segments, np.int16)
    return {
        "task_names": np.asarray(W.TASK_ORDER),
        "region_names": np.asarray(W.REGION_NAMES),
        "region_features": np.stack([features, empty_features]).astype(np.float32),
        "frame_valid_mask": np.stack([valid, empty_valid]),
        "frame_timestamps_s": np.stack([timestamps, empty_times]).astype(np.float32),
        "segment_index": np.stack([np.asarray(segments, np.int16), empty_segs]).astype(np.int16),
        "task_present": np.asarray([True, False], bool),
        "task_valid": np.asarray([bool(valid.any()), False], bool),
        "sample_id": str(sample_id),
    }
