"""FastAPI REST API for Eigenfaces Face Recognition with dynamic dataset upload."""

import base64
from contextlib import asynccontextmanager
import math
import os
from pathlib import Path
import re
import shutil
import sys
from typing import Any
from uuid import uuid4

import cv2
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
import numpy as np

# Ensure the backend directory is importable whether Uvicorn is launched from
# inside `backend/` or from the project root.
BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from algorithms.eigenfaces import (  # noqa: E402
    calculate_covariance,
    calculate_cumulative_variance,
    calculate_eigenvalue_eigenvector,
    calculate_explained_variance,
    calculate_mean_face,
    center_data,
    generate_eigenfaces,
    normalize_eigenfaces,
    project_faces,
    select_components,
    select_eigenfaces,
    sort_eigenvalues,
)
from algorithms.preprocessing import flatten_image, load_dataset, load_image  # noqa: E402
from algorithms.recognition import calibrate_distance_threshold, predict_face  # noqa: E402

UPLOADS_DIR = (
    Path("/tmp/eigenfaces_uploads/datasets")
    if os.environ.get("VERCEL")
    else BASE_DIR / "uploads" / "datasets"
)
VARIANCE_THRESHOLD = 0.95
TEST_SPLIT_RATIO = 0.3

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".pgm"}
ALLOWED_CONTENT_TYPES = {
    "image/jpeg",
    "image/jpg",
    "image/png",
    "image/x-portable-graymap",
    "image/x-pgm",
    "image/pgm",
    "application/octet-stream",
}

# Reusable in-memory Eigenfaces model state populated from uploaded datasets.
model_state: dict[str, Any] = {
    "mean_face": None,
    "selected_eigenfaces": None,
    "eigenvalues": None,
    "explained_variance": None,
    "train_weights": None,
    "train_labels": None,
    "threshold": None,
    "dataset_name": None,
    "dataset_path": None,
    "image_height": 0,
    "image_width": 0,
    "num_components": 0,
    "num_classes": 0,
    "total_images": 0,
    "num_samples": 0,
    "num_test_samples": 0,
    "split_applied": False,
    "is_initialized": False,
    "init_error": None,
}


def _detect_dataset_dimensions(dataset_path: Path) -> tuple[int, int]:
    """Read the 2D (height, width) dimensions from the first image in dataset_path."""
    for person_dir in sorted(dataset_path.iterdir()):
        if not person_dir.is_dir():
            continue
        for image_file in sorted(person_dir.iterdir()):
            if image_file.is_file():
                sample = load_image(str(image_file))
                return int(sample.shape[0]), int(sample.shape[1])
    raise ValueError("Uploaded dataset contains no readable images.")


def _can_apply_stratified_split(y: np.ndarray, test_size: float) -> bool:
    """Return True when a stratified train/test split is mathematically valid."""
    unique_labels, counts = np.unique(y, return_counts=True)
    num_classes = len(unique_labels)
    total_samples = len(y)

    if num_classes < 1 or int(counts.min()) < 2:
        return False

    test_count = math.ceil(total_samples * test_size)
    train_count = total_samples - test_count
    return test_count >= num_classes and train_count >= num_classes


def _stratified_train_test_split(
    X: np.ndarray,
    y: np.ndarray,
    test_size: float = 0.3,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Perform a reproducible stratified train/test split using NumPy."""
    rng = np.random.default_rng(random_state)
    train_indices: list[int] = []
    test_indices: list[int] = []

    for label in np.unique(y):
        label_idx = np.flatnonzero(y == label)
        shuffled = rng.permutation(label_idx)
        n_test = max(1, int(round(len(shuffled) * test_size)))
        if n_test >= len(shuffled):
            n_test = len(shuffled) - 1
        test_indices.extend(shuffled[:n_test].tolist())
        train_indices.extend(shuffled[n_test:].tolist())

    train_idx = np.array(train_indices, dtype=int)
    test_idx = np.array(test_indices, dtype=int)
    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]


def initialize_eigenfaces_model(
    dataset_path: Path, dataset_name: str | None = None
) -> dict[str, Any]:
    """Load a dataset directory and train the PCA Eigenfaces model."""
    if not dataset_path.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_path}")

    X, y = load_dataset(str(dataset_path))
    if len(X) == 0:
        raise ValueError("Uploaded dataset contains no readable images.")
    if len(X) < 2:
        raise ValueError(
            "At least 2 images are required to compute Eigenfaces PCA."
        )

    image_height, image_width = _detect_dataset_dimensions(dataset_path)
    if image_height * image_width != X.shape[1]:
        raise ValueError(
            "Dataset images do not share consistent 2D dimensions."
        )

    if _can_apply_stratified_split(y, TEST_SPLIT_RATIO):
        X_train, X_test, y_train, y_test = _stratified_train_test_split(
            X,
            y,
            test_size=TEST_SPLIT_RATIO,
            random_state=42,
        )
        split_applied = True
    else:
        X_train, y_train = X, y
        X_test = np.empty((0, X.shape[1]), dtype=X.dtype)
        y_test = np.empty((0,), dtype=y.dtype)
        split_applied = False

    mean_face = calculate_mean_face(X_train)
    centered_data = center_data(X_train, mean_face)
    covariance_matrix = calculate_covariance(centered_data)

    eigenvalues, eigenvectors = calculate_eigenvalue_eigenvector(covariance_matrix)
    sorted_eigenvalues, sorted_eigenvectors = sort_eigenvalues(
        eigenvalues, eigenvectors
    )

    if float(np.sum(sorted_eigenvalues)) <= 0:
        raise ValueError(
            "Dataset images have zero variance; cannot compute Eigenfaces."
        )

    eigenfaces = generate_eigenfaces(centered_data, sorted_eigenvectors)
    normalized_eigenfaces = normalize_eigenfaces(eigenfaces)

    explained_variance = calculate_explained_variance(sorted_eigenvalues)
    cumulative_variance = calculate_cumulative_variance(explained_variance)
    k = int(select_components(cumulative_variance, threshold=VARIANCE_THRESHOLD))

    selected_eigenfaces = select_eigenfaces(normalized_eigenfaces, k)
    train_weights = project_faces(centered_data, selected_eigenfaces)

    test_weights = (
        project_faces(center_data(X_test, mean_face), selected_eigenfaces)
        if split_applied and len(X_test) > 0
        else None
    )
    threshold = calibrate_distance_threshold(
        train_weights,
        y_train,
        test_weights=test_weights,
        y_test=y_test if split_applied else None,
    )

    num_classes = int(len(np.unique(y)))
    resolved_name = dataset_name or dataset_path.name

    model_state.update(
        {
            "mean_face": mean_face,
            "selected_eigenfaces": selected_eigenfaces,
            "eigenvalues": sorted_eigenvalues[:k],
            "explained_variance": explained_variance[:k],
            "train_weights": train_weights,
            "train_labels": y_train,
            "threshold": threshold,
            "dataset_name": resolved_name,
            "dataset_path": str(dataset_path),
            "image_height": image_height,
            "image_width": image_width,
            "num_components": k,
            "num_classes": num_classes,
            "total_images": int(len(X)),
            "num_samples": int(len(X_train)),
            "num_test_samples": int(len(X_test)),
            "split_applied": split_applied,
            "is_initialized": True,
            "init_error": None,
        }
    )

    return {
        "dataset_name": resolved_name,
        "image_height": image_height,
        "image_width": image_width,
        "total_images": int(len(X)),
        "num_classes": num_classes,
        "train_images": int(len(X_train)),
        "test_images": int(len(X_test)),
        "eigenfaces_components": k,
        "distance_threshold": round(float(threshold), 4),
        "split_applied": split_applied,
    }


def _find_latest_uploaded_dataset() -> Path | None:
    """Return the most recently modified dataset directory under UPLOADS_DIR."""
    if not UPLOADS_DIR.is_dir():
        return None
    candidates = [p for p in UPLOADS_DIR.iterdir() if p.is_dir()]
    if not candidates:
        return None
    return max(candidates, key=lambda p: p.stat().st_mtime)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Prepare uploads directory and restore latest uploaded dataset if present."""
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    latest_dataset = _find_latest_uploaded_dataset()
    if latest_dataset is not None:
        try:
            display_name = latest_dataset.name.rsplit("_", 1)[0] or latest_dataset.name
            initialize_eigenfaces_model(latest_dataset, dataset_name=display_name)
        except Exception as exc:
            model_state["is_initialized"] = False
            model_state["init_error"] = str(exc)
    yield
    model_state["is_initialized"] = False


app = FastAPI(
    title="Eigenfaces Face Recognition API",
    description="REST API for dynamic dataset upload and PCA-based Eigenfaces face recognition.",
    version="2.0.0",
    lifespan=lifespan,
)

allowed_origins = [
    "http://localhost:5173",
    "https://face-detection-eigenfaces.vercel.app",
]
if extra_origin := os.environ.get("FRONTEND_URL"):
    allowed_origins.append(extra_origin.rstrip("/"))

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_origin_regex=r"^https://face-detection-eigenfaces(-[a-z0-9-]+)?\.vercel\.app$",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _sanitize_slug(name: str) -> str:
    """Create a filesystem-safe folder slug from a user-supplied dataset name."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("._-")
    return cleaned or "dataset"


def _parse_safe_relative_path(raw_path: str) -> list[str]:
    """Validate a relative path and return its clean path segments."""
    if not raw_path or "\x00" in raw_path:
        raise HTTPException(status_code=400, detail="Invalid empty or malformed file path.")

    normalized = raw_path.strip().replace("\\", "/")
    if normalized.startswith("/") or re.match(r"^[A-Za-z]:", normalized):
        raise HTTPException(
            status_code=400,
            detail=f"Absolute file paths are not allowed: '{raw_path}'.",
        )

    parts = [part for part in normalized.split("/") if part != ""]
    if not parts or any(part in {".", ".."} for part in parts):
        raise HTTPException(
            status_code=400,
            detail=f"Unsafe relative path detected: '{raw_path}'.",
        )

    return parts


def validate_uploaded_file(file: UploadFile, path_label: str | None = None) -> str:
    """Validate uploaded filename extension and MIME content type."""
    target_name = path_label or (file.filename if file else "")
    if not file or not target_name:
        raise HTTPException(
            status_code=400,
            detail="No image file was provided.",
        )

    extension = Path(target_name).suffix.lower()
    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Unsupported file format '{extension or 'unknown'}' in '{target_name}'. "
                "Please upload only JPG, JPEG, PNG, or PGM images."
            ),
        )

    if file.content_type and file.content_type.lower() not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Unsupported content type '{file.content_type}' for '{target_name}'. "
                "Please upload only JPG, JPEG, PNG, or PGM images."
            ),
        )

    return extension


def _decode_grayscale_image(
    image_bytes: bytes,
    label: str,
    target_size: tuple[int, int] | None = None,
) -> tuple[np.ndarray, bool]:
    """Decode raw image bytes into grayscale, resizing only if target_size differs."""
    if not image_bytes:
        raise HTTPException(
            status_code=400,
            detail=f"Uploaded image '{label}' is empty.",
        )

    np_buffer = np.frombuffer(image_bytes, dtype=np.uint8)
    image = cv2.imdecode(np_buffer, cv2.IMREAD_GRAYSCALE)

    if image is None or image.size == 0:
        raise HTTPException(
            status_code=400,
            detail=f"Failed to decode '{label}' as a valid image.",
        )

    if target_size is not None and image.shape != target_size:
        target_height, target_width = target_size
        resized = cv2.resize(
            image,
            (target_width, target_height),
            interpolation=cv2.INTER_AREA,
        )
        return resized, True

    return image, False


def decode_and_normalize_image(
    image_bytes: bytes,
    extension: str,
    label: str,
    target_size: tuple[int, int] | None = None,
) -> tuple[bytes, tuple[int, int]]:
    """Validate grayscale image bytes and normalize dimensions to target_size."""
    image, was_resized = _decode_grayscale_image(
        image_bytes,
        label=label,
        target_size=target_size,
    )
    resolved_size = (int(image.shape[0]), int(image.shape[1]))
    if not was_resized:
        return image_bytes, resolved_size

    ok, encoded = cv2.imencode(extension, image)
    if not ok:
        raise HTTPException(
            status_code=400,
            detail=f"Failed to encode normalized image '{label}'.",
        )
    return encoded.tobytes(), resolved_size


def preprocess_uploaded_image(
    image_bytes: bytes,
    target_height: int,
    target_width: int,
) -> np.ndarray:
    """Decode bytes to grayscale, match active model dimensions, and flatten."""
    image, _ = _decode_grayscale_image(
        image_bytes,
        label="uploaded image",
        target_size=(target_height, target_width),
    )
    return flatten_image(image)


def _encode_grayscale_png_data_url(
    array_2d: np.ndarray, normalize_contrast: bool = False
) -> str:
    """Convert a 2D float/uint8 array into a base64-encoded PNG data URL."""
    if normalize_contrast:
        min_val = float(np.min(array_2d))
        max_val = float(np.max(array_2d))
        if max_val > min_val:
            scaled = ((array_2d - min_val) / (max_val - min_val)) * 255.0
        else:
            scaled = np.zeros_like(array_2d, dtype=np.float64)
        image_uint8 = np.clip(scaled, 0, 255).astype(np.uint8)
    else:
        image_uint8 = np.clip(array_2d, 0, 255).astype(np.uint8)

    ok, buffer = cv2.imencode(".png", image_uint8)
    if not ok:
        raise RuntimeError("Failed to encode visualization image as PNG.")

    b64 = base64.b64encode(buffer.tobytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _require_initialized_model() -> None:
    """Raise 503 HTTPException if no Eigenfaces model is currently initialized."""
    if not model_state["is_initialized"]:
        raise HTTPException(
            status_code=503,
            detail=(
                "No dataset has been loaded yet. Please upload a dataset folder first."
                + (
                    f" ({model_state['init_error']})"
                    if model_state["init_error"]
                    else ""
                )
            ),
        )


@app.get("/")
def read_root():
    """Health and status endpoint for the Eigenfaces API."""
    if not model_state["is_initialized"]:
        return {
            "status": "waiting_for_dataset",
            "model_initialized": False,
            "message": "Eigenfaces API is running. Upload a dataset folder to train the model.",
            "error": model_state["init_error"],
        }

    return {
        "status": "ok",
        "model_initialized": True,
        "message": "Eigenfaces Face Recognition API is running.",
        "dataset_name": model_state["dataset_name"],
        "total_images": model_state["total_images"],
        "num_classes": model_state["num_classes"],
        "train_images": model_state["num_samples"],
        "test_images": model_state["num_test_samples"],
        "eigenfaces_components": model_state["num_components"],
        "distance_threshold": (
            round(float(model_state["threshold"]), 4)
            if model_state["threshold"] is not None
            else None
        ),
    }


@app.post("/upload-dataset")
async def upload_dataset(
    files: list[UploadFile] = File(...),
    relative_paths: list[str] | None = Form(default=None),
):
    """Upload a person-organized dataset folder, store it safely, and train Eigenfaces."""
    if not files:
        raise HTTPException(
            status_code=400,
            detail="No files were uploaded. Please select a dataset folder.",
        )

    if relative_paths is not None and len(relative_paths) != len(files):
        raise HTTPException(
            status_code=400,
            detail="Mismatch between uploaded files and relative paths.",
        )

    raw_paths = (
        relative_paths
        if relative_paths is not None
        else [upload.filename or "" for upload in files]
    )

    parsed_entries: list[tuple[UploadFile, list[str], str]] = []
    for upload, raw_path in zip(files, raw_paths):
        parts = _parse_safe_relative_path(raw_path)
        extension = validate_uploaded_file(upload, path_label=raw_path)
        parsed_entries.append((upload, parts, extension))

    # Determine whether paths share a root folder (standard webkitdirectory layout:
    # `<dataset_root>/<person>/<image>` -> 3+ segments).
    first_segments = {parts[0] for _, parts, _ in parsed_entries}
    has_shared_root = len(first_segments) == 1 and all(
        len(parts) >= 3 for _, parts, _ in parsed_entries
    )

    if has_shared_root:
        dataset_name = next(iter(first_segments))
    elif all(len(parts) == 2 for _, parts, _ in parsed_entries) and len(first_segments) > 1:
        dataset_name = "uploaded_dataset"
    else:
        raise HTTPException(
            status_code=400,
            detail=(
                "Invalid folder structure. Please upload a folder containing one "
                "subfolder per person (e.g., my_dataset/person_1/image.jpg)."
            ),
        )

    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    target_dir = UPLOADS_DIR / f"{_sanitize_slug(dataset_name)}_{uuid4().hex[:8]}"
    target_dir.mkdir(parents=True, exist_ok=False)
    resolved_target = target_dir.resolve()

    try:
        expected_size: tuple[int, int] | None = None
        for upload, parts, extension in parsed_entries:
            person_name = parts[-2]
            filename = parts[-1]

            if person_name in {"", ".", ".."} or filename in {"", ".", ".."}:
                raise HTTPException(
                    status_code=400,
                    detail=f"Invalid person folder or filename in '{'/'.join(parts)}'.",
                )

            person_dir = (target_dir / person_name).resolve()
            if not person_dir.is_relative_to(resolved_target) or person_dir == resolved_target:
                raise HTTPException(
                    status_code=400,
                    detail=f"Unsafe person directory path: '{person_name}'.",
                )
            person_dir.mkdir(parents=True, exist_ok=True)

            dest_path = (person_dir / filename).resolve()
            if not dest_path.is_relative_to(person_dir):
                raise HTTPException(
                    status_code=400,
                    detail=f"Unsafe destination filename: '{filename}'.",
                )

            raw_bytes = await upload.read()
            normalized_bytes, image_size = decode_and_normalize_image(
                raw_bytes,
                extension=extension,
                label="/".join(parts),
                target_size=expected_size,
            )
            if expected_size is None:
                expected_size = image_size
            dest_path.write_bytes(normalized_bytes)

        summary = initialize_eigenfaces_model(target_dir, dataset_name=dataset_name)
        return {
            "message": "Dataset uploaded and Eigenfaces model trained successfully.",
            **summary,
        }
    except HTTPException:
        shutil.rmtree(target_dir, ignore_errors=True)
        raise
    except ValueError as exc:
        shutil.rmtree(target_dir, ignore_errors=True)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        shutil.rmtree(target_dir, ignore_errors=True)
        raise HTTPException(
            status_code=500,
            detail=f"Failed to process uploaded dataset: {exc}",
        ) from exc


@app.post("/recognize")
async def recognize_face(file: UploadFile = File(...)):
    """Recognize a face from an uploaded image using the trained Eigenfaces model."""
    _require_initialized_model()
    validate_uploaded_file(file)

    try:
        image_bytes = await file.read()
        flattened_face = preprocess_uploaded_image(
            image_bytes,
            target_height=model_state["image_height"],
            target_width=model_state["image_width"],
        )

        centered_face = center_data(
            flattened_face.reshape(1, -1),
            model_state["mean_face"],
        )
        face_weights = project_faces(
            centered_face,
            model_state["selected_eigenfaces"],
        )

        threshold = model_state["threshold"]
        if threshold is None:
            raise HTTPException(
                status_code=503,
                detail="Recognition threshold is not calibrated yet.",
            )

        predicted_label, distance = predict_face(
            face_weights[0],
            model_state["train_weights"],
            model_state["train_labels"],
            threshold,
        )

        is_unknown = str(predicted_label) == "Unknown"
        return {
            "predicted_identity": str(predicted_label),
            "distance": round(float(distance), 4),
            "threshold": round(float(threshold), 4),
            "message": (
                "Unknown person detected (distance exceeds threshold)"
                if is_unknown
                else "Face recognized successfully"
            ),
        }
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Unexpected error during face recognition: {exc}",
        ) from exc


@app.get("/visualizations/mean-face")
def get_mean_face_visualization():
    """Return the stored mean face reshaped to its 2D image dimensions."""
    _require_initialized_model()

    mean_face = model_state["mean_face"]
    height = model_state["image_height"]
    width = model_state["image_width"]
    if mean_face is None or height <= 0 or width <= 0:
        raise HTTPException(
            status_code=404,
            detail="Mean face visualization is unavailable for the current model.",
        )

    try:
        mean_2d = mean_face.reshape(height, width)
        image_data_url = _encode_grayscale_png_data_url(
            mean_2d, normalize_contrast=False
        )
        return {
            "image": image_data_url,
            "width": width,
            "height": height,
            "train_images": model_state["num_samples"],
            "dataset_name": model_state["dataset_name"],
        }
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to render mean face visualization: {exc}",
        ) from exc


@app.get("/visualizations/eigenfaces")
def get_eigenfaces_visualizations(
    page: int = Query(default=1, ge=1),
    limit: int = Query(default=24, ge=1, le=100),
):
    """Return paginated selected eigenfaces reshaped to 2D grayscale images."""
    _require_initialized_model()

    selected_eigenfaces = model_state["selected_eigenfaces"]
    eigenvalues = model_state["eigenvalues"]
    explained_variance = model_state["explained_variance"]
    height = model_state["image_height"]
    width = model_state["image_width"]

    if selected_eigenfaces is None or height <= 0 or width <= 0:
        raise HTTPException(
            status_code=404,
            detail="Eigenfaces visualizations are unavailable for the current model.",
        )

    total_eigenfaces = int(selected_eigenfaces.shape[1])
    total_pages = max(1, math.ceil(total_eigenfaces / limit))
    start_idx = (page - 1) * limit
    end_idx = min(start_idx + limit, total_eigenfaces)

    try:
        items = []
        for idx in range(start_idx, end_idx):
            eigenface_2d = selected_eigenfaces[:, idx].reshape(height, width)
            image_data_url = _encode_grayscale_png_data_url(
                eigenface_2d, normalize_contrast=True
            )
            entry: dict[str, Any] = {
                "index": idx + 1,
                "label": f"Eigenface {idx + 1}",
                "image": image_data_url,
            }
            if eigenvalues is not None and idx < len(eigenvalues):
                entry["eigenvalue"] = round(float(eigenvalues[idx]), 4)
            if explained_variance is not None and idx < len(explained_variance):
                entry["explained_variance_percent"] = round(
                    float(explained_variance[idx]) * 100.0, 2
                )
            items.append(entry)

        return {
            "dataset_name": model_state["dataset_name"],
            "width": width,
            "height": height,
            "total_eigenfaces": total_eigenfaces,
            "page": page,
            "limit": limit,
            "total_pages": total_pages,
            "eigenfaces": items,
        }
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to render eigenfaces visualizations: {exc}",
        ) from exc
