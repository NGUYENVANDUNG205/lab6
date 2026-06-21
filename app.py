from __future__ import annotations

"""
Lab 6 - Computer Vision as IoT Sensor

One-file backend for the student lab:
- Real-time camera stream with embedded motion detection (Logic mới)
- Real-time motion status endpoint for instant frontend notification
- snapshot capture
- short video recording
- motion capture (historical block analysis)
- image upload
- image preprocessing contact sheet
- metadata and event logging
- browser dashboard served from index.html

Run:
    uvicorn app:app --reload --host 0.0.0.0 --port 8000
Open:
    http://127.0.0.1:8000/
"""
IS_STREAMING = True

import csv
import json
import time
import uuid
from datetime import datetime
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

import os
import torch
import torchvision
from torchvision.models.detection import ssdlite320_mobilenet_v3_large, SSDLite320_MobileNet_V3_Large_Weights

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

weights = SSDLite320_MobileNet_V3_Large_Weights.DEFAULT
detection_model = ssdlite320_mobilenet_v3_large(weights=weights)
detection_model.eval().to(device)

TARGET_CLASSES = {
    1:  ("PERSON",   (0, 255, 0)),
    17: ("CAT",      (255, 165, 0)),
    18: ("DOG",      (0, 165, 255)),
    19: ("HORSE",    (255, 0, 255)),
    20: ("SHEEP",    (200, 200, 0)),
    21: ("COW",      (0, 200, 200)),
    22: ("ELEPHANT", (128, 0, 128)),
    23: ("BEAR",     (0, 0, 255)),
    24: ("ZEBRA",    (128, 128, 0)),
    25: ("GIRAFFE",  (255, 0, 128)),
}

IS_STREAMING = True

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw_images"
PROCESSED_DIR = DATA_DIR / "processed_images"
VIDEO_DIR = DATA_DIR / "videos"
OUTPUT_DIR = ROOT / "outputs"
METADATA_CSV = OUTPUT_DIR / "image_metadata.csv"
EVENT_CSV = OUTPUT_DIR / "image_event_log.csv"
INDEX_HTML = ROOT / "index.html"

for folder in [RAW_DIR, PROCESSED_DIR, VIDEO_DIR, OUTPUT_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

# Thêm đường dẫn file log thử nghiệm nâng cao
PARAMETER_LOG_CSV = OUTPUT_DIR / "parameter_experiment_log.csv"

# Định nghĩa các cột bắt buộc theo Rubric đánh giá của tài liệu nâng cao
PARAMETER_LOG_FIELDS = [
    "experiment_id", "timestamp", "diff_threshold", "min_area", "cooldown_seconds",
    "frames_seen", "motion_score", "motion_detected", "rule_used", "note"
]

METADATA_FIELDS = [
    "image_id", "device_id", "timestamp", "source_type", "image_path", "processed_path",
    "width", "height", "brightness", "processing_status", "processing_time_ms", "note"
]

EVENT_FIELDS = [
    "event_id", "image_id", "timestamp", "event_type", "score", "severity", "explanation", "action_hint"
]

# -------------------------------------------------------------------------
# TRẠNG THÁI TOÀN CỤC PHỤC VỤ LOGIC PHÁT HIỆN CHUYỂN ĐỘNG THỜI GIAN THỰC (STREAM)
# -------------------------------------------------------------------------
CURRENT_MOTION_STATUS = {
    "motion_detected": False,
    "motion_score": 0.0,
    "timestamp": ""
}

# Thêm biến kiểm soát thời gian báo cáo liên tục (Cooldown)
LAST_MOTION_LOG_TIME = 0.0
MOTION_COOLDOWN_SECONDS = 5.0


def now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def append_csv(path: Path, fieldnames: List[str], row: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    file_exists = path.exists() and path.stat().st_size > 0
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow({key: row.get(key, "") for key in fieldnames})


def read_csv(path: Path) -> List[Dict[str, str]]:
    if not path.exists() or path.stat().st_size == 0:
        return []
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def relative_url(path: Optional[Path]) -> Optional[str]:
    if not path:
        return None
    try:
        rel = path.resolve().relative_to(ROOT.resolve())
        return f"/files/{rel.as_posix()}"
    except Exception:
        return None


def validate_image_bytes(data: bytes) -> Image.Image:
    try:
        return Image.open(BytesIO(data)).convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image file: {exc}") from exc


def pil_to_bgr(img: Image.Image) -> np.ndarray:
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def frame_to_jpeg_bytes(frame_bgr: np.ndarray) -> bytes:
    ok, buffer = cv2.imencode(".jpg", frame_bgr)
    if not ok:
        raise RuntimeError("Could not encode frame as JPEG")
    return buffer.tobytes()


def compute_brightness(frame_bgr: np.ndarray) -> float:
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    return float(np.mean(gray))


def create_processed_contact_sheet(frame_bgr: np.ndarray, image_id: str) -> Tuple[Path, float, Dict[str, Any]]:
    start = time.perf_counter()
    
    # 1. Định nghĩa vùng ROI (Ví dụ: hộp tọa độ x1, y1, x2, y2 ngay giữa ảnh)
    h_orig, w_orig = frame_bgr.shape[:2]
    x1, y1, x2, y2 = int(w_orig * 0.2), int(h_orig * 0.2), int(w_orig * 0.8), int(h_orig * 0.8)
    
    # Vẽ khung ROI lên bản sao ảnh gốc để hiển thị
    roi_visualization = frame_bgr.copy()
    cv2.rectangle(roi_visualization, (x1, y1), (x2, y2), (0, 255, 0), 2)
    
    # Tiến hành resize ảnh gốc có khung ROI về kích thước hiển thị grid
    resized_roi = cv2.resize(roi_visualization, (320, 240))
    
    # 2. Xử lý logic thị giác máy tính tiêu chuẩn
    gray = cv2.cvtColor(cv2.resize(frame_bgr, (320, 240)), cv2.COLOR_BGR2GRAY)
    _, threshold = cv2.threshold(gray, 120, 255, cv2.THRESH_BINARY) 
    edges = cv2.Canny(gray, 80, 160)                                

    # 3. Tạo Mask Combined (Gom Threshold và Edge lại để tạo mặt nạ nâng cao)
    mask_combined = cv2.bitwise_or(threshold, edges)

    # Chuyển đổi hệ màu để ghép nối khối đồng nhất
    gray_bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    threshold_bgr = cv2.cvtColor(threshold, cv2.COLOR_GRAY2BGR)
    mask_combined_bgr = cv2.cvtColor(mask_combined, cv2.COLOR_GRAY2BGR)

    def label(tile: np.ndarray, text: str) -> np.ndarray:
        canvas = tile.copy()
        cv2.rectangle(canvas, (0, 0), (320, 30), (255, 255, 255), -1)
        cv2.putText(canvas, text, (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)
        return canvas

    # Ghép layout 4 bước mới bao gồm cả ảnh chỉ định ROI và mặt nạ Combined
    top = np.hstack([label(resized_roi, "1. ORIGINAL + ROI"), label(gray_bgr, "2. GRAYSCALE")])
    bottom = np.hstack([label(threshold_bgr, "3. THRESHOLD"), label(mask_combined_bgr, "4. MASK COMBINED")])
    sheet = np.vstack([top, bottom])

    out_path = PROCESSED_DIR / f"{image_id}_processed_steps.jpg"
    cv2.imwrite(str(out_path), sheet)
    elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
    
    stats = {"brightness": round(compute_brightness(frame_bgr), 2), "width": w_orig, "height": h_orig}
    return out_path, elapsed_ms, stats


def log_image_pipeline(frame_bgr: np.ndarray, source_type: str, device_id: str, note: str = "") -> Dict[str, Any]:
    """Save raw image, preprocess image, write metadata, and create a visual event."""
    image_id = f"img_{uuid.uuid4().hex[:10]}"
    timestamp = now_iso()
    raw_path = RAW_DIR / f"{image_id}.jpg"
    cv2.imwrite(str(raw_path), frame_bgr)

    processed_path, processing_time_ms, stats = create_processed_contact_sheet(frame_bgr, image_id)
    brightness = stats["brightness"]

    metadata_row = {
        "image_id": image_id,
        "device_id": device_id,
        "timestamp": timestamp,
        "source_type": source_type,
        "image_path": str(raw_path.relative_to(ROOT)),
        "processed_path": str(processed_path.relative_to(ROOT)),
        "width": stats["width"],
        "height": stats["height"],
        "brightness": brightness,
        "processing_status": "processed",
        "processing_time_ms": processing_time_ms,
        "note": note,
    }
    append_csv(METADATA_CSV, METADATA_FIELDS, metadata_row)

    if brightness < 70:
        event_type = "LOW_LIGHT"
        severity = "WARNING"
        explanation = "Image brightness is low; later AI inference may be less reliable."
        action_hint = "Improve lighting or review image quality before using the image for object detection."
    else:
        event_type = "IMAGE_PROCESSED"
        severity = "NORMAL"
        explanation = "Image was received, saved, preprocessed, and registered as visual data."
        action_hint = "Continue monitoring or pass the image to Lab 7 object detection."

    event_row = {
        "event_id": f"evt_{uuid.uuid4().hex[:10]}",
        "image_id": image_id,
        "timestamp": timestamp,
        "event_type": event_type,
        "score": brightness,
        "severity": severity,
        "explanation": explanation,
        "action_hint": action_hint,
    }
    append_csv(EVENT_CSV, EVENT_FIELDS, event_row)

    return {
        "image_id": image_id,
        "metadata": metadata_row,
        "event": event_row,
        "raw_image_url": relative_url(raw_path),
        "processed_image_url": relative_url(processed_path),
    }


def parse_camera_source(source: str) -> Any:
    source = str(source).strip()
    return int(source) if source.isdigit() else source


def simulated_frame(counter: int = 0, width: int = 640, height: int = 360) -> np.ndarray:
    """Fallback stream when no laptop/IP camera is available."""
    frame = np.full((height, width, 3), 245, dtype=np.uint8)
    x = 30 + (counter * 12) % max(1, width - 180)
    y = 80 + (counter * 7) % max(1, height - 170)
    cv2.rectangle(frame, (x, 120), (x + 130, 240), (40, 140, 240), -1)
    cv2.circle(frame, (width - 110, y), 38, (80, 200, 120), -1)
    cv2.putText(frame, "SIMULATED CAMERA STREAM", (25, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
    cv2.putText(frame, "Use source=0 for laptop camera or an IP camera URL", (25, height - 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1)
    return frame


def open_capture(source: str) -> Optional[cv2.VideoCapture]:
    cap = cv2.VideoCapture(parse_camera_source(source))
    if not cap.isOpened():
        return None
    return cap


def read_one_frame(source: str = "0") -> Tuple[np.ndarray, str]:
    cap = open_capture(source)
    if cap is None:
        return simulated_frame(0), "simulated"
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        return simulated_frame(0), "simulated"
    return frame, "camera"

def detect_objects(frame_bgr: np.ndarray, conf: float = 0.5) -> Tuple[np.ndarray, Dict[str, Any]]:
    img_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    tensor = torchvision.transforms.functional.to_tensor(img_rgb).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = detection_model(tensor)[0]

    annotated = frame_bgr.copy()
    detections = []
    person_count = 0
    animal_count = 0
    class_summary = {}

    for box, label_id, score in zip(outputs["boxes"], outputs["labels"], outputs["scores"]):
        label_id = int(label_id)
        score = float(score)

        if label_id not in TARGET_CLASSES or score < conf:
            continue

        label, color = TARGET_CLASSES[label_id]
        x1, y1, x2, y2 = map(int, box.tolist())

        if label_id == 1:
            person_count += 1
        else:
            animal_count += 1

        class_summary[label] = class_summary.get(label, 0) + 1
        detections.append({"label": label, "confidence": round(score, 2), "bbox": [x1, y1, x2, y2]})

        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        text = f"{label} {score:.0%}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(annotated, (x1, y1 - th - 10), (x1 + tw + 6, y1), color, -1)
        cv2.putText(annotated, text, (x1 + 3, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    for i, line in enumerate([f"PERSON: {person_count}", f"ANIMAL: {animal_count}"]):
        cv2.putText(annotated, line, (10, 80 + i * 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    return annotated, {
        "person_count": person_count,
        "animal_count": animal_count,
        "class_summary": class_summary,
        "detections": detections,
        "total": len(detections),
    }

def stream_frames(source: str = "0") -> Iterable[bytes]:
    global IS_STREAMING, CURRENT_MOTION_STATUS
    IS_STREAMING = True

    cap = cv2.VideoCapture(int(source) if source.isdigit() else source)
    counter = 0
    prev_gray = None
    last_log_time = 0
    COOLDOWN = 5

    while IS_STREAMING:
        success = False
        frame = None

        if cap is not None and cap.isOpened():
            success, frame = cap.read()

        if not success or frame is None:
            frame = simulated_frame(counter)
            if counter % 30 == 0:
                if cap is not None:
                    cap.release()
                cap = cv2.VideoCapture(int(source) if source.isdigit() else source)
        else:
            # --- MOTION DETECTION ---
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            gray = cv2.GaussianBlur(gray, (11, 11), 0)

            motion_detected = False
            motion_score = 0

            if prev_gray is not None:
                diff = cv2.absdiff(prev_gray, gray)
                _, thresh = cv2.threshold(diff, 25, 255, cv2.THRESH_BINARY)
                thresh = cv2.dilate(thresh, None, iterations=2)
                contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                motion_score = sum(cv2.contourArea(c) for c in contours)
                motion_detected = motion_score > 3000

            prev_gray = gray

            # --- YOLO DETECTION ---
            frame, detection_stats = detect_objects(frame)

            # Cập nhật trạng thái realtime
            CURRENT_MOTION_STATUS = {
                "motion_detected": motion_detected,
                "motion_score": motion_score,
                "timestamp": datetime.now().isoformat(),
                "person_detected": detection_stats["person_count"] > 0,
                "person_count": detection_stats["person_count"],
                "animal_detected": detection_stats["animal_count"] > 0,
                "animal_count": detection_stats["animal_count"],
                "class_summary": detection_stats["class_summary"],
            }

            # Ghi log khi phát hiện người/động vật, có cooldown
            if detection_stats["total"] > 0:
                if time.time() - last_log_time > COOLDOWN:
                    summary_str = ", ".join(f"{k}={v}" for k, v in detection_stats["class_summary"].items())
                    log_image_pipeline(frame, "detection", "camera_0", f"Detected: {summary_str}")
                    last_log_time = time.time()

            # Status overlay
            color = (0, 0, 255) if motion_detected else (0, 255, 0)
            cv2.putText(frame, "MOTION: " + ("ALERT!" if motion_detected else "NORMAL"),
                        (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

        # Encode và gửi frame
        _, buffer = cv2.imencode('.jpg', frame)
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')

        counter += 1
        time.sleep(0.03)

    if cap is not None:
        cap.release()


def record_short_video(source: str, seconds: int = 5) -> Dict[str, Any]:
    seconds = max(1, min(int(seconds), 30))
    cap = open_capture(source)
    fps = 10
    width, height = 640, 360
    video_id = f"vid_{uuid.uuid4().hex[:10]}"
    out_path = VIDEO_DIR / f"{video_id}.mp4"
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    frame_count = 0
    start = time.perf_counter()

    while time.perf_counter() - start < seconds:
        if cap is None:
            frame = simulated_frame(frame_count, width, height)
        else:
            ok, frame = cap.read()
            if not ok or frame is None:
                frame = simulated_frame(frame_count, width, height)
        frame = cv2.resize(frame, (width, height))
        writer.write(frame)
        frame_count += 1
        time.sleep(1.0 / fps)

    if cap is not None:
        cap.release()
    writer.release()

    event_row = {
        "event_id": f"evt_{uuid.uuid4().hex[:10]}",
        "image_id": video_id,
        "timestamp": now_iso(),
        "event_type": "VIDEO_RECORDED",
        "score": frame_count,
        "severity": "NORMAL",
        "explanation": f"Recorded a short video clip with {frame_count} frames.",
        "action_hint": "Use the video clip for later review or image analysis.",
    }
    append_csv(EVENT_CSV, EVENT_FIELDS, event_row)
    return {"video_id": video_id, "video_path": str(out_path.relative_to(ROOT)), "video_url": relative_url(out_path), "seconds": seconds, "frames": frame_count, "event": event_row}


def motion_capture(source: str, seconds: int = 8, threshold: int = 25, min_area: int = 800) -> Dict[str, Any]:
    """Capture the most changed frame over a period and create an entry in the historical log."""
    seconds = max(1, min(int(seconds), 30))
    cap = open_capture(source)
    prev_gray = None
    best_frame = None
    best_score = 0.0
    frames_seen = 0
    start = time.perf_counter()

    while time.perf_counter() - start < seconds:
        if cap is None:
            frame = simulated_frame(frames_seen)
        else:
            ok, frame = cap.read()
            if not ok or frame is None:
                frame = simulated_frame(frames_seen)
        frames_seen += 1
        gray = cv2.cvtColor(cv2.resize(frame, (320, 240)), cv2.COLOR_BGR2GRAY)
        if prev_gray is not None:
            diff = cv2.absdiff(prev_gray, gray)
            _, mask = cv2.threshold(diff, threshold, 255, cv2.THRESH_BINARY)
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            score = float(sum(cv2.contourArea(c) for c in contours))
            if score > best_score:
                best_score = score
                best_frame = frame.copy()
        prev_gray = gray
        time.sleep(0.08)

    if cap is not None:
        cap.release()
    if best_frame is None:
        best_frame = simulated_frame(frames_seen)

    result = log_image_pipeline(best_frame, source_type="motion_capture", device_id=f"camera:{source}", note=f"motion_score={round(best_score, 2)}, threshold={threshold}, min_area={min_area}")
    motion_detected = best_score >= float(min_area)
    param_row = {
        "experiment_id": f"exp_{uuid.uuid4().hex[:10]}",
        "timestamp": now_iso(),
        "diff_threshold": threshold,
        "min_area": min_area,
        "cooldown_seconds": 2,
        "frames_seen": frames_seen,
        "motion_score": round(best_score, 2),
        "motion_detected": "TRUE" if motion_detected else "FALSE",
        "rule_used": f"score_threshold_rule_v1",
        "note": f"Thử nghiệm tham số: threshold={threshold}, min_area={min_area}"
    }
    append_csv(PARAMETER_LOG_CSV, PARAMETER_LOG_FIELDS, param_row)

    motion_event = {
        "event_id": f"evt_{uuid.uuid4().hex[:10]}",
        "image_id": result["image_id"],
        "timestamp": now_iso(),
        "event_type": "MOTION_DETECTED" if motion_detected else "NO_SIGNIFICANT_MOTION",
        "score": round(best_score, 2),
        "severity": "WARNING" if motion_detected else "NORMAL",
        "explanation": "Frame difference exceeded threshold." if motion_detected else "No significant frame difference was detected.",
        "action_hint": "Review captured image and keep the event in the dashboard." if motion_detected else "Continue visual monitoring.",
    }
    append_csv(EVENT_CSV, EVENT_FIELDS, motion_event)
    result["motion_event"] = motion_event
    result["motion_detected"] = motion_detected
    result["frames_seen"] = frames_seen
    
    return result


app = FastAPI(title="Lab 6 - Computer Vision as IoT Sensor", description="Camera stream, snapshot, video, motion, metadata, image event and dashboard.")
app.mount("/files", StaticFiles(directory=str(ROOT)), name="files")


@app.get("/")
def home() -> FileResponse:
    return FileResponse(INDEX_HTML)


@app.get("/dashboard")
def dashboard() -> FileResponse:
    return FileResponse(INDEX_HTML)


@app.get("/camera-demo")
def camera_demo() -> RedirectResponse:
    return RedirectResponse("/")


@app.get("/image-demo")
def image_demo() -> RedirectResponse:
    return RedirectResponse("/")


@app.get("/health")
def health() -> Dict[str, Any]:
    return {"status": "ok", "lab": "Lab 6 - Computer Vision as IoT Sensor", "outputs": {"metadata_csv": str(METADATA_CSV.relative_to(ROOT)), "event_csv": str(EVENT_CSV.relative_to(ROOT))}}


@app.post("/upload-image")
async def upload_image(file: UploadFile = File(...), device_id: str = "upload_client") -> Dict[str, Any]:
    data = await file.read()
    img = validate_image_bytes(data)
    return log_image_pipeline(pil_to_bgr(img), source_type="upload", device_id=device_id, note=f"filename={file.filename}")


@app.get("/snapshot")
def snapshot(source: str = Query("0", description="0 for laptop camera, or IP camera/video URL")) -> Dict[str, Any]:
    frame, source_type = read_one_frame(source)
    return log_image_pipeline(frame, source_type=source_type, device_id=f"camera:{source}", note="snapshot button")


@app.get("/record-video")
def record_video(source: str = Query("0"), seconds: int = Query(5, ge=1, le=30)) -> Dict[str, Any]:
    return record_short_video(source, seconds=seconds)


@app.get("/motion-capture")
def motion_capture_endpoint(
    source: str = Query("0"), 
    seconds: int = Query(8, ge=1, le=30), 
    threshold: int = Query(12, ge=1, le=255), 
    min_area: int = Query(200, ge=10, le=50000)
) -> Dict[str, Any]:
    return motion_capture(source, seconds=seconds, threshold=threshold, min_area=min_area)


@app.get("/video_feed")
def video_feed(source: str = Query("0")) -> StreamingResponse:
    return StreamingResponse(stream_frames(source), media_type="multipart/x-mixed-replace; boundary=frame")


@app.get("/metadata")
def metadata(limit: int = 20) -> Dict[str, Any]:
    # Khắc phục lỗi reportUndefinedVariable bằng cách gọi hàm đọc dữ liệu thực tế
    rows = read_csv(METADATA_CSV)
    return {"count": len(rows), "items": rows[-limit:]}


@app.get("/events")
def events(limit: int = 20) -> Dict[str, Any]:
    # Khắc phục lỗi reportUndefinedVariable bằng cách gọi hàm đọc dữ liệu thực tế
    rows = read_csv(EVENT_CSV)
    return {"count": len(rows), "items": rows[-limit:]}


@app.get("/latest")
def latest() -> Dict[str, Any]:
    meta_rows = read_csv(METADATA_CSV)
    event_rows = read_csv(EVENT_CSV)
    latest_meta = meta_rows[-1] if meta_rows else None
    raw_url = processed_url = None
    if latest_meta:
        raw_url = relative_url(ROOT / latest_meta.get("image_path", ""))
        processed_url = relative_url(ROOT / latest_meta.get("processed_path", ""))
    return {"latest_metadata": latest_meta, "latest_event": event_rows[-1] if event_rows else None, "raw_image_url": raw_url, "processed_image_url": processed_url, "metadata_count": len(meta_rows), "event_count": len(event_rows)}


# -------------------------------------------------------------------------
# ENDPOINT MỚI: PHỤC VỤ TRẢ VỀ TRẠNG THÁI CHUYỂN ĐỘNG THỜI GIAN THỰC CHO WEB INTERFACE
# -------------------------------------------------------------------------
@app.get("/motion-status")
def get_motion_status() -> Dict[str, Any]:
    """Trả về trạng thái kiểm tra chuyển động tức thời tại giây hiện tại của hệ thống."""
    global CURRENT_MOTION_STATUS
    return CURRENT_MOTION_STATUS

@app.post("/stop-stream")
def stop_stream():
    global IS_STREAMING
    IS_STREAMING = False
    return {"status": "Stream stopped"}
if __name__ == "__main__":
    frame = simulated_frame(1)
    result = log_image_pipeline(frame, source_type="script", device_id="local_smoke", note="python app.py smoke test")
    print(json.dumps(result, indent=2, ensure_ascii=False))