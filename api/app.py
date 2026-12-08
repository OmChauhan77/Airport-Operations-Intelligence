"""FastAPI + WebSocket replay of the offline WILDTRACK pipeline.

Run with::

    python main.py serve --root PATH

A background thread replays the dataset through the tracking pipeline and
publishes the latest state; REST endpoints expose a snapshot and the WebSocket
streams live updates.
"""

from __future__ import annotations

import base64
import os
import threading
import time

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse

app = FastAPI(title="Multi-camera people counting")

_DASHBOARD_PATH = os.path.join(os.path.dirname(__file__), "dashboard.html")

_pipeline = None
_cameras_meta: list[dict] = []
_state = {
    "version": 0,
    "timestamp": 0.0,
    "frame_index": None,
    "unique_count": 0,
    "active_cameras": 0,
    "people": [],
    "cameras": [],
    "feeds": [],
}
_lock = threading.Lock()
_stop = threading.Event()
_thread: threading.Thread | None = None

THUMB_WIDTH = 480


def configure(pipeline) -> None:
    global _pipeline, _cameras_meta
    _pipeline = pipeline
    _cameras_meta = pipeline.camera_metadata()
    with _lock:
        _state["cameras"] = _cameras_meta


def _set_state(**kwargs) -> None:
    global _state
    with _lock:
        _state.update(kwargs)
        _state["version"] += 1


def _snapshot() -> dict:
    with _lock:
        return dict(_state)


def _encode_feed(frame, thumbnail_width: int = THUMB_WIDTH) -> str:
    import cv2

    h, w = frame.shape[:2]
    scale = thumbnail_width / w
    thumb = cv2.resize(frame, (thumbnail_width, int(h * scale)))
    ok, buf = cv2.imencode(".jpg", thumb, [cv2.IMWRITE_JPEG_QUALITY, 72])
    return base64.b64encode(buf).decode("ascii"), thumbnail_width, int(h * scale), scale


def _replay_worker(max_frames: int | None = None, delay: float = 0.0) -> None:
    global _pipeline, _cameras_meta
    if _pipeline is None:
        return
    try:
        for n, batch in enumerate(_pipeline.camera_manager.iter_batches()):
            if _stop.is_set():
                break
            if max_frames is not None and n >= max_frames:
                break
            observations, fused, records = _pipeline.process_frame(batch.frames, batch.timestamp)

            # local_id -> global_id mapping for feed annotation
            local_to_global: dict[tuple[int, int], int] = {}
            for track in _pipeline.global_tracker.active_tracks():
                for cam, lid in track.observed_by.items():
                    local_to_global[(cam, lid)] = track.id

            feeds = []
            enabled_cameras = []
            for cam_id, frame in batch.frames.items():
                if cam_id in _pipeline.disabled_cameras:
                    continue
                enabled_cameras.append(cam_id)
                b64, w, h, scale = _encode_feed(frame)
                detections = []
                for o in observations:
                    if o.camera_id != cam_id:
                        continue
                    x1, y1, x2, y2 = o.bbox
                    detections.append(
                        {
                            "id": local_to_global.get((cam_id, o.local_id), o.local_id),
                            "local_id": o.local_id,
                            "x": round(x1 * scale, 1),
                            "y": round(y1 * scale, 1),
                            "w": round((x2 - x1) * scale, 1),
                            "h": round((y2 - y1) * scale, 1),
                            "conf": round(o.confidence, 2),
                        }
                    )
                feeds.append(
                    {"id": cam_id, "image": b64, "w": w, "h": h, "detections": detections}
                )

            cameras = [
                {**c, "enabled": c["id"] not in _pipeline.disabled_cameras}
                for c in _cameras_meta
            ]

            _set_state(
                timestamp=batch.timestamp,
                frame_index=batch.frame_index,
                unique_count=len(records),
                active_cameras=len(enabled_cameras),
                people=records,
                cameras=cameras,
                feeds=feeds,
            )
            if delay:
                time.sleep(delay)
    except Exception as e:  # surface errors rather than silently dying
        _set_state(error=str(e))


def start(max_frames: int | None = None, delay: float = 0.0) -> None:
    global _thread
    _stop.clear()
    _thread = threading.Thread(target=_replay_worker, args=(max_frames, delay), daemon=True)
    _thread.start()


def stop() -> None:
    _stop.set()


@app.get("/", response_class=HTMLResponse)
def dashboard():
    if os.path.isfile(_DASHBOARD_PATH):
        with open(_DASHBOARD_PATH, "r", encoding="utf-8") as f:
            return HTMLResponse(f.read())
    return HTMLResponse("<h1>dashboard.html not found</h1>", status_code=404)


@app.get("/api/tracking/summary")
def summary():
    s = _snapshot()
    return {
        "timestamp": s["timestamp"],
        "unique_people_count": s["unique_count"],
        "active_cameras": s["active_cameras"],
    }


@app.get("/api/tracking/people")
def people():
    s = _snapshot()
    return {"timestamp": s["timestamp"], "people": s["people"]}


@app.get("/api/cameras")
def cameras():
    return {"cameras": _snapshot().get("cameras", _cameras_meta)}


@app.post("/api/cameras/{cam_id}/toggle")
def toggle_camera(cam_id: int):
    if _pipeline is None:
        return {"error": "pipeline not configured"}
    enabled = _pipeline.toggle_camera(cam_id)
    return {"camera_id": cam_id, "enabled": enabled}


@app.websocket("/ws/tracking")
async def websocket_tracking(ws: WebSocket):
    await ws.accept()
    last_version = -1
    try:
        while True:
            s = _snapshot()
            if s["version"] != last_version:
                await ws.send_json(
                    {
                        "type": "update",
                        "timestamp": s["timestamp"],
                        "frame_index": s["frame_index"],
                        "unique_count": s["unique_count"],
                        "active_cameras": s["active_cameras"],
                        "people": s["people"],
                        "cameras": s["cameras"],
                        "feeds": s["feeds"],
                    }
                )
                last_version = s["version"]
            import asyncio

            await asyncio.sleep(0.1)
    except WebSocketDisconnect:
        return
