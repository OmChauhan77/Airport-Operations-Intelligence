"""FastAPI + WebSocket replay of the offline WILDTRACK pipeline.

Run with::

    python main.py serve --root PATH

A background thread replays the dataset through the tracking pipeline and
publishes the latest state; REST endpoints expose a snapshot and the WebSocket
streams live updates.
"""

from __future__ import annotations

import os
import threading
import time

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse

app = FastAPI(title="Multi-camera people counting")

_DASHBOARD_PATH = os.path.join(os.path.dirname(__file__), "dashboard.html")

_pipeline = None
_state = {
    "version": 0,
    "timestamp": 0.0,
    "frame_index": None,
    "unique_count": 0,
    "active_cameras": 0,
    "people": [],
}
_lock = threading.Lock()
_stop = threading.Event()
_thread: threading.Thread | None = None


def configure(pipeline) -> None:
    global _pipeline
    _pipeline = pipeline


def _set_state(**kwargs) -> None:
    global _state
    with _lock:
        _state.update(kwargs)
        _state["version"] += 1


def _snapshot() -> dict:
    with _lock:
        return dict(_state)


def _replay_worker(max_frames: int | None = None, delay: float = 0.0) -> None:
    global _pipeline
    if _pipeline is None:
        return
    try:
        for n, batch in enumerate(_pipeline.camera_manager.iter_batches()):
            if _stop.is_set():
                break
            if max_frames is not None and n >= max_frames:
                break
            observations, fused, records = _pipeline.process_frame(batch.frames, batch.timestamp)
            _set_state(
                timestamp=batch.timestamp,
                frame_index=batch.frame_index,
                unique_count=len(records),
                active_cameras=len(batch.frames),
                people=records,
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
                    }
                )
                last_version = s["version"]
            import asyncio

            await asyncio.sleep(0.1)
    except WebSocketDisconnect:
        return
