import argparse
import base64
import json
import os
from dataclasses import dataclass

import cv2
import requests
from tqdm import tqdm


@dataclass
class CaptionResult:
    caption: str
    backend: str


class CaptionBackend:
    name = "base"

    def caption(self, image_bgr, prompt: str) -> CaptionResult:
        raise NotImplementedError


class PlaceholderBackend(CaptionBackend):
    name = "placeholder"

    def caption(self, image_bgr, prompt: str) -> CaptionResult:
        h, w = image_bgr.shape[:2]
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        brightness = float(gray.mean())
        blur = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        mood = "terang" if brightness > 140 else "gelap" if brightness < 80 else "normal"
        sharpness = "tajam" if blur > 120 else "agak blur" if blur < 40 else "cukup jelas"
        caption = (
            f"Frame {w}x{h}, pencahayaan {mood} (avg {brightness:.0f}), "
            f"ketajaman {sharpness} (var {blur:.0f}). "
            "Deskripsi visual detail butuh backend VLM aktif."
        )
        return CaptionResult(caption=caption, backend=self.name)


class OllamaBackend(CaptionBackend):
    name = "ollama"

    def __init__(self, model: str, host: str):
        self.model = model
        self.host = host.rstrip("/")

    def caption(self, image_bgr, prompt: str) -> CaptionResult:
        ok, buf = cv2.imencode(".jpg", image_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        if not ok:
            raise RuntimeError("Failed to encode frame")
        image_b64 = base64.b64encode(buf.tobytes()).decode("utf-8")
        resp = requests.post(
            f"{self.host}/api/generate",
            json={
                "model": self.model,
                "prompt": prompt,
                "images": [image_b64],
                "stream": False,
            },
            timeout=120,
        )
        resp.raise_for_status()
        data = resp.json()
        caption = (data.get("response") or "").strip()
        if not caption:
            caption = "[Empty response from Ollama]"
        return CaptionResult(caption=caption, backend=f"{self.name}:{self.model}")


def build_backend(name: str, model: str, host: str) -> CaptionBackend:
    if name == "placeholder":
        return PlaceholderBackend()
    if name == "ollama":
        return OllamaBackend(model=model, host=host)
    if name == "auto":
        try:
            r = requests.get(f"{host.rstrip('/')}/api/tags", timeout=3)
            if r.ok:
                return OllamaBackend(model=model, host=host)
        except Exception:
            pass
        return PlaceholderBackend()
    raise ValueError(f"Unknown backend: {name}")


def extract_keyframes(video_path: str, interval: float):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_step = max(1, int(round(fps * interval)))

    keyframes = []
    frame_count = 0
    while frame_count < total_frames:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_count % frame_step == 0:
            current_time = frame_count / fps
            keyframes.append((current_time, min(current_time + interval, total_frames / fps), frame))
        frame_count += 1
    cap.release()
    return keyframes


def save_frame(frame, output_dir: str, index: int, timestamp: float) -> str:
    os.makedirs(output_dir, exist_ok=True)
    filename = f"frame_{index:04d}_{timestamp:06.2f}s.jpg"
    path = os.path.join(output_dir, filename)
    cv2.imwrite(path, frame)
    return path


def main():
    parser = argparse.ArgumentParser(description="Video-to-structured-timeline prototype")
    parser.add_argument("video_path", help="Path to input video")
    parser.add_argument("output_path", help="Path to output JSON timeline")
    parser.add_argument("--interval", type=float, default=2.0, help="Seconds between keyframes")
    parser.add_argument("--backend", choices=["auto", "ollama", "placeholder"], default="auto")
    parser.add_argument("--model", default="llava", help="VLM model name (for ollama backend)")
    parser.add_argument("--ollama-host", default="http://localhost:11434", help="Ollama host URL")
    parser.add_argument("--frames-dir", default=None, help="Optional directory to save extracted keyframes")
    parser.add_argument(
        "--prompt",
        default=(
            "Describe this video frame in detail. Focus on: people/objects, actions, "
            "scene setting, visible text, and notable visual cues. Be concise but specific."
        ),
    )
    args = parser.parse_args()

    backend = build_backend(args.backend, args.model, args.ollama_host)
    keyframes = extract_keyframes(args.video_path, args.interval)
    timeline = []

    for i, (start, end, frame) in enumerate(tqdm(keyframes, desc=f"Captioning ({backend.name})")):
        frame_path = save_frame(frame, args.frames_dir, i, start) if args.frames_dir else None
        try:
            result = backend.caption(frame, args.prompt)
        except Exception as exc:
            result = CaptionResult(caption=f"[Caption error: {exc}]", backend=backend.name)
        entry = {
            "start": round(start, 3),
            "end": round(end, 3),
            "caption": result.caption,
            "backend": result.backend,
        }
        if frame_path:
            entry["frame_path"] = frame_path
        timeline.append(entry)

    output = {
        "video_path": os.path.abspath(args.video_path),
        "interval_seconds": args.interval,
        "backend_requested": args.backend,
        "backend_used": backend.name,
        "frame_count": len(timeline),
        "timeline": timeline,
    }

    with open(args.output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    print(f"Saved {len(timeline)} entries to {args.output_path} (backend: {backend.name})")


if __name__ == "__main__":
    main()
