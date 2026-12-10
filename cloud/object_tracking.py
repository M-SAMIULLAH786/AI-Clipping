"""Lightweight, ROI-initialized object tracking for Clipify's Streamlit editor.

Uses OpenCV's CSRT tracker (opencv-contrib) and keeps all processing local to the
uploaded clip. It does not identify a person; it follows the visual patch selected
by the editor.
"""
from pathlib import Path
import shutil
import subprocess

def _tracker(cv2):
    factory = getattr(cv2, "TrackerCSRT_create", None)
    if factory:
        return factory()
    legacy = getattr(cv2, "legacy", None)
    factory = getattr(legacy, "TrackerCSRT_create", None) if legacy else None
    if factory:
        return factory()
    raise RuntimeError("CSRT tracker is unavailable. Wait for OpenCV-contrib to finish installing, then reload the app.")

def track_and_render(source, output, roi, effect="Sticker", sticker="STAR",
                     label="Look here!", custom_sticker=None, sticker_scale=1.0,
                     start=0.0, end=None, max_duration=300):
    """Track one user-selected ROI and render an attached visual effect."""
    import cv2
    import numpy as np
    from PIL import Image

    source = Path(source)
    output = Path(output)
    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise RuntimeError("Could not open the uploaded video for tracking.")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    fps = max(1.0, min(fps, 60.0))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if width < 2 or height < 2:
        cap.release()
        raise RuntimeError("The video has invalid dimensions.")
    duration = total_frames / fps if total_frames else 0
    end = duration if end is None else min(float(end), duration)
    start = max(0.0, float(start))
    if end <= start:
        cap.release()
        raise RuntimeError("Tracking end time must be after its start time.")
    if end - start > max_duration:
        cap.release()
        raise RuntimeError(f"Object tracking is limited to {max_duration // 60} minutes per export on free cloud hosting.")
    x, y, w, h = [int(round(v)) for v in roi]
    x = max(0, min(width - 2, x)); y = max(0, min(height - 2, y))
    w = max(2, min(width - x, w)); h = max(2, min(height - y, h))
    if w < 8 or h < 8:
        cap.release()
        raise RuntimeError("Select a larger target area (at least 8 × 8 pixels).")
    start_frame = int(round(start * fps))
    stop_frame = min(total_frames or int(end * fps), int(round(end * fps)))
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    ok, first = cap.read()
    if not ok:
        cap.release()
        raise RuntimeError("Could not read the selected tracking start frame.")
    tracker = _tracker(cv2)
    initialized = tracker.init(first, (x, y, w, h))
    if initialized is False:
        cap.release()
        raise RuntimeError("The tracker could not initialize. Select a clearer, more distinctive object.")
    silent = output.with_name(output.stem + "_silent.mp4")
    writer = cv2.VideoWriter(str(silent), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError("Could not create the tracked video.")
    sticker_img = None
    if custom_sticker is not None:
        try:
            sticker_img = Image.open(custom_sticker).convert("RGBA")
        except Exception as exc:
            cap.release(); writer.release()
            raise RuntimeError("The custom sticker must be a valid transparent PNG or image.") from exc
    lost_frames = 0
    total_lost_frames = 0
    processed = 0
    last_box = (x, y, w, h)
    try:
        frame = first
        frame_index = start_frame
        while frame_index < stop_frame:
            if frame_index != start_frame:
                ok, frame = cap.read()
                if not ok:
                    break
            success, box = tracker.update(frame)
            if success:
                bx, by, bw, bh = [int(round(v)) for v in box]
                bx = max(0, min(width - 1, bx)); by = max(0, min(height - 1, by))
                bw = max(2, min(width - bx, bw)); bh = max(2, min(height - by, bh))
                last_box = (bx, by, bw, bh)
                lost_frames = 0
            else:
                lost_frames += 1
                total_lost_frames += 1
                bx, by, bw, bh = last_box
            if success or lost_frames <= 12:
                if effect == "Blur":
                    pad_x, pad_y = int(bw * .12), int(bh * .12)
                    xa, ya = max(0, bx-pad_x), max(0, by-pad_y)
                    xb, yb = min(width, bx+bw+pad_x), min(height, by+bh+pad_y)
                    region = frame[ya:yb, xa:xb]
                    if region.size:
                        frame[ya:yb, xa:xb] = cv2.GaussianBlur(region, (0, 0), sigmaX=18, sigmaY=18)
                    cv2.rectangle(frame, (bx, by), (bx+bw, by+bh), (40, 220, 255), 2)
                elif effect in ("Outline", "Highlight"):
                    color = (40, 240, 100) if effect == "Highlight" else (0, 190, 255)
                    thickness = max(2, int(min(width, height) / 300))
                    if effect == "Highlight":
                        overlay = frame.copy()
                        cv2.rectangle(overlay, (bx, by), (bx+bw, by+bh), color, -1)
                        frame = cv2.addWeighted(overlay, 0.16, frame, 0.84, 0)
                    cv2.rectangle(frame, (bx, by), (bx+bw, by+bh), color, thickness)
                elif effect == "Label":
                    cv2.rectangle(frame, (bx, max(0, by-36)), (min(width-1, bx+max(150,bw)), by), (20,20,20), -1)
                    cv2.putText(frame, label[:60], (bx+8, max(18,by-11)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255,255,255), 2, cv2.LINE_AA)
                    cv2.rectangle(frame, (bx, by), (bx+bw, by+bh), (0,190,255), 2)
                elif effect == "Sticker":
                    sw = max(36, int(bw * .55 * float(sticker_scale)))
                    sh = max(36, int(sw * .82))
                    if sticker_img is not None:
                        icon = sticker_img.copy()
                    else:
                        # Built-in vector-like badges; no external asset download required.
                        icon = Image.new("RGBA", (240, 190), (0,0,0,0))
                        from PIL import ImageDraw, ImageFont
                        draw = ImageDraw.Draw(icon)
                        palette = {"STAR":(255,190,35,255),"FIRE":(245,90,35,255),"CROWN":(255,205,40,255),
                                   "HEART":(235,55,100,255),"WOW":(40,165,245,255),"LIGHTNING":(155,95,245,255)}
                        fill = palette.get(sticker, (255,190,35,255))
                        draw.rounded_rectangle((8,8,232,182), radius=36, fill=fill, outline=(255,255,255,255), width=8)
                        font = ImageFont.load_default()
                        glyph = {"STAR":"STAR","FIRE":"FIRE","CROWN":"CROWN","HEART":"LOVE","WOW":"WOW","LIGHTNING":"ZAP"}.get(sticker,"★")
                        draw.text((120,95), glyph, anchor="mm", fill=(255,255,255,255), font=font, stroke_width=1, stroke_fill=(35,35,35,255))
                    icon.thumbnail((sw, sh), Image.Resampling.LANCZOS)
                    rgba = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).convert("RGBA")
                    px = max(0, min(width-icon.width, bx+(bw-icon.width)//2))
                    py = max(0, by-icon.height-8)
                    rgba.alpha_composite(icon, (px, py))
                    frame = cv2.cvtColor(np.array(rgba.convert("RGB")), cv2.COLOR_RGB2BGR)
            if not success and lost_frames == 13:
                cv2.putText(frame, "TRACKING LOST", (24, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255), 2, cv2.LINE_AA)
            writer.write(frame)
            processed += 1
            frame_index += 1
    finally:
        cap.release()
        writer.release()
    if processed == 0 or not silent.exists() or silent.stat().st_size == 0:
        raise RuntimeError("No frames were rendered by the object tracker.")
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("FFmpeg is missing.")
    cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-i", str(silent),
           "-ss", f"{start:.4f}", "-i", str(source), "-t", f"{(processed / fps):.4f}",
           "-map", "0:v:0", "-map", "1:a:0?", "-c:v", "libx264", "-preset", "veryfast",
           "-crf", "23", "-c:a", "aac", "-shortest", "-movflags", "+faststart", str(output)]
    run = subprocess.run(cmd, capture_output=True, text=True)
    silent.unlink(missing_ok=True)
    if run.returncode:
        raise RuntimeError(run.stderr[-1800:])
    return {"frames": processed, "duration": round(processed / fps, 2), "lost_frames": total_lost_frames}
