from __future__ import annotations

import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import streamlit as st
from groq import Groq

st.set_page_config(page_title="AI-Clipping Studio", page_icon="🎬", layout="wide")

st.markdown("""
<style>
.block-container {max-width: 1180px; padding-top: 2rem;}
.hero {padding: 1.4rem 1.6rem; border: 1px solid rgba(128,128,128,.25); border-radius: 18px; margin-bottom: 1.2rem;}
.hero h1 {margin:0 0 .35rem 0;}
.muted {opacity:.72;}
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="hero"><h1>🎬 AI-Clipping Studio</h1><div class="muted">Turn a long video into captioned vertical clips using Groq transcription and FFmpeg.</div></div>', unsafe_allow_html=True)

with st.sidebar:
    st.header("Clip settings")
    clip_count = st.slider("Number of clips", 1, 5, 3)
    clip_length = st.slider("Target clip length (seconds)", 20, 60, 35, 5)
    language = st.selectbox("Audio language", ["Auto detect", "English", "Urdu", "Hindi", "Spanish", "French", "Arabic"])
    st.caption("Cloud MVP: short videos work best. Very large videos may exceed the cloud runtime limits.")
    st.divider()
    st.caption("Your Groq API key is read from Streamlit Secrets and is never saved in this repository.")

def run_ffmpeg(args: list[str]) -> None:
    proc = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *args],
                          capture_output=True, text=True)
    if proc.returncode:
        raise RuntimeError(proc.stderr[-2500:] or "FFmpeg processing failed.")

def get_duration(path: Path) -> float:
    proc = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
        capture_output=True, text=True
    )
    if proc.returncode:
        raise RuntimeError("Could not read video duration. Please upload a valid video.")
    return float(proc.stdout.strip())

def transcribe_audio(client: Groq, audio_path: Path, lang: str) -> list[dict]:
    """Split audio into 10-minute chunks to stay below transcription upload limits."""
    chunk_dir = audio_path.parent / "audio_chunks"
    chunk_dir.mkdir()
    run_ffmpeg(["-i", str(audio_path), "-f", "segment", "-segment_time", "600",
                "-c", "copy", str(chunk_dir / "part_%03d.mp3")])
    chunks = sorted(chunk_dir.glob("part_*.mp3"))
    all_segments: list[dict] = []
    offset = 0.0
    language_code = {"English":"en", "Urdu":"ur", "Hindi":"hi", "Spanish":"es",
                     "French":"fr", "Arabic":"ar"}.get(lang)
    for part in chunks:
        part_duration = get_audio_duration(part)
        if part.stat().st_size > 24 * 1024 * 1024:
            raise RuntimeError("An audio chunk is still larger than 24 MB. Try a shorter or lower-bitrate source video.")
        with part.open("rb") as audio:
            result = client.audio.transcriptions.create(
                file=(part.name, audio.read()),
                model="whisper-large-v3-turbo",
                response_format="verbose_json",
                timestamp_granularities=["segment"],
                language=language_code,
                temperature=0,
            )
        for item in (getattr(result, "segments", None) or []):
            # Groq SDK versions may expose segments as model objects or dictionaries.
            def field(name: str, default=None):
                return item.get(name, default) if isinstance(item, dict) else getattr(item, name, default)
            start = float(field("start", 0)) + offset
            end = float(field("end", start)) + offset
            text = str(field("text", "")).strip()
            if text and end > start:
                all_segments.append({"start": start, "end": end, "text": text})
        offset += part_duration
    return all_segments

def get_audio_duration(path: Path) -> float:
    proc = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
        capture_output=True, text=True
    )
    return float(proc.stdout.strip())

HOOK_WORDS = {
    "secret": 2.2, "never": 1.4, "mistake": 1.8, "shocking": 2.0,
    "amazing": 1.2, "important": 1.0, "best": 1.0, "worst": 1.0,
    "truth": 1.6, "why": 0.8, "how": 0.7, "imagine": 1.2,
    "actually": 0.8, "remember": 0.8, "finally": 0.8, "problem": 1.0,
    "solution": 1.0, "but": 0.4, "because": 0.3, "free": 0.6,
}

def rank_windows(segments: list[dict], duration: float, target: int, count: int) -> list[dict]:
    candidates = []
    step = max(8, target // 3)
    for start in range(0, max(1, int(duration - target + 1)), step):
        end = min(duration, start + target)
        chosen = [s for s in segments if s["end"] > start and s["start"] < end]
        if not chosen:
            continue
        text = " ".join(s["text"] for s in chosen)
        words = re.findall(r"\b[\w']+\b", text.lower())
        if len(words) < 12:
            continue
        score = sum(weight for word, weight in HOOK_WORDS.items() if word in words)
        score += min(len(words) / 45, 2.0)
        score += min(len(set(words)) / 35, 1.0)
        # Small preference for clips with a clear spoken opening and closing.
        score += 0.5 if text.strip().endswith((".", "!", "?")) else 0
        candidates.append({"start": float(start), "end": float(end), "text": text, "score": score})
    selected = []
    for item in sorted(candidates, key=lambda x: x["score"], reverse=True):
        if all(item["end"] <= old["start"] or item["start"] >= old["end"] for old in selected):
            selected.append(item)
        if len(selected) >= count:
            break
    return sorted(selected, key=lambda x: x["start"])

def make_srt(segments: list[dict], start: float, end: float, path: Path) -> None:
    lines = []
    idx = 1
    for seg in segments:
        if seg["end"] <= start or seg["start"] >= end:
            continue
        a = max(0, seg["start"] - start)
        b = min(end - start, seg["end"] - start)
        text = re.sub(r"\s+", " ", seg["text"]).strip()
        if not text:
            continue
        def stamp(value: float) -> str:
            ms = int(value * 1000)
            h, ms = divmod(ms, 3600000)
            m, ms = divmod(ms, 60000)
            s, ms = divmod(ms, 1000)
            return f"{h:02}:{m:02}:{s:02},{ms:03}"
        lines.extend([str(idx), f"{stamp(a)} --> {stamp(max(a + .2, b))}", text, ""])
        idx += 1
    path.write_text("\n".join(lines), encoding="utf-8")

def render_clip(video: Path, clip: dict, segments: list[dict], out: Path, work: Path) -> None:
    srt = work / f"{out.stem}.srt"
    make_srt(segments, clip["start"], clip["end"], srt)
    # Escape characters required by FFmpeg's subtitles filter.
    subtitle_path = srt.as_posix().replace(":", r"\:").replace("'", r"\'")
    vf = (
        "scale=1080:1920:force_original_aspect_ratio=increase,"
        "crop=1080:1920,"
        f"subtitles='{subtitle_path}':force_style='FontName=DejaVu Sans,FontSize=16,"
        "Bold=1,Outline=2,Shadow=1,Alignment=2,MarginV=100'"
    )
    run_ffmpeg(["-ss", f"{clip['start']:.3f}", "-i", str(video),
                "-t", f"{clip['end']-clip['start']:.3f}",
                "-vf", vf, "-c:v", "libx264", "-preset", "veryfast",
                "-crf", "23", "-c:a", "aac", "-b:a", "128k",
                "-movflags", "+faststart", str(out)])

def main() -> None:
    try:
        api_key = st.secrets["GROQ_API_KEY"]
    except Exception:
        st.error("Groq API key is missing. Add GROQ_API_KEY in Streamlit app Settings → Secrets.")
        st.code('GROQ_API_KEY = "gsk_your_key_here"', language="toml")
        st.stop()

    uploaded = st.file_uploader("Upload a video", type=["mp4", "mov", "mkv", "webm", "avi", "m4v"])
    if uploaded:
        st.video(uploaded)
        st.caption(f"{uploaded.name} · {uploaded.size / (1024*1024):.1f} MB")
    if st.button("✨ Find highlights and create Shorts", type="primary", disabled=uploaded is None, use_container_width=True):
        client = Groq(api_key=api_key)
        progress = st.progress(0, text="Preparing video...")
        try:
            with tempfile.TemporaryDirectory(prefix="ai_clipping_") as tmp:
                work = Path(tmp)
                video = work / Path(uploaded.name).name
                video.write_bytes(uploaded.getvalue())
                duration = get_duration(video)
                if duration < 20:
                    st.error("Please upload a video at least 20 seconds long.")
                    st.stop()
                if duration > 3600:
                    st.error("For this cloud MVP, videos are limited to 60 minutes.")
                    st.stop()
                progress.progress(10, text="Extracting audio...")
                audio = work / "audio.mp3"
                run_ffmpeg(["-i", str(video), "-vn", "-ac", "1", "-ar", "16000",
                            "-b:a", "48k", str(audio)])
                progress.progress(25, text="Transcribing with Groq Whisper...")
                segments = transcribe_audio(client, audio, language)
                if not segments:
                    st.error("No speech was detected. Try a video with clearer spoken audio.")
                    st.stop()
                progress.progress(55, text="Ranking highlight moments...")
                clips = rank_windows(segments, duration, clip_length, clip_count)
                if not clips:
                    st.error("Couldn't find enough spoken moments. Try another video or a longer clip length.")
                    st.stop()
                progress.progress(65, text="Rendering vertical clips and captions...")
                results = []
                for index, clip in enumerate(clips, 1):
                    out = work / f"short_{index:02}.mp4"
                    render_clip(video, clip, segments, out, work)
                    results.append((out.read_bytes(), clip))
                    progress.progress(65 + int(35 * index / len(clips)), text=f"Rendered clip {index}/{len(clips)}")
                st.success(f"Created {len(results)} vertical Shorts.")
                for index, (data, clip) in enumerate(results, 1):
                    st.subheader(f"Short {index} · {clip['start']:.0f}s–{clip['end']:.0f}s")
                    st.video(data)
                    st.caption(f"Highlight score: {clip['score']:.2f} · {clip['text'][:350]}")
                    st.download_button(
                        f"⬇️ Download Short {index}",
                        data=data,
                        file_name=f"ai_short_{index}.mp4",
                        mime="video/mp4",
                        key=f"download_{index}",
                        use_container_width=True,
                    )
        except Exception as exc:
            st.error(f"Processing failed: {exc}")
            st.info("Check the Groq API key, uploaded video format, and available cloud resources.")

st.divider()
st.caption("AI-Clipping Cloud MVP · Groq Whisper transcription · FFmpeg vertical rendering")
main()
