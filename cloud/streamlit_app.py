import re, json, shutil, subprocess, tempfile, xml.etree.ElementTree as ET, hashlib
from pathlib import Path
import sys

# Streamlit runs this file from /cloud; add the repository root so shared modules resolve.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import requests
import streamlit as st
import edge_tts
from groq import Groq
from live.caption_styler import CaptionStyler, ffmpeg_ass_filter
from online_video import (download_online_video, classify_url, PlatformBlocked, OnlineVideoError, TooLong)

st.set_page_config(page_title="Clipify AI Cloud Studio",page_icon="🎬",layout="wide")
st.title("🎬 Clipify AI — Cloud Studio")
st.caption("Free browser edition with AI clipping, explainable highlight scoring, content analysis, quick editing and trend-derived hashtag ideas.")

with st.sidebar:
    st.header("Clip settings")
    count=st.slider("Number of clips",1,5,3)
    clip_len=st.slider("Clip length (seconds)",15,90,35,5)
    lang=st.selectbox("Language",["Auto detect","English","Urdu","Hindi","Arabic","Spanish","French"])

def ff(args):
    exe=shutil.which("ffmpeg")
    if not exe: raise RuntimeError("FFmpeg is missing.")
    p=subprocess.run([exe,"-hide_banner","-loglevel","error","-y",*args],capture_output=True,text=True)
    if p.returncode: raise RuntimeError(p.stderr[-2000:])
def dur(p):
    r=subprocess.run(["ffprobe","-v","error","-show_entries","format=duration","-of","default=noprint_wrappers=1:nokey=1",str(p)],capture_output=True,text=True)
    if r.returncode: raise RuntimeError("Invalid video.")
    return float(r.stdout.strip())

def identify_music(video, work):
    """Extract a short audio sample and identify its song with Shazam."""
    import asyncio
    total=dur(video)
    if total<=0:
        raise RuntimeError("Could not read the video's duration.")
    start_at=max(0.0,min(max(0.0,total-12.0),total*0.25))
    sample=work/"music_sample.mp3"
    ff(["-ss",f"{start_at:.2f}","-i",str(video),"-t","12","-vn","-ac","1","-ar","44100","-b:a","128k",str(sample)])
    if not sample.is_file() or sample.stat().st_size<2048:
        raise RuntimeError("Could not extract audio. Make sure the video contains audible sound.")
    try:
        from shazamio import Shazam
    except ImportError as exc:
        raise RuntimeError("Music recognition is not installed yet. Wait for the app to finish rebuilding.") from exc
    async def recognize():
        async with Shazam() as shazam:
            return await shazam.recognize(str(sample))
    try:
        result=asyncio.run(asyncio.wait_for(recognize(),timeout=45))
    except Exception as exc:
        raise RuntimeError("The music recognition service is temporarily unavailable. Please try again.") from exc
    track=result.get("track") if isinstance(result,dict) else getattr(result,"track",None)
    if not track:
        return {"matched":False,"sample_start":round(start_at,1)}
    def value(key,default=""):
        return track.get(key,default) if isinstance(track,dict) else getattr(track,key,default)
    title=str(value("title","") or "")
    artist=str(value("subtitle","") or "")
    if not (title or artist):
        return {"matched":False,"sample_start":round(start_at,1)}
    return {"matched":True,"title":title,"artist":artist,"album":str(value("album","") or ""),
            "cover":str(value("photo_url","") or ""),"url":str(value("shazam_url","") or value("url","") or ""),
            "sample_start":round(start_at,1)}


def smart_reframe_video(source, output, width, height, max_seconds):
    """Face-aware split-panel crop. Falls back to centered framing when no face is found."""
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("Smart face framing is not installed yet. Wait for Streamlit to rebuild.") from exc
    cap=cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise RuntimeError("Could not open the second video for smart framing.")
    fps=float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    fps=max(1.0,min(fps,60.0))
    source_w=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    source_h=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    if source_w<2 or source_h<2:
        cap.release()
        raise RuntimeError("The second video has invalid dimensions.")
    scale=max(width/source_w,height/source_h)
    scaled_w=max(width,int(round(source_w*scale)))
    scaled_h=max(height,int(round(source_h*scale)))
    face=cv2.CascadeClassifier(cv2.data.haarcascades+"haarcascade_frontalface_default.xml")
    if face.empty():
        cap.release()
        raise RuntimeError("The face detector could not be loaded.")
    temp=output.with_name(output.stem+"_silent.mp4")
    writer=cv2.VideoWriter(str(temp),cv2.VideoWriter_fourcc(*"mp4v"),fps,(width,height))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError("Could not create the smart-framed video.")
    frame_no=0
    crop_x=(scaled_w-width)/2
    crop_y=(scaled_h-height)/2
    smooth_x=crop_x
    smooth_y=crop_y
    max_frames=max(1,int(max_seconds*fps))
    try:
        while frame_no<max_frames:
            ok,frame=cap.read()
            if not ok: break
            if frame_no%5==0:
                small=cv2.resize(frame,(min(640,source_w),max(1,int(source_h*min(640,source_w)/source_w))))
                gray=cv2.cvtColor(small,cv2.COLOR_BGR2GRAY)
                faces=face.detectMultiScale(gray,scaleFactor=1.12,minNeighbors=5,minSize=(24,24))
                if len(faces):
                    fx,fy,fw,fh=max(faces,key=lambda z:z[2]*z[3])
                    factor=source_w/small.shape[1]
                    face_cx=(fx+fw/2)*factor*scale
                    face_cy=(fy+fh/2)*factor*scale
                    target_x=max(0,min(scaled_w-width,face_cx-width*0.5))
                    target_y=max(0,min(scaled_h-height,face_cy-height*0.40))
                    smooth_x=0.72*smooth_x+0.28*target_x
                    smooth_y=0.72*smooth_y+0.28*target_y
            resized=cv2.resize(frame,(scaled_w,scaled_h),interpolation=cv2.INTER_AREA if scale<1 else cv2.INTER_LINEAR)
            x=max(0,min(scaled_w-width,int(round(smooth_x))))
            y=max(0,min(scaled_h-height,int(round(smooth_y))))
            panel=resized[y:y+height,x:x+width]
            if panel.shape[1]!=width or panel.shape[0]!=height:
                panel=cv2.resize(panel,(width,height))
            writer.write(panel)
            frame_no+=1
    finally:
        cap.release()
        writer.release()
    if frame_no==0 or not temp.exists() or temp.stat().st_size==0:
        raise RuntimeError("No frames could be processed for smart framing.")
    ff(["-i",str(temp),"-i",str(source),"-map","0:v:0","-map","1:a:0?","-c:v","libx264","-preset","veryfast","-crf","23","-c:a","aac","-shortest","-movflags","+faststart",str(output)])
    temp.unlink(missing_ok=True)
    return frame_no/fps

def detect_silence(video,threshold_db=-35,min_silence=0.7):
    """Return silence intervals from FFmpeg silencedetect."""
    exe=shutil.which("ffmpeg")
    if not exe: raise RuntimeError("FFmpeg is missing.")
    probe=subprocess.run(["ffprobe","-v","error","-select_streams","a:0","-show_entries","stream=index","-of","csv=p=0",str(video)],capture_output=True,text=True)
    if probe.returncode!=0 or not probe.stdout.strip():
        raise RuntimeError("This video has no audio track, so there are no silent audio gaps to detect.")
    p=subprocess.run([exe,"-hide_banner","-i",str(video),"-af",f"silencedetect=noise={threshold_db}dB:d={min_silence}","-f","null","-"],capture_output=True,text=True)
    log=(p.stderr or "")+"\n"+(p.stdout or "")
    starts=[]; intervals=[]
    for line in log.splitlines():
        m=re.search(r"silence_start:\s*([0-9.]+)",line)
        if m: starts.append(float(m.group(1)))
        m=re.search(r"silence_end:\s*([0-9.]+)",line)
        if m and starts:
            a=starts.pop(0); b=float(m.group(1))
            if b>a: intervals.append((a,b))
    for a in starts:
        if a<dur(video): intervals.append((a,dur(video)))
    return intervals

def transcribe(client,video,work,language=None):
    audio=work/"audio.mp3"; ff(["-i",str(video),"-vn","-ac","1","-ar","16000","-b:a","48k",str(audio)])
    folder=work/"chunks"; folder.mkdir(); ff(["-i",str(audio),"-f","segment","-segment_time","480","-c","copy",str(folder/"p_%03d.mp3")])
    code={"English":"en","Urdu":"ur","Hindi":"hi","Arabic":"ar","Spanish":"es","French":"fr"}.get(language if language is not None else lang)
    out=[]; offset=0.0
    for part in sorted(folder.glob("p_*.mp3")):
        if part.stat().st_size>24*1024*1024: raise RuntimeError("Audio chunk too large. Use a shorter video.")
        with part.open("rb") as f:
            r=client.audio.transcriptions.create(file=(part.name,f.read()),model="whisper-large-v3-turbo",response_format="verbose_json",timestamp_granularities=["segment"],language=code,temperature=0)
        for x in (getattr(r,"segments",None) or []):
            get=lambda k,d=None: x.get(k,d) if isinstance(x,dict) else getattr(x,k,d)
            a=float(get("start",0))+offset; b=float(get("end",a))+offset; t=str(get("text","")).strip()
            if t and b>a: out.append({"start":a,"end":b,"text":t})
        offset+=dur(part)
    return out
def rank(segs,total,client=None,target_count=None,target_length=None):
    """AI-scored transcript candidates with a deterministic fallback."""
    target_count=count if target_count is None else target_count
    target_length=clip_len if target_length is None else target_length
    hooks={"secret":2,"never":1.4,"mistake":1.8,"shocking":2,"amazing":1.2,"important":1,"best":1,"truth":1.5,"why":.8,"how":.7,"problem":1,"solution":1}
    candidates=[]
    for start in range(0,max(1,int(total-target_length+1)),max(6,target_length//3)):
        end=min(total,start+target_length)
        chosen=[x for x in segs if x["end"]>start and x["start"]<end]
        words=re.findall(r"\b[\w']+\b"," ".join(x["text"] for x in chosen).lower())
        if len(words)<10: continue
        heuristic=sum(v for k,v in hooks.items() if k in words)+min(len(words)/45,2)
        candidates.append({"id":len(candidates),"start":round(start,2),"end":round(end,2),
                           "heuristic":round(heuristic,2),"text":" ".join(x["text"] for x in chosen)[:1100]})
    candidates=sorted(candidates,key=lambda z:z["heuristic"],reverse=True)[:12]
    analysis={"summary":"","topics":[],"audience":"General audience","recommendations":[]}
    if client and candidates:
        compact=[{"id":x["id"],"time":f"{x['start']:.1f}-{x['end']:.1f}s","transcript":x["text"]} for x in candidates]
        prompt=("You are a careful short-form video editor. Analyze only the supplied transcript; do not invent visual events. "
                "Return valid JSON only with keys summary (2 sentences), topics (array of up to 5), audience, "
                "recommendations (array of 3 practical editing tips), and candidates (array). For each candidate include "
                "id, score (1-100), category, title, hook (opening line), reason (one sentence), and weakness "
                "(one sentence). Score for a self-contained, engaging, understandable short, not clickbait. "
                "Do not infer facial expressions, visuals, or sound effects from text. Candidates:\n"+json.dumps(compact,ensure_ascii=False))
        try:
            response=client.chat.completions.create(model="openai/gpt-oss-20b",
                messages=[{"role":"user","content":prompt}],temperature=0.2,max_tokens=1800)
            raw=(response.choices[0].message.content or "").strip()
            raw=raw.replace(chr(96)*3+"json","").replace(chr(96)*3,"").strip()
            result=json.loads(raw)
            for key in analysis: analysis[key]=result.get(key,analysis[key])
            by_id={x["id"]:x for x in candidates}
            scored=[]
            for item in result.get("candidates",[]):
                base=by_id.get(int(item.get("id",-1)))
                if not base: continue
                base.update({"ai_score":max(1,min(100,int(item.get("score",50)))),
                    "category":str(item.get("category","General")),"title":str(item.get("title","Suggested highlight")),
                    "hook":str(item.get("hook","")),"reason":str(item.get("reason","")),
                    "weakness":str(item.get("weakness",""))})
                scored.append(base)
            selected=[]
            for x in sorted(scored,key=lambda z:z["ai_score"],reverse=True):
                if all(x["end"]<=y["start"] or x["start"]>=y["end"] for y in selected): selected.append(x)
                if len(selected)>=target_count: break
            if selected: return sorted(selected,key=lambda z:z["start"]),analysis,"Groq AI ranking"
        except Exception as exc:
            analysis["fallback_note"]="AI ranking unavailable; deterministic fallback used: "+str(exc)[:180]
    selected=[]
    for x in candidates:
        x.update({"ai_score":min(100,int(x["heuristic"]*12)),"category":"Transcript signal",
                  "title":"Transcript highlight","hook":"",
                  "reason":"Selected using transcript keyword and density signals.",
                  "weakness":"AI review was unavailable; manually check context before posting."})
        if all(x["end"]<=y["start"] or x["start"]>=y["end"] for y in selected): selected.append(x)
        if len(selected)>=target_count: break
    return sorted(selected,key=lambda z:z["start"]),analysis,"Heuristic fallback"
def load_avatar_sheet():
    import base64
    from io import BytesIO
    from PIL import Image
    from avatar_assets import AVATAR_SHEET_B64
    return Image.open(BytesIO(base64.b64decode(AVATAR_SHEET_B64))).convert("RGBA")

def create_avatar_frames(audio_path,work,avatar_id,total,fps=12):
    import array, math
    from PIL import Image, ImageDraw, ImageFilter
    sheet=load_avatar_sheet()
    boxes={"anime_male":(0,0,96,96),"anime_female":(96,0,192,96),"person_male":(0,96,96,192),"person_female":(96,96,192,192)}
    if avatar_id not in boxes: raise RuntimeError("Please select one of the four available avatar portraits.")
    portrait=sheet.crop(boxes[avatar_id]).resize((256,256),Image.Resampling.LANCZOS)
    raw=work/"avatar_audio.pcm"
    ff(["-i",str(audio_path),"-vn","-ac","1","-ar","16000","-f","s16le",str(raw)])
    samples=array.array("h"); samples.frombytes(raw.read_bytes())
    rate=16000; hop=max(1,int(rate/fps)); count=max(1,int(math.ceil(total*fps)))
    energies=[]
    for i in range(count):
        chunk=samples[i*hop:min(len(samples),(i+1)*hop)]
        energies.append(math.sqrt(sum(float(v)*v for v in chunk)/max(1,len(chunk))) if chunk else 0.0)
    active=sorted(v for v in energies if v>70)
    floor=active[max(0,int(len(active)*.12))] if active else 70
    peak=active[min(len(active)-1,int(len(active)*.85))] if active else 500
    threshold=max(85,min(260,floor*1.35))
    mouth_x=128; mouth_y=132 if avatar_id.startswith("anime") else (151 if avatar_id=="person_male" else 139)
    frame_dir=work/"selected_avatar_frames"; frame_dir.mkdir()
    for i in range(count):
        window=energies[max(0,i-1):min(count,i+2)]; rms=sum(window)/len(window)
        strength=max(0,min(1,(rms-threshold)/max(1,peak-threshold)))
        state=0 if rms<threshold else (1 if strength<.28 else (2 if strength<.62 else 3))
        frame=portrait.copy(); skin_samples=[]
        for yy in range(mouth_y-12,mouth_y-5):
            for xx in range(mouth_x-12,mouth_x+13):
                px=portrait.getpixel((xx,yy))
                if px[3]>180 and max(px[:3])-min(px[:3])<90 and px[0]>150: skin_samples.append(px[:3])
        skin=tuple(int(sum(p[k] for p in skin_samples)/max(1,len(skin_samples))) for k in range(3)) if skin_samples else (245,190,170)
        patch=Image.new("RGBA",frame.size,(0,0,0,0)); pd=ImageDraw.Draw(patch)
        pd.ellipse((mouth_x-19,mouth_y-11,mouth_x+19,mouth_y+12),fill=skin+(255,))
        patch=patch.filter(ImageFilter.GaussianBlur(3))
        frame=Image.alpha_composite(frame,patch); d=ImageDraw.Draw(frame)
        if state==0: d.arc((mouth_x-16,mouth_y-5,mouth_x+16,mouth_y+10),10,170,fill=(126,55,64,255),width=3)
        elif state==1: d.ellipse((mouth_x-8,mouth_y-2,mouth_x+8,mouth_y+4),fill=(105,34,49,255))
        elif state==2:
            d.ellipse((mouth_x-10,mouth_y-7,mouth_x+10,mouth_y+9),fill=(91,27,43,255))
            d.ellipse((mouth_x-6,mouth_y-5,mouth_x+6,mouth_y-1),fill=(250,151,158,255))
        else:
            d.ellipse((mouth_x-12,mouth_y-10,mouth_x+12,mouth_y+12),fill=(83,23,42,255))
            d.ellipse((mouth_x-7,mouth_y-8,mouth_x+7,mouth_y-2),fill=(255,165,171,255))
        frame.save(frame_dir/f"avatar_{i:06d}.png",optimize=True)
    return frame_dir,count

def srtstamp(v):
    ms=int(v*1000); h,ms=divmod(ms,3600000); m,ms=divmod(ms,60000); s,ms=divmod(ms,1000)
    return f"{h:02}:{m:02}:{s:02},{ms:03}"
def music_energy_moments(video,total,target_length,target_count):
    """Choose distinct high-energy sections for music-led videos without treating lyrics as dialogue."""
    import array, math
    exe=shutil.which("ffmpeg")
    if not exe: raise RuntimeError("FFmpeg is missing.")
    p=subprocess.run([exe,"-hide_banner","-loglevel","error","-i",str(video),"-vn","-ac","1","-ar","8000","-f","s16le","-"],capture_output=True)
    if p.returncode or not p.stdout:
        raise RuntimeError("Could not analyse the video's audio energy.")
    samples=array.array("h"); samples.frombytes(p.stdout)
    rate=8000
    one_sec=max(1,rate)
    energy=[]
    for i in range(0,len(samples),one_sec):
        chunk=samples[i:i+one_sec]
        if not chunk: break
        energy.append(math.sqrt(sum(float(v)*v for v in chunk)/len(chunk)))
    clip_len=max(6.0,min(14.0,float(target_length)/max(2,target_count)))
    clip_len=min(clip_len,max(6.0,total/max(2,target_count)))
    span=max(1,int(clip_len))
    candidates=[]
    step=max(1,int(clip_len//3))
    for start in range(0,max(1,int(total-clip_len)+1),step):
        end=min(total,start+clip_len)
        a=max(0,int(start)); b=min(len(energy),int(math.ceil(end)))
        values=energy[a:b]
        if not values: continue
        score=sum(values)/len(values)
        candidates.append({"start":float(start),"end":float(end),"energy_score":score})
    candidates.sort(key=lambda x:x["energy_score"],reverse=True)
    selected=[]
    for item in candidates:
        if all(item["end"]<=old["start"] or item["start"]>=old["end"] for old in selected):
            selected.append(item)
        if len(selected)>=target_count: break
    if not selected:
        selected=[{"start":0.0,"end":min(total,clip_len),"energy_score":0.0}]
    return sorted(selected,key=lambda x:x["start"])

def looks_like_lyrics(segs):
    """Conservative signal for repeated sung/lyrical transcript, not a definitive music classifier."""
    import re
    texts=[re.sub(r"[^a-z0-9 ]"," ",str(x.get("text","")).lower()).strip() for x in segs]
    texts=[re.sub(r"\\s+"," ",x) for x in texts if x]
    if len(texts)<4: return False
    normalized=[x for x in texts if len(x.split())>=2]
    if len(normalized)<4: return False
    repeated=sum(1 for x in normalized if normalized.count(x)>1)/len(normalized)
    tokens=" ".join(normalized).split()
    unique=len(set(tokens))/max(1,len(tokens))
    return repeated>=0.30 or (len(tokens)>=35 and unique<0.42)

def parse_ai_json(raw):
    raw=(raw or "").strip().replace(chr(96)*3+"json","").replace(chr(96)*3,"").strip()
    try: value=json.loads(raw) if raw else {}
    except json.JSONDecodeError:
        first,last=raw.find("{"),raw.rfind("}"); value={}
        if first>=0 and last>first:
            try: value=json.loads(raw[first:last+1])
            except json.JSONDecodeError: pass
    return value if isinstance(value,dict) else {}

def extract_vision_frames(video,total,work,count=9):
    """Extract evenly spaced, resized JPEG frames for visual analysis."""
    import base64
    frames=[]
    for i in range(count):
        stamp=min(max(0.1,total-0.1),(i+0.5)*total/count)
        path=work/f"vision_{i:02d}.jpg"
        p=subprocess.run(["ffmpeg","-hide_banner","-loglevel","error","-ss",f"{stamp:.2f}","-i",str(video),"-frames:v","1","-vf","scale=512:-2","-q:v","6",str(path)],capture_output=True)
        if p.returncode==0 and path.exists() and path.stat().st_size:
            frames.append({"time":round(stamp,2),"path":path,"data_url":"data:image/jpeg;base64,"+base64.b64encode(path.read_bytes()).decode("ascii")})
    return frames

def groq_vision_json(client,frames,prompt):
    """Send compact batches of up to three frames and retry brief Groq rate limits once."""
    content=[{"type":"text","text":prompt}]
    for frame in frames[:3]:
        content.append({"type":"text","text":f"Frame timestamp: {frame['time']} seconds"})
        content.append({"type":"image_url","image_url":{"url":frame["data_url"]}})
    for attempt in range(2):
        try:
            response=client.chat.completions.create(model="qwen/qwen3.8-27b",
                messages=[{"role":"user","content":content}],temperature=0.2,max_tokens=900)
            return parse_ai_json(response.choices[0].message.content or "")
        except Exception as e:
            if getattr(e,"status_code",None)==429 and attempt==0:
                import time
                time.sleep(3)
                continue
            if getattr(e,"status_code",None)==429:
                raise RuntimeError("Groq vision rate limit is still active. Wait about 30 seconds and retry; no Creator DNA profile was created.") from e
            raise

def analyse_visual_story(client,frames):
    observations=[]
    for i in range(0,len(frames),3):
        batch=frames[i:i+3]
        prompt=("Act as a cinematographer and documentary editor. Describe only visible evidence in these sampled video frames. "
            "For each timestamp identify subject/action, setting, shot type/framing, composition, lighting, colour palette, "
            "visual emotion/energy, on-screen text and whether it looks like a strong opening, context, build or payoff. "
            "Do not guess events between frames or identify private people. Return JSON with observations array; each item must include timestamp, "
            "visual_description, shot_type, composition, lighting, palette, energy, text_visible, editorial_value.")
        result=groq_vision_json(client,batch,prompt)
        observations.extend(result.get("observations",[]) if isinstance(result.get("observations",[]),list) else [])
    return observations

def build_creator_dna(client,frames):
    prompt=("You are a visual brand and editing-style analyst. Infer a reusable creator style guide only from the supplied reference-video frames. "
        "Describe palette, contrast, lighting, framing, camera distance, composition, visual mood, recurring overlays/caption treatment if visible, "
        "backgrounds, subject placement and a coherent editing identity. Do not claim to infer music, exact cut speed or unseen transitions from still frames. "
        "Return JSON with profile_name, visual_identity, palette, lighting, framing, composition, caption_style, mood, do_more, avoid, confidence.")
    return groq_vision_json(client,frames,prompt)

def human_editor_review(client,segs,total,trailer_length,wanted):
    """Review every transcript section, then let a lead-editor pass build a coherent story."""
    timeline=[{"start":round(float(s["start"]),2),"end":round(float(s["end"]),2),"text":str(s["text"])} for s in segs]
    chunks=[]; current=[]; size=0
    for item in timeline:
        n=len(json.dumps(item,ensure_ascii=False))
        if current and size+n>8500: chunks.append(current); current=[]; size=0
        current.append(item); size+=n+1
    if current: chunks.append(current)
    evidence=[]
    for idx,chunk in enumerate(chunks,1):
        prompt=("Act as a senior documentary editor. Analyse this transcript section in context. Find only strong, self-contained moments: "
            "revealing answers, useful explanations, surprising insights, clear opinions, story turns, emotional truths, practical lessons, "
            "funny exchanges or memorable payoffs. Reject generic phrases, repeated lyrics, greetings, filler and incomplete thoughts. "
            "Never invent quotes or events. For song lyrics/music vocals return content_type song_or_music and an empty moments array. "
            "Return JSON: content_type, section_summary, topics, moments. Each moment: start, end, importance 1-100, type, title, "
            "reason, context_note, quote. Use exact timestamps from this section; normally 5-25 seconds, longer only when context needs it. "
            f"Section {idx}/{len(chunks)}. Transcript:\n"+json.dumps(chunk,ensure_ascii=False))
        res=client.chat.completions.create(model="openai/gpt-oss-20b",messages=[{"role":"user","content":prompt}],temperature=0.15,max_tokens=1400)
        part=parse_ai_json(res.choices[0].message.content or "")
        evidence.append({"content_type":str(part.get("content_type","other")).lower(),
            "section_summary":str(part.get("section_summary","")),"topics":part.get("topics",[]),
            "moments":part.get("moments",[]) if isinstance(part.get("moments",[]),list) else []})
    if evidence and sum(x["content_type"] in {"song_or_music","song","music","lyrics"} for x in evidence)>len(evidence)/2:
        return {"content_type":"song_or_music","overall_summary":"This is primarily a music-led video; spoken highlight extraction is not suitable for repeated lyrics.","main_topics":["Music"],"audience":"Music listeners","moments":[]}
    candidates=[]
    for section in evidence:
        for item in section["moments"]:
            if not isinstance(item,dict): continue
            try:
                a=max(0.0,float(item.get("start",0))); b=min(total,float(item.get("end",0)))
                if b-a<4 or b-a>45: continue
                relevant=[s for s in segs if s["end"]>a and s["start"]<b]
                if not relevant: continue
                a=max(0.0,float(relevant[0]["start"])); b=min(total,float(relevant[-1]["end"]))
                if b-a<4: continue
                candidates.append({"start":round(a,2),"end":round(b,2),"importance":max(1,min(100,int(item.get("importance",50)))),
                    "type":str(item.get("type","insight")),"title":str(item.get("title","Key moment"))[:90],
                    "reason":str(item.get("reason",""))[:300],"context_note":str(item.get("context_note",""))[:220],
                    "quote":str(item.get("quote",""))[:250],"text":" ".join(s["text"] for s in relevant)[:900]})
            except (TypeError,ValueError): continue
    prompt=("You are the lead human editor assembling a short trailer from candidates selected across the entire source video. "
        "Compare originality, emotional impact, clarity, usefulness, story progression and duplication. Do not simply take the highest scores. "
        "Build a strong cold open, enough context, rising interest and a satisfying payoff. Selected clips must not overlap. "
        "Never invent events or alter meaning. Choose up to "+str(wanted)+" clips, aiming near "+str(trailer_length)+
        " seconds without padding with weak material. Return JSON: overall_summary, main_topics, audience, moments. "
        "Each moment must repeat exact candidate start/end and include importance,type,title,reason,context_note,sequence_order,narrative_role. "
        "Candidates:\n"+json.dumps(candidates,ensure_ascii=False)[:18000])
    res=client.chat.completions.create(model="openai/gpt-oss-20b",messages=[{"role":"user","content":prompt}],temperature=0.15,max_tokens=1800)
    review=parse_ai_json(res.choices[0].message.content or "")
    review["candidate_count"]=len(candidates); review["analysis_passes"]=len(chunks)+1
    return review

def render(video,x,segs,out,work,ratio,burn):
    srt=work/"captions.srt"; rows=[]; n=1
    for z in segs:
        if z["end"]<=x["start"] or z["start"]>=x["end"]: continue
        a=max(0,z["start"]-x["start"]); b=min(x["end"]-x["start"],z["end"]-x["start"])
        rows += [str(n),f"{srtstamp(a)} --> {srtstamp(max(a+.15,b))}",z["text"],""]; n+=1
    srt.write_text("\n".join(rows),encoding="utf-8")
    w,h={"9:16":(1080,1920),"1:1":(1080,1080),"4:5":(1080,1350),"16:9":(1920,1080)}[ratio]
    vf=f"scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h}"
    if burn:
        sub=srt.as_posix().replace(":","\\:").replace("'","\\'")
        vf+=f",subtitles='{sub}':force_style='FontName=DejaVu Sans,FontSize=18,Bold=1,Outline=2,Alignment=2,MarginV=90'"
    ff(["-ss",str(x["start"]),"-i",str(video),"-t",str(x["end"]-x["start"]),"-vf",vf,"-c:v","libx264","-preset","veryfast","-crf","23","-c:a","aac","-movflags","+faststart",str(out)])

@st.cache_data(ttl=1800,show_spinner=False)
def trends(region):
    url=f"https://trends.google.com/trending/rss?geo={region}"
    r=requests.get(url,timeout=12,headers={"User-Agent":"Mozilla/5.0"}); r.raise_for_status()
    root=ET.fromstring(r.content); topics=[x.findtext("title","").strip() for x in root.findall(".//item")]
    return [x for x in topics if x][:25],url
def trend_tags(items):
    return ["#"+"".join(w.title() for w in re.findall(r"[A-Za-z0-9]+",x)[:4]) for x in items if re.findall(r"[A-Za-z0-9]+",x)]

try: api=st.secrets["GROQ_API_KEY"]
except Exception:
    st.error("Add GROQ_API_KEY in Streamlit Settings → Secrets."); st.code('GROQ_API_KEY = "gsk_your_key_here"'); st.stop()
client=Groq(api_key=api)
tab1,tab2,tab_smartcut,tab_transcript,tab_enhancer,tab_background,tab_trailer,tab_director,tab3,tab5,tab4=st.tabs(["Create Clips","Quick Editor","AI Smart Cut","Add Transcript","Video Enhancer","AI Background Studio","AI Trailer Studio","AI Director + Creator DNA","Hashtag Studio","Timeline Editor","Feature Map"])
def process_create_clips(video,work,ratio,burn,client):
    total=dur(video)
    if total>1800:
        raise TooLong("Online videos must be 30 minutes or shorter.")
    segs=transcribe(client,video,work)
    if not segs:
        raise RuntimeError("No speech detected.")
    st.session_state["transcript"]=" ".join(x["text"] for x in segs)
    clips,analysis,ranking_mode=rank(segs,total,client)
    st.session_state["last_analysis"]=analysis
    st.session_state["last_clips"]=clips
    st.caption(f"Ranking engine: {ranking_mode}. Scores are editorial estimates, not guaranteed virality.")
    if analysis.get("summary"):
        with st.expander("AI content analysis",expanded=True):
            st.write(analysis["summary"])
            st.write("**Topics:**",", ".join(analysis.get("topics",[])))
            st.write("**Likely audience:**",analysis.get("audience","General audience"))
            for tip in analysis.get("recommendations",[]): st.write("•",tip)
    for i,x in enumerate(clips,1):
        out=work/f"clip_{i}.mp4"
        render(video,x,segs,out,work,ratio,burn)
        data=out.read_bytes()
        st.subheader(f"Clip {i} · {x['start']}s–{x['end']}s · Score {x.get('ai_score',0)}/100")
        st.markdown(f"**{x.get('title','Suggested highlight')}** · {x.get('category','General')}")
        if x.get("hook"): st.write("**Suggested opening hook:**",x["hook"])
        if x.get("reason"): st.write("**Why selected:**",x["reason"])
        if x.get("weakness"): st.caption("Review note: "+x["weakness"])
        st.video(data)
        st.download_button(f"Download clip {i}",data,file_name=f"clipify_{i}.mp4",mime="video/mp4",key=f"dl_{i}")
    st.success(f"Created {len(clips)} clips.")

@st.cache_data(ttl=3600,show_spinner=False)
def youtube_public_preview(url):
    """Fetch public embed metadata only; never downloads YouTube audiovisual content."""
    response=requests.get("https://www.youtube.com/oembed",params={"url":url,"format":"json"},timeout=12)
    response.raise_for_status()
    data=response.json()
    return {"title":data.get("title","YouTube video"),"author":data.get("author_name",""),"thumbnail":data.get("thumbnail_url","")}

with tab1:
    ratio=st.selectbox("Output ratio",["9:16","1:1","4:5","16:9"])
    burn=st.checkbox("Burn subtitles",True)
    st.markdown("### Choose your video source")
    source_mode=st.radio("Video source",["Upload video","Online video URL"],horizontal=True,key="create_clips_source_mode")
    upload=None; video_url=""; youtube_import=None; youtube_url_mode=False
    if source_mode=="Upload video":
        upload=st.file_uploader("Upload video",type=["mp4","mov","mkv","webm","avi","m4v"],key="create_clips_upload")
        if upload: st.video(upload)
    else:
        video_url=st.text_input("Paste public video URL",placeholder="https://www.youtube.com/watch?v=...",key="create_clips_video_url")
        st.caption("Only process videos you own or are authorized to edit. No passwords, cookies or login tokens are requested.")
        url_kind=classify_url(video_url) if video_url.strip() else ""
        youtube_url_mode=url_kind=="youtube"
        if youtube_url_mode:
            st.info("YouTube link detected. Clipify can preview the public video here. YouTube does not provide an official API for downloading arbitrary video files, so import the original file you own or are authorized to edit.")
            try:
                preview=youtube_public_preview(video_url)
                st.markdown("**"+preview["title"]+"**")
                if preview.get("author"): st.caption("Channel: "+preview["author"])
                st.video(video_url)
            except Exception:
                st.video(video_url)
                st.caption("Preview metadata is unavailable, but you can still provide an authorized video file below.")
            st.markdown("**Import the video file to create clips**")
            st.caption("For your own upload: open YouTube Studio → Content → video menu → Download. Then upload that MP4 here. You can also use an original file you already have.")
            youtube_import=st.file_uploader("Select the authorized YouTube video file",type=["mp4","mov","mkv","webm","avi","m4v"],key="create_clips_youtube_import")
        else:
            st.caption("Public direct video and supported cloud-share links can be fetched automatically when the host permits it.")
        with st.expander("Which links work best?"):
            st.markdown("- **Automatic import:** direct .mp4, .mov, .webm or .mkv links")
            st.markdown("- **Supported share links:** public Google Drive and Dropbox links")
            st.markdown("- **YouTube:** preview the link, then import your authorized original video file")
            st.markdown("- **Other platforms:** availability depends on their download permissions and cloud access")
    source_ready=(upload is not None) if source_mode=="Upload video" else ((youtube_import is not None) if youtube_url_mode else bool(video_url.strip()))
    st.markdown("### 🎵 Music Recognition")
    st.caption("Identify a song heard in your source video. Clipify analyses a 12-second audio sample; clear music gives the best results.")
    music_file=upload if source_mode=="Upload video" else (youtube_import if youtube_url_mode else None)
    can_identify=music_file is not None or (source_mode=="Online video URL" and not youtube_url_mode and bool(video_url.strip()))
    if st.button("♫ Identify Music",key="create_clips_identify_music",disabled=not can_identify):
        try:
            with st.spinner("Listening to a short sample and identifying the music..."):
                with tempfile.TemporaryDirectory() as music_td:
                    music_work=Path(music_td)
                    if music_file is not None:
                        music_video=music_work/Path(music_file.name).name
                        music_video.write_bytes(music_file.getvalue())
                    else:
                        music_video,_=download_online_video(video_url,music_work)
                    match=identify_music(music_video,music_work)
            if not match["matched"]:
                st.warning("No confident song match found. Try a section with clearer music.")
            else:
                st.success("Song identified!")
                left,right=st.columns([1,3])
                with left:
                    if match.get("cover"):
                        st.image(match["cover"],use_container_width=True)
                with right:
                    st.subheader(match["title"])
                    st.write("**Artist:** "+(match.get("artist") or "Unknown"))
                    if match.get("album"): st.write("**Album:** "+match["album"])
                    if match.get("url"): st.markdown("[Open song on Shazam]("+match["url"]+")")
                st.caption(f"Audio sample taken around {match['sample_start']} seconds into the video.")
        except Exception as exc:
            st.error("Music recognition failed: "+str(exc))
    if st.button("Find highlights and create clips",type="primary",disabled=not source_ready):
        try:
            with tempfile.TemporaryDirectory() as td:
                work=Path(td)
                if source_mode=="Upload video":
                    video=work/Path(upload.name).name
                    video.write_bytes(upload.getvalue())
                elif youtube_url_mode:
                    video=work/Path(youtube_import.name).name
                    video.write_bytes(youtube_import.getvalue())
                    st.caption("Using the authorized video file supplied for the YouTube link.")
                else:
                    with st.spinner("Fetching your online video..."):
                        video,online_info=download_online_video(video_url,work)
                    st.success("Video fetched: "+str(online_info.get("title") or video.name))
                process_create_clips(video,work,ratio,burn,client)
        except PlatformBlocked as e:
            st.warning(str(e)+" This host does not permit the cloud server to fetch the file. Upload an authorized video file instead.")
        except OnlineVideoError as e:
            st.error(str(e))
        except Exception as e:
            st.error(f"Processing failed: {e}")
with tab2:
    st.caption("Quick editor with a simple timed-text list, persistent channel branding and audio-rights controls.")
    source=st.file_uploader("Choose clip",type=["mp4","mov","mkv","webm"],key="edit")
    if source:
        with tempfile.TemporaryDirectory() as td:
            work=Path(td); video=work/Path(source.name).name; video.write_bytes(source.getvalue()); total=dur(video)
            st.video(source)

            st.markdown("### 🖼️ Custom crop — drag to select the area")
            crop_enabled=st.checkbox(
                "Enable visual crop for the entire video",
                value=False,
                key="quick_custom_crop_enable",
                help="Drag a rectangle directly over the video frame. The selected area is applied to every frame of the exported video."
            )
            crop_filter=None
            if crop_enabled:
                from PIL import Image
                from streamlit_cropper import st_cropper
                preview_frame=work/"quick_crop_preview.jpg"
                ff(["-ss",f"{min(1.0,max(0.0,total/4)):.2f}","-i",str(video),"-frames:v","1",str(preview_frame)])
                with Image.open(preview_frame) as frame:
                    frame=frame.convert("RGB")
                    st.caption("Drag on the frame to draw your crop rectangle. You can resize and move the rectangle until it covers exactly what you want to keep.")
                    crop_box=st_cropper(
                        frame,
                        realtime_update=True,
                        box_color="#00A6FF",
                        aspect_ratio=None,
                        return_type="box"
                    )
                    if crop_box and crop_box.get("width",0)>1 and crop_box.get("height",0)>1:
                        cx=max(0,min(frame.width-2,int(crop_box["left"])))
                        cy=max(0,min(frame.height-2,int(crop_box["top"])))
                        cw=max(2,min(frame.width-cx,int(crop_box["width"])))
                        ch=max(2,min(frame.height-cy,int(crop_box["height"])))
                        # Align to even pixel dimensions for reliable H.264 encoding.
                        cx-=cx%2; cy-=cy%2; cw-=cw%2; ch-=ch%2
                        crop_filter=f"crop={cw}:{ch}:{cx}:{cy}"
                        st.image(frame.crop((cx,cy,cx+cw,cy+ch)),caption="Selected crop preview — this same area will be used throughout the video.",use_container_width=True)
                        st.caption(f"Crop area: {cw} × {ch} px, starting at ({cx}, {cy}).")
                    else:
                        st.info("Draw a crop rectangle on the frame to activate custom cropping.")
            st.markdown("### 🎮 Dual Video / Split Screen")
            dual_enable=st.checkbox("Add a second video (split-screen)",value=False,key="quick_dual_enable")
            dual_video=None
            dual_layout="Top / Bottom"
            mute_second_audio=True
            second_audio_volume=0.7
            second_subtitles=False
            second_subtitle_language="Auto detect"
            second_overlay_items=[]
            if dual_enable:
                dual_video=st.file_uploader("Upload second video (e.g. Subway Surfers gameplay)",type=["mp4","mov","mkv","webm","avi","m4v"],key="quick_dual_video")
                dual_layout=st.selectbox("Split layout",["Top / Bottom","Side by Side"],help="Top / Bottom is ideal for vertical gameplay shorts.")
                second_fit=st.selectbox("Second video framing",["Match first video (same panel size)","Fit full video (no cropping)"],index=0,help="Match first video makes both split-screen panels exactly the same size and fills each panel consistently. Fit full video preserves the entire second frame with padding.")
                smart_subject_framing=st.checkbox("AI face tracking (keep the face in view)",value=False,key="quick_dual_smart_face",help="Tracks a visible face and adjusts the crop as it moves. If no face is detected, it uses centered framing.")
                mute_second_audio=st.checkbox("Mute second video's audio",value=True,key="quick_dual_mute_audio")
                if not mute_second_audio:
                    second_audio_volume=st.slider("Second video audio volume (%)",0,200,70,5,key="quick_dual_audio_volume")/100
                second_subtitles=st.checkbox("Generate subtitles for second video",value=False,key="quick_dual_subtitles")
                if second_subtitles:
                    second_subtitle_language=st.selectbox("Second video subtitle language",["Auto detect","English","Urdu","Hindi","Arabic","Spanish","French"],key="quick_dual_subtitle_language")
                st.markdown("**Timed text on second video**")
                second_overlay_count=st.number_input("How many second-video text messages?",0,8,0,1,key="quick_dual_overlay_count")
                for si in range(int(second_overlay_count)):
                    with st.expander(f"Second video message {si+1}",expanded=True):
                        ca,cb=st.columns(2)
                        sa=ca.number_input("Show from (sec)",min_value=0.0,value=float(si*5),step=0.5,key=f"quick_dual_ov_a_{si}")
                        sb=cb.number_input("Hide at (sec)",min_value=0.1,value=float(si*5+5),step=0.5,key=f"quick_dual_ov_b_{si}")
                        sm=st.text_input("Text to show",key=f"quick_dual_ov_text_{si}")
                        sc=st.color_picker("Text colour","#FFFFFF",key=f"quick_dual_ov_color_{si}")
                        ss=st.slider("Text size",14,72,30,key=f"quick_dual_ov_size_{si}")
                        if sm.strip():
                            second_overlay_items.append({"start":sa,"end":sb,"text":sm.strip(),"color":sc,"size":ss})
                if dual_video:
                    st.video(dual_video)
                else:
                    st.info("Upload a second video to enable split-screen export.")
            st.markdown("### Single-clip manual editor")
            start=st.number_input("Start seconds",0.0,float(max(0,total-.2)),0.0)
            end=st.number_input("End seconds",.2,float(total),float(total))
            st.markdown("### 🎯 AI Object & Motion Tracking")
            tracking_enabled=st.checkbox(
                "Enable AI Object Tracking & Effects",
                value=False,
                key="quick_object_tracking_enable",
                help="Select one object with a rectangle, then follow it through the selected clip."
            )
            tracking_roi=None
            tracking_effect="Sticker"
            tracking_sticker="STAR"
            tracking_label="Look here!"
            tracking_custom_sticker=None
            tracking_sticker_scale=1.0
            if tracking_enabled:
                st.caption("Select one clear person, vehicle, animal or object. Clipify follows the selected visual target; it does not identify who the person is.")
                from PIL import Image
                from streamlit_cropper import st_cropper
                tracking_preview=work/"object_tracking_preview.jpg"
                ff(["-ss",f"{start:.3f}","-i",str(video),"-frames:v","1",str(tracking_preview)])
                with Image.open(tracking_preview) as tracking_frame:
                    tracking_frame=tracking_frame.convert("RGB")
                    st.caption("Drag a rectangle around the target in this frame. Keep the box tight, but include the whole object.")
                    tracking_box=st_cropper(
                        tracking_frame,
                        realtime_update=True,
                        box_color="#FFB000",
                        aspect_ratio=None,
                        return_type="box"
                    )
                    if tracking_box and tracking_box.get("width",0)>7 and tracking_box.get("height",0)>7:
                        tx=max(0,min(tracking_frame.width-2,int(tracking_box["left"])))
                        ty=max(0,min(tracking_frame.height-2,int(tracking_box["top"])))
                        tw=max(8,min(tracking_frame.width-tx,int(tracking_box["width"])))
                        th=max(8,min(tracking_frame.height-ty,int(tracking_box["height"])))
                        tracking_roi=(tx,ty,tw,th)
                        st.image(tracking_frame.crop((tx,ty,tx+tw,ty+th)),caption="Selected tracking target",width=260)
                    else:
                        st.info("Draw a rectangle around the target to activate tracking.")
                tracking_effect=st.selectbox(
                    "Effect attached to the tracked object",
                    ["Sticker","Blur","Highlight","Outline","Label"],
                    key="quick_object_tracking_effect",
                    help="Blur obscures the selected object. Highlight and Outline mark its tracked position."
                )
                if tracking_effect=="Sticker":
                    st.markdown("**Built-in sticker gallery**")
                    tracking_sticker=st.selectbox(
                        "Choose a sticker",
                        ["STAR","FIRE","CROWN","HEART","WOW","LIGHTNING"],
                        format_func=lambda v: {"STAR":"⭐ Star","FIRE":"🔥 Fire","CROWN":"👑 Crown","HEART":"❤️ Heart","WOW":"💥 Wow","LIGHTNING":"⚡ Lightning"}[v],
                        key="quick_object_tracking_sticker"
                    )
                    tracking_custom_sticker=st.file_uploader(
                        "Or upload your own transparent sticker (PNG)",
                        type=["png"],
                        key="quick_object_tracking_custom_sticker"
                    )
                    tracking_sticker_scale=st.slider("Sticker size",0.5,2.0,1.0,0.1,key="quick_object_tracking_sticker_scale")
                elif tracking_effect=="Label":
                    tracking_label=st.text_input("Tracked object label","Look here!",max_chars=60,key="quick_object_tracking_label")
                st.caption("Tracking is frame-by-frame and works best when the target stays visible. Fast movement, similar-looking objects and long occlusion can cause drift. One target is tracked per export.")
            ratio=st.selectbox("Aspect ratio",["9:16","1:1","4:5","16:9"],key="edit_ratio")
            speed=st.select_slider("Speed",[.5,.75,1.0,1.25,1.5,2.0],value=1.0)
            brightness=st.slider("Brightness",-.3,.3,0.0,.05); contrast=st.slider("Contrast",.5,1.8,1.0,.05); saturation=st.slider("Saturation",0.0,2.0,1.0,.1)
            with st.expander("🎨 Advanced colour grading & visual effects",expanded=False):
                color_preset=st.selectbox("Colour preset",["Original","Cinematic","Warm","Cool","Vintage","Black & White","Vibrant"],key="quick_color_preset")
                gamma=st.slider("Gamma / midtone brightness",0.5,1.8,1.0,0.05,key="quick_gamma")
                warmth=st.slider("Colour temperature (cool ↔ warm)",-1.0,1.0,0.0,0.05,key="quick_warmth")
                tint=st.slider("Tint (green ↔ magenta)",-1.0,1.0,0.0,0.05,key="quick_tint")
                hue=st.slider("Hue rotation (degrees)",-180,180,0,5,key="quick_hue")
                sharpen=st.slider("Sharpening",0.0,2.0,0.0,0.1,key="quick_sharpen")
                vignette=st.checkbox("Add cinematic vignette (darken edges)",value=False,key="quick_vignette")
                denoise=st.checkbox("Reduce video noise / grain",value=False,key="quick_denoise")
                video_fade_in=st.slider("Video fade-in (seconds)",0.0,3.0,0.0,0.25,key="quick_video_fade_in")
                video_fade_out=st.slider("Video fade-out (seconds)",0.0,3.0,0.0,0.25,key="quick_video_fade_out")
            st.markdown("### Automatic subtitles")
            auto_subtitles=st.checkbox("Generate and add subtitles automatically?",value=False,key="quick_manual_auto_subtitles")
            subtitle_language="Auto detect"
            subtitle_size=26
            subtitle_color="#FFFFFF"
            subtitle_position="Bottom center"
            if auto_subtitles:
                subtitle_language=st.selectbox("Subtitle language",["Auto detect","English","Urdu","Hindi","Arabic","Spanish","French"],key="quick_manual_subtitle_language")
                st.markdown("**Customize your subtitles**")
                sub_col1,sub_col2=st.columns(2)
                subtitle_size=sub_col1.slider("Subtitle size",14,64,26,2,key="quick_manual_subtitle_size")
                subtitle_color=sub_col2.color_picker("Subtitle colour","#FFFFFF",key="quick_manual_subtitle_color")
                subtitle_position=st.selectbox(
                    "Subtitle position",
                    ["Bottom center","Top center","Middle center"],
                    index=0,
                    key="quick_manual_subtitle_position",
                    help="Choose where the subtitles appear in the exported video."
                )
                st.caption("Clipify transcribes the selected portion and burns your customized subtitles into the edited video. Leave the checkbox off for no subtitles.")

            st.markdown("### Text that stays for the whole video")
            brand=st.text_input("Channel name / permanent title",placeholder="e.g. My Gaming Channel")
            brand_pos=st.selectbox("Brand position",["Top left","Top center","Top right","Bottom left","Bottom center","Bottom right"])
            brand_size=st.slider("Brand font size",18,96,30,key="brand_size")
            font_choices={
                "DejaVu Sans":"/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                "DejaVu Sans Bold":"/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
                "DejaVu Serif":"/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
                "DejaVu Serif Bold":"/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf",
                "DejaVu Sans Mono":"/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"
            }
            brand_font=st.selectbox("Brand font",list(font_choices),key="brand_font")
            brand_color=st.color_picker("Brand text colour","#FFFFFF",key="brand_color")
            brand_shape=st.selectbox("Brand text style",["Plain","Outlined","Solid box","Soft translucent box"],key="brand_shape")
            brand_box=brand_shape in ["Solid box","Soft translucent box"]

            st.markdown("### Timed text — add one line for each time range")
            st.caption("Example: 0–10 seconds = INTRO, 10–20 seconds = BIG MOMENT. Times are relative to the trimmed clip.")
            overlay_count=st.number_input("How many timed messages?",0,8,0,1,key="quick_overlay_count")
            quick_overlays=[]
            for oi in range(int(overlay_count)):
                with st.expander(f"Message {oi+1}",expanded=True):
                    left,right=st.columns(2)
                    a=left.number_input("Show from (sec)",min_value=0.0,value=float(oi*5),step=0.5,key=f"quick_ov_a_{oi}")
                    b=right.number_input("Hide at (sec)",min_value=0.1,value=float(oi*5+5),step=0.5,key=f"quick_ov_b_{oi}")
                    msg=st.text_input("What should appear?",placeholder="Type this message",key=f"quick_ov_msg_{oi}")
                    pos=st.selectbox("Where?",["Top","Center","Bottom"],key=f"quick_ov_pos_{oi}")
                    size=st.slider("Text size",16,100,44,key=f"quick_ov_size_{oi}")
                    text_font=st.selectbox("Font",list(font_choices),key=f"quick_ov_font_{oi}")
                    text_color=st.color_picker("Text colour","#FFFFFF",key=f"quick_ov_color_{oi}")
                    text_shape=st.selectbox("Text style",["Plain","Outlined","Solid box","Soft translucent box"],key=f"quick_ov_shape_{oi}")
                    if msg.strip(): quick_overlays.append({"start":a,"end":b,"text":msg.strip(),"position":pos,"size":size,"font":text_font,"color":text_color,"shape":text_shape})

            st.markdown("### 🛡️ Copyright Safety Assistant")
            st.info("This check helps you spot music that may need a licence. It is not YouTube Content ID and cannot confirm ownership, grant permission or guarantee that a claim will not happen. Never change pitch, speed or filters to try to disguise copyrighted material.")
            with st.expander("Run an audio music check before export",expanded=True):
                st.caption("Clipify samples the source video and, if enabled, the second video to identify recognisable songs. A match is a warning to verify your licence, not proof of infringement.")
                if st.button("🔎 Check music in my videos",key="quick_copyright_audio_scan"):
                    scan_results=[]
                    with st.spinner("Checking audio samples..."):
                        try:
                            scan_results.append(("Main video",identify_music(video,work)))
                        except Exception as scan_error:
                            scan_results.append(("Main video",{"error":str(scan_error)}))
                        if dual_enable and dual_video is not None:
                            second_scan_path=work/("copyright_second"+Path(dual_video.name).suffix.lower())
                            second_scan_path.write_bytes(dual_video.getvalue())
                            try:
                                scan_results.append(("Second video",identify_music(second_scan_path,work)))
                            except Exception as scan_error:
                                scan_results.append(("Second video",{"error":str(scan_error)}))
                    st.session_state["quick_copyright_scan_results"]=scan_results
                for scan_name,scan_result in st.session_state.get("quick_copyright_scan_results",[]):
                    if scan_result.get("error"):
                        st.warning(f"{scan_name}: Could not check audio — {scan_result['error']}")
                    elif scan_result.get("matched"):
                        st.warning(f"{scan_name}: Recognised music: {scan_result.get('title','Unknown title')} — {scan_result.get('artist','Unknown artist')}. Verify that your licence covers this use, or mute/remove this track and use music you are licensed to use.")
                        if scan_result.get("url"):
                            st.markdown("[Open track details]("+scan_result["url"]+")")
                    else:
                        st.success(f"{scan_name}: No recognisable song found in the sample. This does not mean the audio is copyright-free.")
            footage_rights_ok=st.checkbox("I own this footage or have permission/licence to use it.",key="quick_footage_rights")
            audio_rights_ok=st.checkbox("Every audio track in my final export is mine or licensed for this use.",key="quick_audio_rights")
            rights_ok=footage_rights_ok and audio_rights_ok
            st.markdown("### 🎚️ AI Copyright-Safe Remix")
            remix_mode=st.selectbox(
                "Audio cleanup mode",
                ["Keep original audio","Replace all source audio with licensed music","Mix licensed music under original audio"],
                index=0,key="quick_copyright_remix_mode",
                help="Replace mode removes the original audio tracks and uses only the music you provide. This is the most reliable way to remove a recognised song, but it also removes original speech/game sound. Mixing retains source audio and cannot remove copyrighted music from it."
            )
            if remix_mode=="Replace all source audio with licensed music":
                st.warning("The original audio will be completely removed, including speech, gameplay sounds and music. Upload audio you own or have a licence to use.")
            elif remix_mode=="Mix licensed music under original audio":
                st.info("This adds your licensed music but keeps the original audio. If the original contains copyrighted music, it may still trigger a claim.")
            force_replace_audio=(remix_mode=="Replace all source audio with licensed music")
            preserve_speech=st.checkbox(
                "🎙️ Preserve speech while removing background music (experimental)",
                value=False,key="quick_preserve_speech",
                disabled=force_replace_audio,
                help="Uses optional Demucs AI source separation to keep the vocal stem and discard the music stem. Speech and music can overlap, so results vary."
            )
            if preserve_speech:
                st.info("AI voice preservation needs the optional Demucs package and can be slow on free cloud hardware. If unavailable, rendering will stop with an installation message rather than silently deleting your speech.")
            def sync_mute_audio():
                if st.session_state.get("quick_mute_original"):
                    st.session_state["quick_add_audio"]=True
            advanced_audio=st.checkbox("🎼 Enable Advanced Audio Timeline",value=False,key="quick_advanced_audio",help="Create multiple timed music sections and mute original audio during selected ranges.")
            advanced_music_tracks=[]
            original_mute_ranges=[]
            if advanced_audio:
                st.caption("Times are measured from the beginning of the final exported clip, after trimming and speed adjustment.")
                st.markdown("#### Original video audio")
                keep_original_audio=st.checkbox("Keep original video audio",value=not force_replace_audio,disabled=force_replace_audio,key="quick_adv_keep_original",help="Disabled when Replace all source audio is selected.")
                if keep_original_audio:
                    advanced_original_volume=st.slider("Original audio volume (%)",0,200,100,5,key="quick_adv_original_volume")/100
                    mute_count=st.number_input("Number of original-audio mute ranges",0,12,0,1,key="quick_adv_mute_count")
                    for mi in range(int(mute_count)):
                        with st.expander(f"Mute range {mi+1}",expanded=(mi==0)):
                            ma,mb=st.columns(2)
                            mute_a=ma.number_input("Mute from (sec)",min_value=0.0,value=0.0,step=0.5,key=f"quick_adv_mute_a_{mi}")
                            mute_b=mb.number_input("Restore at (sec)",min_value=0.1,value=3.0,step=0.5,key=f"quick_adv_mute_b_{mi}")
                            if mute_b<=mute_a: st.error("Restore time must be later than mute start.")
                            else: original_mute_ranges.append((mute_a,mute_b))
                else:
                    advanced_original_volume=0.0
                    st.info("Original video audio will be completely muted.")
                st.divider()
                st.markdown("#### Timed music sections")
                music_track_count=st.number_input("Number of music sections",0,8,1,1,key="quick_adv_music_count")
                for ti in range(int(music_track_count)):
                    with st.expander(f"Music section {ti+1}",expanded=(ti==0)):
                        music_file=st.file_uploader("Choose music file",type=["mp3","wav","m4a","aac","ogg"],key=f"quick_adv_music_file_{ti}")
                        ta,tb=st.columns(2)
                        track_start=ta.number_input("Start at (sec)",min_value=0.0,value=float(ti*5),step=0.5,key=f"quick_adv_music_start_{ti}")
                        track_end=tb.number_input("End at (sec)",min_value=0.1,value=float(ti*5+3),step=0.5,key=f"quick_adv_music_end_{ti}")
                        track_volume=st.slider("Music volume (%)",0,200,60,5,key=f"quick_adv_music_volume_{ti}")/100
                        tf1,tf2=st.columns(2)
                        track_fade_in=tf1.slider("Fade in (sec)",0.0,3.0,0.0,0.1,key=f"quick_adv_music_fadein_{ti}")
                        track_fade_out=tf2.slider("Fade out (sec)",0.0,3.0,0.3,0.1,key=f"quick_adv_music_fadeout_{ti}")
                        if track_end<=track_start: st.error("Music end time must be later than start time.")
                        elif music_file is None: st.warning("Upload a music file for this section.")
                        else:
                            advanced_music_tracks.append({"file":music_file,"start":track_start,"end":track_end,"volume":track_volume,"fade_in":track_fade_in,"fade_out":track_fade_out})
                st.caption("Different music files can play in different sections. Overlapping sections will mix together.")
                mute_original=False
                add_audio=False
                audio_source=None
                audio_url=""
                replacement_music=None
                music_volume=0.0
                original_volume=advanced_original_volume
                original_bass=original_treble=0.0
                music_bass=music_treble=music_mid=0.0
                compressor=False
                normalize=False
                loop_music=False
                fade_in=fade_out=0.0
            else:
                mute_original=force_replace_audio or st.checkbox("Mute original video audio",value=False,key="quick_mute_original",on_change=sync_mute_audio)
                add_audio=force_replace_audio or st.checkbox("Add background audio / music",value=mute_original,key="quick_add_audio")
                audio_source=None
                audio_url=""
                replacement_music=None
                music_volume=0.5
                original_volume=0.7
                original_bass=original_treble=0.0
                compressor=False
                normalize=False
                loop_music=True
                fade_in=fade_out=0.0
                if add_audio:
                    st.caption("Choose a track you created, own, or are licensed to use. The export automatically fits the video length.")
                    if force_replace_audio: st.success("Safe-remix mode: original main-video audio and second-video audio will both be excluded from the export.")
                    audio_source=st.radio("New audio source",["Upload from my PC","Direct online audio-file URL"],horizontal=True,key="quick_audio_source")
                    if audio_source=="Upload from my PC":
                        replacement_music=st.file_uploader("Choose background audio",type=["mp3","wav","m4a","aac","ogg"],key="quick_editor_music")
                    else:
                        audio_url=st.text_input("Direct audio file URL",placeholder="https://example.com/licensed-audio.mp3",key="quick_audio_url")
                        st.caption("YouTube/Spotify page links are not supported. Upload audio you own or are licensed to use.")
                    st.markdown("**Audio mixer**")
                    music_volume=st.slider("Background music volume (%)",0,200,60,5,key="quick_music_volume")/100
                    if not mute_original: original_volume=st.slider("Original video volume (%)",0,200,70,5,key="quick_original_volume")/100
                    st.markdown("**Equalizer & sound enhancement**")
                    music_bass=st.slider("Background music bass boost (dB)",-12.0,12.0,0.0,0.5,key="quick_music_bass")
                    music_treble=st.slider("Background music treble (dB)",-12.0,12.0,0.0,0.5,key="quick_music_treble")
                    music_mid=st.slider("Background music presence / clarity (dB)",-12.0,12.0,0.0,0.5,key="quick_music_mid")
                    if not mute_original:
                        original_bass=st.slider("Original audio bass (dB)",-12.0,12.0,0.0,0.5,key="quick_original_bass")
                        original_treble=st.slider("Original audio treble (dB)",-12.0,12.0,0.0,0.5,key="quick_original_treble")
                    compressor=st.checkbox("Enable audio compressor (even out loud and quiet parts)",value=False,key="quick_audio_compressor")
                    normalize=st.checkbox("Normalize final audio loudness",value=False,key="quick_audio_normalize")
                    loop_music=st.checkbox("Loop short music to fill the video",True,key="quick_loop_music")
                    fade_in=st.slider("Music fade-in (seconds)",0.0,5.0,0.0,0.5,key="quick_music_fade_in")
                    fade_out=st.slider("Music fade-out (seconds)",0.0,5.0,0.5,0.5,key="quick_music_fade")
                elif not mute_original:
                    original_volume=st.slider("Original video volume (%)",0,200,100,5,key="quick_original_only_volume")/100
            st.caption("Longer audio is trimmed automatically; shorter audio can loop or end naturally. The edited video duration follows the trim and speed settings.")
            audio_ready=(all(x["file"] is not None and x["end"]>x["start"] for x in advanced_music_tracks) if advanced_audio else (not add_audio or (replacement_music is not None if audio_source=="Upload from my PC" else bool(audio_url.strip()))))
            if st.button("Render edit",disabled=end<=start or not rights_ok or not audio_ready or (dual_enable and dual_video is None)):
                try:
                    w,h={"9:16":(1080,1920),"1:1":(1080,1080),"4:5":(1080,1350),"16:9":(1920,1080)}[ratio]
                    vf=[f"setpts=PTS/{speed}"]
                    if crop_filter: vf.append(crop_filter)
                    vf.append(f"scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h}")
                    preset_filters={
                        "Original":[],
                        "Cinematic":["eq=contrast=1.12:saturation=0.88:gamma=0.98"],
                        "Warm":["colorbalance=rs=0.08:gs=0.02:bs=-0.08"],
                        "Cool":["colorbalance=rs=-0.06:gs=0.01:bs=0.09"],
                        "Vintage":["eq=contrast=0.92:saturation=0.72:gamma=1.06","colorbalance=rs=0.06:gs=0.02:bs=-0.03"],
                        "Black & White":["hue=s=0"],
                        "Vibrant":["eq=contrast=1.08:saturation=1.3"]
                    }
                    vf.extend(preset_filters[color_preset])
                    vf.append(f"eq=brightness={brightness}:contrast={contrast}:saturation={saturation}:gamma={gamma}")
                    if warmth or tint:
                        vf.append(f"colorbalance=rs={warmth*0.18+tint*0.08:.3f}:gs={-tint*0.12:.3f}:bs={-warmth*0.18+tint*0.08:.3f}")
                    if hue: vf.append(f"hue=h={hue}")
                    if sharpen>0: vf.append(f"unsharp=5:5:{sharpen:.2f}:5:5:0")
                    if denoise: vf.append("hqdn3d=1.5:1.5:3:3")
                    if vignette: vf.append("vignette=PI/5")
                    output_seconds=(end-start)/speed
                    if advanced_audio:
                        for range_index,(range_start,range_end) in enumerate(original_mute_ranges,1):
                            if range_start>=output_seconds or range_end>output_seconds:
                                raise ValueError(f"Original-audio mute range {range_index} must fit within the exported clip duration ({output_seconds:.2f}s).")
                        for track_index,track in enumerate(advanced_music_tracks,1):
                            if track["start"]>=output_seconds or track["end"]>output_seconds:
                                raise ValueError(f"Music section {track_index} must fit within the exported clip duration ({output_seconds:.2f}s).")
                            if track["fade_in"]+track["fade_out"]>track["end"]-track["start"]:
                                raise ValueError(f"Music section {track_index}: combined fade-in and fade-out cannot exceed its duration.")
                    if advanced_audio and preserve_speech:
                        st.warning("AI speech preservation is handled by the standard audio mode. In Advanced Audio Timeline, use the original-audio mute ranges to control the source sound.")
                    if video_fade_in>0: vf.append(f"fade=t=in:st=0:d={min(video_fade_in,output_seconds):.3f}")
                    if video_fade_out>0: vf.append(f"fade=t=out:st={max(0,output_seconds-video_fade_out):.3f}:d={min(video_fade_out,output_seconds):.3f}")
                    if auto_subtitles:
                        with st.spinner("Generating subtitles for the selected video section..."):
                            subtitle_segments=transcribe(client,video,work,subtitle_language)
                        subtitle_rows=[]; subtitle_index=1
                        for segment in subtitle_segments:
                            if segment["end"]<=start or segment["start"]>=end: continue
                            sub_a=max(0.0,(segment["start"]-start)/speed)
                            sub_b=min((end-start)/speed,(segment["end"]-start)/speed)
                            if sub_b<=sub_a: continue
                            subtitle_rows.extend([str(subtitle_index),f"{srtstamp(sub_a)} --> {srtstamp(max(sub_a+0.15,sub_b))}",segment["text"],""])
                            subtitle_index+=1
                        if not subtitle_rows: raise RuntimeError("No speech was detected in the selected video section, so subtitles could not be generated.")
                        subtitle_file=work/"quick_editor_subtitles.srt"
                        subtitle_file.write_text("\n".join(subtitle_rows),encoding="utf-8")
                        subtitle_path=subtitle_file.as_posix().replace(":","\\:").replace("'","\\'")
                        subtitle_alignment={"Bottom center":2,"Middle center":5,"Top center":8}[subtitle_position]
                        # ASS colours use &HAABBGGRR (alpha, blue, green, red).
                        subtitle_rgb=subtitle_color.lstrip("#")
                        subtitle_ass_color=f"&H00{subtitle_rgb[4:6]}{subtitle_rgb[2:4]}{subtitle_rgb[0:2]}"
                        subtitle_margin=70 if subtitle_position=="Bottom center" else (70 if subtitle_position=="Top center" else 0)
                        vf.append(f"subtitles='{subtitle_path}':force_style='FontName=DejaVu Sans,FontSize={subtitle_size},Bold=1,PrimaryColour={subtitle_ass_color},OutlineColour=&H00000000,Outline=2,Shadow=1,Alignment={subtitle_alignment},MarginV={subtitle_margin}'")
                    def add_textfile(text_value,filename):
                        p=work/filename; p.write_text(text_value,encoding="utf-8"); return p.as_posix()
                    def ff_color(value):
                        return "0x"+value.lstrip("#").upper()
                    def draw_style(shape):
                        if shape=="Outlined": return ":borderw=3:bordercolor=black"
                        if shape=="Solid box": return ":borderw=0:box=1:boxcolor=black@1.0:boxborderw=14"
                        if shape=="Soft translucent box": return ":borderw=0:box=1:boxcolor=black@0.55:boxborderw=14"
                        return ":borderw=0"
                    if brand.strip():
                        brand_file=add_textfile(brand.strip(),"channel_brand.txt")
                        x={"Top left":"40","Top center":"(w-text_w)/2","Top right":"w-text_w-40","Bottom left":"40","Bottom center":"(w-text_w)/2","Bottom right":"w-text_w-40"}[brand_pos]
                        y="40" if brand_pos.startswith("Top") else "h-text_h-55"
                        brand_style=draw_style(brand_shape)
                        brand_fontfile=font_choices[brand_font]
                        vf.append(f"drawtext=textfile='{brand_file}':fontfile='{brand_fontfile}':fontcolor={ff_color(brand_color)}:fontsize={brand_size}:borderw=2:bordercolor=black:x={x}:y={y}{brand_style}")
                    for oi,ov in enumerate(quick_overlays):
                        if ov["end"]<=ov["start"]: raise ValueError(f"Message {oi+1}: hide time must be after show time.")
                        if ov["start"]>=end-start: raise ValueError(f"Message {oi+1}: start time is beyond the trimmed clip length ({end-start:.1f}s).")
                        textfile=add_textfile(ov["text"],f"quick_overlay_{oi}.txt")
                        y={"Top":"h*0.12","Center":"(h-text_h)/2","Bottom":"h*0.82"}[ov["position"]]
                        text_style=draw_style(ov["shape"])
                        text_fontfile=font_choices[ov["font"]]
                        vf.append(f"drawtext=textfile='{textfile}':fontfile='{text_fontfile}':fontcolor={ff_color(ov['color'])}:fontsize={ov['size']}:borderw=2:bordercolor=black{text_style}:x=(w-text_w)/2:y={y}:enable='between(t,{ov['start']},{min(ov['end'],end-start)})'")
                    if tracking_enabled:
                        if not tracking_roi:
                            raise RuntimeError("Enable tracking only after drawing a target rectangle on the preview.")
                        from object_tracking import track_and_render
                        tracked_video=work/"object_tracked_source.mp4"
                        with st.spinner("Tracking your selected object and rendering its effect..."):
                            tracking_result=track_and_render(
                                video,tracked_video,tracking_roi,effect=tracking_effect,
                                sticker=tracking_sticker,label=tracking_label,
                                custom_sticker=tracking_custom_sticker,start=start,end=end,
                                sticker_scale=tracking_sticker_scale
                            )
                        video=tracked_video
                        start=0.0
                        end=tracking_result["duration"]
                        if tracking_result["lost_frames"]>12:
                            st.warning("The tracker lost the target for part of the clip. Review the preview carefully; a new selection may improve the result.")
                        st.caption(f"Object tracking processed {tracking_result['frames']} frames.")
                    out=work/"edited.mp4"
                    output_seconds=(end-start)/speed
                    args=["-ss",str(start),"-t",str(end-start),"-i",str(video)]
                    dual_active=bool(dual_enable and dual_video is not None)
                    second_path=None
                    if dual_active:
                        second_path=work/("second_video"+Path(dual_video.name).suffix.lower())
                        second_path.write_bytes(dual_video.getvalue())
                        if smart_subject_framing:
                            tracked_path=work/"second_video_smart_framed.mp4"
                            with st.spinner("Tracking faces and reframing the second video..."):
                                smart_reframe_video(second_path,tracked_path,(w//2 if dual_layout=="Side by Side" else w),(h if dual_layout=="Side by Side" else h//2),output_seconds)
                            second_path=tracked_path
                        args+=["-stream_loop","-1","-i",str(second_path)]
                    music_input_index=2 if dual_active else 1
                    if advanced_audio:
                        for track_index,track in enumerate(advanced_music_tracks):
                            music_path=work/(f"advanced_music_{track_index}"+Path(track["file"].name).suffix.lower())
                            music_path.write_bytes(track["file"].getvalue())
                            args+=["-i",str(music_path)]
                    elif add_audio:
                        if audio_source=="Upload from my PC":
                            music_path=work/("replacement_audio"+Path(replacement_music.name).suffix)
                            music_path.write_bytes(replacement_music.getvalue())
                        else:
                            from urllib.parse import urlparse
                            import ipaddress, socket
                            from requests.adapters import HTTPAdapter
                            from urllib3.util.retry import Retry
                            url=audio_url.strip()
                            parsed=urlparse(url)
                            if parsed.scheme!="https" or not parsed.hostname or parsed.username or parsed.password:
                                raise ValueError("Use a public HTTPS direct audio-file URL.")
                            def public_host(host):
                                for entry in socket.getaddrinfo(host,None):
                                    address=ipaddress.ip_address(entry[4][0])
                                    if not address.is_global: raise ValueError("Audio URL must point to a public internet address.")
                            public_host(parsed.hostname)
                            session=requests.Session()
                            session.trust_env=False
                            response=session.get(url,stream=True,timeout=(10,30),allow_redirects=False,headers={"User-Agent":"ClipifyAI/1.0"})
                            try:
                                if 300<=response.status_code<400: raise ValueError("Redirecting audio URLs are not supported. Paste the final direct file URL.")
                                response.raise_for_status()
                                content_type=response.headers.get("Content-Type","").split(";")[0].lower()
                                if content_type and not (content_type.startswith("audio/") or content_type=="application/octet-stream"):
                                    raise ValueError("URL does not point to a downloadable audio file.")
                                music_path=work/"replacement_audio_download"
                                downloaded=0
                                with music_path.open("wb") as target:
                                    for chunk in response.iter_content(chunk_size=1024*1024):
                                        if not chunk: continue
                                        downloaded+=len(chunk)
                                        if downloaded>50*1024*1024: raise ValueError("Online audio exceeds 50 MB.")
                                        target.write(chunk)
                                if not downloaded: raise ValueError("Audio URL returned an empty file.")
                            finally:
                                response.close()
                                session.close()
                        if loop_music: args+=["-stream_loop","-1"]
                        args+=["-i",str(music_path)]
                    args+=["-filter_complex"]
                    if dual_active:
                        region_w,region_h=(w,h//2) if dual_layout=="Top / Bottom" else (w//2,h)
                        main_filters=[vf[0]]
                        if crop_filter: main_filters.append(crop_filter)
                        main_filters += [f"scale={region_w}:{region_h}:force_original_aspect_ratio=increase,crop={region_w}:{region_h}","fps=30","setsar=1"]
                        if second_fit=="Fit full video (no cropping)":
                            second_scale=f"scale={region_w}:{region_h}:force_original_aspect_ratio=decrease,pad={region_w}:{region_h}:(ow-iw)/2:(oh-ih)/2:color=black"
                        else:
                            second_scale=f"scale={region_w}:{region_h}:force_original_aspect_ratio=increase,crop={region_w}:{region_h}"
                        second_filters=["setpts=PTS-STARTPTS",second_scale,"fps=30","setsar=1"]
                        if second_subtitles:
                            with st.spinner("Generating subtitles for the second video..."):
                                second_segments=transcribe(client,second_path,work,second_subtitle_language)
                            second_rows=[]; second_idx=1
                            for seg in second_segments:
                                if seg["end"]<=0 or seg["start"]>=output_seconds: continue
                                second_rows.extend([str(second_idx),f"{srtstamp(max(0,seg['start']))} --> {srtstamp(max(seg['start']+0.15,seg['end']))}",seg["text"],""])
                                second_idx+=1
                            if not second_rows:
                                raise RuntimeError("No speech was detected in the second video for subtitles.")
                            second_srt=work/"second_video_subtitles.srt"
                            second_srt.write_text("\n".join(second_rows),encoding="utf-8")
                            second_srt_path=second_srt.as_posix().replace(":","\\\\:").replace("'","\\\\'")
                            second_filters.append(f"subtitles='{second_srt_path}':force_style='FontName=DejaVu Sans,FontSize=16,Bold=1,Outline=2,Alignment=2,MarginV=30'")
                        for si,item in enumerate(second_overlay_items):
                            if item["end"]<=item["start"]: raise ValueError(f"Second video message {si+1}: hide time must be after show time.")
                            text_path=work/f"second_overlay_{si}.txt"
                            text_path.write_text(item["text"],encoding="utf-8")
                            second_filters.append(f"drawtext=textfile='{text_path.as_posix()}':fontcolor=0x{item['color'].lstrip('#').upper()}:fontsize={item['size']}:borderw=2:bordercolor=black:x=(w-text_w)/2:y=(h-text_h)/2:enable='between(t,{item['start']},{min(item['end'],output_seconds)})'")
                        filters=["[0:v]"+",".join(main_filters)+"[main]","[1:v]"+",".join(second_filters)+"[second]"]
                        stack="vstack" if dual_layout=="Top / Bottom" else "hstack"
                        filters.append(f"[main][second]{stack}=inputs=2[combined]")
                        global_filters=vf[3:] if crop_filter else vf[2:]
                        filters.append("[combined]"+(",".join(global_filters)+"," if global_filters else "")+"format=yuv420p[v]")
                    else:
                        filters=["[0:v]"+",".join(vf)+",format=yuv420p[v]"]
                    audio_maps=[]
                    audio_probe=subprocess.run(["ffprobe","-v","error","-select_streams","a:0","-show_entries","stream=index","-of","csv=p=0",str(video)],capture_output=True,text=True)
                    source_has_audio=audio_probe.returncode==0 and bool(audio_probe.stdout.strip())
                    speech_input_index=None
                    if preserve_speech:
                        if not source_has_audio:
                            raise RuntimeError("The main video has no audio track to separate.")
                        import importlib.util
                        if importlib.util.find_spec("demucs") is None and shutil.which("demucs") is None:
                            raise RuntimeError("AI voice preservation is not installed in this Streamlit environment. Install Demucs (pip install demucs) in the app environment, then restart. For now, turn this checkbox off or use Replace mode to remove all original audio.")
                        source_audio=work/"source_audio_for_separation.wav"
                        ff(["-ss",str(start),"-i",str(video),"-t",str(end-start),"-vn","-ac","2","-ar","44100",str(source_audio)])
                        with st.spinner("Separating speech from background music with Demucs AI..."):
                            demucs_output=work/"demucs_output"
                            demucs_cmd=[sys.executable,"-m","demucs","--two-stems","vocals","-n","htdemucs","--out",str(demucs_output),str(source_audio)]
                            demucs_run=subprocess.run(demucs_cmd,capture_output=True,text=True,timeout=900)
                            if demucs_run.returncode!=0:
                                raise RuntimeError("Demucs could not separate the audio: "+(demucs_run.stderr[-1200:] or demucs_run.stdout[-1200:]))
                            vocal_candidates=list(demucs_output.rglob("vocals.wav"))
                            if not vocal_candidates:
                                raise RuntimeError("Demucs finished but its vocals output was not found.")
                            vocals_path=work/"preserved_speech.wav"
                            shutil.copy2(vocal_candidates[0],vocals_path)
                        speech_input_index=(3 if dual_active else 2) if add_audio else (2 if dual_active else 1)
                        args+=["-i",str(vocals_path)]
                    if advanced_audio:
                        if keep_original_audio and source_has_audio and advanced_original_volume>0:
                            original_filter=f"[0:a:0]atempo={speed},volume={advanced_original_volume},atrim=duration={output_seconds:.4f},asetpts=PTS-STARTPTS"
                            if original_mute_ranges:
                                mute_expr="+".join(f"between(t,{max(0.0,x):.4f},{min(output_seconds,y):.4f})" for x,y in original_mute_ranges)
                                original_filter+=f",volume='if(gt({mute_expr},0),0,1)':eval=frame"
                            filters.append(original_filter+"[orig]")
                            audio_maps.append("[orig]")
                    elif not mute_original and not force_replace_audio and source_has_audio and original_volume>0:
                        if preserve_speech and speech_input_index is not None:
                            original_filter=f"[{speech_input_index}:a:0]atempo={speed},volume={original_volume},atrim=duration={output_seconds:.4f},asetpts=PTS-STARTPTS"
                        else:
                            original_filter=f"[0:a:0]atempo={speed},volume={original_volume},bass=g={original_bass}:f=100,treble=g={original_treble}:f=5000,atrim=duration={output_seconds:.4f},asetpts=PTS-STARTPTS"
                        if compressor: original_filter+=",acompressor=threshold=0.125:ratio=3:attack=20:release=250"
                        filters.append(original_filter+"[orig]")
                        audio_maps.append("[orig]")
                    if dual_active and not mute_second_audio and not force_replace_audio:
                        second_audio_probe=subprocess.run(["ffprobe","-v","error","-select_streams","a:0","-show_entries","stream=index","-of","csv=p=0",str(second_path)],capture_output=True,text=True)
                        if second_audio_probe.returncode==0 and second_audio_probe.stdout.strip():
                            filters.append(f"[1:a:0]volume={second_audio_volume},atrim=duration={output_seconds:.4f},asetpts=PTS-STARTPTS[secondaudio]")
                            audio_maps.append("[secondaudio]")
                    if advanced_audio:
                        for track_index,track in enumerate(advanced_music_tracks):
                            track_input_index=music_input_index+track_index
                            track_start=max(0.0,float(track["start"]))
                            track_end=min(output_seconds,float(track["end"]))
                            if track_end<=track_start: continue
                            segment_duration=track_end-track_start
                            music_filter=f"[{track_input_index}:a:0]atrim=duration={segment_duration:.4f},asetpts=PTS-STARTPTS,volume={track['volume']:.4f}"
                            if track["fade_in"]>0:
                                music_filter+=f",afade=t=in:st=0:d={min(float(track['fade_in']),segment_duration):.4f}"
                            if track["fade_out"]>0:
                                fade_start=max(0.0,segment_duration-float(track["fade_out"]))
                                music_filter+=f",afade=t=out:st={fade_start:.4f}:d={min(float(track['fade_out']),segment_duration):.4f}"
                            delay_ms=int(round(track_start*1000))
                            music_filter+=f",adelay={delay_ms}|{delay_ms},apad=whole_dur={output_seconds:.4f},atrim=duration={output_seconds:.4f}[adv_music_{track_index}]"
                            filters.append(music_filter)
                            audio_maps.append(f"[adv_music_{track_index}]")
                    elif add_audio:
                        music_filter=f"[{music_input_index}:a:0]volume={music_volume},bass=g={music_bass}:f=100,treble=g={music_treble}:f=5000,equalizer=f=2500:t=q:w=1:g={music_mid},atrim=duration={output_seconds:.4f},asetpts=PTS-STARTPTS"
                        if fade_in>0: music_filter+=f",afade=t=in:st=0:d={min(fade_in,output_seconds):.4f}"
                        if fade_out>0:
                            fade_start=max(0,output_seconds-fade_out)
                            music_filter+=f",afade=t=out:st={fade_start:.4f}:d={min(fade_out,output_seconds):.4f}"
                        if compressor: music_filter+=",acompressor=threshold=0.125:ratio=3:attack=20:release=250"
                        filters.append(music_filter+"[music]")
                        audio_maps.append("[music]")
                    if len(audio_maps)>1:
                        labels="".join(audio_maps)
                        filters.append(labels+f"amix=inputs={len(audio_maps)}:duration=longest:dropout_transition=0[a]")
                        audio_map="[a]"
                    elif audio_maps: audio_map=audio_maps[0]
                    else: audio_map=None
                    args+=[";".join(filters),"-map","[v]"]
                    if audio_map:
                        if normalize: filters.append(f"{audio_map}loudnorm=I=-16:TP=-1.5:LRA=11[finalaudio]"); audio_map="[finalaudio]"
                        args[-3]= ";".join(filters)
                        args+=[ "-map",audio_map,"-c:a","aac"]
                    else: args+=["-an"]
                    args+=["-t",f"{output_seconds:.4f}","-c:v","libx264","-preset","veryfast","-crf","23","-movflags","+faststart",str(out)]
                    ff(args)
                    data=out.read_bytes(); st.video(data); st.download_button("Download edited clip",data,file_name="clipify_edited.mp4",mime="video/mp4")
                except Exception as e: st.error(f"Edit failed: {e}")
with tab_smartcut:
    st.subheader("✂️ AI Smart Cut — Silence & Pause Remover")
    st.caption("Find long silent gaps in your video, review the suggested cuts, and export a tighter version.")
    smart_video=st.file_uploader("Upload a video",type=["mp4","mov","mkv","webm","avi","m4v"],key="smartcut_video")
    if smart_video:
        st.video(smart_video)
        threshold=st.slider("Silence sensitivity (dB)",-60,-20,-35,1,key="smartcut_threshold")
        min_silence=st.slider("Only detect silence longer than (seconds)",0.3,3.0,0.8,0.1,key="smartcut_min_silence")
        keep_pad=st.slider("Keep a little silence around each cut (seconds)",0.0,0.5,0.12,0.02,key="smartcut_padding")
        if st.button("Detect silent sections",type="primary",key="smartcut_detect"):
            try:
                with tempfile.TemporaryDirectory() as td:
                    work=Path(td); source=work/Path(smart_video.name).name; source.write_bytes(smart_video.getvalue())
                    total=dur(source)
                    if total>1800: raise RuntimeError("For the free cloud editor, use videos up to 30 minutes.")
                    silences=detect_silence(source,threshold,min_silence)
                    kept=[]; cursor=0.0
                    for sa,sb in silences:
                        ka=max(0.0,sa-keep_pad); kb=min(total,sb+keep_pad)
                        if ka>cursor+0.08: kept.append((cursor,ka))
                        cursor=max(cursor,kb)
                    if total>cursor+0.08: kept.append((cursor,total))
                    removed=sum(max(0,min(total,b)-max(0,a)) for a,b in silences)
                    st.session_state["smartcut_result"]={"name":smart_video.name,"bytes":smart_video.getvalue(),"kept":kept,"silences":silences,"duration":total,"removed":removed,"threshold":threshold,"min_silence":min_silence,"padding":keep_pad}
            except Exception as exc: st.error(f"Silence detection failed: {exc}")
        result=st.session_state.get("smartcut_result")
        if result and result.get("name")==smart_video.name:
            st.write(f"Detected **{len(result['silences'])}** silent section(s). Estimated silence duration: **{sum(b-a for a,b in result['silences']):.1f}s**.")
            if result["silences"]:
                with st.expander("Review detected silent sections"):
                    for i,(sa,sb) in enumerate(result["silences"],1): st.write(f"{i}. {sa:.2f}s – {sb:.2f}s ({sb-sa:.2f}s)")
            st.write(f"Kept sections: **{len(result['kept'])}** · Estimated removed duration: **{result['removed']:.1f}s**")
            if not result["kept"]:
                st.warning("No usable video sections remain. Try a less sensitive threshold or shorter minimum silence.")
            elif st.button("Create video with silent gaps removed",type="primary",key="smartcut_render"):
                try:
                    with tempfile.TemporaryDirectory() as td:
                        work=Path(td); source=work/Path(result["name"]).name; source.write_bytes(result["bytes"])
                        parts=[]
                        progress=st.progress(0.0,text="Cutting video...")
                        for i,(sa,sb) in enumerate(result["kept"],1):
                            part=work/f"part_{i:03d}.mp4"
                            ff(["-ss",f"{sa:.4f}","-i",str(source),"-t",f"{sb-sa:.4f}","-map","0:v:0","-map","0:a?","-c:v","libx264","-preset","veryfast","-crf","23","-c:a","aac","-b:a","160k","-avoid_negative_ts","make_zero",str(part)])
                            parts.append(part); progress.progress(i/len(result["kept"]),text=f"Rendering section {i} of {len(result['kept'])}...")
                        concat=work/"concat.txt"
                        concat.write_text("\n".join("file '"+p.as_posix()+"'" for p in parts),encoding="utf-8")
                        output=work/"smart_cut.mp4"
                        ff(["-f","concat","-safe","0","-i",str(concat),"-c","copy","-movflags","+faststart",str(output)])
                        data=output.read_bytes()
                        st.success(f"Smart Cut complete. Original: {result['duration']:.1f}s · Export: {dur(output):.1f}s")
                        st.video(data)
                        st.download_button("Download Smart Cut video",data,file_name="clipify_smart_cut.mp4",mime="video/mp4",key="smartcut_download")
                except Exception as exc: st.error(f"Smart Cut rendering failed: {exc}")
    else:
        st.session_state.pop("smartcut_result",None)

with tab_transcript:
    st.subheader("🎙️ Add Transcript — AI Voiceover Studio")
    st.caption("Turn your written script into a multi-speaker voiceover, then sync it to your video.")
    voice_video=st.file_uploader("Upload video for voiceover",type=["mp4","mov","mkv","webm","avi","m4v"],key="voiceover_video")
    if voice_video:
        st.video(voice_video)
        voice_duration=None
        live_speaking=st.checkbox("🎤 Live speaking: record my voice in Urdu and convert it into English narration",value=False,key="voiceover_live_speaking")
        if live_speaking:
            st.write("Record a short Urdu explanation using your microphone. Clipify transcribes it, translates it into English, and prepares it for the selected AI voice. Your original recording is not used as the final narrator.")
            live_recording=st.audio_input("Record your Urdu explanation",key="voiceover_urdu_recording")
            if live_recording and st.button("Transcribe Urdu → translate to English",type="primary",key="voiceover_translate_urdu"):
                try:
                    with st.spinner("Recognising Urdu speech and translating it into natural English..."):
                        raw=client.audio.transcriptions.create(file=(live_recording.name or "urdu_recording.wav",live_recording.getvalue()),model="whisper-large-v3-turbo",language="ur",response_format="text",temperature=0)
                        urdu_text=str(raw).strip()
                        if not urdu_text: raise RuntimeError("No clear speech was recognised. Please record again.")
                        translation=client.chat.completions.create(model="openai/gpt-oss-20b",messages=[{"role":"system","content":"Translate the user's Urdu speech into natural, fluent English suitable for a spoken video voiceover. Preserve all facts, names, numbers, meaning and tone. Do not add information. Return only the English translation."},{"role":"user","content":urdu_text}],temperature=0,max_tokens=1800)
                        english_text=(translation.choices[0].message.content or "").strip()
                        if not english_text: raise RuntimeError("Translation returned empty text.")
                        st.session_state["voiceover_live_urdu_text"]=urdu_text
                        st.session_state["voiceover_live_english_text"]=english_text
                        # Set the keyed widget state before it is created on this rerun.
                        st.session_state["voiceover_live_english_edit"]=english_text
                    st.success("Urdu speech transcribed and translated. Review the English script below.")
                except Exception as exc: st.error(f"Speech translation failed: {exc}")
            if st.session_state.get("voiceover_live_urdu_text"):
                with st.expander("View recognised Urdu transcript"):
                    st.write(st.session_state["voiceover_live_urdu_text"])
            if "voiceover_live_english_edit" not in st.session_state:
                st.session_state["voiceover_live_english_edit"]=st.session_state.get("voiceover_live_english_text","")
            voice_script=st.text_area("English narration script (you can edit it)",height=220,key="voiceover_live_english_edit",placeholder="Your translated English script will appear here.")
            voice_language_default="English"
            st.caption("Live Urdu mode uses an English AI narrator. Review the translation before generating the video.")
        else:
            voice_script=st.text_area("Paste your script / dialogue",height=220,placeholder="1: Welcome back to the channel!\n2: Today we are exploring something amazing.\n1: Let's get started.",key="voiceover_script")
            voice_language_default=None
        st.caption("Put each spoken line on a new line. Start each line with 1:, 2:, 3: or 4: to choose its speaker. Lines without a number use Speaker 1.")
        speaker_count=st.selectbox("Number of speakers", [1,2,3,4],index=1,key="voiceover_speaker_count")
        voice_catalog={
            "English":[("Aria — Female (US)","en-US-AriaNeural"),("Jenny — Female (US)","en-US-JennyNeural"),("Guy — Male (US)","en-US-GuyNeural"),("Davis — Male (US)","en-US-DavisNeural")],
            "Urdu":[("Uzma — Female (Pakistan)","ur-PK-UzmaNeural"),("Asad — Male (Pakistan)","ur-PK-AsadNeural")],
            "Hindi":[("Swara — Female (India)","hi-IN-SwaraNeural"),("Madhur — Male (India)","hi-IN-MadhurNeural")],
            "Arabic":[("Zariyah — Female","ar-SA-ZariyahNeural"),("Hamed — Male","ar-SA-HamedNeural")],
            "Spanish":[("Elvira — Female (Spain)","es-ES-ElviraNeural"),("Alvaro — Male (Spain)","es-ES-AlvaroNeural")]
        }
        voice_language=st.selectbox("Voice language",list(voice_catalog),index=list(voice_catalog).index(voice_language_default) if voice_language_default else 0,key="voiceover_language")
        voice_map={}
        for si in range(1,int(speaker_count)+1):
            options=voice_catalog[voice_language]
            default_index=(si-1)%len(options)
            selected_voice=st.selectbox(f"Speaker {si} voice",options, index=default_index,format_func=lambda x:x[0],key=f"voiceover_voice_{si}")
            voice_map[si]=selected_voice[1]
        rate=st.select_slider("Speaking speed",options=["-15%","-10%","+0%","+5%","+10%","+15%"],value="+0%",key="voiceover_rate")
        pitch=st.select_slider("Voice pitch",options=["-10Hz","-5Hz","+0Hz","+5Hz","+10Hz"],value="+0Hz",key="voiceover_pitch")
        trim_mode=st.radio("Voiceover timing",["Fit video length (trim if narration is longer)","Keep full narration (extend video with a freeze frame)"],key="voiceover_fit_mode")
        mute_source=st.checkbox("Mute original video audio",value=True,key="voiceover_mute_original")
        if not mute_source:
            source_volume=st.slider("Original audio volume (%)",0,100,20,key="voiceover_source_volume")/100
        else:
            source_volume=0.0
        burn_script_subs=st.checkbox("Also show this script as subtitles",value=False,key="voiceover_burn_subtitles")
        subtitle_color=st.color_picker("Subtitle text colour","#FFFFFF",key="voiceover_subtitle_color")
        subtitle_size=st.slider("Subtitle font size",16,48,26,key="voiceover_subtitle_size")
        subtitle_background=st.selectbox("Subtitle background",["Black translucent box","Outline only","No background"],key="voiceover_subtitle_background")
        st.info("This uses the online Edge text-to-speech service through the edge-tts Python package. It needs an internet connection and may be rate-limited; it is not a guaranteed uptime or commercial voice API.")
        add_anime_avatar=st.checkbox("🎭 Enable speaking avatar",value=False,key="voiceover_add_anime_avatar")
        avatar_segments=[]
        if add_anime_avatar:
            st.caption("Choose a portrait avatar. It stays as a still image on screen while the generated voice speaks (no mouth animation).")
            avatar_style=st.radio("Avatar Style",["Anime","Person"],horizontal=True,key="voiceover_avatar_style")
            avatar_gender=st.radio("Gender",["Male","Female"],horizontal=True,key="voiceover_anime_gender")
            avatar_sheet=load_avatar_sheet()
            avatar_choices=[("anime_male","Anime male",(0,0,96,96)),("anime_female","Anime female",(96,0,192,96)),("person_male","Person male",(0,96,96,192)),("person_female","Person female",(96,96,192,192))]
            st.markdown("**Choose Avatar**")
            avatar_cols=st.columns(4)
            current_avatar=f"{avatar_style.lower()}_{avatar_gender.lower()}"
            for ci,(aid,label,crop) in enumerate(avatar_choices):
                with avatar_cols[ci]:
                    st.image(avatar_sheet.crop(crop),width="stretch")
                    st.caption(label)
                    if current_avatar==aid: st.caption("✓ Selected")
            avatar_size_pct=st.slider("Size",10,30,20,1,key="voiceover_avatar_size_pct",help="Percentage of video width.")
            st.markdown("**Position (on screen)**")
            avatar_position=st.radio("Avatar corner",["Top left","Top right","Bottom left","Bottom right"],index=3,horizontal=True,key="voiceover_avatar_position",label_visibility="collapsed")
            if "voiceover_avatar_segment_count" not in st.session_state: st.session_state["voiceover_avatar_segment_count"]=1
            if st.button("＋ Add Segment",key="voiceover_avatar_add_segment"):
                st.session_state["voiceover_avatar_segment_count"]=min(5,int(st.session_state["voiceover_avatar_segment_count"])+1)
            avatar_count=st.number_input("Timeline segments",min_value=1,max_value=5,value=1,step=1,key="voiceover_avatar_segment_count")
            for ai in range(int(avatar_count)):
                with st.expander(f"Avatar segment {ai+1}",expanded=(ai==0)):
                    ac1,ac2=st.columns(2)
                    avatar_start=ac1.number_input("Show from (seconds)",min_value=0.0,value=0.0 if ai==0 else float(ai*5),step=0.5,key=f"voiceover_avatar_start_{ai}")
                    avatar_end=ac2.number_input("Hide at (seconds)",min_value=0.5,value=float((ai+1)*10),step=0.5,key=f"voiceover_avatar_end_{ai}")
                    avatar_corner=st.selectbox("Screen corner",["Top left","Top right","Bottom left","Bottom right"],index=["Top left","Top right","Bottom left","Bottom right"].index(avatar_position),key=f"voiceover_avatar_corner_{ai}")
                    avatar_segments.append({"start":float(avatar_start),"end":float(avatar_end),"corner":avatar_corner})
        if st.button("Generate voiceover and sync to video",type="primary",disabled=not voice_script.strip(),key="voiceover_generate"):
            try:
                lines=[]
                for raw_line in voice_script.splitlines():
                    raw_line=raw_line.strip()
                    if not raw_line: continue
                    match=re.match(r"^([1-4])\s*[:：-]\s*(.+)$",raw_line)
                    if match:
                        speaker=int(match.group(1)); spoken=match.group(2).strip()
                    else:
                        speaker=1; spoken=raw_line
                    if speaker>int(speaker_count):
                        raise ValueError(f"Script uses Speaker {speaker}, but you selected only {speaker_count} speaker(s).")
                    if spoken: lines.append((speaker,spoken))
                if not lines: raise ValueError("Enter at least one spoken line.")
                if len(lines)>80: raise ValueError("For this free cloud editor, keep the script to 80 lines or fewer.")
                with tempfile.TemporaryDirectory() as td:
                    work=Path(td); video=work/Path(voice_video.name).name; video.write_bytes(voice_video.getvalue())
                    voice_duration=dur(video)
                    audio_parts=[]; subtitle_rows=[]; cursor=0.0
                    progress=st.progress(0.0,text="Preparing voiceover...")
                    for line_index,(speaker,spoken) in enumerate(lines,1):
                        part=work/f"voice_{line_index:03d}.mp3"
                        edge_tts.Communicate(spoken,voice_map[speaker],rate=rate,pitch=pitch).save_sync(str(part))
                        if not part.exists() or part.stat().st_size==0: raise RuntimeError(f"Voice generation failed on line {line_index}.")
                        part_duration=dur(part)
                        audio_parts.append(part)
                        subtitle_rows.extend([str(line_index),f"{srtstamp(cursor)} --> {srtstamp(cursor+part_duration)}",spoken,""])
                        cursor+=part_duration
                        progress.progress(line_index/len(lines),text=f"Generating line {line_index} of {len(lines)}...")
                    progress.empty()
                    if trim_mode.startswith("Fit video"):
                        final_duration=voice_duration
                        if cursor>final_duration:
                            st.warning(f"The narration is {cursor:.1f}s but the video is {final_duration:.1f}s. The voiceover will be trimmed at the video end. Shorten the script if the ending gets cut off.")
                    else:
                        final_duration=max(voice_duration,cursor)
                    concat_file=work/"voice_concat.txt"
                    concat_file.write_text("\n".join("file '"+p.as_posix()+"'" for p in audio_parts),encoding="utf-8")
                    narration=work/"narration.mp3"
                    ff(["-f","concat","-safe","0","-i",str(concat_file),"-c:a","libmp3lame","-q:a","3",str(narration)])
                    final_video=work/"voiceover_video.mp4"
                    video_args=["-i",str(video),"-i",str(narration)]
                    video_filters=[]
                    if final_duration>voice_duration:
                        video_filters.append(f"tpad=stop_mode=clone:stop_duration={final_duration-voice_duration:.3f}")
                    video_args += ["-t",f"{final_duration:.3f}"]
                    if video_filters: video_args += ["-vf",",".join(video_filters)]
                    source_probe=subprocess.run(["ffprobe","-v","error","-select_streams","a:0","-show_entries","stream=index","-of","csv=p=0",str(video)],capture_output=True,text=True)
                    has_source_audio=source_probe.returncode==0 and bool(source_probe.stdout.strip())
                    if source_volume>0 and has_source_audio:
                        complex_filter=f"[0:a:0]volume={source_volume}[original];[1:a:0]atrim=duration={final_duration:.3f},apad,volume=1[narration];[original][narration]amix=inputs=2:duration=longest:dropout_transition=0[a]"
                        audio_map=["-filter_complex",complex_filter,"-map","0:v:0","-map","[a]"]
                    else:
                        audio_map=["-map","0:v:0","-map","1:a:0"]
                    ff(video_args+audio_map+["-c:v","libx264","-preset","veryfast","-crf","23","-c:a","aac","-b:a","160k","-movflags","+faststart",str(final_video)])
                    if burn_script_subs:
                        srt=work/"voiceover_script.srt"
                        srt.write_text("\n".join(subtitle_rows),encoding="utf-8")
                        sub_path=srt.as_posix().replace(":","\\\\:")
                        ass_color="&H00"+subtitle_color.lstrip("#")[4:6]+subtitle_color.lstrip("#")[2:4]+subtitle_color.lstrip("#")[0:2]
                        box_style="BackColour=&H99000000,BorderStyle=3,Outline=0" if subtitle_background=="Black translucent box" else ("BackColour=&H00000000,BorderStyle=1,Outline=2" if subtitle_background=="Outline only" else "BackColour=&H00000000,BorderStyle=1,Outline=0")
                        style=f"FontName=DejaVu Sans,FontSize={subtitle_size},Bold=1,PrimaryColour={ass_color},{box_style},Alignment=2,MarginV=90"
                        subtitled=work/"voiceover_subtitled.mp4"
                        ff(["-i",str(final_video),"-vf",f"subtitles='{sub_path}':force_style='{style}'","-c:v","libx264","-preset","veryfast","-crf","23","-c:a","copy",str(subtitled)])
                        final_video=subtitled
                    if add_anime_avatar:
                        total_for_avatar=dur(final_video)
                        for ai,seg in enumerate(avatar_segments,1):
                            if seg["end"]<=seg["start"]: raise RuntimeError(f"Avatar segment {ai}: end time must be after start time.")
                            if seg["start"]>=total_for_avatar: raise RuntimeError(f"Avatar segment {ai}: start time is beyond the final video duration ({total_for_avatar:.1f}s).")
                            seg["end"]=min(seg["end"],total_for_avatar)
                        if total_for_avatar>300: raise RuntimeError("Anime avatar rendering is limited to 5 minutes per export on free CPU hosting. Disable the avatar or shorten the video.")
                        avatar_id=f"{avatar_style.lower()}_{avatar_gender.lower()}"
                        # Keep the selected portrait completely static: the previous
                        # audio-reactive mouth overlay was inaccurate on different faces.
                        from PIL import Image
                        avatar_boxes={"anime_male":(0,0,96,96),"anime_female":(96,0,192,96),"person_male":(0,96,96,192),"person_female":(96,96,192,192)}
                        avatar_portrait=load_avatar_sheet().crop(avatar_boxes[avatar_id]).resize((512,512),Image.Resampling.LANCZOS)
                        avatar_image=work/"selected_avatar.png"
                        avatar_portrait.save(avatar_image,optimize=True)
                        avatar_video=work/"anime_avatar_composite.mp4"
                        n=len(avatar_segments)
                        filters=[]
                        probe=subprocess.run(["ffprobe","-v","error","-select_streams","v:0","-show_entries","stream=width","-of","csv=p=0",str(final_video)],capture_output=True,text=True)
                        video_width=int(probe.stdout.strip()) if probe.returncode==0 and probe.stdout.strip().isdigit() else 720
                        avatar_width=max(96,int(video_width*avatar_size_pct/100))
                        corner_margin=max(12,int(video_width*.02))
                        filters.append(f"[1:v]scale={avatar_width}:-1[avatar_scaled]")
                        if n>1:
                            filters.append(f"[avatar_scaled]split={n}"+ "".join(f"[av{i}]" for i in range(n)))
                        for ai,seg in enumerate(avatar_segments):
                            src=f"[av{ai}]" if n>1 else "[avatar_scaled]"
                            dst=f"[v{ai}]"
                            x={"Bottom right":f"W-w-{corner_margin}","Bottom left":str(corner_margin),"Top right":f"W-w-{corner_margin}","Top left":str(corner_margin)}[seg["corner"]]
                            y={"Bottom right":f"H-h-{corner_margin}","Bottom left":f"H-h-{corner_margin}","Top right":str(corner_margin),"Top left":str(corner_margin)}[seg["corner"]]
                            main_stream="[0:v]" if ai==0 else f"[v{ai-1}]"
                            filters.append(f"{main_stream}{src}overlay=x={x}:y={y}:eof_action=pass:enable='between(t,{seg['start']:.3f},{seg['end']:.3f})'{dst}")
                        filters.append(f"[v{n-1}]null[outv]")
                        fc=";".join(filters)
                        ff(["-i",str(final_video),"-loop","1","-i",str(avatar_image),"-filter_complex",fc,"-map","[outv]","-map","0:a?","-c:v","libx264","-preset","veryfast","-crf","23","-c:a","copy","-movflags","+faststart","-shortest",str(avatar_video)])
                        final_video=avatar_video
                    final_bytes=final_video.read_bytes()
                    st.success(f"Voiceover created. Script narration: {cursor:.1f}s · Final video: {final_duration:.1f}s · Speakers: {speaker_count}")
                    st.audio(narration.read_bytes(),format="audio/mp3")
                    st.video(final_bytes)
                    st.download_button("Download video with voiceover",final_bytes,file_name="clipify_voiceover.mp4",mime="video/mp4",key="download_voiceover_video")
                    st.download_button("Download narration audio",narration.read_bytes(),file_name="clipify_narration.mp3",mime="audio/mpeg",key="download_voiceover_audio")
            except Exception as exc:
                st.error(f"Voiceover generation failed: {exc}")
with tab_enhancer:
    st.subheader("✨ Video Enhancer")
    st.caption("Improve the look and playback format of your footage using free FFmpeg filters. This is conventional video processing, not AI super-resolution.")
    enhance_upload=st.file_uploader("Upload a video to enhance",type=["mp4","mov","mkv","webm","avi","m4v"],key="enhancer_video")
    if enhance_upload:
        st.video(enhance_upload)
        with st.expander("Enhancement settings",expanded=True):
            enhance_preset=st.selectbox("Enhancement preset",["Natural","Clean & Sharp","Cinematic","Low-light gentle","Vibrant","Custom"],key="enhancer_preset")
            resolution=st.selectbox("Output resolution",["Keep original","720p","1080p","1440p"],key="enhancer_resolution")
            fps_choice=st.selectbox("Frame rate",["Keep original","24 FPS","30 FPS","60 FPS"],key="enhancer_fps")
            col_a,col_b=st.columns(2)
            with col_a:
                denoise_video=st.checkbox("Reduce visual noise / grain",value=False,key="enhancer_denoise")
                sharpen_video=st.slider("Sharpening",0.0,2.0,0.5,0.1,key="enhancer_sharpen")
                brightness_video=st.slider("Brightness",-.25,.25,0.0,.01,key="enhancer_brightness")
            with col_b:
                contrast_video=st.slider("Contrast",.7,1.5,1.0,.05,key="enhancer_contrast")
                saturation_video=st.slider("Saturation",.0,1.8,1.0,.05,key="enhancer_saturation")
                stabilize_video=st.checkbox("Reduce camera shake (deshake)",value=False,key="enhancer_stabilize")
            st.caption("Upscaling changes output dimensions but cannot recreate detail that was never present. 60 FPS conversion may increase processing time.")
        if st.button("Enhance video",type="primary",key="enhancer_render"):
            try:
                with tempfile.TemporaryDirectory() as td:
                    work=Path(td); source=work/Path(enhance_upload.name).name; source.write_bytes(enhance_upload.getvalue())
                    source_duration=dur(source)
                    if source_duration>900: raise RuntimeError("For the free cloud editor, use videos up to 15 minutes.")
                    probe=subprocess.run(["ffprobe","-v","error","-select_streams","v:0","-show_entries","stream=width,height","-of","csv=s=x:p=0",str(source)],capture_output=True,text=True)
                    dims=probe.stdout.strip().split("x") if probe.returncode==0 else []
                    if len(dims)!=2: raise RuntimeError("Could not read the video's dimensions.")
                    src_w,src_h=map(int,dims)
                    filters=[]
                    if resolution!="Keep original":
                        target_h={"720p":720,"1080p":1080,"1440p":1440}[resolution]
                        target_w=max(2,int(round(src_w*target_h/src_h/2)*2))
                        filters.append(f"scale={target_w}:{target_h}:flags=lanczos")
                    if enhance_preset=="Natural":
                        filters += ["hqdn3d=1.2:1.2:3:3"] if denoise_video else []
                        filters.append(f"eq=brightness={brightness_video}:contrast={contrast_video}:saturation={saturation_video}")
                    elif enhance_preset=="Clean & Sharp":
                        filters += ["hqdn3d=1.5:1.5:4:4",f"eq=brightness={brightness_video}:contrast={max(contrast_video,1.04)}:saturation={saturation_video}","unsharp=5:5:0.8:3:3:0"]
                    elif enhance_preset=="Cinematic":
                        filters += ["eq=contrast=1.12:saturation=0.9:gamma=0.98","colorbalance=rs=0.04:bs=-0.04"]
                    elif enhance_preset=="Low-light gentle":
                        filters += ["hqdn3d=2:1.5:4:3",f"eq=brightness={max(brightness_video,0.06)}:contrast={min(contrast_video,1.08)}:gamma=1.08:saturation={saturation_video}"]
                    elif enhance_preset=="Vibrant":
                        filters += [f"eq=brightness={brightness_video}:contrast={max(contrast_video,1.08)}:saturation={max(saturation_video,1.2)}"]
                    else:
                        if denoise_video: filters.append("hqdn3d=1.5:1.5:4:4")
                        filters.append(f"eq=brightness={brightness_video}:contrast={contrast_video}:saturation={saturation_video}")
                    if enhance_preset=="Custom" and sharpen_video>0:
                        filters.append(f"unsharp=5:5:{sharpen_video:.2f}:5:5:0")
                    elif enhance_preset not in ("Clean & Sharp",) and sharpen_video>0:
                        filters.append(f"unsharp=5:5:{sharpen_video:.2f}:5:5:0")
                    if denoise_video and enhance_preset in ("Natural","Custom") and "hqdn3d=1.2:1.2:3:3" not in filters:
                        filters.append("hqdn3d=1.5:1.5:4:4")
                    if stabilize_video: filters.append("deshake")
                    if fps_choice!="Keep original": filters.append(f"fps={int(fps_choice.split()[0])}")
                    output=work/"clipify_enhanced.mp4"
                    args=["-i",str(source)]
                    if filters: args += ["-vf",",".join(filters)]
                    args += ["-map","0:v:0","-map","0:a?","-c:v","libx264","-preset","veryfast","-crf","21","-c:a","aac","-b:a","160k","-movflags","+faststart",str(output)]
                    with st.spinner("Enhancing video. Longer or higher-resolution videos take more time..."):
                        ff(args)
                    enhanced_bytes=output.read_bytes()
                    st.success(f"Enhancement complete · {source_duration:.1f} seconds · {resolution} · {fps_choice}")
                    st.video(enhanced_bytes)
                    st.download_button("Download enhanced video",enhanced_bytes,file_name="clipify_enhanced.mp4",mime="video/mp4",key="enhancer_download")
            except Exception as exc:
                st.error(f"Video enhancement failed: {exc}")
    else:
        st.info("Upload a video to choose enhancement settings and render an improved copy. Your original file is not modified.")

with tab_background:
    st.subheader("🪄 AI Background Studio")
    st.caption("Replace a green or blue screen with a custom background. This first version uses FFmpeg chroma keying; it does not automatically segment people from ordinary backgrounds.")
    fg=st.file_uploader("Upload foreground video (green/blue screen)",type=["mp4","mov","mkv","webm","avi","m4v"],key="bg_foreground")
    if fg:
        st.video(fg)
        bg_mode=st.radio("Replacement background",["Solid colour","Upload an image","Upload a background video"],horizontal=True,key="bg_mode")
        bg_image=None; bg_video=None
        if bg_mode=="Solid colour":
            bg_color=st.color_picker("Background colour","#243B55",key="bg_solid_color")
        elif bg_mode=="Upload an image":
            bg_image=st.file_uploader("Choose background image",type=["png","jpg","jpeg","webp"],key="bg_image")
            if bg_image: st.image(bg_image,caption="Replacement background")
        else:
            bg_video=st.file_uploader("Choose background video",type=["mp4","mov","mkv","webm"],key="bg_video")
            if bg_video: st.video(bg_video)
        key_color=st.selectbox("Screen colour to remove",["Green","Blue","Custom"],key="bg_key_color")
        custom_key=st.color_picker("Custom key colour","#00FF00",key="bg_custom_key") if key_color=="Custom" else ("#00FF00" if key_color=="Green" else "#0000FF")
        similarity=st.slider("Key sensitivity",0.05,0.50,0.22,0.01,key="bg_similarity")
        blend=st.slider("Edge softness",0.0,0.30,0.08,0.01,key="bg_blend")
        if st.button("Replace video background",type="primary",key="bg_render",disabled=(bg_mode=="Upload an image" and bg_image is None) or (bg_mode=="Upload a background video" and bg_video is None)):
            try:
                with tempfile.TemporaryDirectory() as td:
                    work=Path(td); foreground=work/Path(fg.name).name; foreground.write_bytes(fg.getvalue())
                    duration=dur(foreground)
                    if duration>300: raise RuntimeError("For free Cloud processing, use foreground videos up to 5 minutes.")
                    probe=subprocess.run(["ffprobe","-v","error","-select_streams","v:0","-show_entries","stream=width,height","-of","csv=s=x:p=0",str(foreground)],capture_output=True,text=True)
                    dims=probe.stdout.strip().split("x") if probe.returncode==0 else []
                    if len(dims)!=2: raise RuntimeError("Could not read foreground video dimensions.")
                    width,height=map(int,dims)
                    key_hex=custom_key.lstrip("#")
                    if len(key_hex)!=6: raise RuntimeError("Choose a valid key colour.")
                    key_ff="0x"+key_hex.upper()
                    args=["-i",str(foreground)]
                    if bg_mode=="Solid colour":
                        args += ["-f","lavfi","-i",f"color=c={bg_color}:s={width}x{height}:r=30:d={duration:.3f}"]
                    elif bg_mode=="Upload an image":
                        bg_path=work/Path(bg_image.name).name; bg_path.write_bytes(bg_image.getvalue())
                        args += ["-loop","1","-i",str(bg_path)]
                    else:
                        bg_path=work/Path(bg_video.name).name; bg_path.write_bytes(bg_video.getvalue())
                        args += ["-stream_loop","-1","-i",str(bg_path)]
                    graph=f"[1:v]scale={width}:{height}:force_original_aspect_ratio=increase,crop={width}:{height},setsar=1[bg];[0:v]chromakey={key_ff}:{similarity:.3f}:{blend:.3f},format=rgba[fg];[bg][fg]overlay=shortest=1:format=auto,format=yuv420p[outv]"
                    output=work/"background_replaced.mp4"
                    with st.spinner("Removing the selected screen colour and composing the new background..."):
                        ff(args+["-filter_complex",graph,"-map","[outv]","-map","0:a?","-t",f"{duration:.3f}","-c:v","libx264","-preset","veryfast","-crf","22","-c:a","aac","-b:a","160k","-movflags","+faststart",str(output)])
                    data=output.read_bytes()
                    st.success("Background replacement complete.")
                    st.video(data)
                    st.download_button("Download video with new background",data,file_name="clipify_background_studio.mp4",mime="video/mp4",key="bg_download")
            except Exception as exc:
                st.error(f"Background replacement failed: {exc}")
    else:
        st.info("Upload a green-screen or blue-screen video to get started. For best results, use even lighting and keep the subject separate from the background.")

with tab_trailer:
    st.subheader("🎞️ AI Trailer Studio")
    st.caption("Turn a long video into a short, AI-curated teaser montage. Uses transcript-based moment selection and FFmpeg rendering.")
    trailer_source=st.file_uploader("Upload your long video",type=["mp4","mov","mkv","webm","avi","m4v"],key="trailer_source")
    if trailer_source:
        st.video(trailer_source)
        tcol1,tcol2,tcol3=st.columns(3)
        with tcol1: trailer_length=st.select_slider("Trailer length",options=[15,20,30,40,45],value=30,key="trailer_length")
        with tcol2: trailer_ratio=st.selectbox("Trailer format",["9:16","16:9","1:1"],index=0,key="trailer_ratio")
        with tcol3: trailer_language=st.selectbox("Transcript language",["Auto detect","English","Urdu","Hindi","Arabic","Spanish","French"],key="trailer_language")
        trailer_style=st.selectbox("Trailer vibe",["Hype & energetic","Professional & informative","Curiosity & mystery","Motivational"],key="trailer_style")
        trailer_cta=st.text_input("Closing call-to-action","Follow for more",key="trailer_cta")
        trailer_music=st.file_uploader("Optional background music (you must have rights to use it)",type=["mp3","wav","m4a","aac"],key="trailer_music")
        st.info("The AI reviews the transcript as a human editor would: it considers context, story flow, useful insights, memorable answers and natural sentence boundaries. It selects different-length moments instead of fixed 10-second chunks. This version analyses spoken content, not every visual detail.")
        if st.button("✨ Create my AI trailer",type="primary",key="make_trailer"):
            try:
                with tempfile.TemporaryDirectory() as td:
                    work=Path(td); src=work/Path(trailer_source.name).name; src.write_bytes(trailer_source.getvalue())
                    total=dur(src)
                    if total<15: raise RuntimeError("Please upload a video at least 15 seconds long.")
                    if total>600: raise RuntimeError("For free cloud processing, keep trailer source videos under 10 minutes.")
                    with st.spinner("🎧 Transcribing your video and finding the strongest moments..."):
                        segs=transcribe(client,src,work,trailer_language)
                    if not segs: raise RuntimeError("No speech was detected. Try a video with clear spoken audio.")
                    # Multi-pass editor: review all transcript sections before selecting the final story.
                    wanted=3 if trailer_length<=30 else 4
                    with st.spinner("🧠 Human editor is reviewing every section and comparing the strongest moments..."):
                        review=human_editor_review(client,segs,total,trailer_length,wanted)
                    # Detect song/lyric transcripts before selecting spoken-content highlights.
                    # Repeated chorus/verse lines are not valid podcast moments.
                    content_type=str(review.get("content_type","")).lower()
                    music_mode=(content_type in {"song_or_music","music","song","lyrics"} or looks_like_lyrics(segs))
                    chosen=[]
                    if music_mode:
                        music_picks=music_energy_moments(src,total,trailer_length,wanted)
                        for idx,item in enumerate(music_picks,1):
                            chosen.append({"start":round(item["start"],2),"end":round(item["end"],2),
                                "ai_score":max(1,min(100,int(45+min(55,item["energy_score"]/500)))),
                                "category":"Music highlight","title":f"Music section {idx}",
                                "reason":"Selected from the strongest audio-energy section; repeated lyrics are not treated as spoken highlights.",
                                "weakness":"","sequence_order":idx,"narrative_role":"music highlight","text":""})
                        review["overall_summary"]="This appears to be a song or music-led video. The trailer uses distinct high-energy sections rather than analysing repeated lyrics as dialogue."
                        review["main_topics"]=["Music","Audio energy"]
                        review["audience"]="Music listeners"
                    for item in ([] if music_mode else (review.get("moments",[]) or [])):
                        try:
                            start=max(0.0,float(item.get("start",0)))
                            end=min(total,float(item.get("end",0)))
                            if end-start<4 or end-start>40: continue
                            relevant=[s for s in segs if s["end"]>start and s["start"]<end]
                            if not relevant: continue
                            # Snap to real speech boundaries so edits do not cut words in half.
                            start=max(0.0,float(relevant[0]["start"]))
                            end=min(total,float(relevant[-1]["end"]))
                            if end-start<4: continue
                            chosen.append({"start":round(start,2),"end":round(end,2),
                                "ai_score":max(1,min(100,int(item.get("importance",50)))),
                                "category":str(item.get("type","Key moment")),
                                "title":str(item.get("title","Important moment"))[:100],
                                "reason":str(item.get("reason","Selected for its importance and context."))[:350],
                                "weakness":str(item.get("context_note",""))[:250],
                                "sequence_order":max(1,int(item.get("sequence_order",len(chosen)+1))),
                                "narrative_role":str(item.get("narrative_role","story beat"))[:40],
                                "text":" ".join(s["text"] for s in relevant)})
                        except (TypeError,ValueError): continue
                    chosen=sorted(chosen,key=lambda z:z["ai_score"],reverse=True)
                    distinct=[]
                    for moment in chosen:
                        if all(moment["end"]<=kept["start"] or moment["start"]>=kept["end"] for kept in distinct):
                            distinct.append(moment)
                    chosen=sorted(distinct,key=lambda z:z.get("sequence_order",999))
                    if music_mode:
                        chosen=sorted(chosen,key=lambda z:z["start"])
                        mode="Music-aware edit (distinct high-energy sections; no lyric captions)"
                    # Reliable fallback: if the model response is empty, malformed, or too strict,
                    # build distinct sentence-aware candidates from Whisper's real speech segments.
                    if not music_mode and len(chosen)<2:
                        candidates=[]
                        bucket=[]
                        bucket_start=None
                        for seg in segs:
                            text_part=str(seg.get("text","")).strip()
                            if not text_part: continue
                            if bucket_start is None: bucket_start=float(seg["start"])
                            bucket.append(seg)
                            span=float(seg["end"])-bucket_start
                            if span>=7 or (span>=4 and text_part.endswith((".", "!", "?", "。", "؟"))):
                                joined=" ".join(str(x.get("text","")).strip() for x in bucket).strip()
                                if joined and float(bucket[-1]["end"])-bucket_start>=4:
                                    words=joined.lower().split()
                                    signal=sum(1 for w in words if w.strip(".,!?") in {"because","but","so","important","remember","learn","discover","first","finally","problem","solution","why","how","best","never","always","actually","مگر","کیونکہ","لیکن","اہم","کیسے"})
                                    candidates.append({"start":max(0.0,bucket_start),"end":min(total,float(bucket[-1]["end"])),
                                        "ai_score":min(90,45+signal*5+min(len(words),35)),
                                        "category":"Speech highlight","title":"Key moment",
                                        "reason":"Selected from a distinct complete speech passage by the automatic speech-highlight fallback.",
                                        "weakness":"","sequence_order":len(candidates)+1,"narrative_role":"story beat","text":joined})
                                bucket=[]; bucket_start=None
                        if bucket and float(bucket[-1]["end"])-bucket_start>=4:
                            joined=" ".join(str(x.get("text","")).strip() for x in bucket).strip()
                            candidates.append({"start":max(0.0,bucket_start),"end":min(total,float(bucket[-1]["end"])),
                                "ai_score":50,"category":"Speech highlight","title":"Key moment",
                                "reason":"Selected from a distinct complete speech passage by the automatic speech-highlight fallback.",
                                "weakness":"","sequence_order":len(candidates)+1,"narrative_role":"story beat","text":joined})
                        candidates=sorted(candidates,key=lambda z:z["ai_score"],reverse=True)
                        fallback=[]
                        for item in candidates:
                            if all(item["end"]<=kept["start"] or item["start"]>=kept["end"] for kept in fallback):
                                fallback.append(item)
                            if len(fallback)>=max(2,wanted): break
                        if len(fallback)>=2:
                            chosen=sorted(fallback,key=lambda z:z["start"])
                            review.setdefault("overall_summary","The trailer was assembled from distinct speech passages because the AI moment response was unavailable or incomplete.")
                            review.setdefault("main_topics",[])
                            review.setdefault("audience","General audience")
                            mode="Automatic speech-highlight fallback (sentence-aware cuts)"
                        else:
                            raise RuntimeError("Not enough separate speech passages were detected to build a trailer. Try a longer video with more speech.")
                    elif not music_mode:
                        mode="Human-editor style semantic review (variable, sentence-aware cuts)"
                    transcript=" ".join(x["text"] for x in segs)[:6500]
                    st.markdown("#### 🧠 AI editor's understanding")
                    st.write(review.get("overall_summary",""))
                    st.write("**Main topics:**",", ".join(review.get("main_topics",[])))
                    st.write("**Likely audience:**",review.get("audience","General audience"))
                    if review.get("analysis_passes"): st.caption(f"Editorial analysis: {review['analysis_passes']} passes · {review.get('candidate_count',0)} candidate moments compared across the full transcript")
                    style_instruction={"Hype & energetic":"energetic, punchy and exciting","Professional & informative":"clear, credible and professional","Curiosity & mystery":"curiosity-driven without misleading claims","Motivational":"uplifting and motivational"}[trailer_style]
                    if music_mode:
                        copy={"hook":"Feel every beat","title":"Music Highlights","closing_line":"Watch the full video"}
                    else:
                        prompt=("Create concise trailer copy based only on this transcript. Tone: "+style_instruction+
                            ". Return valid JSON only with keys hook (maximum 9 words), closing_line (maximum 12 words, use this CTA idea: "+trailer_cta[:100]+
                            "), title (maximum 6 words). Do not invent facts or promise results. Transcript:\n"+transcript)
                        try:
                            resp=client.chat.completions.create(model="openai/gpt-oss-20b",messages=[{"role":"user","content":prompt}],temperature=0.6,max_tokens=250)
                            raw=(resp.choices[0].message.content or "").strip().replace(chr(96)*3+"json","").replace(chr(96)*3,"").strip()
                            copy=json.loads(raw)
                        except Exception:
                            copy={"hook":"The moments you need to hear","title":"A short worth watching","closing_line":trailer_cta or "Follow for more"}
                    st.markdown("### Your AI trailer concept")
                    st.markdown("**"+str(copy.get("title","Your Trailer"))+"**")
                    st.write("Opening hook:",str(copy.get("hook",""))," | Closing:",str(copy.get("closing_line","")))
                    st.caption("Moment selection: "+mode+" · Multi-pass editorial review compares context, story value, distinctness and pacing across the full transcript.")
                    st.write("**Selected moments**")
                    for i,x in enumerate(chosen,1):
                        st.write(f"{i}. {x['start']:.1f}s – {x['end']:.1f}s · "+str(x.get("title","Highlight")))
                        if x.get("reason"): st.caption(x["reason"])
                    with st.spinner("🎬 Editing the montage and preparing your export..."):
                        parts=[]
                        for i,x in enumerate(chosen,1):
                            part=work/f"moment_{i}.mp4"
                            render(src,x,([] if music_mode else segs),part,work,trailer_ratio,not music_mode)
                            parts.append(part)
                        concat=work/"parts.txt"
                        concat.write_text("".join("file '"+p.as_posix().replace("'","'\\''")+"'\n" for p in parts),encoding="utf-8")
                        silent=work/"montage.mp4"
                        ff(["-f","concat","-safe","0","-i",str(concat),"-c:v","libx264","-preset","veryfast","-crf","23","-c:a","aac","-movflags","+faststart",str(silent)])
                        # Burn the AI hook and closing call-to-action into the finished teaser.
                        montage_duration=dur(silent)
                        cards=work/"trailer_cards.srt"
                        hook_text=str(copy.get("hook","The moments you need to hear")).replace("\\n"," ").strip()
                        closing_text=str(copy.get("closing_line",trailer_cta or "Follow for more")).replace("\\n"," ").strip()
                        cards.write_text("\n".join(["1",f"{srtstamp(0)} --> {srtstamp(min(2.8,montage_duration))}",hook_text,"","2",f"{srtstamp(max(0,montage_duration-2.8))} --> {srtstamp(montage_duration)}",closing_text,""]),encoding="utf-8")
                        carded=work/"montage_with_hook.mp4"
                        card_sub=cards.as_posix().replace(":","\\\\:").replace("'","\\\\'")
                        ff(["-i",str(silent),"-vf",f"subtitles='{card_sub}':force_style='FontName=DejaVu Sans,FontSize=24,Bold=1,Outline=3,Alignment=5,MarginV=0'","-c:v","libx264","-preset","veryfast","-crf","23","-c:a","copy",str(carded)])
                        final=work/"clipify_ai_trailer.mp4"
                        if trailer_music:
                            music=work/Path(trailer_music.name).name; music.write_bytes(trailer_music.getvalue())
                            fade_start=max(0,montage_duration-4)
                            ff(["-i",str(carded),"-stream_loop","-1","-i",str(music),"-filter_complex",f"[1:a]volume=0.22,afade=t=out:st={fade_start:.2f}:d=4[m];[0:a][m]amix=inputs=2:duration=first:dropout_transition=2[a]","-map","0:v","-map","[a]","-c:v","copy","-c:a","aac","-shortest",str(final)])
                        else:
                            shutil.copyfile(carded,final)
                        trailer_bytes=final.read_bytes()
                    st.success("Your trailer montage is ready!")
                    st.video(trailer_bytes)
                    st.download_button("⬇️ Download AI trailer",data=trailer_bytes,file_name="clipify_ai_trailer.mp4",mime="video/mp4",key="download_ai_trailer")
                    st.caption("Review the edit before publishing. Background music is mixed at a reduced level; use only music you own or are licensed to use.")
            except Exception as exc:
                st.error("Trailer creation failed: "+str(exc))
    else:
        st.info("Upload a video with clear speech to let Clipify find the strongest moments and assemble a teaser.")

with tab_director:
    st.subheader("🎬 AI Director + Creator DNA")
    st.caption("AI analyses nine sampled frames and speech. It does not continuously watch every frame.")
    director_video=st.file_uploader("Upload a video for AI Director",type=["mp4","mov","mkv","webm","avi","m4v"],key="director_video")
    dna_col1,dna_col2=st.columns(2)
    with dna_col1:
        reference_video=st.file_uploader("Creator DNA reference video (your own style)",type=["mp4","mov","mkv","webm","avi","m4v"],key="creator_dna_reference")
        saved_dna=st.file_uploader("Or import a saved Creator DNA profile",type=["json"],key="import_creator_dna")
        if saved_dna:
            try:
                imported=json.loads(saved_dna.getvalue().decode("utf-8"))
                if isinstance(imported,dict): st.session_state["creator_dna_profile"]=imported; st.success("Creator DNA profile loaded.")
                else: st.error("Invalid Creator DNA profile.")
            except Exception as e: st.error(f"Could not load Creator DNA JSON: {e}")
        if st.button("🧬 Analyse my Creator DNA",disabled=reference_video is None,key="analyse_creator_dna"):
            bar=st.progress(0,text="Preparing reference video...")
            try:
                with tempfile.TemporaryDirectory() as td:
                    work=Path(td); ref=work/Path(reference_video.name).name; ref.write_bytes(reference_video.getvalue()); length=dur(ref)
                    if length>300: raise RuntimeError("Keep the reference video under 5 minutes.")
                    bar.progress(.2,text="Extracting nine reference frames...")
                    frames=extract_vision_frames(ref,length,work,3)
                    if not frames: raise RuntimeError("Could not extract reference frames.")
                    bar.progress(.45,text="AI is studying your visual identity...")
                    profile=build_creator_dna(client,frames); profile["reference_file"]=reference_video.name
                    st.session_state["creator_dna_profile"]=profile
                    bar.progress(1.0,text="Creator DNA complete")
                    st.success("Creator DNA profile created for this session.")
            except Exception as e: st.error(f"Creator DNA analysis failed: {e}")
            finally: bar.empty()
    with dna_col2:
        st.markdown("**Your saved style profile**")
        profile=st.session_state.get("creator_dna_profile")
        if profile:
            st.write(profile.get("visual_identity","Visual identity analysed"))
            st.write("**Palette:**",profile.get("palette","Not specified")); st.write("**Lighting:**",profile.get("lighting","Not specified"))
            st.write("**Framing:**",profile.get("framing","Not specified")); st.write("**Mood:**",profile.get("mood","Not specified"))
            st.download_button("⬇️ Download Creator DNA profile",data=json.dumps(profile,ensure_ascii=False,indent=2),file_name="clipify_creator_dna.json",mime="application/json",key="download_creator_dna")
        else: st.info("Create a profile from a reference video, then download it to reuse later.")
    st.divider()
    director_style=st.selectbox("Director's goal",["Cinematic story trailer","High-retention social reel","Educational explainer","Emotional mini-story","Product / brand showcase"],key="director_goal")
    director_length=st.select_slider("Final edit target (seconds)",options=[15,20,30,40,45],value=30,key="director_length")
    director_ratio=st.selectbox("Director output format",["9:16","16:9","1:1"],key="director_ratio")
    use_dna=st.checkbox("Apply my Creator DNA profile",value=bool(st.session_state.get("creator_dna_profile")),disabled=not bool(st.session_state.get("creator_dna_profile")),key="director_use_dna")
    video_bytes=director_video.getvalue() if director_video else None
    video_hash=hashlib.sha256(video_bytes).hexdigest() if video_bytes else None
    st.caption("Changing only the output ratio reuses the saved AI plan and does not repeat transcription or vision calls.")
    if st.button("✨ Analyse and plan my edit",type="primary",disabled=director_video is None,key="run_ai_director"):
        bar=st.progress(0,text="Starting AI Director...")
        try:
            with tempfile.TemporaryDirectory() as td:
                work=Path(td); src=work/Path(director_video.name).name; src.write_bytes(video_bytes); total=dur(src)
                if total<15: raise RuntimeError("Use a source video at least 15 seconds long.")
                if total>600: raise RuntimeError("Keep the source video under 10 minutes.")
                cache=st.session_state.get("director_analysis_cache",{})
                if cache.get("video_hash")==video_hash:
                    segs=cache["segments"]; observations=cache["observations"]
                    bar.progress(.5,text="Reusing cached transcript and visual analysis...")
                else:
                    bar.progress(.05,text="Extracting nine video frames...")
                    frames=extract_vision_frames(src,total,work,9)
                    if not frames: raise RuntimeError("Could not extract video frames.")
                    bar.progress(.18,text="Transcribing speech with Whisper...")
                    segs=transcribe(client,src,work,lang)
                    if not segs: raise RuntimeError("No speech was detected. AI Director currently needs spoken content.")
                    bar.progress(.48,text="Transcription complete. Analysing sampled visuals...")
                    observations=analyse_visual_story(client,frames)
                    st.session_state["director_analysis_cache"]={"video_hash":video_hash,"segments":segs,"observations":observations,"duration":total}
                dna=st.session_state.get("creator_dna_profile") if use_dna else None
                dna_json=json.dumps(dna,sort_keys=True,ensure_ascii=False) if dna else ""
                plan_key=hashlib.sha256((video_hash+director_style+str(director_length)+dna_json).encode()).hexdigest()
                pc=st.session_state.get("director_plan_cache",{})
                if pc.get("plan_key")==plan_key:
                    plan=pc["plan"]; picks=pc["picks"]; bar.progress(.95,text="Reusing your existing edit plan...")
                else:
                    prompt=("You are an expert short-form film editor. Use timestamped transcript and sampled visual observations to make an honest, coherent edit. Choose complete spoken moments supported by visual interest; never invent events between frames. Create an opening, context, rising interest and payoff. "
                        f"Goal: {director_style}. Target: {director_length} seconds. Output ratio: {director_ratio}. Creator DNA is styling guidance only: {dna_json[:4000]}. "
                        "Return JSON keys creative_direction, story_summary, visual_style, moments. Each moment has start,end,title,reason,visual_note,importance,role. Select 2-5 distinct non-overlapping clips near target duration. Transcript: "+
                        json.dumps([{"start":x["start"],"end":x["end"],"text":x["text"]} for x in segs],ensure_ascii=False)[:18000]+
                        " Visual observations: "+json.dumps(observations,ensure_ascii=False)[:12000])
                    bar.progress(.78,text="AI is building the story and selecting moments...")
                    response=client.chat.completions.create(model="openai/gpt-oss-20b",messages=[{"role":"user","content":prompt}],temperature=.2,max_tokens=1800)
                    plan=parse_ai_json(response.choices[0].message.content or "")
                    picks=[]
                    for item in plan.get("moments",[]) if isinstance(plan.get("moments",[]),list) else []:
                        try:
                            x=max(0.,float(item.get("start",0))); y=min(total,float(item.get("end",0)))
                            relevant=[s for s in segs if s["end"]>x and s["start"]<y]
                            if y-x<4 or not relevant: continue
                            x=float(relevant[0]["start"]); y=float(relevant[-1]["end"])
                            if y-x>=4: picks.append({"start":x,"end":y,"title":str(item.get("title","Director's pick"))[:80],"reason":str(item.get("reason",""))[:300],"visual_note":str(item.get("visual_note",""))[:250],"importance":int(item.get("importance",50)),"role":str(item.get("role","story beat"))})
                        except (TypeError,ValueError): continue
                    picks=sorted(picks,key=lambda x:x["importance"],reverse=True); unique=[]
                    for item in picks:
                        if all(item["end"]<=z["start"] or item["start"]>=z["end"] for z in unique): unique.append(item)
                        if len(unique)==5: break
                    picks=sorted(unique,key=lambda x:x["start"])
                    if len(picks)<2: raise RuntimeError("The director could not find two distinct spoken moments. Try a video with clearer speech and varied scenes.")
                    st.session_state["director_plan_cache"]={"plan_key":plan_key,"plan":plan,"picks":picks}
                st.session_state["director_ready"]={"video_hash":video_hash,"plan_key":plan_key,"filename":director_video.name}
                bar.progress(1.0,text="Your edit plan is ready for review.")
                st.success("Analysis complete. Review and approve your moments below.")
        except Exception as e:
            st.error(f"AI Director failed: {e}")
            st.caption("If Groq reports a model access or rate-limit error, check that qwen/qwen3.8-27b is available for your API key.")
        finally: bar.empty()
    ready=st.session_state.get("director_ready"); pc=st.session_state.get("director_plan_cache",{}); ac=st.session_state.get("director_analysis_cache",{})
    if ready and video_hash and ready.get("video_hash")==video_hash and pc.get("plan_key")==ready.get("plan_key") and ac.get("video_hash")==video_hash:
        plan=pc["plan"]; all_picks=pc["picks"]
        st.markdown("### 🎥 Director's creative vision")
        st.write(plan.get("creative_direction","")); st.write("**Story:**",plan.get("story_summary","")); st.write("**Visual direction:**",plan.get("visual_style",""))
        st.caption(f"Reviewed nine sampled frames and {len(ac['observations'])} visual observations.")
        st.markdown("### ✂️ Preview and approve moments")
        labels={f"{i+1}. {x['start']:.1f}s–{x['end']:.1f}s · {x['title']}":i for i,x in enumerate(all_picks)}
        chosen=st.multiselect("Keep moments in your preferred order (remove any you do not want)",options=list(labels),default=list(labels),key="director_approved_moments")
        approved=[all_picks[labels[x]] for x in chosen]
        for i,item in enumerate(approved,1):
            st.write(f"{i}. {item['start']:.1f}s–{item['end']:.1f}s · {item['title']} · {item['role']}")
            st.caption(item["reason"])
            if item["visual_note"]: st.caption("Visual: "+item["visual_note"])
        if st.button("✂️ Render approved Director's Cut",type="primary",disabled=len(approved)<2,key="render_approved_director"):
            bar=st.progress(0,text="Preparing your approved edit...")
            try:
                with tempfile.TemporaryDirectory() as td:
                    work=Path(td); src=work/Path(director_video.name).name; src.write_bytes(video_bytes); parts=[]
                    for i,item in enumerate(approved,1):
                        bar.progress((i-1)/(len(approved)+1),text=f"Rendering moment {i}/{len(approved)}...")
                        part=work/f"director_{i}.mp4"; render(src,item,ac["segments"],part,work,director_ratio,True); parts.append(part)
                    bar.progress(len(approved)/(len(approved)+1),text="Joining clips and encoding final video...")
                    concat=work/"director_parts.txt"; concat.write_text("".join("file '"+p.as_posix().replace("'","'\\''")+"'\n" for p in parts),encoding="utf-8")
                    output=work/"clipify_directors_cut.mp4"
                    ff(["-f","concat","-safe","0","-i",str(concat),"-c:v","libx264","-preset","veryfast","-crf","23","-c:a","aac","-movflags","+faststart",str(output)])
                    result=output.read_bytes()
                bar.progress(1.0,text="Director's Cut complete.")
                st.success("Your approved AI Director cut is ready!"); st.video(result)
                st.download_button("⬇️ Download Director's Cut",data=result,file_name="clipify_directors_cut.mp4",mime="video/mp4",key="download_directors_cut")
            except Exception as e: st.error(f"Rendering failed: {e}")
            finally: bar.empty()
    elif ready and video_hash and ready.get("video_hash")!=video_hash:
        st.info("A different video is selected. Run AI Director again to create its edit plan.")

with tab3:
    platform=st.selectbox("Platform",["TikTok","Instagram Reels","YouTube Shorts"])
    transcript=st.text_area("Paste transcript or describe video",value=st.session_state.get("transcript",""),height=160)
    if st.button("Generate AI title, description and hashtags",disabled=not transcript.strip()):
        try:
            prompt=f"Create {platform} metadata. Return ONLY JSON keys title, description, hashtags array, tags array. Do not claim trending. Transcript: {transcript[:9000]}"
            r=client.chat.completions.create(model="openai/gpt-oss-20b",messages=[{"role":"user","content":prompt}],temperature=.4,max_tokens=850)
            raw=(r.choices[0].message.content or "{}").strip().replace(chr(96)*3+"json","").replace(chr(96)*3,"")
            data=json.loads(raw); st.session_state["meta"]=data
        except Exception as e: st.error(f"Metadata generation failed: {e}")
    if "meta" in st.session_state:
        m=st.session_state["meta"]; st.text_input("Title",m.get("title","")); st.text_area("Description",m.get("description",""))
        st.text_area("AI hashtags (not live trend data)"," ".join("#"+str(x).lstrip("#").replace(" ","") for x in m.get("hashtags",[])))
        st.write("Related tags:",", ".join(m.get("tags",[])))
    st.divider(); st.caption("Live trend source: Google Trends RSS. These are search topics converted into hashtag ideas, NOT official TikTok or Instagram hashtag rankings.")
    region=st.selectbox("Region",["Pakistan (PK)","Worldwide (US)","India (IN)","United Kingdom (GB)"])
    if st.button("Refresh trend topics"): trends.clear()
    try:
        topics,url=trends(region[-3:-1]); ideas=trend_tags(topics)
        st.write("   ".join(ideas))
        st.dataframe([{"Trending search topic":a,"Hashtag idea":b} for a,b in zip(topics,ideas)],width="stretch",hide_index=True)
        st.markdown(f"[Open trend feed]({url})")
    except Exception: st.warning("Trend feed temporarily unavailable; AI-generated tags are still available.")

with tab5:
    st.subheader("Multi-clip timeline")
    st.caption("Lightweight sequential timeline using the repository's FFmpeg and ASS caption engines. Split, reorder, undo/redo, add music and render animated word captions.")
    uploads=st.file_uploader("Add video clips to timeline",type=["mp4","mov","mkv","webm","avi","m4v"],accept_multiple_files=True,key="timeline_uploads")
    if "timeline_items" not in st.session_state: st.session_state["timeline_items"]=[]
    if "timeline_undo" not in st.session_state: st.session_state["timeline_undo"]=[]
    if "timeline_redo" not in st.session_state: st.session_state["timeline_redo"]=[]
    items=st.session_state["timeline_items"]
    if uploads:
        known={x["name"] for x in items}
        for up in uploads:
            if up.name not in known:
                with tempfile.NamedTemporaryFile(suffix=Path(up.name).suffix,delete=False) as tmp:
                    tmp.write(up.getvalue()); p=tmp.name
                try: length=dur(Path(p))
                except Exception: length=0
                items.append({"name":up.name,"path":p,"start":0.0,"end":length})
                known.add(up.name)
    def save_timeline():
        st.session_state["timeline_undo"].append([dict(x) for x in st.session_state["timeline_items"]])
        st.session_state["timeline_undo"]=st.session_state["timeline_undo"][-30:]
        st.session_state["timeline_redo"]=[]
    b1,b2,b3=st.columns(3)
    if b1.button("↶ Undo",disabled=not st.session_state["timeline_undo"]):
        st.session_state["timeline_redo"].append([dict(x) for x in items])
        st.session_state["timeline_items"]=st.session_state["timeline_undo"].pop(); st.rerun()
    if b2.button("↷ Redo",disabled=not st.session_state["timeline_redo"]):
        st.session_state["timeline_undo"].append([dict(x) for x in items])
        st.session_state["timeline_items"]=st.session_state["timeline_redo"].pop(); st.rerun()
    if b3.button("Clear timeline",disabled=not items):
        save_timeline(); st.session_state["timeline_items"]=[]; st.rerun()
    if items:
        st.write("**Timeline order**")
        for i,it in enumerate(items): st.write(f"{i+1}. **{it['name']}** — {it['start']:.1f}s to {it['end']:.1f}s")
        idx=st.selectbox("Select timeline segment",range(len(items)),format_func=lambda i:f"{i+1}. {items[i]['name']} ({items[i]['start']:.1f}–{items[i]['end']:.1f}s)")
        selected=items[idx]; c1,c2,c3=st.columns(3)
        if c1.button("Split at midpoint"):
            mid=(selected["start"]+selected["end"])/2
            if mid-selected["start"]>.2 and selected["end"]-mid>.2:
                save_timeline(); left=dict(selected); right=dict(selected); left["end"]=mid; right["start"]=mid
                st.session_state["timeline_items"]=items[:idx]+[left,right]+items[idx+1:]; st.rerun()
        if c2.button("Move up",disabled=idx==0):
            save_timeline(); new=list(items); new[idx-1],new[idx]=new[idx],new[idx-1]; st.session_state["timeline_items"]=new; st.rerun()
        if c3.button("Move down",disabled=idx>=len(items)-1):
            save_timeline(); new=list(items); new[idx+1],new[idx]=new[idx],new[idx+1]; st.session_state["timeline_items"]=new; st.rerun()
        st.caption("Split creates two editable timeline segments. Undo/redo restores timeline structure.")
        music=st.file_uploader("Optional background music (MP3/WAV/M4A)",type=["mp3","wav","m4a","aac"],key="timeline_music")
        st.markdown("**Timed text overlays**")
        st.caption("Add text that appears only during the time range you choose. Times are measured from the start of the final combined timeline.")
        overlay_count=st.number_input("Number of timed text overlays",min_value=0,max_value=8,value=1,step=1,key="timeline_overlay_count")
        timed_overlays=[]
        for oi in range(int(overlay_count)):
            with st.expander(f"Text overlay {oi+1}",expanded=(oi==0)):
                oc1,oc2=st.columns(2)
                oa=oc1.number_input("Show from (seconds)",min_value=0.0,value=float(oi*5),step=0.5,key=f"tl_text_start_{oi}")
                ob=oc2.number_input("Hide at (seconds)",min_value=0.5,value=float(oi*5+5),step=0.5,key=f"tl_text_end_{oi}")
                ot=st.text_input("Text to display",key=f"tl_text_value_{oi}",placeholder="Example: Wait for the ending!")
                op=st.selectbox("Text position",["Bottom","Center","Top"],key=f"tl_text_pos_{oi}")
                osize=st.slider("Font size",20,80,48,key=f"tl_text_size_{oi}")
                if ot.strip():
                    timed_overlays.append({"start":oa,"end":ob,"text":ot.strip(),"position":op,"size":osize})
        caption_text=st.text_area("Optional animated captions (word timings are estimated evenly)",key="timeline_caption",height=90)
        preset=st.selectbox("Animated caption preset",["highlight","creator","gaming","clean","minimal"],index=0)
        if st.button("Render timeline video",type="primary"):
            try:
                with tempfile.TemporaryDirectory() as td:
                    work=Path(td); rendered=[]
                    for i,it in enumerate(items):
                        src=Path(it["path"])
                        if not src.exists(): raise RuntimeError(f"Missing source file: {it['name']}. Please upload it again.")
                        part=work/f"part_{i:03d}.mp4"
                        ff(["-ss",str(it["start"]),"-i",str(src),"-t",str(it["end"]-it["start"]),"-vf","scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,setsar=1,fps=30,format=yuv420p","-c:v","libx264","-preset","veryfast","-crf","23","-c:a","aac","-ar","44100",str(part)])
                        rendered.append(part)
                    manifest=work/"concat.txt"
                    manifest.write_text("\n".join("file '"+p.as_posix().replace("'","'\\''")+"'" for p in rendered),encoding="utf-8")
                    joined=work/"joined.mp4"; ff(["-f","concat","-safe","0","-i",str(manifest),"-c","copy",str(joined)])
                    final=work/"clipify_timeline.mp4"
                    if music:
                        mp=work/("music"+Path(music.name).suffix); mp.write_bytes(music.getvalue())
                        ff(["-i",str(joined),"-stream_loop","-1","-i",str(mp),"-filter_complex","[1:a]volume=0.18[bg];[0:a][bg]amix=inputs=2:duration=first:dropout_transition=2[a]","-map","0:v","-map","[a]","-c:v","copy","-c:a","aac","-shortest",str(final)])
                    else: shutil.copy2(joined,final)
                    if timed_overlays:
                        total_out=dur(final)
                        vf_parts=[]
                        for oi,ov in enumerate(timed_overlays):
                            if ov["end"]<=ov["start"]: raise RuntimeError(f"Text overlay {oi+1}: end time must be after start time.")
                            if ov["start"]>=total_out: raise RuntimeError(f"Text overlay {oi+1}: start time is beyond the final video duration ({total_out:.1f}s).")
                            txtfile=work/f"overlay_{oi}.txt"
                            txtfile.write_text(ov["text"],encoding="utf-8")
                            y={"Top":"h*0.12","Center":"(h-text_h)/2","Bottom":"h*0.82"}[ov["position"]]
                            vf_parts.append(f"drawtext=textfile='{txtfile.as_posix()}':fontcolor=white:fontsize={ov['size']}:borderw=3:bordercolor=black:box=1:boxcolor=black@0.35:boxborderw=14:x=(w-text_w)/2:y={y}:enable='between(t,{ov['start']},{min(ov['end'],total_out)})'")
                        overlaid=work/"timed_text.mp4"
                        ff(["-i",str(final),"-vf",",".join(vf_parts),"-c:v","libx264","-preset","veryfast","-crf","23","-c:a","copy",str(overlaid)])
                        final=overlaid
                    if caption_text.strip():
                        total_out=dur(final); tokens=caption_text.split(); step=total_out/max(1,len(tokens))
                        words=[{"word":w,"start":i*step,"end":(i+1)*step} for i,w in enumerate(tokens)]
                        ass=work/"timeline.ass"
                        CaptionStyler().build_ass([{"start":0,"end":total_out,"text":caption_text,"words":words}],0,total_out,str(ass),style_preset=preset)
                        subtitled=work/"captioned.mp4"
                        ff(["-i",str(final),"-vf",ffmpeg_ass_filter(str(ass)),"-c:v","libx264","-preset","veryfast","-crf","23","-c:a","copy",str(subtitled)]); final=subtitled
                    data=final.read_bytes(); st.video(data)
                    st.download_button("Download timeline export",data,file_name="clipify_timeline.mp4",mime="video/mp4")
                    st.success(f"Rendered {len(items)} timeline segments.")
            except Exception as e: st.error(f"Timeline render failed: {e}")
    else: st.info("Upload two or more clips to start building a timeline.")

with tab4:
    st.markdown("""
| Original repo feature | Cloud edition |
|---|---|
| AI highlight detection and transcription | Groq Whisper + LLM transcript scoring, rationale and content analysis; heuristic fallback |
| Vertical, square and landscape exports | Included |
| Subtitle burn-in | Included, static style |
| AI Smart Cut | New tab detects long silent gaps, lets users review cut points, and exports a tighter video |
| Advanced colour grading | Quick Editor colour presets, temperature, tint, hue, gamma, sharpening, denoise, vignette and video fades |
| Video Enhancer | Separate enhancement tab with presets, denoise, sharpening, colour correction, deshake, output resizing and FPS conversion |
| AI Background Studio | Separate chroma-key studio for green/blue screen removal and replacement with solid colours, images or looping videos |
| AI Trailer Studio | Transcribes long videos, AI-ranks three spoken highlights, generates trailer hook/title/CTA and assembles a captioned montage with optional licensed background music |
| Script-to-voiceover studio | Add Transcript tab: typed scripts or microphone-recorded Urdu translated into English, 1–4 neural voice speakers, optional original-audio mix/mute and customizable subtitle colour/size/background |\n| AI titles, descriptions, hashtags and tags | Included |
| Trending discovery | Google Trends RSS-derived ideas, not platform rankings |
| Trim, speed, colour, timed text and persistent channel branding | Quick Editor with per-layer font, colour, size and text-style controls |
| Multi-clip timeline, split, undo/redo and timed text overlays | Included as a lightweight sequential timeline |
| Face/body tracking and dual-speaker split | Original face tracker exists; cloud integration still needs testing |
| Animated caption presets and karaoke captions | Included in Timeline Editor using the original ASS CaptionStyler |
| Background music and copyright controls | Independent mute/add checkboxes, PC upload or direct HTTPS audio, volume mixer, automatic trim/loop and fade-out; no copyright-clearance guarantee |
| Kokoro narration | Not included in free cloud build |
| OBS/RTMP live clipping | Not supported on Streamlit Community Cloud |
| YouTube URL workflow | Public link preview and metadata; authorized source-file import for AI clipping. Arbitrary YouTube media downloading is not provided by the official API. |
""")
    st.info("Original Flask and desktop files are unchanged. The cloud editor now reuses the repository ASS caption engine and adds a lightweight sequential timeline. Heavy local/GPU pipelines remain excluded.")
    st.warning("Brightness, contrast, saturation, cropping and text styling are creative edits, not copyright protection or a way to bypass detection. Editing or adding hashtags does not grant copyright permission. Use content and music you own or are licensed to use. Repository license: CC BY-NC 4.0.")
