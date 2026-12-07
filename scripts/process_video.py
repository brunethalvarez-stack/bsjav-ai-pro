import argparse
import gc
import glob
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from google import genai
from google.genai import types


def run_cmd(cmd: list[str], check: bool = True) -> subprocess.CompletedProcess:
    print(f"[CMD] {' '.join(cmd)}", flush=True)
    return subprocess.run(cmd, check=check, text=True, capture_output=True)


def seconds_to_ass_time(sec: float) -> str:
    sec = max(0.0, sec)
    h = int(sec // 3600)
    m = int((sec % 3600) // 60)
    s = int(sec % 60)
    cs = int(round((sec - int(sec)) * 100))
    if cs >= 100:
        cs = 99
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def parse_srt_timestamp(ts: str) -> float:
    ts = ts.strip().replace(",", ".")
    parts = ts.split(":")
    if len(parts) == 2:
        # Formato MM:SS.mmm (sin horas): lo escribe Gemini a veces al generar
        # SRT; el de yt-dlp siempre trae HH:MM:SS,mmm. Aceptar ambos.
        m, s = float(parts[0]), float(parts[1])
        return m * 60 + s
    h, m, s = float(parts[0]), float(parts[1]), float(parts[2])
    return h * 3600 + m * 60 + s


def parse_srt(srt_path: str) -> list[dict]:
    content = Path(srt_path).read_text(encoding="utf-8", errors="ignore")
    blocks = re.split(r"\r?\n\r?\n+", content.strip())
    entries = []
    for block in blocks:
        lines = [l.strip() for l in block.splitlines() if l.strip()]
        if len(lines) < 3:
            continue
        time_line = lines[1] if "-->" in lines[1] else (lines[0] if "-->" in lines[0] else None)
        if not time_line or "-->" not in time_line:
            continue
        start_str, end_str = [x.strip().split(" ")[0] for x in time_line.split("-->")]
        text_lines = lines[2:] if "-->" in lines[1] else lines[1:]
        clean_text = re.sub(r"<[^>]+>", "", " ".join(text_lines)).strip()
        if clean_text:
            entries.append({
                "start": parse_srt_timestamp(start_str),
                "end": parse_srt_timestamp(end_str),
                "text": clean_text,
            })
    return entries


def download_subtitles_and_video(url: str, work_dir: str, cookies_file: str | None) -> tuple[str, list[dict]]:
    base_cmd = ["yt-dlp", "--no-playlist"]
    if cookies_file:
        base_cmd += ["--cookies", cookies_file]

    # 1. Intentar descargar primero subtítulos nativos o automáticos (es/en)
    sub_tpl = os.path.join(work_dir, "subs.%(ext)s")
    sub_cmd = base_cmd + [
        "--write-subs", "--write-auto-subs",
        "--sub-langs", "es,en",
        "--sub-format", "srt",
        "--convert-subs", "srt",
        "--skip-download",
        "-o", sub_tpl,
        url,
    ]
    run_cmd(sub_cmd, check=False)

    srt_files = sorted(glob.glob(os.path.join(work_dir, "*.srt")))
    # Preferir español: sorted() pondría *.en.srt antes que *.es.srt.
    es_files = [f for f in srt_files if f.endswith(".es.srt")]
    entries = parse_srt(es_files[0] if es_files else srt_files[0]) if srt_files else []

    # 2. Descargar el video MP4
    vid_tpl = os.path.join(work_dir, "source.%(ext)s")
    vid_cmd = base_cmd + [
        "-f", "bv*[height<=1080][ext=mp4]+ba[ext=m4a]/b[ext=mp4]/b",
        "--merge-output-format", "mp4",
        "-o", vid_tpl,
        url,
    ]
    res = run_cmd(vid_cmd, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"Error en yt-dlp al descargar video: {res.stderr}")

    mp4_files = sorted(glob.glob(os.path.join(work_dir, "source*.mp4")))
    if not mp4_files:
        all_vids = sorted(glob.glob(os.path.join(work_dir, "source.*")))
        if not all_vids:
            raise FileNotFoundError("No se encontró el archivo de video descargado.")
        video_path = all_vids[0]
    else:
        video_path = mp4_files[0]

    return video_path, entries


def transcribe_with_whisper(video_path: str) -> list[dict]:
    from faster_whisper import WhisperModel

    print("[WHISPER] Transcribiendo audio con faster-whisper tiny...", flush=True)
    model = WhisperModel("tiny", device="cpu", compute_type="int8")
    segments, _ = model.transcribe(video_path, word_timestamps=False)
    entries = []
    for seg in segments:
        txt = seg.text.strip()
        if txt:
            entries.append({"start": float(seg.start), "end": float(seg.end), "text": txt})

    # Liberar memoria antes de pasar a FFmpeg
    del model
    gc.collect()
    return entries


def get_video_info(video_path: str) -> tuple[int, int, float]:
    res = run_cmd([
        "ffprobe", "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=width,height",
        "-show_entries", "format=duration",
        "-of", "json",
        video_path,
    ])
    data = json.loads(res.stdout)
    stream = data["streams"][0]
    duration = float(data["format"]["duration"])
    return int(stream["width"]), int(stream["height"]), duration


def ask_gemini_for_clips(entries: list[dict], clip_count: int, duration: float, api_key: str) -> list[dict]:
    transcript_lines = []
    for e in entries:
        transcript_lines.append(f"[{e['start']:.1f}s - {e['end']:.1f}s] {e['text']}")
    transcript_text = "\n".join(transcript_lines)

    prompt = f"""Eres un editor experto en videos virales verticales (TikTok, Reels, YouTube Shorts).
Analiza la siguiente transcripción con marcas de tiempo (duración total: {duration:.1f}s) y selecciona exactamente {clip_count} fragmentos virales.

REGLAS ESTRICTAS:
1. Cada clip debe durar entre 20 y 60 segundos.
2. El inicio debe tener un GANCHO fuerte en los primeros 3 segundos.
3. El final debe cerrar una idea completa (nunca cortes una oración a la mitad).
4. Devuelve ÚNICAMENTE un JSON válido (sin markdown ni texto extra) con esta estructura:
[
  {{
    "start": 12.5,
    "end": 48.0,
    "title": "Título corto atractivo",
    "score": 92,
    "reason": "Por qué es viral en 1 oración"
  }}
]

TRANSCRIPCIÓN:
{transcript_text[:45000]}
"""
    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model="gemini-3.5-flash",
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0.4,
        ),
    )
    raw = response.text.strip()
    raw = re.sub(r"^```json\s*", "", raw)
    raw = re.sub(r"\s*```$", "", raw)
    try:
        clips = json.loads(raw)
    except json.JSONDecodeError:
        # Aunque se pide JSON puro, a veces viene con texto alrededor:
        # extraer el primer bloque [...] antes de rendirse.
        m = re.search(r"\[.*\]", raw, re.S)
        if not m:
            print("[GEMINI] Respuesta no es JSON válido; se usará clip de respaldo.", flush=True)
            return []
        clips = json.loads(m.group(0))

    valid_clips = []
    for c in clips[:clip_count]:
        st = max(0.0, float(c["start"]))
        en = min(duration, float(c["end"]))
        if en - st >= 8.0:
            valid_clips.append({
                "start": round(st, 2),
                "end": round(en, 2),
                "title": str(c.get("title", "Clip Viral")),
                "score": int(c.get("score", 85)),
                "reason": str(c.get("reason", "")),
            })
    return valid_clips


def generate_karaoke_ass(entries: list[dict], clip_start: float, clip_end: float, ass_path: str) -> None:
    header = """[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920
WrapStyle: 0

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,DejaVu Sans,72,&H00FFFFFF,&H0000D7FF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,5,2,2,60,60,340,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    events = []
    for e in entries:
        if e["end"] <= clip_start or e["start"] >= clip_end:
            continue
        seg_start = max(0.0, e["start"] - clip_start)
        seg_end = min(clip_end - clip_start, e["end"] - clip_start)
        words = e["text"].split()
        if not words or seg_end <= seg_start:
            continue

        # Agrupar de 3 en 3 palabras con resaltado amarillo (#FFD700 -> &H0000D7FF&) por palabra activa
        total_dur = seg_end - seg_start
        word_dur = total_dur / len(words)
        for i in range(0, len(words), 3):
            chunk = words[i : i + 3]
            for active_idx in range(len(chunk)):
                w_start = seg_start + (i + active_idx) * word_dur
                w_end = seg_start + (i + active_idx + 1) * word_dur
                parts = []
                for j, w in enumerate(chunk):
                    safe_w = w.replace("{", "").replace("}", "")
                    if j == active_idx:
                        parts.append(r"{\c&H0000D7FF&}" + safe_w + r"{\c&H00FFFFFF&}")
                    else:
                        parts.append(safe_w)
                line_text = " ".join(parts)
                events.append(
                    f"Dialogue: 0,{seconds_to_ass_time(w_start)},{seconds_to_ass_time(w_end)},Default,,0,0,0,,{line_text}"
                )

    Path(ass_path).write_text(header + "\n".join(events) + "\n", encoding="utf-8")


def detect_face_center_x(video_path: str, start: float, end: float) -> float | None:
    try:
        import cv2
        import mediapipe as mp
    except Exception:
        return None

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step_sec = 0.5
    centers = []
    mp_face = mp.solutions.face_detection

    with mp_face.FaceDetection(model_selection=1, min_detection_confidence=0.5) as detector:
        t = start
        while t < end:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * fps))
            ok, frame = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = detector.process(rgb)
            if res.detections:
                det = res.detections[0]
                box = det.location_data.relative_bounding_box
                cx = box.xmin + box.width / 2.0
                centers.append(max(0.0, min(1.0, cx)))
            t += step_sec

    cap.release()
    if len(centers) < 3:
        return None
    centers.sort()
    return centers[len(centers) // 2]


def has_audio_stream(video_path: str) -> bool:
    """True si el video trae al menos una pista de audio (loudnorm fallaría
    en un video mudo)."""
    try:
        res = run_cmd([
            "ffprobe", "-v", "error",
            "-select_streams", "a",
            "-show_entries", "stream=index",
            "-of", "csv=p=0",
            video_path,
        ], check=False)
        return bool(res.stdout.strip())
    except Exception:
        return True


def render_clip(
    video_path: str,
    clip: dict,
    entries: list[dict],
    out_mp4: str,
    work_dir: str,
    idx: int,
    src_w: int,
    src_h: int,
) -> None:
    st, en = clip["start"], clip["end"]
    dur = en - st
    ass_path = os.path.join(work_dir, f"clip_{idx}.ass")
    generate_karaoke_ass(entries, st, en, ass_path)
    ass_escaped = ass_path.replace("\\", "/").replace(":", "\\:")

    face_x = None
    if src_w > src_h:
        try:
            face_x = detect_face_center_x(video_path, st, en)
        except Exception as exc:
            # MediaPipe/OpenCV no puede tumbar el trabajo: sin rostro se usa
            # el fondo desenfocado por escalado.
            print(f"[ROSTRO] Detección falló, usando fondo desenfocado: {exc}", flush=True)
            face_x = None

    if face_x is not None:
        # Encuadre vertical 9:16 siguiendo el rostro detectado
        crop_w = int(round(src_h * 9 / 16))
        crop_w = min(crop_w, src_w)
        center_px = int(round(face_x * src_w))
        x_off = max(0, min(src_w - crop_w, center_px - crop_w // 2))
        vf = (
            f"crop={crop_w}:{src_h}:{x_off}:0,"
            f"scale=1080:1920:flags=lanczos,"
            f"subtitles='{ass_escaped}'"
        )
    else:
        # Fondo desenfocado por escalado + video centrado + subtítulos
        vf = (
            f"split=2[bg][fg];"
            f"[bg]scale=270:480,scale=1080:1920:flags=bilinear,setsar=1[bgblur];"
            f"[fg]scale=1080:-2[fgscaled];"
            f"[bgblur][fgscaled]overlay=(W-w)/2:(H-h)/2,"
            f"subtitles='{ass_escaped}'"
        )

    audio_args = ["-af", "loudnorm=I=-14:TP=-1.5:LRA=11", "-c:a", "aac", "-b:a", "192k"]
    if not has_audio_stream(video_path):
        # Video mudo: loudnorm no tiene pista que normalizar y FFmpeg fallaría.
        audio_args = ["-an"]

    cmd = [
        "ffmpeg", "-y",
        "-ss", f"{st:.2f}",
        "-t", f"{dur:.2f}",
        "-i", video_path,
        "-filter_complex", vf,
        *audio_args,
        "-c:v", "libx264",
        "-preset", "veryfast",
        "-crf", "22",
        "-movflags", "+faststart",
        out_mp4,
    ]
    res = run_cmd(cmd, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"FFmpeg falló en clip {idx}: {res.stderr}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", required=True)
    parser.add_argument("--folder", default="Proyectos Virales")
    parser.add_argument("--count", type=int, default=3)
    parser.add_argument("--job-id", required=True)
    parser.add_argument("--out-dir", default="output")
    args = parser.parse_args()

    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("Falta GEMINI_API_KEY en los secretos de GitHub Actions.")

    os.makedirs(args.out_dir, exist_ok=True)
    cookies_env = os.environ.get("YT_COOKIES", "").strip()

    with tempfile.TemporaryDirectory() as work_dir:
        cookies_file = None
        if cookies_env:
            cookies_file = os.path.join(work_dir, "cookies.txt")
            Path(cookies_file).write_text(cookies_env, encoding="utf-8")

        video_path, entries = download_subtitles_and_video(args.url, work_dir, cookies_file)
        if not entries:
            entries = transcribe_with_whisper(video_path)

        src_w, src_h, duration = get_video_info(video_path)
        clips = ask_gemini_for_clips(entries, args.count, duration, api_key)
        if not clips:
            # Respaldo (igual que el backend en Render): si Gemini no devuelve
            # clips válidos, no dejar el trabajo vacío o el Release fallaría
            # sin .mp4 que subir.
            dur = min(duration, 30.0) if duration else 25.0
            clips = [{
                "start": 0.0,
                "end": round(dur, 2),
                "title": "Momento Destacado #1",
                "score": 82,
                "reason": "Fragmento inicial con alta energía visual.",
            }]

        results = []
        for idx, clip in enumerate(clips, start=1):
            filename = f"clip_{idx}.mp4"
            out_mp4 = os.path.join(args.out_dir, filename)
            render_clip(video_path, clip, entries, out_mp4, work_dir, idx, src_w, src_h)
            results.append({
                "index": idx,
                "filename": filename,
                "title": clip["title"],
                "score": clip["score"],
                "reason": clip["reason"],
                "start": clip["start"],
                "end": clip["end"],
                "folder": args.folder,
            })

        result_payload = {
            "job_id": args.job_id,
            "folder": args.folder,
            "source_url": args.url,
            "clips": results,
        }
        Path(os.path.join(args.out_dir, "result.json")).write_text(
            json.dumps(result_payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"[OK] Generados {len(results)} clips en {args.out_dir}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        sys.exit(1)