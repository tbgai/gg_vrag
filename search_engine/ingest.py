"""Chunk-level ingestion for text / table / image / audio / video.

Outputs a JSONL of chunk records consumable by SearchEngine.build_index().

Chunk schema (shared by all modalities):
    uid, type, source_name, source_path, source_uri, location,
    file_path (media used for embedding), content / transcript,
    start, end, page, rows, preview
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import mimetypes
import os
import re
import subprocess

import numpy as np
import sys
from PIL import Image
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple
from urllib.parse import quote

SEARCH_DIR = Path(__file__).resolve().parent
ROOT = SEARCH_DIR.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from search_engine.config import (  # noqa: E402
    AUDIO_EXT,
    IMAGE_EXT,
    TABLE_EXT,
    TEXT_EXT,
    VIDEO_EXT,
    write_jsonl_atomic,
)

DEFAULT_CHUNK_CHARS = 800
DEFAULT_CHUNK_OVERLAP = 100
DEFAULT_ROWS_PER_CHUNK = 12
DEFAULT_WINDOW_SEC = 15.0


def _uid(*parts: Any) -> str:
    return hashlib.sha1("|".join(str(p) for p in parts).encode("utf-8")).hexdigest()[:20]


def make_uid(source: Path, chunk: Dict[str, Any]) -> str:
    """Stable chunk id derived from the *real* source path and chunk fields.

    Subset builds must use the original source path (not a temporary copy),
    otherwise every rebuild yields a new uid and appends duplicate vectors.
    """
    return _uid(
        Path(source).resolve(),
        chunk["type"],
        chunk.get("location"),
        chunk.get("preview"),
    )


def source_uri(path: Path) -> str:
    """HTTP URI served by the API's /media static mount."""
    try:
        rel = path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return "file:///" + quote(path.resolve().as_posix())
    return "/media/" + quote(rel)


def _base_record(source: Path, chunk_type: str, **extra: Any) -> Dict[str, Any]:
    record: Dict[str, Any] = {
        "type": chunk_type,
        "source_name": source.name,
        "source_path": source.resolve().as_posix(),
        "source_uri": source_uri(source),
        "location": {},
        "preview": "",
    }
    record.update(extra)
    return record


def chunk_text(source: Path, chunk_chars: int, overlap: int) -> List[Dict[str, Any]]:
    text = source.read_text(encoding="utf-8", errors="replace")
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_chars, len(text))
        segment = text[start:end].strip()
        if segment:
            chunks.append(
                _base_record(
                    source, "text",
                    content=segment,
                    location={"char_start": start, "char_end": end},
                    preview=segment[:120],
                )
            )
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


def chunk_table(source: Path, rows_per_chunk: int) -> List[Dict[str, Any]]:
    import pandas as pd

    if source.suffix.lower() in {".csv", ".tsv"}:
        frame = pd.read_csv(source, sep="\t" if source.suffix.lower() == ".tsv" else ",")
    else:
        frame = pd.read_excel(source)
    chunks = []
    for start in range(0, len(frame), rows_per_chunk):
        part = frame.iloc[start:start + rows_per_chunk]
        lines = [f"表格 {source.name}，列名：{', '.join(map(str, frame.columns))}"]
        for offset, (_, row) in enumerate(part.iterrows(), start=start):
            values = " | ".join(f"{col}={row[col]}" for col in frame.columns)
            lines.append(f"第 {offset + 1} 行：{values}")
        text = "\n".join(lines)
        chunks.append(
            _base_record(
                source, "table",
                content=text,
                location={"row_start": start + 1, "row_end": min(start + rows_per_chunk, len(frame))},
                preview=text[:160],
            )
        )
    return chunks


def chunk_image(source: Path, cache_dir: Path) -> List[Dict[str, Any]]:
    # Embedding copies are downscaled to 512px; source_uri/source_path keep
    # pointing at the original high-resolution file.
    thumb_dir = cache_dir / "image"
    thumb_dir.mkdir(parents=True, exist_ok=True)
    thumb = thumb_dir / f"{source.stem}_512.jpg"
    try:
        if not _cache_fresh(thumb, source):
            with Image.open(source) as img:
                img = img.convert("RGB")
                img.thumbnail((512, 512), Image.LANCZOS)
                img.save(thumb, quality=85)
        embed_path = thumb.resolve().as_posix()
    except Exception:
        embed_path = source.resolve().as_posix()
    return [
        _base_record(
            source, "image",
            file_path=embed_path,
            location={"page": 1},
            preview=source.name,
        )
    ]


def media_duration(path: Path) -> float:
    cmd = ["ffprobe", "-v", "error", "-show_entries", "format=duration",
           "-of", "default=nw=1:nk=1", str(path)]
    try:
        return float(subprocess.check_output(cmd, text=True).strip())
    except Exception:
        return 0.0


MODELSCOPE_WHISPER = {
    "tiny": "pengzhendong/faster-whisper-tiny",
    "small": "pengzhendong/faster-whisper-small",
    "medium": "pengzhendong/faster-whisper-medium",
    "large-v3": "pengzhendong/faster-whisper-large-v3",
}


def _patch_whisper_audio_decoder() -> None:
    """Use ffmpeg instead of PyAV for audio decoding.

    faster-whisper 1.2 calls av.open(..., metadata_errors="ignore"), which
    breaks with newer PyAV builds. ffmpeg is already a project dependency.
    """

    def decode_audio_ffmpeg(input_file, sampling_rate: int = 16000):
        cmd = [
            "ffmpeg", "-v", "error", "-i", str(input_file),
            "-f", "f32le", "-ac", "1", "-ar", str(sampling_rate), "pipe:1",
        ]
        raw = subprocess.check_output(cmd)
        return np.frombuffer(raw, dtype="<f4").copy()

    try:
        import faster_whisper.audio as fw_audio
        import faster_whisper.transcribe as fw_transcribe

        fw_audio.decode_audio = decode_audio_ffmpeg
        fw_transcribe.decode_audio = decode_audio_ffmpeg
    except Exception:
        pass


class ASR:
    """Transcription with timestamps.

    Default backend is ModelScope (domestic access; no Hugging Face needed).
    Falls back to an already cached local model, then DashScope Qwen3-ASR-Flash
    with proportional timestamp estimation. Never silently drops content.
    """

    def __init__(self, model_size: str = "small", device: str = "auto"):
        self.model = None
        self.sense_model = None
        self.sense_postprocess = None
        self.error: Optional[str] = None
        self.backend = "local"
        self.model_source = model_size
        self.model_size = model_size
        self.lang = os.environ.get("VRAG_ASR_LANG", "zh")
        preferred = os.environ.get("VRAG_ASR_BACKEND", "sensevoice").lower()
        use_cuda = device == "cuda" or (
            device == "auto" and os.environ.get("VRAG_ASR_DEVICE", "cuda") == "cuda"
        )

        # Primary: SenseVoiceSmall from ModelScope via FunASR (best Chinese).
        if preferred in ("sensevoice", "auto"):
            self._init_sensevoice(use_cuda)

        # Fallback: faster-whisper with ModelScope weights.
        if self.sense_model is None:
            try:
                from faster_whisper import WhisperModel

                _patch_whisper_audio_decoder()
                candidates = []
                if preferred in ("modelscope", "auto", "sensevoice") and model_size in MODELSCOPE_WHISPER:
                    try:
                        from modelscope import snapshot_download

                        model_id = MODELSCOPE_WHISPER[model_size]
                        candidates.append((snapshot_download(model_id), "modelscope:" + model_id))
                    except Exception as exc:
                        self.error = f"ModelScope download failed: {exc}"
                candidates.append((model_size, "local-cache:" + model_size))

                for path_or_name, source in candidates:
                    for dev, ctype in [
                        ("cuda" if use_cuda else "cpu", "float16" if use_cuda else "int8"),
                        ("cpu", "int8"),
                    ]:
                        try:
                            self.model = WhisperModel(path_or_name, device=dev, compute_type=ctype)
                            self.model_source = source
                            break
                        except Exception as exc:
                            self.error = str(exc)
                    if self.model is not None:
                        break
                if self.model is not None:
                    self.backend = "local"
            except Exception as exc:
                self.error = str(exc)

        if self.sense_model is None and self.model is None and os.environ.get("DASHSCOPE_API_KEY"):
            self.backend = "dashscope"
        if self.sense_model is not None:
            self.model_source = "modelscope:iic/SenseVoiceSmall"
        print(f"[INFO] ASR backend: {self.backend} ({self.model_source})")

    def cache_key(self, path: Path) -> str:
        """Fingerprint for caching transcription results (size + mtime + backend)."""
        try:
            st = path.stat()
            fp = f"{st.st_size}:{st.st_mtime_ns}"
        except OSError:
            fp = "missing"
        raw = f"{path.resolve()}|{fp}|{self.backend}|{self.model_source}|{self.model_size}|{self.lang}"
        return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:24]

    def _init_sensevoice(self, use_cuda: bool) -> None:
        try:
            from funasr import AutoModel
            from funasr.utils.postprocess_utils import rich_transcription_postprocess

            self.sense_model = AutoModel(
                model=os.environ.get("VRAG_SENSEVOICE_MODEL", "iic/SenseVoiceSmall"),
                vad_model="fsmn-vad",
                vad_kwargs={"max_single_segment_time": 30000},
                device="cuda" if use_cuda else "cpu",
                disable_pbar=True,
                disable_update=True,
            )
            self.sense_postprocess = None  # custom tag stripping keeps the transcript
            self.backend = "sensevoice"
        except Exception as exc:
            self.error = f"SenseVoice unavailable: {exc}"
            self.sense_model = None

    def _sensevoice_transcribe(self, path: Path) -> Tuple[List[Dict[str, Any]], str]:
        try:
            result = self.sense_model.generate(
                input=str(path),
                language=self.lang,
                use_itn=True, batch_size_s=60, merge_vad=True, merge_length_s=15,
            )
        except Exception as exc:
            return [], f"SenseVoice transcription failed: {exc}"
        if not result:
            return [], ""
        entry = result[0]

        def clean(raw: str) -> str:
            # SenseVoice emits <|zh|><|NEUTRAL|><|BGM|> style tags. Strip them
            # but keep acoustic-event hints as searchable text.
            tags = re.findall(r"<\|([A-Za-z0-9]+)\|>", raw)
            events = {"BGM": "背景音乐", "Music": "音乐", "Applause": "掌声", "Laughter": "笑声"}
            hints = [events[t] for t in tags if t in events]
            body = re.sub(r"<\|[^|]+\|>", "", raw).strip()
            return ("[" + "、".join(hints) + "] " if hints else "") + body

        # FunASR VAD pipeline returns precise millisecond segments.
        if entry.get("sentence_info"):
            segments = [
                {
                    "start": round(float(s["start"]) / 1000.0, 2),
                    "end": round(float(s["end"]) / 1000.0, 2),
                    "text": clean(s.get("sentence", "")).strip(),
                }
                for s in entry["sentence_info"]
            ]
            segments = [s for s in segments if s["text"]]
            if segments:
                return segments, ""

        # Fallback: one utterance, estimate timestamps proportionally.
        text = clean(entry.get("text", "")).strip()
        duration = media_duration(path)
        if not text:
            return [], ""
        if not duration:
            return [{"start": 0.0, "end": 0.0, "text": text}], ""
        sentences = [s.strip() for s in text.replace("。", "。\n").split("\n") if s.strip()] or [text]
        total = sum(len(s) for s in sentences) or 1
        cursor = 0.0
        segments = []
        for sentence in sentences:
            span = duration * len(sentence) / total
            segments.append({
                "start": round(cursor, 2), "end": round(cursor + span, 2),
                "text": sentence, "estimated": True,
            })
            cursor += span
        return segments, ""

    def _dashscope_transcribe(self, path: Path) -> Tuple[List[Dict[str, Any]], str]:
        import requests

        api_key = os.environ.get("DASHSCOPE_API_KEY")
        if not api_key:
            return [], "No ASR backend available"
        mime = mimetypes.guess_type(path.name)[0] or "audio/mpeg"
        data_uri = f"data:{mime};base64," + base64.b64encode(path.read_bytes()).decode("ascii")
        try:
            response = requests.post(
                "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions",
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                json={
                    "model": "qwen3-asr-flash",
                    "messages": [{
                        "role": "user",
                        "content": [{"type": "input_audio", "input_audio": {"data": data_uri}}],
                    }],
                },
                timeout=180,
            )
            response.raise_for_status()
            text = response.json()["choices"][0]["message"]["content"].strip()
        except Exception as exc:
            return [], f"DashScope ASR failed: {exc}"

        # Qwen3-ASR-Flash returns text without timestamps. Estimate segment
        # boundaries by character share so video/audio hits still have a
        # seekable location; mark them as estimated in the chunk record.
        duration = media_duration(path)
        if not duration or not text:
            return ([{"start": 0.0, "end": duration, "text": text}] if text else []), ""
        sentences = [s.strip() for s in text.replace("。", "。\n").split("\n") if s.strip()]
        total_chars = sum(len(s) for s in sentences) or 1
        cursor = 0.0
        segments = []
        for sentence in sentences:
            span = duration * len(sentence) / total_chars
            segments.append({
                "start": round(cursor, 2),
                "end": round(cursor + span, 2),
                "text": sentence,
                "estimated": True,
            })
            cursor += span
        return segments, ""

    def transcribe(self, path: Path) -> Tuple[List[Dict[str, Any]], str]:
        errors = []
        if self.sense_model is not None:
            segments, error = self._sensevoice_transcribe(path)
            if segments:
                return segments, ""
            if error:
                errors.append(error)
        if self.model is not None:
            try:
                segments, _ = self.model.transcribe(
                    str(path), language=None, vad_filter=True, beam_size=5
                )
                result = [
                    {"start": float(seg.start), "end": float(seg.end), "text": seg.text.strip()}
                    for seg in segments
                ]
                if result:
                    return result, ""
            except Exception as exc:
                errors.append(str(exc))
        if self.backend == "dashscope" or (not self.sense_model and not self.model):
            segments, error = self._dashscope_transcribe(path)
            if segments:
                return segments, ""
            if error:
                errors.append(error)
        return [], "ASR unavailable: " + "; ".join(errors + [str(self.error)])


def _window_segments(segments: List[Dict[str, Any]], window: float) -> List[Tuple[float, float, str]]:
    if not segments:
        return []
    windows: List[Tuple[float, float, str, bool]] = []
    win_start = segments[0]["start"]
    texts: List[str] = []
    win_end = win_start
    estimated = False
    for seg in segments:
        if seg["start"] - win_start >= window and texts:
            windows.append((win_start, win_end, " ".join(texts).strip(), estimated))
            win_start = seg["start"]
            texts = []
            estimated = False
        texts.append(seg["text"])
        estimated = estimated or bool(seg.get("estimated"))
        win_end = seg["end"]
    if texts:
        windows.append((win_start, win_end, " ".join(texts).strip(), estimated))
    return windows


def _cache_fresh(cache_path: Path, source: Path) -> bool:
    """Reuse a cached derivative only if it is at least as new as its source."""
    try:
        return (
            cache_path.is_file()
            and cache_path.stat().st_mtime >= source.stat().st_mtime
        )
    except OSError:
        return False


def _transcribe_cached(
    asr: "ASR", source: Path, cache_dir: Path
) -> Tuple[List[Dict[str, Any]], str]:
    """Transcribe with a persistent per-file cache (incremental builds skip ASR)."""
    key = asr.cache_key(source)
    cache_file = cache_dir / "asr" / f"{key}.json"
    if cache_file.is_file():
        try:
            payload = json.loads(cache_file.read_text(encoding="utf-8"))
            return payload.get("segments", []), payload.get("error", "")
        except (OSError, ValueError):
            pass
    segments, error = asr.transcribe(source)
    if not error:
        try:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            tmp = cache_file.with_name(cache_file.name + f".{os.getpid()}.tmp")
            tmp.write_text(
                json.dumps({"segments": segments, "error": ""}, ensure_ascii=False),
                encoding="utf-8",
            )
            os.replace(tmp, cache_file)
        except OSError as exc:
            print(f"[WARN] ASR cache write failed for {source.name}: {exc}")
    return segments, error


def _ffmpeg_clip(source: Path, start: float, end: float, out_path: Path) -> bool:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if _cache_fresh(out_path, source):
        return True
    duration = max(0.5, end - start)
    cmd = [
        "ffmpeg", "-y", "-v", "error", "-ss", f"{start:.2f}", "-i", str(source),
        "-t", f"{duration:.2f}", "-vf", "scale=512:-2",
        "-c:v", "libx264", "-preset", "veryfast",
        "-crf", "30", "-c:a", "aac", "-b:a", "64k",
        "-movflags", "+faststart", str(out_path),
    ]
    try:
        subprocess.run(cmd, check=True, timeout=300)
        return True
    except Exception as exc:
        print(f"[WARN] ffmpeg clip failed for {source.name} [{start:.1f}-{end:.1f}]: {exc}")
        return False


def _ffmpeg_audio_clip(source: Path, start: float, end: float, out_path: Path) -> bool:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if _cache_fresh(out_path, source):
        return True
    duration = max(0.5, end - start)
    cmd = [
        "ffmpeg", "-y", "-v", "error", "-ss", f"{start:.2f}", "-i", str(source),
        "-t", f"{duration:.2f}", "-vn", "-ac", "1", "-ar", "16000",
        "-c:a", "pcm_s16le", str(out_path),
    ]
    try:
        subprocess.run(cmd, check=True, timeout=300)
        return True
    except Exception as exc:
        print(f"[WARN] ffmpeg audio clip failed for {source.name}: {exc}")
        return False


def chunk_audio(source: Path, asr: ASR, cache_dir: Path, window: float) -> List[Dict[str, Any]]:
    segments, error = _transcribe_cached(asr, source, cache_dir)
    if error:
        print(f"[WARN] {error}; falling back to filename-based audio chunks")
    windows = _window_segments(segments, window)
    if not windows:
        windows = [(0.0, min(media_duration(source) or window, window), "", False)]
    chunks = []
    for start, end, transcript, estimated in windows:
        text = transcript or f"音频片段：{source.name}，{start:.0f} 秒至 {end:.0f} 秒"
        loc = {"start": round(start, 2), "end": round(end, 2)}
        if estimated:
            loc["timestamp_estimated"] = True
        clip = cache_dir / "audio" / f"{source.stem}__{int(start):05d}_{int(end):05d}.wav"
        if not _ffmpeg_audio_clip(source, start, end, clip):
            continue
        chunks.append(
            _base_record(
                source, "audio",
                file_path=clip.resolve().as_posix(),
                content=text,
                transcript=transcript,
                start=round(start, 2), end=round(end, 2),
                location=loc,
                preview=text[:160],
            )
        )
    return chunks


def chunk_video(source: Path, asr: ASR, cache_dir: Path, window: float) -> List[Dict[str, Any]]:
    segments, error = _transcribe_cached(asr, source, cache_dir)
    if error:
        print(f"[WARN] video ASR: {error}")
    windows = _window_segments(segments, window)
    if not windows:
        # No speech: split by uniform windows using ffprobe duration.
        cmd = ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", str(source)]
        try:
            duration = float(subprocess.check_output(cmd, text=True).strip())
        except Exception:
            duration = window
        windows = [(s, min(s + window, duration), "", False) for s in range(0, int(duration), int(window))]
        if not windows:
            windows = [(0.0, min(duration or window, window), "", False)]

    chunks = []
    for start, end, transcript, estimated in windows:
        clip_name = f"{source.stem}__{int(start):05d}_{int(end):05d}.mp4"
        clip = cache_dir / "video" / clip_name
        if not _ffmpeg_clip(source, start, end, clip):
            continue
        text = f"视频 {source.name}，{start:.0f}-{end:.0f} 秒。" + (f" 旁白：{transcript}" if transcript else "")
        chunks.append(
            _base_record(
                source, "video",
                file_path=clip.resolve().as_posix(),
                content=text,
                transcript=transcript,
                start=round(start, 2), end=round(end, 2),
                location={
                    "start": round(start, 2),
                    "end": round(end, 2),
                    **({"timestamp_estimated": True} if estimated else {}),
                },
                preview=text[:180],
            )
        )
    return chunks


def ingest(
    input_dir: Path,
    output_jsonl: Path,
    asr_model: str = "small",
    window: float = DEFAULT_WINDOW_SEC,
    chunk_chars: int = DEFAULT_CHUNK_CHARS,
    rows_per_chunk: int = DEFAULT_ROWS_PER_CHUNK,
    indexed_at: Optional[int] = None,
    files: Optional[Iterable[Path]] = None,
) -> List[Dict[str, Any]]:
    input_dir = Path(input_dir).resolve()
    output_jsonl = Path(output_jsonl)
    cache_dir = output_jsonl.parent / ".chunks"
    cache_dir.mkdir(parents=True, exist_ok=True)

    asr: Optional[ASR] = None
    all_chunks: List[Dict[str, Any]] = []
    if files is not None:
        # Subset build: process only the requested files, using their real
        # paths so uid/transcription caches stay consistent with full builds.
        files = sorted(
            {
                Path(p).resolve()
                for p in files
                if Path(p).is_file() and not Path(p).name.startswith(".")
            },
            key=lambda p: str(p).lower(),
        )
    else:
        files = sorted(p for p in input_dir.rglob("*") if p.is_file() and not p.name.startswith("."))
    for file in files:
        ext = file.suffix.lower()
        try:
            if ext in TEXT_EXT:
                chunks = chunk_text(file, chunk_chars, DEFAULT_CHUNK_OVERLAP)
            elif ext in TABLE_EXT:
                chunks = chunk_table(file, rows_per_chunk)
            elif ext in IMAGE_EXT:
                chunks = chunk_image(file, cache_dir)
            elif ext in AUDIO_EXT or ext in VIDEO_EXT:
                if asr is None:
                    asr = ASR(asr_model)
                chunks = chunk_audio(file, asr, cache_dir, window) if ext in AUDIO_EXT else chunk_video(file, asr, cache_dir, window)
            else:
                continue
        except Exception as exc:
            print(f"[WARN] Failed to chunk {file}: {exc}")
            continue

        for chunk in chunks:
            chunk["uid"] = make_uid(file, chunk)
            if indexed_at is not None:
                chunk["indexed_at"] = int(indexed_at)
            all_chunks.append(chunk)
        print(f"  {file.name}: {len(chunks)} chunk(s)")
        if not chunks:
            print(f"[WARN] No chunks produced for {file.name}")

    write_jsonl_atomic(output_jsonl, all_chunks)
    print(f"Ingested {len(all_chunks)} chunks from {input_dir} -> {output_jsonl}")
    return all_chunks


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Chunk a multimodal corpus into embedding-ready JSONL")
    parser.add_argument("--input", default="search_engine/corpus/all")
    parser.add_argument("--output", default="search_engine/corpus/all_index/chunks.jsonl")
    parser.add_argument("--asr-model", default="small")
    parser.add_argument("--window", type=float, default=DEFAULT_WINDOW_SEC)
    args = parser.parse_args()
    ingest(
        ROOT / args.input if not Path(args.input).is_absolute() else args.input,
        ROOT / args.output if not Path(args.output).is_absolute() else args.output,
        args.asr_model,
        args.window,
    )
