"""Small, independent RapidOCR service for Better Organizing AI Text Semantics."""
import base64
import json
import os
import sys
import tempfile
import threading
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

if sys.stdout is None or sys.stderr is None:
    try:
        _log = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "text-semantics-ocr.log"), "a", buffering=1, encoding="utf-8")
        sys.stdout = sys.stderr = _log
    except OSError:
        pass

from rapidocr import RapidOCR
from langdetect import DetectorFactory, LangDetectException, detect

DetectorFactory.seed = 0

PORT = int(os.environ.get("TEXT_OCR_PORT", "11536"))
HOST = os.environ.get("TEXT_OCR_HOST", "127.0.0.1")
if "--host" in sys.argv:
    HOST = sys.argv[sys.argv.index("--host") + 1]
if "--port" in sys.argv:
    PORT = int(sys.argv[sys.argv.index("--port") + 1])
MAX_BODY = 256 * 1024 * 1024
ENGINE = RapidOCR()
ENGINE_LOCK = threading.Lock()
ASR_MODEL_SIZE = "base"
ASR_ENGINE = None
ASR_WORKERS = 1
ASR_INIT_LOCK = threading.Lock()


def _asr_ready():
    try:
        import faster_whisper  # noqa: F401
        return True
    except Exception:
        return False


def _detect_language(text):
    value = str(text or "").strip()
    if len(value) < 10:
        return ""
    try:
        return detect(value)
    except LangDetectException:
        return ""


def _prepare_pyav_compatibility():
    """Drop Faster-Whisper's optional metadata_errors kw when newer PyAV rejects it."""
    import av

    original_open = av.open
    try:
        container = original_open(os.devnull, mode="r", metadata_errors="ignore")
    except TypeError as exc:
        if "metadata_errors" not in str(exc):
            raise

        def open_compatible(*args, **kwargs):
            kwargs.pop("metadata_errors", None)
            return original_open(*args, **kwargs)

        av.open = open_compatible
        print("text-semantics-ocr: PyAV does not support metadata_errors; using its default metadata handling.",
              flush=True)
    except Exception:
        # PyAV accepted the argument and rejected the empty null device as media.
        pass
    else:
        container.close()


def _transcriber(workers=None):
    global ASR_ENGINE, ASR_WORKERS
    requested = max(1, int(workers or ASR_WORKERS or 1))
    with ASR_INIT_LOCK:
        if ASR_ENGINE is None or ASR_WORKERS != requested:
            _prepare_pyav_compatibility()
            from faster_whisper import WhisperModel
            cpu_threads = max(1, (os.cpu_count() or requested) // requested)
            print("text-semantics-ocr: loading Faster-Whisper %s for %d parallel scene(s) (%d CPU thread(s) each)." %
                  (ASR_MODEL_SIZE, requested, cpu_threads), flush=True)
            ASR_ENGINE = WhisperModel(ASR_MODEL_SIZE, device="cpu", compute_type="int8",
                                      num_workers=requested, cpu_threads=cpu_threads)
            ASR_WORKERS = requested
    return ASR_ENGINE


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        print("text-semantics-ocr: " + (fmt % args), flush=True)

    def send_json(self, status, value):
        data = json.dumps(value, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/health":
            import rapidocr
            self.send_json(200, {"ok": True, "rapidocr": True,
                                 "langdetect": True,
                                 "faster_whisper": _asr_ready(),
                                 "asr_model": ASR_MODEL_SIZE,
                                 "asr_workers": ASR_WORKERS,
                                 "version": str(getattr(rapidocr, "__version__", "installed"))})
        else:
            self.send_json(404, {"error": "not found"})

    def do_POST(self):
        if self.path == "/asr/warmup":
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > 1024:
                return self.send_json(400, {"error": "warmup request is empty or too large"})
            try:
                request = json.loads(self.rfile.read(length).decode("utf-8"))
                workers = max(1, int(request.get("workers") or 1))
                _transcriber(workers)
                return self.send_json(200, {"ok": True, "asr_model": ASR_MODEL_SIZE,
                                            "asr_workers": ASR_WORKERS})
            except Exception as exc:
                self.log_message("model warmup failed: %s", exc)
                traceback.print_exc()
                return self.send_json(500, {"error": str(exc)})
        if self.path == "/detect":
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > MAX_BODY:
                return self.send_json(413, {"error": "request body is empty or too large"})
            try:
                request = json.loads(self.rfile.read(length).decode("utf-8"))
                texts = request.get("texts")
                if not isinstance(texts, list):
                    raise ValueError("texts must be a list")
                languages = [_detect_language(text) for text in texts]
                return self.send_json(200, {"languages": languages})
            except Exception as exc:
                return self.send_json(400, {"error": str(exc)})
        if self.path == "/transcribe":
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > MAX_BODY:
                return self.send_json(413, {"error": "audio is empty or too large"})
            path = None
            try:
                with tempfile.NamedTemporaryFile(prefix="text-asr-", suffix=".flac", delete=False) as audio_file:
                    path = audio_file.name
                    remaining = length
                    while remaining:
                        chunk = self.rfile.read(min(1024 * 1024, remaining))
                        if not chunk:
                            raise ValueError("audio upload ended before its declared length")
                        audio_file.write(chunk)
                        remaining -= len(chunk)
                engine = _transcriber()
                segments, info = engine.transcribe(path, beam_size=5, vad_filter=True)
                text = "".join(segment.text for segment in segments).strip()
                language = _detect_language(text) or str(info.language or "")
                return self.send_json(200, {"text": text, "language": language})
            except Exception as exc:
                self.log_message("transcription failed: %s", exc)
                traceback.print_exc()
                return self.send_json(500, {"error": str(exc)})
            finally:
                if path:
                    try:
                        os.unlink(path)
                    except OSError:
                        pass
        if self.path != "/ocr":
            return self.send_json(404, {"error": "not found"})
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0 or length > MAX_BODY:
            return self.send_json(413, {"error": "request body is empty or too large"})
        try:
            request = json.loads(self.rfile.read(length).decode("utf-8"))
            images = request.get("images")
            if not isinstance(images, list):
                raise ValueError("images must be a list")
            results = []
            for encoded in images:
                try:
                    image = base64.b64decode(encoded, validate=True)
                    with ENGINE_LOCK:
                        result = ENGINE(image)
                    lines = getattr(result, "txts", None) or []
                    results.append({"text": "\n".join(str(x).strip() for x in lines if str(x).strip())})
                except Exception as exc:
                    results.append({"text": "", "error": str(exc)})
            self.send_json(200, {"results": results})
        except Exception as exc:
            self.send_json(400, {"error": str(exc)})


if __name__ == "__main__":
    print("Text Semantics RapidOCR listening on %s:%d" % (HOST, PORT), flush=True)
    ThreadingHTTPServer((HOST, PORT), Handler).serve_forever()
