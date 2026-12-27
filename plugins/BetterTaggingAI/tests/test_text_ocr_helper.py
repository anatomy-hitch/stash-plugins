import importlib.util
import pathlib
import sys
import types
import unittest
from unittest.mock import patch


def _load_helper():
    rapidocr = types.ModuleType("rapidocr")
    rapidocr.RapidOCR = lambda: object()
    rapidocr.__version__ = "test"
    langdetect = types.ModuleType("langdetect")
    langdetect.DetectorFactory = type("DetectorFactory", (), {"seed": 0})
    langdetect.LangDetectException = type("LangDetectException", (Exception,), {})
    langdetect.detect = lambda text: "en"
    path = pathlib.Path(__file__).resolve().parents[1] / "text-semantics-ocr" / "text_ocr_helper.py"
    spec = importlib.util.spec_from_file_location("text_ocr_helper_test", path)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {"rapidocr": rapidocr, "langdetect": langdetect}):
        spec.loader.exec_module(module)
    return module


class TextOcrHelperTests(unittest.TestCase):
    def test_asr_health_reports_missing_and_installed_package(self):
        helper = _load_helper()
        with patch.dict(sys.modules, {"faster_whisper": None}):
            self.assertFalse(helper._asr_ready())
        with patch.dict(sys.modules, {"faster_whisper": types.ModuleType("faster_whisper")}):
            self.assertTrue(helper._asr_ready())

    def test_transcriber_loads_selected_cpu_model_once(self):
        helper = _load_helper()
        calls = []

        class Model:
            def __init__(self, *args, **kwargs):
                calls.append((args, kwargs))

        package = types.ModuleType("faster_whisper")
        package.WhisperModel = Model
        helper.ASR_MODEL_SIZE = "tiny"
        helper.ASR_ENGINE = None
        with patch.dict(sys.modules, {"faster_whisper": package}):
            first = helper._transcriber()
            second = helper._transcriber()

        self.assertIs(first, second)
        self.assertEqual(calls, [(('tiny',), {"device": "cpu", "compute_type": "int8"})])


if __name__ == "__main__":
    unittest.main()
