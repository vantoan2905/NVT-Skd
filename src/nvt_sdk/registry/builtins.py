"""Built-in core kinds backed by NVT-Core."""
import importlib.util
import shutil
from functools import partial
from collections.abc import Mapping
from typing import Any

from nvt_ocr_core import OCRConfig, OCRCore, ProviderUnavailableError

from .core_kind import CoreKind


def create_core(kind: str, **options: Any) -> OCRCore:
    config = OCRConfig(
        provider=kind,
        language=options.pop("language", None),
        device=options.pop("device", "cpu"),
        options=options,
    )
    return OCRCore(config)


def _check_tesseract(options: Mapping[str, Any]) -> None:
    executable = options.get("executable", "tesseract")
    if shutil.which(executable) is None:
        raise ProviderUnavailableError(f"Tesseract executable was not found: {executable}")


def _check_paddle(options: Mapping[str, Any]) -> None:
    if importlib.util.find_spec("paddleocr") is None:
        raise ProviderUnavailableError("Install nvt-ocr-local[paddle] to use PaddleOCR")


BUILTIN_KINDS = (
    CoreKind("tesseract", partial(create_core, "tesseract"), _check_tesseract, "Tesseract CLI (CPU)"),
    CoreKind("paddleocr", partial(create_core, "paddleocr"), _check_paddle, "PaddleOCR 3.x"),
    CoreKind("marker", partial(create_core, "marker"), description="Marker PDF"),
)
