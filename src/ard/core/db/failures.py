"""The stored reason of a failed recording: JSON in ``recordings.error_msg``; LLD §6.4, ADR-0033."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

__all__ = ["ERROR_MSG_MAX", "Failure", "Stage", "dump_failure", "load_failure"]

Stage = Literal["transcription", "embedding"]

ERROR_MSG_MAX = 2000  # characters of ``detail``


@dataclass(frozen=True)
class Failure:
    """Stage, error code and params (for the Polish message) and the technical detail."""

    stage: str | None
    code: str | None
    params: Mapping[str, Any] = field(default_factory=dict)
    detail: str = ""


def _scalar(value: object) -> object:
    if value is None or isinstance(value, bool | int | str):
        return value
    if isinstance(value, float) and math.isfinite(value):
        return value
    return str(value)


def dump_failure(failure: Failure) -> str:
    text = json.dumps(
        {
            "stage": failure.stage,
            "code": failure.code,
            "params": {str(k): _scalar(v) for k, v in failure.params.items()},
            "detail": failure.detail[:ERROR_MSG_MAX],
        },
        ensure_ascii=False,
        allow_nan=False,
    )
    # A lone surrogate cannot be stored; as \\udcXX it is a valid JSON escape.
    return text.encode("utf-8", "backslashreplace").decode("utf-8")


def load_failure(text: str | None) -> Failure:
    """The stored reason; never raises: any other text (older databases) becomes ``detail``."""
    legacy = Failure(stage=None, code=None, params={}, detail=text or "")
    try:
        data = json.loads(text or "")
    except (ValueError, RecursionError):
        return legacy
    if not isinstance(data, dict) or not {"stage", "code", "params", "detail"} <= data.keys():
        return legacy
    stage, code, params, detail = data["stage"], data["code"], data["params"], data["detail"]
    if not (
        (stage is None or isinstance(stage, str))
        and (code is None or isinstance(code, str))
        and isinstance(params, dict)
        and isinstance(detail, str)
    ):
        return legacy
    return Failure(stage=stage, code=code, params=params, detail=detail)
