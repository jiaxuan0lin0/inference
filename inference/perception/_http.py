"""Shared JSON and image encoding for the lab's perception services."""

import base64
from io import BytesIO

import numpy as np
from PIL import Image
import requests


def encode_bytes(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def encode_rgb(rgb: np.ndarray) -> str:
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8 or not rgb.size:
        raise ValueError("Expected a nonempty HxWx3 uint8 RGB image")
    stream = BytesIO()
    Image.fromarray(rgb).save(stream, format="PNG")
    return encode_bytes(stream.getvalue())


def post_json(url: str, payload: dict, timeout: float) -> dict:
    response = requests.post(url, json=payload, timeout=(10, timeout))
    response.raise_for_status()
    result = response.json()
    if not isinstance(result, dict):
        raise ValueError(f"Expected a JSON object from {url}")
    return result
