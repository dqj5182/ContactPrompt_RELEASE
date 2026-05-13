import cv2
import base64
import numpy as np


def encode_llm_image(img_bgr, size=512, jpeg_quality=90):
    if img_bgr.dtype in (np.float32, np.float64):
        if img_bgr.max() <= 1.0:
            img_bgr = (img_bgr * 255.0).clip(0, 255).astype(np.uint8)
        else:
            img_bgr = img_bgr.clip(0, 255).astype(np.uint8)
    elif img_bgr.dtype != np.uint8:
        img_bgr = img_bgr.clip(0, 255).astype(np.uint8)

    img_rgb = img_bgr
    img_rgb = cv2.resize(img_rgb, (size, size), interpolation=cv2.INTER_AREA)

    encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality]
    success, buffer = cv2.imencode(".jpg", img_rgb, encode_param)

    if not success:
        raise ValueError("Failed to JPEG-encode image for LLM input.")

    return base64.b64encode(buffer).decode("utf-8")