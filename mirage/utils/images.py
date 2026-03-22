"""Image handling utilities."""

import io
import base64
from typing import List, Optional, Union
from pathlib import Path


def encode_image_to_base64(image_bytes: bytes) -> str:
    """Encode image bytes to base64 string."""
    return base64.b64encode(image_bytes).decode("utf-8")


def decode_base64_to_image(base64_string: str) -> bytes:
    """Decode base64 string to image bytes."""
    return base64.b64decode(base64_string)


def image_to_bytes(image, format: str = "PNG") -> bytes:
    """Convert PIL Image to bytes."""
    buffer = io.BytesIO()
    image.save(buffer, format=format)
    return buffer.getvalue()


def bytes_to_image(image_bytes: bytes):
    """Convert bytes to PIL Image."""
    from PIL import Image
    return Image.open(io.BytesIO(image_bytes))


def create_black_image(width: int = 512, height: int = 512) -> bytes:
    """Create a black image of specified size."""
    from PIL import Image
    img = Image.new("RGB", (width, height), color=(128, 128, 128))
    return image_to_bytes(img, format="PNG")


def detect_image_type(image_bytes: bytes) -> str:
    """Detect image MIME type from magic bytes."""
    if image_bytes[:8] == b'\x89PNG\r\n\x1a\n':
        return "image/png"
    elif image_bytes[:2] == b'\xff\xd8':
        return "image/jpeg"
    elif image_bytes[:6] in (b'GIF87a', b'GIF89a'):
        return "image/gif"
    elif image_bytes[:4] == b'RIFF' and image_bytes[8:12] == b'WEBP':
        return "image/webp"
    return "image/jpeg"  # default


def extract_video_frames(
    video_path: Union[str, Path],
    max_frames: int = 50,
    output_format: str = "PNG",
) -> List[bytes]:
    """
    Extract frames from a video file.
    
    If the video has more than max_frames, uniformly sample max_frames.
    Returns a list of image bytes.
    """
    try:
        import cv2
    except ImportError:
        raise ImportError("opencv-python is required for video processing. Install with: pip install opencv-python")
    
    from PIL import Image
    
    video_path = str(video_path)
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")
    
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    if total_frames <= 0:
        raise ValueError(f"Could not determine frame count for: {video_path}")
    
    # Determine which frames to extract
    if total_frames <= max_frames:
        frame_indices = list(range(total_frames))
    else:
        # Uniformly sample max_frames
        step = total_frames / max_frames
        frame_indices = [int(i * step) for i in range(max_frames)]
    
    frames = []
    for frame_idx in frame_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        
        if ret:
            # Convert BGR to RGB
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(frame_rgb)
            frames.append(image_to_bytes(pil_image, format=output_format))
    
    cap.release()
    return frames


def load_image_from_path(image_path: Union[str, Path]) -> bytes:
    """Load an image from a file path and return as bytes."""
    with open(image_path, "rb") as f:
        return f.read()


def load_images_from_paths(image_paths: List[Union[str, Path]]) -> List[bytes]:
    """Load multiple images from file paths."""
    return [load_image_from_path(p) for p in image_paths]
