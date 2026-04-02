"""
Preprocessing utilities for different input modalities.
"""

import os
import tempfile
import logging
from typing import List, Optional, Tuple, Union, Any

try:
    from PIL import Image, ImageOps, ImageEnhance
    import numpy as np
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False
    Image = None
    np = None

from src.config.settings import (
    IMAGE_TRANSFORMS,
    AUDIO_MODEL_CONFIG,
    FACE_DETECTION_CONFIG,
)

# Add torch import for audio preprocessing
try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    torch = None

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
#  Face Detection Backends
# ---------------------------------------------------------------------------

def _detect_face_mediapipe(img_rgb: 'np.ndarray') -> Optional[Tuple[int, int, int, int]]:
    """
    Detect the most prominent face using MediaPipe Face Detection.

    Returns (x, y, w, h) of the bounding box or None.
    """
    try:
        import mediapipe as mp

        mp_face = mp.solutions.face_detection
        with mp_face.FaceDetection(
            model_selection=1,  # 1 = full-range model (better for varied distances)
            min_detection_confidence=FACE_DETECTION_CONFIG["mediapipe_confidence"],
        ) as face_detection:
            results = face_detection.process(img_rgb)

            if not results.detections:
                return None

            # Pick the detection with the highest score
            best = max(results.detections, key=lambda d: d.score[0])
            bbox = best.location_data.relative_bounding_box
            h_img, w_img = img_rgb.shape[:2]

            x = int(bbox.xmin * w_img)
            y = int(bbox.ymin * h_img)
            w = int(bbox.width * w_img)
            h = int(bbox.height * h_img)
            return (x, y, w, h)

    except ImportError:
        logger.warning("MediaPipe not installed. Skipping MediaPipe face detection.")
        return None
    except Exception as e:
        logger.warning(f"MediaPipe face detection error: {e}")
        return None


def _detect_face_haar(gray: 'np.ndarray') -> Optional[Tuple[int, int, int, int]]:
    """
    Fallback face detection using OpenCV Haar cascade.

    Returns (x, y, w, h) of the largest face or None.
    """
    try:
        import cv2

        face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        faces = face_cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
        )
        if len(faces) == 0:
            return None
        # Largest face
        x, y, w, h = max(faces, key=lambda r: r[2] * r[3])
        return (int(x), int(y), int(w), int(h))

    except Exception as e:
        logger.warning(f"Haar cascade detection error: {e}")
        return None


# ---------------------------------------------------------------------------
#  Image Enhancement Helpers
# ---------------------------------------------------------------------------

def _apply_clahe(img_bgr: 'np.ndarray') -> 'np.ndarray':
    """Apply CLAHE (Contrast Limited Adaptive Histogram Equalization) to normalise lighting."""
    try:
        import cv2

        lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
        l_channel, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(
            clipLimit=FACE_DETECTION_CONFIG["clahe_clip_limit"],
            tileGridSize=FACE_DETECTION_CONFIG["clahe_grid_size"],
        )
        l_channel = clahe.apply(l_channel)
        lab = cv2.merge([l_channel, a, b])
        return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    except Exception:
        return img_bgr  # return unmodified on failure


def _square_pad_and_resize(img_rgb: 'np.ndarray', target_size: int) -> 'np.ndarray':
    """
    Pad the image to a square (preserving aspect ratio) then resize.
    Uses reflection padding for a more natural look at the borders.
    """
    import cv2

    h, w = img_rgb.shape[:2]
    if h == w:
        return cv2.resize(img_rgb, (target_size, target_size), interpolation=cv2.INTER_LANCZOS4)

    diff = abs(h - w)
    pad1, pad2 = diff // 2, diff - diff // 2

    if h > w:
        # pad width
        padded = cv2.copyMakeBorder(img_rgb, 0, 0, pad1, pad2, cv2.BORDER_REFLECT_101)
    else:
        # pad height
        padded = cv2.copyMakeBorder(img_rgb, pad1, pad2, 0, 0, cv2.BORDER_REFLECT_101)

    return cv2.resize(padded, (target_size, target_size), interpolation=cv2.INTER_LANCZOS4)


# ---------------------------------------------------------------------------
#  Main Entry Point
# ---------------------------------------------------------------------------

def detect_and_preprocess_face(
    image: Union['Image.Image', 'np.ndarray', Any], crop_tightness: float = None
) -> Optional['Image.Image']:
    """
    Detect face in image, crop with generous padding, enhance, and resize.

    Detection chain: MediaPipe → Haar cascade → centre-crop fallback.

    Args:
        image: Input image (PIL Image or numpy array)
        crop_tightness: Override padding around face. If None, uses config default.

    Returns:
        Preprocessed PIL Image or None if preprocessing fails
    """
    if not PIL_AVAILABLE:
        logger.error("PIL (Pillow) not available. Cannot process images.")
        return None

    padding = crop_tightness if crop_tightness is not None else FACE_DETECTION_CONFIG["face_padding"]

    try:
        import cv2

        # --- Convert to OpenCV BGR ---
        if isinstance(image, Image.Image):
            img_array = np.array(image.convert("RGB"))
            img_bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
        elif isinstance(image, np.ndarray):
            img_bgr = image.copy()
            # Ensure 3-channel
            if len(img_bgr.shape) == 2:
                img_bgr = cv2.cvtColor(img_bgr, cv2.COLOR_GRAY2BGR)
        else:
            logger.error(f"Unsupported image type: {type(image)}")
            return _fallback_preprocessing(image)

        # --- Prepare variants for detectors ---
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

        # --- Tier 1: MediaPipe ---
        bbox = _detect_face_mediapipe(img_rgb)

        # --- Tier 2: Haar cascade ---
        if bbox is None:
            logger.info("MediaPipe missed face, trying Haar cascade fallback…")
            bbox = _detect_face_haar(gray)

        # --- Tier 3: Centre-crop fallback ---
        if bbox is None:
            logger.warning("No face detected by any detector. Using centre-crop fallback.")
            return _fallback_preprocessing(image)

        x, y, w, h = bbox

        # --- Add padding ---
        padding_x = int(w * padding)
        padding_y = int(h * padding)

        x1 = max(0, x - padding_x)
        y1 = max(0, y - padding_y)
        x2 = min(img_bgr.shape[1], x + w + padding_x)
        y2 = min(img_bgr.shape[0], y + h + padding_y)

        face_crop_bgr = img_bgr[y1:y2, x1:x2]

        # --- Histogram equalization (CLAHE) ---
        face_crop_bgr = _apply_clahe(face_crop_bgr)

        # --- Convert to RGB ---
        face_crop_rgb = cv2.cvtColor(face_crop_bgr, cv2.COLOR_BGR2RGB)

        # --- Square-pad and resize ---
        target_size = IMAGE_TRANSFORMS["resize"]
        face_resized = _square_pad_and_resize(face_crop_rgb, target_size)

        return Image.fromarray(face_resized)

    except ImportError:
        logger.error(
            "OpenCV not installed. Please install it with: pip install opencv-python"
        )
        return _fallback_preprocessing(image)
    except Exception as e:
        logger.error(f"Error in face detection pipeline: {str(e)}")
        return _fallback_preprocessing(image)


def _fallback_preprocessing(
    image: Union['Image.Image', 'np.ndarray', Any],
) -> Optional['Image.Image']:
    """Fallback preprocessing when face detection fails — centre-crop to square."""
    try:
        if isinstance(image, np.ndarray):
            image = Image.fromarray(image)
        if isinstance(image, Image.Image):
            rgb_pil = image.convert("RGB")
            # Centre-crop to square
            w, h = rgb_pil.size
            short = min(w, h)
            left = (w - short) // 2
            top = (h - short) // 2
            rgb_pil = rgb_pil.crop((left, top, left + short, top + short))
            target_size = IMAGE_TRANSFORMS["resize"]
            resized = rgb_pil.resize(
                (target_size, target_size), Image.Resampling.LANCZOS
            )
            return resized
        return None
    except Exception as e:
        logger.error(f"Fallback preprocessing failed: {str(e)}")
        return None


def preprocess_audio_for_model(audio_bytes: bytes) -> Optional['torch.Tensor']:
    """
    Preprocess audio bytes for wav2vec2 model input using AutoFeatureExtractor.

    Args:
        audio_bytes: Raw audio bytes

    Returns:
        Preprocessed audio tensor ready for wav2vec2 model
    """
    if not TORCH_AVAILABLE:
        logger.error("PyTorch not available. Cannot process audio.")
        return None

    try:
        from transformers import AutoFeatureExtractor
        import librosa

        # Save audio bytes to temporary file
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_file:
            tmp_file.write(audio_bytes)
            tmp_file_path = tmp_file.name

        try:
            # Load and resample audio to target sampling rate
            audio, sr = librosa.load(
                tmp_file_path, sr=AUDIO_MODEL_CONFIG["target_sampling_rate"]
            )
            
            # Ensure it's not too long or too short (though extract_features handles max_length)
            
            # Use AutoFeatureExtractor (same as training)
            feature_extractor = AutoFeatureExtractor.from_pretrained(
                AUDIO_MODEL_CONFIG["model_name"]
            )

            # Calculate max length in samples (5 seconds * 16kHz = 80000 samples)
            max_length = int(
                AUDIO_MODEL_CONFIG["max_duration"]
                * AUDIO_MODEL_CONFIG["target_sampling_rate"]
            )

            # logger.info(f"Audio length: {len(audio)} samples, max_length: {max_length}")

            inputs = feature_extractor(
                audio,
                sampling_rate=AUDIO_MODEL_CONFIG["target_sampling_rate"],
                max_length=max_length,
                truncation=True,
                padding="max_length",
                return_tensors="pt",
            )

            # Return tensor with correct shape for wav2vec2
            # The model expects: [batch_size, sequence_length]
            tensor = inputs.input_values

            return tensor

        finally:
            # Clean up temporary file
            try:
                os.unlink(tmp_file_path)
            except (OSError, PermissionError):
                pass

    except ImportError as e:
        logger.error(f"Required library not installed: {str(e)}")
        # Don't raise, just return None to handle gracefully
        return None
    except Exception as e:
        logger.error(f"Error processing audio: {str(e)}")
        return None


def extract_frames_from_video(video_file, max_frames: int = 5) -> List[Any]:
    """
    Extract frames from video file for vision sentiment analysis.

    Args:
        video_file: Video file object or bytes
        max_frames: Maximum number of frames to extract

    Returns:
        List of PIL Image objects
    """
    try:
        import cv2

        # If bytes, save to temp file
        if isinstance(video_file, bytes):
            with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp_file:
                tmp_file.write(video_file)
                tmp_file_path = tmp_file.name
        elif hasattr(video_file, "getvalue"):
             with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp_file:
                tmp_file.write(video_file.getvalue())
                tmp_file_path = tmp_file.name
        else:
            # Assume it's a file path or similar, but for now we handle bytes/buffers mainly
             return []

        try:
            # Open video with OpenCV
            cap = cv2.VideoCapture(tmp_file_path)

            if not cap.isOpened():
                logger.error("Could not open video file")
                return []

            frames = []
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            
            # Extract frames at strategic intervals
            if total_frames > 0:
                # Select frames: start, 25%, 50%, 75%, end
                frame_indices = [
                    0,
                    int(total_frames * 0.25),
                    int(total_frames * 0.5),
                    int(total_frames * 0.75),
                    total_frames - 1,
                ]
                frame_indices = list(set(frame_indices))  # Remove duplicates
                frame_indices.sort()

                for frame_idx in frame_indices:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                    ret, frame = cap.read()
                    if ret:
                        # Convert BGR to RGB
                        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        # Convert to PIL Image
                        pil_image = Image.fromarray(frame_rgb)
                        frames.append(pil_image)

            cap.release()
            return frames

        finally:
            # Clean up temporary file
            try:
                os.unlink(tmp_file_path)
            except (OSError, PermissionError):
                pass

    except ImportError:
        logger.error("OpenCV not installed.")
        return []
    except Exception as e:
        logger.error(f"Error extracting frames: {str(e)}")
        return []

def extract_audio_from_video(video_file) -> Optional[bytes]:
    """
        Extract audio from video file for audio sentiment analysis.
    """
    try:
        from moviepy import VideoFileClip
    except ImportError:
        logger.error("MoviePy not installed.")
        return None

    try:
        # Handle input types
        if isinstance(video_file, bytes):
            content = video_file
        elif hasattr(video_file, "getvalue"):
            content = video_file.getvalue()
        else:
            logger.error(f"Unsupported video file type: {type(video_file)}")
            return None

        # Save video bytes to temporary file
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp_file:
            tmp_file.write(content)
            tmp_file_path = tmp_file.name

        try:
            # Extract audio using moviepy
            video = VideoFileClip(tmp_file_path)
            audio = video.audio

            if audio is None:
                logger.warning("No audio track found in video")
                return None

            # Save audio to temporary WAV file
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as audio_file:
                audio_path = audio_file.name

            # Export audio as WAV
            audio.write_audiofile(audio_path, logger=None)

            # Read the audio file and return bytes
            with open(audio_path, "rb") as f:
                audio_bytes = f.read()
            
            # Clean up temporary audio file
            try:
                os.unlink(audio_path)
            except: 
                pass

            return audio_bytes

        finally:
            if 'video' in locals(): video.close()
            if 'audio' in locals() and audio: audio.close()
            try:
                os.unlink(tmp_file_path)
            except:
                pass
    except Exception as e:
        logger.error(f"Error extracting audio from video: {e}")
        return None

def transcribe_audio(audio_bytes: bytes) -> str:
    """
    Transcribe audio to text.
    """
    if not audio_bytes: return ""
    
    try:
        import speech_recognition as sr
        
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_file:
            tmp_file.write(audio_bytes)
            tmp_file_path = tmp_file.name
            
        try:
            recognizer = sr.Recognizer()
            with sr.AudioFile(tmp_file_path) as source:
                audio_data = recognizer.record(source)
                try:
                    text = recognizer.recognize_google(audio_data)
                    return text
                except sr.UnknownValueError:
                    return ""
                except sr.RequestError:
                    return ""
        finally:
            try:
                os.unlink(tmp_file_path)
            except:
                pass
    except ImportError:
        logger.error("SpeechRecognition not installed.")
        return ""
    except Exception as e:
        logger.error(f"Error transcribing: {e}")
        return ""
