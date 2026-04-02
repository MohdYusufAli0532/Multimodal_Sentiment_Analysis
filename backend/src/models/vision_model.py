import torch
import numpy as np
from scipy.special import softmax
from PIL import Image, ImageOps, ImageEnhance
import logging

from services.model_loader import model_loader
from src.utils.preprocessing import detect_and_preprocess_face
from src.config.settings import TTA_CONFIG

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
#  Test-Time Augmentation helpers
# ---------------------------------------------------------------------------

def _generate_tta_variants(pil_image: Image.Image) -> list[Image.Image]:
    """
    Generate augmented variants of a face crop for test-time augmentation.

    Returns a list of PIL images (always includes the original).
    """
    variants = [pil_image]

    if not TTA_CONFIG.get("enabled", False):
        return variants

    # Horizontal flip — faces are not perfectly symmetric
    if TTA_CONFIG.get("horizontal_flip", True):
        variants.append(ImageOps.mirror(pil_image))

    # Brightness variations — handles under/over-exposed images
    delta = TTA_CONFIG.get("brightness_delta", 0.10)
    if delta > 0:
        enhancer = ImageEnhance.Brightness(pil_image)
        variants.append(enhancer.enhance(1.0 + delta))  # slightly brighter
        variants.append(enhancer.enhance(1.0 - delta))  # slightly darker

    return variants


# ---------------------------------------------------------------------------
#  Main prediction function
# ---------------------------------------------------------------------------

def predict_vision_sentiment(image, crop_tightness=None):
    """
    Predict sentiment from image using ViT model with optional TTA.

    Args:
        image: PIL Image or numpy array
        crop_tightness: Float, padding for face crop (None = use config default)

    Returns:
        (sentiment_label: str, confidence: float)
    """
    # Load model
    model, device, config, processor = model_loader.load_vision_model()

    # Preprocess image (Face detection + crop + CLAHE + square-pad)
    face_image = detect_and_preprocess_face(image, crop_tightness)

    if face_image is None:
        # Ultimate fallback — use original image as-is
        face_image = image

    # Ensure PIL Image
    if not isinstance(face_image, Image.Image):
        try:
            face_image = Image.fromarray(face_image)
        except Exception:
            logger.error("Could not convert face_image to PIL Image")
            return "Error", 0.0

    # Generate TTA variants
    variants = _generate_tta_variants(face_image)

    try:
        all_scores = []

        for variant in variants:
            inputs = processor(images=variant, return_tensors="pt")
            inputs = {k: v.to(device) for k, v in inputs.items()}

            with torch.no_grad():
                output = model(**inputs)

            logits = output.logits[0].detach().cpu().numpy()
            scores = softmax(logits)
            all_scores.append(scores)

        # Average scores across all TTA variants
        avg_scores = np.mean(all_scores, axis=0)

        # Get ranking
        ranking = np.argsort(avg_scores)[::-1]

        # Map to labels
        id2label = config.id2label

        top_label_idx = ranking[0]
        top_score = avg_scores[top_label_idx]

        sentiment = id2label[top_label_idx]
        confidence = float(top_score)

        if len(variants) > 1:
            logger.info(
                f"TTA ({len(variants)} variants): {sentiment} @ {confidence:.3f}"
            )

        return sentiment, confidence

    except Exception as e:
        logger.error(f"Error in vision prediction: {e}")
        return "Error", 0.0
