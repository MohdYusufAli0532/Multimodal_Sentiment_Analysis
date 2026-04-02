import torch
import numpy as np
from scipy.special import softmax
import logging

from services.model_loader import model_loader
from src.config.settings import TEXT_MODEL_CONFIG, ENGLISH_FALLBACK_MODEL_CONFIG

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
#  Language Detection
# ---------------------------------------------------------------------------

def detect_language(text: str) -> str:
    """
    Detect the language of the input text.

    Returns ISO 639-1 code (e.g. 'en', 'hi') or 'unknown'.
    """
    try:
        from langdetect import detect, LangDetectException
        lang = detect(text)
        logger.info(f"Detected language: {lang} for text: '{text[:50]}…'")
        return lang
    except LangDetectException:
        logger.warning("Language detection failed — defaulting to 'unknown'")
        return "unknown"
    except ImportError:
        logger.warning("langdetect not installed — defaulting to 'unknown'")
        return "unknown"
    except Exception as e:
        logger.warning(f"Language detection error: {e}")
        return "unknown"


# ---------------------------------------------------------------------------
#  XAI (Captum) Reasoning — works for both models
# ---------------------------------------------------------------------------

def _generate_xai_reasoning(model, tokenizer, encoded_input, top_label_idx: int, model_type: str) -> list:
    """
    Generate Captum LayerIntegratedGradients explanations.

    Args:
        model: The loaded model (PeftModel or standard RobertaForSequenceClassification)
        tokenizer: The tokenizer
        encoded_input: Dict with input_ids, attention_mask on device
        top_label_idx: Index of the predicted label
        model_type: 'xlmr_lora' or 'roberta_en' — controls embedding layer & token cleanup

    Returns:
        List of {"word": str, "weight": float}
    """
    reasoning = []
    try:
        from captum.attr import LayerIntegratedGradients

        # 1. Forward function wrapper
        def forward_func(inputs, attention_mask=None):
            return model(input_ids=inputs, attention_mask=attention_mask).logits

        # 2. Find the word embeddings layer
        embedding_layer = None
        if model_type == "xlmr_lora":
            # PeftModel wrapping XLM-RoBERTa
            if hasattr(model, 'base_model') and hasattr(model.base_model.model, 'roberta'):
                embedding_layer = model.base_model.model.roberta.embeddings.word_embeddings
            elif hasattr(model, 'roberta'):
                embedding_layer = model.roberta.embeddings.word_embeddings
        elif model_type == "roberta_en":
            # Standard RobertaForSequenceClassification
            if hasattr(model, 'roberta'):
                embedding_layer = model.roberta.embeddings.word_embeddings

        if embedding_layer is None:
            logger.warning(f"Could not find embedding layer for model_type={model_type}")
            return reasoning

        lig = LayerIntegratedGradients(forward_func, embedding_layer)

        # 3. Calculate attributions
        attributions = lig.attribute(
            inputs=encoded_input['input_ids'],
            target=int(top_label_idx),
            additional_forward_args=(encoded_input['attention_mask'],),
            internal_batch_size=1
        )

        # 4. Summarize over embedding dimension
        attributions = attributions.sum(dim=-1).squeeze(0)
        attributions = attributions / torch.norm(attributions)
        attributions = attributions.cpu().detach().numpy()

        # 5. Map back to tokens
        tokens = tokenizer.convert_ids_to_tokens(encoded_input['input_ids'][0].tolist())

        # Token cleanup differs by tokenizer
        if model_type == "xlmr_lora":
            # XLM-R uses SentencePiece: spaces marked with U+2581 (▁)
            special_tokens = {"<s>", "</s>", "<pad>"}
            clean_fn = lambda t: t.replace("\u2581", "").replace("_", "")
        else:
            # RoBERTa-en uses GPT-2 BPE: spaces marked with Ġ (U+0120)
            special_tokens = {"<s>", "</s>", "<pad>"}
            clean_fn = lambda t: t.replace("\u0120", "").replace("Ġ", "")

        for token, weight in zip(tokens, attributions):
            if token not in special_tokens:
                clean_token = clean_fn(token)
                if abs(weight) > 0.01 and clean_token.strip():
                    reasoning.append({
                        "word": clean_token,
                        "weight": float(weight)
                    })

    except ImportError:
        logger.warning("Captum not available — skipping XAI reasoning")
    except Exception as e:
        logger.error(f"Failed to generate XAI reasoning: {e}")

    return reasoning


# ---------------------------------------------------------------------------
#  Primary Model Prediction (XLM-R + LoRA, 6 emotions)
# ---------------------------------------------------------------------------

def _predict_primary(text: str):
    """
    Run inference with the primary XLM-RoBERTa + LoRA model.

    Returns (sentiment, confidence, reasoning)
    """
    model, device, config, tokenizer = model_loader.load_text_model()

    encoded_input = tokenizer(text, return_tensors='pt', truncation=True, max_length=512)
    encoded_input = {k: v.to(device) for k, v in encoded_input.items()}

    with torch.no_grad():
        output = model(**encoded_input)

    scores = output.logits[0].detach().cpu().numpy()
    scores = softmax(scores)

    ranking = np.argsort(scores)[::-1]
    labels = TEXT_MODEL_CONFIG["labels"]

    top_label_idx = ranking[0]
    top_score = scores[top_label_idx]
    sentiment = labels[top_label_idx]
    confidence = float(top_score)

    reasoning = _generate_xai_reasoning(model, tokenizer, encoded_input, top_label_idx, "xlmr_lora")

    return sentiment, confidence, reasoning


# ---------------------------------------------------------------------------
#  Fallback Model Prediction (Cardiff NLP, 3-class → mapped to 6-emotion)
# ---------------------------------------------------------------------------

def _predict_english_fallback(text: str):
    """
    Run inference with the English fallback model (cardiffnlp/twitter-roberta-base-sentiment-latest).

    Returns (sentiment, confidence, reasoning) where sentiment is mapped to
    the 6-emotion label set via ENGLISH_FALLBACK_MODEL_CONFIG['label_to_emotion'].
    """
    model, device, config, tokenizer = model_loader.load_english_fallback_model()

    encoded_input = tokenizer(text, return_tensors='pt', truncation=True, max_length=512)
    encoded_input = {k: v.to(device) for k, v in encoded_input.items()}

    with torch.no_grad():
        output = model(**encoded_input)

    scores = output.logits[0].detach().cpu().numpy()
    scores = softmax(scores)

    ranking = np.argsort(scores)[::-1]

    # Cardiff model labels: {0: 'Negative', 1: 'Neutral', 2: 'Positive'}
    labels_3class = ENGLISH_FALLBACK_MODEL_CONFIG["labels"]
    label_to_emotion = ENGLISH_FALLBACK_MODEL_CONFIG["label_to_emotion"]

    top_label_idx = ranking[0]
    top_score = scores[top_label_idx]
    three_class_label = labels_3class[top_label_idx]

    # Map 3-class → 6-emotion
    sentiment = label_to_emotion.get(three_class_label, three_class_label)
    confidence = float(top_score)

    reasoning = _generate_xai_reasoning(model, tokenizer, encoded_input, top_label_idx, "roberta_en")

    logger.info(f"English fallback: {three_class_label} → {sentiment} @ {confidence:.3f}")

    return sentiment, confidence, reasoning


# ---------------------------------------------------------------------------
#  Public API — Orchestrator
# ---------------------------------------------------------------------------

def predict_text_sentiment(text: str):
    """
    Predict sentiment from text with language-aware routing.

    - English text: primary model → if confidence < threshold → English fallback
    - Non-English / unknown: primary model only

    Returns (sentiment: str, confidence: float, reasoning: list)
    """
    lang = detect_language(text)

    # Always run primary model first
    try:
        sentiment, confidence, reasoning = _predict_primary(text)
    except Exception as e:
        logger.error(f"Primary text model failed: {e}")
        # If primary fails and it's English, try fallback directly
        if lang == "en":
            try:
                return _predict_english_fallback(text)
            except Exception as e2:
                logger.error(f"English fallback also failed: {e2}")
        return "Error", 0.0, []

    # For English text: check if we should use fallback
    threshold = ENGLISH_FALLBACK_MODEL_CONFIG["confidence_threshold"]
    if lang == "en" and confidence < threshold:
        logger.info(
            f"Primary model low confidence on English text ({confidence:.3f} < {threshold}). "
            f"Switching to English fallback model."
        )
        try:
            return _predict_english_fallback(text)
        except Exception as e:
            logger.error(f"English fallback failed: {e}. Returning primary result.")
            # Fall through to return primary result

    return sentiment, confidence, reasoning
