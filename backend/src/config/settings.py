# Text Model Configuration (Multilingual 6-Emotions via LoRA)
TEXT_MODEL_CONFIG = {
    # The base model is what the tokenzier needs
    "base_model_name": "xlm-roberta-base",
    # The local path where our fine-tuned LoRA adapters are saved
    "lora_path": "./models_weights/6class_xlmr_lora",
    "labels": [
        "sadness", "joy", "love", "anger", "fear", "surprise"
    ]
}

# English Fallback Model Configuration (3-class sentiment for English text)
ENGLISH_FALLBACK_MODEL_CONFIG = {
    "model_name": "cardiffnlp/twitter-roberta-base-sentiment-latest",
    "confidence_threshold": 0.65,  # Primary model must beat this on English text
    "labels": ["Negative", "Neutral", "Positive"],
    # Secondary mapping: convert 3-class → 6-emotion so frontend sees uniform labels
    "label_to_emotion": {
        "Positive": "joy",
        "Negative": "sadness",
        "Neutral": "surprise",
    },
}

# Audio Model Configuration
AUDIO_MODEL_CONFIG = {
    "model_name": "ehcalabres/wav2vec2-lg-xlsr-en-speech-emotion-recognition",
    "target_sampling_rate": 16000,
    "max_duration": 5  # seconds
}

# Vision Model Configuration
VISION_MODEL_CONFIG = {
    "model_name": "dima806/facial_emotions_image_detection",
    "image_size": 224,
    "normalize_mean": [0.5, 0.5, 0.5], # ViT usually uses 0.5 mean/std or ImageNet
    "normalize_std": [0.5, 0.5, 0.5]
}

# Face Detection Configuration
FACE_DETECTION_CONFIG = {
    "mediapipe_confidence": 0.5,   # MediaPipe min detection confidence
    "face_padding": 0.20,          # 20% padding around detected face (preserves forehead/chin)
    "clahe_clip_limit": 2.0,       # CLAHE contrast enhancement clip limit
    "clahe_grid_size": (8, 8),     # CLAHE tile grid size
}

# Test-Time Augmentation Configuration
TTA_CONFIG = {
    "enabled": True,               # Toggle TTA on/off
    "brightness_delta": 0.10,      # ±10% brightness variation
    "horizontal_flip": True,       # Include horizontal flip
}

# Image Preprocessing Configuration
IMAGE_TRANSFORMS = {
    "resize": 224,
    "center_crop": 224,
    "normalize_mean": [0.485, 0.456, 0.406], # ImageNet defaults, kept for face extraction/ResNet compat if needed
    "normalize_std": [0.229, 0.224, 0.225],
}

# File Processing Configuration
SUPPORTED_IMAGE_FORMATS = ["png", "jpg", "jpeg", "bmp", "tiff"]
SUPPORTED_AUDIO_FORMATS = ["wav", "mp3", "m4a", "flac"]
SUPPORTED_VIDEO_FORMATS = ["mp4", "avi", "mov", "mkv", "wmv", "flv"]

# Video Processing Configuration
MAX_VIDEO_FRAMES = 5
VIDEO_FRAME_INTERVALS = [0, 0.25, 0.5, 0.75, 1.0]

# Sentiment Grouping (for fusion)
SENTIMENT_UNIFICATION = {
    # Base
    "Positive": "Positive",
    "Neutral": "Neutral",
    "Negative": "Negative",
    
    # Audio/Vision Original
    "Happy": "Positive",
    "Sad": "Negative",
    "Angry": "Negative",
    "Fear": "Negative",
    "Disgust": "Negative",
    "Surprise": "Neutral",
    
    # Text Model 6 Core Emotions mapping
    "joy": "Positive",
    "love": "Positive",
    "sadness": "Negative",
    "anger": "Negative",
    "fear": "Negative",
    "surprise": "Neutral"
}

