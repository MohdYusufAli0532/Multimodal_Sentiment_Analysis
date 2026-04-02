import logging
import torch
from transformers import AutoConfig, AutoModelForAudioClassification, AutoFeatureExtractor
from transformers import AutoModelForImageClassification, AutoImageProcessor
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from peft import PeftModel, PeftConfig
import os
from src.config.settings import AUDIO_MODEL_CONFIG, VISION_MODEL_CONFIG, TEXT_MODEL_CONFIG, ENGLISH_FALLBACK_MODEL_CONFIG

# Ensure absolute paths are used for models to avoid CWD issues
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

logger = logging.getLogger(__name__)

class ModelLoader:
    _instance = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(ModelLoader, cls).__new__(cls)
            cls._instance.audio_model = None
            cls._instance.vision_model = None
            cls._instance.text_model = None
            cls._instance.english_fallback_model = None
            cls._instance.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return cls._instance

    def load_audio_model(self):
        if self.audio_model is None:
            try:
                logger.info("Loading Audio Model...")
                model_name = AUDIO_MODEL_CONFIG["model_name"]
                self.audio_config = AutoConfig.from_pretrained(model_name)
                self.audio_feature_extractor = AutoFeatureExtractor.from_pretrained(model_name)
                self.audio_model = AutoModelForAudioClassification.from_pretrained(model_name)
                self.audio_model.to(self.device)
                logger.info(f"Audio model loaded on {self.device}")
            except Exception as e:
                logger.error(f"Failed to load audio model: {e}")
                raise e
        return self.audio_model, self.device, self.audio_config, self.audio_feature_extractor

    def load_vision_model(self):
        if self.vision_model is None:
            try:
                logger.info("Loading Vision Model...")
                model_name = VISION_MODEL_CONFIG["model_name"]
                self.vision_config = AutoConfig.from_pretrained(model_name)
                self.vision_processor = AutoImageProcessor.from_pretrained(model_name)
                self.vision_model = AutoModelForImageClassification.from_pretrained(model_name)
                self.vision_model.to(self.device)
                logger.info(f"Vision model loaded on {self.device}")
            except Exception as e:
                logger.error(f"Failed to load vision model: {e}")
                raise e
        return self.vision_model, self.device, self.vision_config, self.vision_processor

    def load_text_model(self):
        if self.text_model is None:
            try:
                logger.info("Loading Multilingual 6-Emotion Text Model (via LoRA)...")
                base_model_name = TEXT_MODEL_CONFIG["base_model_name"]
                lora_path = os.path.join(BASE_DIR, "models_weights", "multilingual_6_emotions_lora")
                
                # We do not use AutoConfig for the base model during PEFT loading usually,
                # we just instantiate the model and load the PEFT adapters.
                self.text_config = TEXT_MODEL_CONFIG # Dummy config backward compatibility
                
                self.text_tokenizer = AutoTokenizer.from_pretrained(base_model_name)
                
                # 1. Load Base XLM-R
                base_model = AutoModelForSequenceClassification.from_pretrained(
                    base_model_name,
                    num_labels=6
                )
                
                # 2. Inject LoRA Wrappers
                self.text_model = PeftModel.from_pretrained(base_model, lora_path)
                self.text_model.to(self.device)
                self.text_model.eval()
                
                logger.info(f"LoRA Text model loaded on {self.device}")
            except Exception as e:
                logger.error(f"Failed to load text model: {e}")
                raise e
        return self.text_model, self.device, self.text_config, self.text_tokenizer

    def load_english_fallback_model(self):
        """Load the English-specific sentiment model (cardiffnlp/twitter-roberta-base-sentiment-latest)."""
        if self.english_fallback_model is None:
            try:
                logger.info("Loading English Fallback Sentiment Model...")
                model_name = ENGLISH_FALLBACK_MODEL_CONFIG["model_name"]
                self.en_fallback_config = AutoConfig.from_pretrained(model_name)
                self.en_fallback_tokenizer = AutoTokenizer.from_pretrained(model_name)
                self.english_fallback_model = AutoModelForSequenceClassification.from_pretrained(model_name)
                self.english_fallback_model.to(self.device)
                self.english_fallback_model.eval()
                logger.info(f"English fallback model loaded on {self.device}")
            except Exception as e:
                logger.error(f"Failed to load English fallback model: {e}")
                raise e
        return self.english_fallback_model, self.device, self.en_fallback_config, self.en_fallback_tokenizer

model_loader = ModelLoader()
