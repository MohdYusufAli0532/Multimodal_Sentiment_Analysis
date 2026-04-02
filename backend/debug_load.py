import os
import sys
import torch
from transformers import AutoConfig, AutoTokenizer, AutoModelForSequenceClassification
from peft import PeftModel

# Add backend to path
sys.path.append(os.path.join(os.getcwd(), "src"))

from config.settings import TEXT_MODEL_CONFIG

def test_load():
    try:
        print("BASE_DIR calculation check...")
        # Simulating model_loader.py BASE_DIR
        # In script, BASE_DIR is current dir (backend)
        BASE_DIR = os.path.dirname(os.getcwd()) # One level up to project root
        print(f"Project ROOT (BASE_DIR): {BASE_DIR}")
        
        lora_path = os.path.join(BASE_DIR, "models_weights", "6class_xlmr_lora")
        print(f"Expected LoRA Path: {lora_path}")
        print(f"Exists? {os.path.exists(lora_path)}")
        
        base_model_name = TEXT_MODEL_CONFIG["base_model_name"]
        print(f"Loading base model: {base_model_name}")
        
        tokenizer = AutoTokenizer.from_pretrained(base_model_name)
        base_model = AutoModelForSequenceClassification.from_pretrained(
            base_model_name,
            num_labels=6
        )
        
        print("Injecting LoRA...")
        model = PeftModel.from_pretrained(base_model, lora_path)
        print("SUCCESS!")
        
    except Exception as e:
        print(f"\nFAILED: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_load()
