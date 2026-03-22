import requests
import json
import pandas as pd
import time
from tqdm import tqdm
import re

class OllamaEmotionLabeler:
    def __init__(self, model_name="huihui_ai/qwen3-vl-abliterated:4b-instruct", host="http://localhost:11434"):
        self.model_name = model_name
        self.host = host
        self.api_url = f"{self.host}/api/chat"
        
        # 6-Class Emotion Taxonomy mapped to IDs
        self.label_map = {
            0: "sadness",
            1: "joy",
            2: "love",
            3: "anger",
            4: "fear",
            5: "surprise"
        }
        
        self.system_prompt = (
            "You are an expert Multilingual Emotion Classification AI. "
            "Your task is to classify sentences into exactly ONE of the following 6 core emotions:\n"
            "- sadness\n- joy\n- love\n- anger\n- fear\n- surprise\n\n"
            "RULES:\n"
            "- Read the text carefully and determine the primary underlying emotion.\n"
            "- Understand contextual Hindi and English sentences.\n"
            "- Output ONLY the exact emotion word from the list above. No other words, no punctuation, no explanations.\n\n"
            "EXAMPLES:\n"
            "Text: \"im feeling exhausted today\"\nEmotion: sadness\n"
            "Text: \"i actually feel a bit reluctant to really tell you too much about it\"\nEmotion: fear\n"
            "Text: \"i started having that creepy feeling again like she still hated me\"\nEmotion: anger\n"
            "Text: \"i will share my home my life and what i feel is gorgeous fun and noteworthy all the while tracking my existence day to day\"\nEmotion: joy\n"
            "Text: \"मैंने कभी भी किसी को इतना प्यार नहीं किया है जितना मैं तुम्हें प्यार करता हूँ।\"\nEmotion: love\n"
            "Text: \"Hey!-Hey! क्या हो रहा है?\"\nEmotion: surprise\n"
            "Text: \"मैं वहाँ जाऊँगा।\" (I am going there - contextually firm)\nEmotion: anger\n"
            "Text: \"मैं इतना निराश हूँ कि मुझे कुछ समझ नहीं आ रहा।\"\nEmotion: sadness\n"
            "Text: \"वाह, यह बहुत अच्छा है!\"\nEmotion: joy\n"
            "Text: \"मुझे चिंता नहीं है! तारें आपके सिर में छूट गई हैं!\"\nEmotion: anger\n"
            "Text: \"i feel super awkward and out of place right now\"\nEmotion: sadness\n"
        )

    def classify_text(self, text, retries=3):
        """Send a single text to the Ollama model and return the parsed integer ID (0-5)."""
        prompt = f"Text: \"{text}\"\nEmotion:"
        
        payload = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": prompt}
            ],
            "stream": False,
            "options": {
                "temperature": 0.0, # Greedy decoding for consistent classification
                "top_k": 1,
                "num_predict": 10  # A small number of tokens just enough for the emotion word
            }
        }
        
        for attempt in range(retries):
            try:
                response = requests.post(self.api_url, json=payload, timeout=30)
                if response.status_code == 200:
                    result = response.json()
                    response_text = result.get("message", {}).get("content", "").strip()
                    
                    # Match the semantic word directly instead of relying on its ID mapping
                    response_lower = response_text.lower()
                    for k, v in self.label_map.items():
                        if v in response_lower:
                            return k
                            
                time.sleep(1) # Backoff
            except Exception as e:
                print(f"Error on attempt {attempt+1}: {e}")
                time.sleep(2)
                
        return -1 # Return -1 if classification fails

    def process_csv(self, input_csv, output_csv, text_column, label_column="ollama_label", sample_size=None):
        """Read a CSV, run the model over the texts, and save the output CSV."""
        print(f"Loading data from {input_csv}...")
        df = pd.read_csv(input_csv)
        
        if sample_size and sample_size < len(df):
            df = df.sample(n=sample_size, random_state=42).copy()
            
        print(f"Processing {len(df)} rows using model: {self.model_name}")
        
        results = []
        for text in tqdm(df[text_column].astype(str), desc="Classifying"):
            label_id = self.classify_text(text)
            results.append(label_id)
            
        df[label_column] = results
        
        # Calculate failure rate
        failures = (df[label_column] == -1).sum()
        print(f"Classification complete! Valid responses: {len(df)-failures}/{len(df)}")
        
        df.to_csv(output_csv, index=False, encoding='utf-8')
        print(f"Saved labeled data to {output_csv}")
        return df

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Ollama 6-Class Emotion Labeling Pipeline")
    parser.add_argument("--input", "-i", type=str, required=True, help="Input CSV file path")
    parser.add_argument("--output", "-o", type=str, required=True, help="Output CSV file path")
    parser.add_argument("--col", "-c", type=str, default="text", help="Text column name")
    parser.add_argument("--sample", "-s", type=int, default=None, help="Process only a subset of rows")
    
    args = parser.parse_args()
    labeler = OllamaEmotionLabeler()
    labeler.process_csv(args.input, args.output, args.col, sample_size=args.sample)
