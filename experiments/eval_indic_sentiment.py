import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import classification_report, accuracy_score
from tqdm import tqdm

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

# Load ai4bharat/IndicSentiment
model_name = "ai4bharat/IndicSentiment"
print(f"Loading {model_name}...")
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSequenceClassification.from_pretrained(model_name).to(device)
model.eval()

# Load Validation data
val_df = pd.read_csv("../dataset/robust_6_emotions/val.csv")
print(f"Loaded {len(val_df)} validation samples.")

# Mapping 6-class to 3-class for our ground truth
# 0: sadness -> Negative
# 1: joy -> Positive
# 2: love -> Positive
# 3: anger -> Negative
# 4: fear -> Negative
# 5: surprise -> Neutral
our_label_map = {
    0: "Negative",
    1: "Positive",
    2: "Positive",
    3: "Negative",
    4: "Negative",
    5: "Neutral"
}

y_true = []
y_pred = []

print("Running inference...")
for text, true_label_idx in tqdm(zip(val_df["text"], val_df["label"]), total=len(val_df)):
    text = str(text)
    # Our true sentiment
    true_sentiment = our_label_map[int(true_label_idx)]
    
    # Model prediction
    inputs = tokenizer(text, return_tensors="pt", max_length=128, truncation=True, padding=True).to(device)
    with torch.no_grad():
        outputs = model(**inputs)
        pred_idx = torch.argmax(outputs.logits, dim=-1).item()
        
    # ai4bharat/IndicSentiment mapping (usually POSITIVE=0, NEGATIVE=1, NEUTRAL=2 or similar)
    # Let's inspect config id2label
    pred_sentiment = model.config.id2label[pred_idx]
    
    y_true.append(true_sentiment.upper())
    y_pred.append(pred_sentiment.upper())

print("\n--- CLASSIFICATION REPORT (ai4bharat/IndicSentiment) ---")
print(classification_report(y_true, y_pred))
print(f"Overall Accuracy: {accuracy_score(y_true, y_pred):.4f}")
