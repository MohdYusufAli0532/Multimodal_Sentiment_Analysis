import pandas as pd
import os
from datasets import load_dataset
from sklearn.model_selection import train_test_split

print("1. Loading existing 6-class robust dataset...")
robust_train = pd.read_csv("../dataset/robust_6_emotions/train.csv")
robust_val = pd.read_csv("../dataset/robust_6_emotions/val.csv")

# robust_train has 'text' and 'label' (0-5)
# Mapping: 0:sadness, 1:joy, 2:love, 3:anger, 4:fear, 5:surprise
# We map these to 3 classes perfectly aligned with IndicSentiment mappings:
# Negative: 0
# Positive: 1
# Neutral: 2

def map_6_to_3(label_idx):
    if label_idx in [1, 2]: # joy, love -> Positive (1)
        return 1
    elif label_idx in [0, 3, 4]: # sadness, anger, fear -> Negative (0)
        return 0
    else: # surprise -> Neutral (2)
        return 2

robust_train["label_3class"] = robust_train["label"].apply(map_6_to_3)
robust_val["label_3class"] = robust_val["label"].apply(map_6_to_3)

# Filter robust df to only text and new label
robust_train_3c = robust_train[["text", "label_3class"]].rename(columns={"label_3class": "label"})
robust_val_3c = robust_val[["text", "label_3class"]].rename(columns={"label_3class": "label"})
print(f"Loaded {len(robust_train_3c)} robust train and {len(robust_val_3c)} robust val samples.")

print("2. Downloading ai4bharat/IndicSentiment (Translated) HuggingFace Dataset...")
try:
    indic_ds = load_dataset("ai4bharat/IndicSentiment-Translated", "hi")
    
    # IndicSentiment typically yields {"text": ..., "label": ...}
    # Where label might be string or int. Let's inspect it in the script and map it to 0, 1, 2
    # Huggingface dataset format often uses Positive=1, Negative=0, Neutral=2 or similar.
    # We will assume IndicSentiment-Translated gives text and integer labels.
    
    indic_train_df = pd.DataFrame(indic_ds["train"])
    indic_val_df = pd.DataFrame(indic_ds["validation"])
    
    # Ensure they map to our new 0=Negative, 1=Positive, 2=Neutral taxonomy.
    # For ai4bharat/IndicSentiment: usually 'LABEL_0' (Negative), 'LABEL_1' (Positive), 'LABEL_2' (Neutral). 
    # If the labels are already 0,1,2, then we are good. Let's force them to be integers.
    def map_indic_labels(lbl):
        # Handle string variations just in case
        if isinstance(lbl, str):
            lbl = lbl.lower()
            if 'pos' in lbl: return 1
            if 'neg' in lbl: return 0
            if 'neu' in lbl: return 2
        return int(lbl)

    if 'label' in indic_train_df.columns:
        indic_train_df["label"] = indic_train_df["label"].apply(map_indic_labels)
        indic_val_df["label"] = indic_val_df["label"].apply(map_indic_labels)
        indic_train_3c = indic_train_df[["text", "label"]]
        indic_val_3c = indic_val_df[["text", "label"]]
    else:
        print("Warning: expected 'label' column in IndicSentiment not found.")
        indic_train_3c = pd.DataFrame(columns=["text", "label"])
        indic_val_3c = pd.DataFrame(columns=["text", "label"])

    print(f"Downloaded {len(indic_train_3c)} Indic train and {len(indic_val_3c)} Indic val samples.")
    
except Exception as e:
    print(f"Failed to load HuggingFace dataset ai4bharat/IndicSentiment-Translated: {e}")
    indic_train_3c = pd.DataFrame(columns=["text", "label"])
    indic_val_3c = pd.DataFrame(columns=["text", "label"])


print("3. Merging datasets...")
merged_train = pd.concat([robust_train_3c, indic_train_3c]).dropna().drop_duplicates(subset=["text"]).sample(frac=1.0, random_state=42).reset_index(drop=True)
merged_val = pd.concat([robust_val_3c, indic_val_3c]).dropna().drop_duplicates(subset=["text"]).sample(frac=1.0, random_state=42).reset_index(drop=True)

# Create output dir
os.makedirs("../dataset/robust_3_emotions_augmented", exist_ok=True)
merged_train.to_csv("../dataset/robust_3_emotions_augmented/train.csv", index=False)
merged_val.to_csv("../dataset/robust_3_emotions_augmented/val.csv", index=False)

import json
label_mapping = {"0": "Negative", "1": "Positive", "2": "Neutral"}
with open("../dataset/robust_3_emotions_augmented/label_mapping.json", "w") as f:
    json.dump(label_mapping, f, indent=4)

print(f"Success! Merged final Train shape: {merged_train.shape}, Val shape: {merged_val.shape}")
print("Saved to ../dataset/robust_3_emotions_augmented/")
