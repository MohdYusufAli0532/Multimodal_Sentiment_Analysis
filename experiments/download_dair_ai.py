import os
import pandas as pd
from datasets import load_dataset

def map_6_to_3(label_idx):
    if label_idx in [1, 2]: return 1      # Joy, Love -> Positive
    elif label_idx in [0, 3, 4]: return 0 # Sadness, Anger, Fear -> Negative
    else: return 2                        # Surprise -> Neutral

def main():
    print("Downloading dair-ai/emotion from Hugging Face...")
    dataset = load_dataset("dair-ai/emotion", "split")
    
    output_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "dataset", "dair_ai_emotion")
    os.makedirs(output_dir, exist_ok=True)
    
    labels_3class = {0: "Negative", 1: "Positive", 2: "Neutral"}
    labels_6class = {0: "sadness", 1: "joy", 2: "love", 3: "anger", 4: "fear", 5: "surprise"}

    for split in ["train", "validation", "test"]:
        print(f"Processing split: {split}...")
        ds = dataset[split]
        
        data = {
            "text": ds["text"],
            "label_6class_id": ds["label"],
            "label_6class_text": [labels_6class[l] for l in ds["label"]],
            "label_3class_id": [map_6_to_3(l) for l in ds["label"]],
            "label_3class_text": [labels_3class[map_6_to_3(l)] for l in ds["label"]]
        }
        
        df = pd.DataFrame(data)
        out_path = os.path.join(output_dir, f"{split}.csv")
        df.to_csv(out_path, index=False)
        print(f"Saved {len(df)} rows to {out_path}")
        
    print(f"\nSuccessfully downloaded and saved dataset to {output_dir}")

if __name__ == "__main__":
    main()
