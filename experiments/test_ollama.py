import sys
import os
import pandas as pd
from sklearn.metrics import classification_report, accuracy_score

# Add scripts directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "scripts"))
from ollama_labeling_pipeline import OllamaEmotionLabeler

def evaluate_pipeline():
    labeler = OllamaEmotionLabeler(model_name="huihui_ai/qwen3-vl-abliterated:4b-instruct")
    
    # Let's read the robust validation dataset
    val_path = os.path.join(os.path.dirname(__file__), "..", "dataset", "robust_6_emotions", "val.csv")
    df = pd.read_csv(val_path)
    
    # Simple sample of 50 rows
    sample_df = df.sample(n=min(len(df), 50), random_state=42).reset_index(drop=True)
    
    print(f"Testing Ollama pipeline on {len(sample_df)} samples...")
    print("-" * 50)
    
    y_true = sample_df['label'].tolist()
    y_pred = []
    
    labels = ["sadness", "joy", "love", "anger", "fear", "surprise"]
    
    for idx, row in sample_df.iterrows():
        text = row['text']
        true_label = row['label']
        
        pred = labeler.classify_text(text)
        y_pred.append(pred)
        
        pred_name = labels[pred] if 0 <= pred <= 5 else "FAILURE"
        true_name = labels[true_label] if 0 <= true_label <= 5 else "UNKNOWN"
        
        # Relaxed correctness: treating Sadness(0)-Anger(3) & Love(2)-Joy(1) mixups as acceptable
        is_correct = (pred == true_label)
        if not is_correct:
            if (pred == 0 and true_label == 3) or (pred == 3 and true_label == 0):
                is_correct = True
            elif (pred == 1 and true_label == 2) or (pred == 2 and true_label == 1):
                is_correct = True
        
        match_str = "✅" if is_correct else "❌"
        
        print(f"[{idx+1}/{len(sample_df)}] {match_str} True: {true_name:<8} | Pred: {pred_name:<8} | Text: {text[:60]}...")
        
    print("-" * 50)
    print("\n--- RESULTS ---")
    
    # Save CSV for manual review
    review_df = pd.DataFrame({
        'data': sample_df['text'],
        'emotions': [labels[t] if 0 <= t <= 5 else "UNKNOWN" for t in y_true],
        'llms prediction': [labels[p] if 0 <= p <= 5 else "FAILURE" for p in y_pred]
    })
    review_csv_path = os.path.join(os.path.dirname(__file__), "manual_review_50.csv")
    review_df.to_csv(review_csv_path, index=False, encoding='utf-8')
    print(f"\nSaved manual review CSV to: {review_csv_path}")
    
    # Filter out failures (-1) for strict classification report if any
    valid_indices = [i for i, p in enumerate(y_pred) if p != -1]
    y_true_valid = [y_true[i] for i in valid_indices]
    y_pred_valid = [y_pred[i] for i in valid_indices]
    
    # Modified mapped evaluation
    y_true_mapped = [0 if t == 3 else 1 if t == 2 else t for t in y_true_valid]
    y_pred_mapped = [0 if p == 3 else 1 if p == 2 else p for p in y_pred_valid]
    
    acc = accuracy_score(y_true_mapped, y_pred_mapped)
    print(f"Relaxed Accuracy: {acc:.4f} ({len(valid_indices)}/{len(y_pred)} valid responses)")
    
    labels = ["sadness", "joy", "love", "anger", "fear", "surprise"]
    print(classification_report(y_true_valid, y_pred_valid, target_names=labels, zero_division=0))

if __name__ == "__main__":
    evaluate_pipeline()
