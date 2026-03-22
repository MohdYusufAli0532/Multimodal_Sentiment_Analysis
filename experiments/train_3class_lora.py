import os
import torch
import numpy as np
import json
import pandas as pd
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer
from peft import get_peft_model, LoraConfig, TaskType
from sklearn.utils.class_weight import compute_class_weight
import evaluate
from torch import nn

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {device}")

DATASET_DIR = "../dataset/robust_3_emotions_augmented"
OUTPUT_DIR = "../models_weights/multilingual_3_emotions_lora"

with open(os.path.join(DATASET_DIR, "label_mapping.json"), "r") as f:
    id2label = json.load(f)
    id2label = {int(k): v for k, v in id2label.items()}
    label2id = {v: k for k, v in id2label.items()}

num_labels = len(id2label)
print(f"Classes ({num_labels}): {list(id2label.values())}")

data_files = {
    "train": os.path.join(DATASET_DIR, "train.csv"),
    "val": os.path.join(DATASET_DIR, "val.csv")
}
dataset = load_dataset("csv", data_files=data_files)
print(dataset)

# Compute class weights
train_labels = np.array(dataset["train"]["label"])
unique_classes = np.unique(train_labels)
class_weights_np = compute_class_weight(class_weight='balanced', classes=unique_classes, y=train_labels)
class_weights_tensor = torch.tensor(class_weights_np, dtype=torch.float32).to(device)

print("Class weights:")
for c, w in zip(unique_classes, class_weights_np):
    print(f"  {id2label[c]:<10}: {w:.3f}")

MODEL_NAME = "xlm-roberta-base"
MAX_LENGTH = 128  

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=num_labels,
    id2label=id2label,
    label2id=label2id
)

peft_config = LoraConfig(
    task_type=TaskType.SEQ_CLS,
    inference_mode=False,
    r=8,
    lora_alpha=16,
    lora_dropout=0.1,
    target_modules=["query", "value"]
)

model = get_peft_model(model, peft_config)
model.print_trainable_parameters()

def tokenize_function(examples):
    # Ensure text is cast to string
    texts = [str(t) for t in examples["text"]]
    return tokenizer(texts, padding="max_length", truncation=True, max_length=MAX_LENGTH)

tokenized_datasets = dataset.map(tokenize_function, batched=True)

metric_f1 = evaluate.load("f1")
metric_acc = evaluate.load("accuracy")

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    acc = metric_acc.compute(predictions=predictions, references=labels)["accuracy"]
    f1_macro = metric_f1.compute(predictions=predictions, references=labels, average="macro")["f1"]
    return {"accuracy": acc, "f1_macro": f1_macro}

class WeightedTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits
        loss_fct = nn.CrossEntropyLoss(weight=class_weights_tensor)
        loss = loss_fct(logits.view(-1, self.model.config.num_labels), labels.view(-1))
        return (loss, outputs) if return_outputs else loss

training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    eval_strategy="epoch",  
    save_strategy="epoch",  
    learning_rate=3e-4,              
    num_train_epochs=3,           
    weight_decay=0.01,
    per_device_train_batch_size=8,   
    per_device_eval_batch_size=8,    
    gradient_accumulation_steps=4,   
    fp16=True,                       
    logging_dir='../logs',
    logging_steps=100,
    load_best_model_at_end=True,
    metric_for_best_model="f1_macro",
)

trainer = WeightedTrainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_datasets["train"],
    eval_dataset=tokenized_datasets["val"],
    compute_metrics=compute_metrics,
)

print("Starting training...")
trainer.train()

model.save_pretrained(OUTPUT_DIR) 
tokenizer.save_pretrained(OUTPUT_DIR)
print(f"Training Complete and LoRA Weights Saved to {OUTPUT_DIR}!")
