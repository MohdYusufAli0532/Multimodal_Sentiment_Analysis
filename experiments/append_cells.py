import json

with open('g:/Final_year_project_ysf/experiments/train_3class_lora.ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)

cell_md_9 = {
    "cell_type": "markdown",
    "metadata": {},
    "source": [
        "## Step 9: Final Evaluation (Real-World English Test Set)\n",
        "We test our new 3-class model purely on unseen English (`dair-ai/emotion` test split). We will map the original 6-class labels to our 3-class schema (Positive, Negative, Neutral) to match our new model outputs."
    ]
}

cell_code_9 = {
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": [
        "from sklearn.metrics import classification_report, confusion_matrix\n",
        "import matplotlib.pyplot as plt\n",
        "import seaborn as sns\n",
        "\n",
        "print(\"Loading English Test Data...\")\n",
        "test_dataset = load_dataset(\"dair-ai/emotion\", \"split\", split=\"test\")\n",
        "\n",
        "# Map dair-ai 6 classes to our new 3-class system\n",
        "def map_6_to_3(label_idx):\n",
        "    if label_idx in [1, 2]: return 1      # Joy, Love -> Positive\n",
        "    elif label_idx in [0, 3, 4]: return 0 # Sadness, Anger, Fear -> Negative\n",
        "    else: return 2                        # Surprise -> Neutral\n",
        "\n",
        "y_true = []\n",
        "y_pred = []\n",
        "model.eval()\n",
        "\n",
        "print(\"Evaluating English Dataset (this may take a minute)...\")\n",
        "for i in range(len(test_dataset)):\n",
        "    text = test_dataset[i][\"text\"]\n",
        "    true_label_id = map_6_to_3(test_dataset[i][\"label\"])\n",
        "    \n",
        "    inputs = tokenizer(text, return_tensors=\"pt\", max_length=128, truncation=True, padding=True).to(device)\n",
        "    with torch.no_grad():\n",
        "        outputs = model(**inputs)\n",
        "        pred_idx = torch.argmax(outputs.logits, dim=-1).item()\n",
        "        \n",
        "    y_true.append(true_label_id)\n",
        "    y_pred.append(pred_idx)\n",
        "\n",
        "labels_list = [id2label[0], id2label[1], id2label[2]]\n",
        "print(\"\\n--- 3-CLASS ENGLISH CLASSIFICATION REPORT ---\")\n",
        "print(classification_report(y_true, y_pred, target_names=labels_list, zero_division=0))\n",
        "\n",
        "cm = confusion_matrix(y_true, y_pred)\n",
        "plt.figure(figsize=(6, 4))\n",
        "sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=labels_list, yticklabels=labels_list)\n",
        "plt.xlabel('Predicted Sentiment')\n",
        "plt.ylabel('True Sentiment')\n",
        "plt.title('Confusion Matrix - dair-ai/emotion (Test)')\n",
        "plt.show()"
    ]
}

cell_md_10 = {
    "cell_type": "markdown",
    "metadata": {},
    "source": [
        "## Step 10: Hindi Robustness Test\n",
        "Evaluating the 3-class model against our reserved `dataset/robust_6_emotions/val.csv`, combining English and Hindi rows not seen by the model. Labels are transformed to Positive/Negative/Neutral."
    ]
}

cell_code_10 = {
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": [
        "print(\"Loading Validation Data...\")\n",
        "val_df = pd.read_csv(\"../dataset/robust_6_emotions/val.csv\")\n",
        "print(f\"Loaded {len(val_df)} total evaluation samples.\\n\")\n",
        "\n",
        "y_true_hi = []\n",
        "y_pred_hi = []\n",
        "\n",
        "model.eval()\n",
        "print(\"Evaluating (this may take a minute)...\")\n",
        "for i in range(len(val_df)):\n",
        "    text = str(val_df.iloc[i][\"text\"])\n",
        "    true_label_id = map_6_to_3(int(val_df.iloc[i][\"label\"]))\n",
        "    \n",
        "    inputs = tokenizer(text, return_tensors=\"pt\", max_length=128, truncation=True, padding=True).to(device)\n",
        "    with torch.no_grad():\n",
        "        outputs = model(**inputs)\n",
        "        pred_idx = torch.argmax(outputs.logits, dim=-1).item()\n",
        "        \n",
        "    y_true_hi.append(true_label_id)\n",
        "    y_pred_hi.append(pred_idx)\n",
        "\n",
        "print(\"\\n--- 3-CLASS HINDI/ENGLISH CLASSIFICATION REPORT ---\")\n",
        "print(classification_report(y_true_hi, y_pred_hi, target_names=labels_list, zero_division=0))\n",
        "\n",
        "cm_hi = confusion_matrix(y_true_hi, y_pred_hi)\n",
        "plt.figure(figsize=(6, 4))\n",
        "sns.heatmap(cm_hi, annot=True, fmt='d', cmap='Oranges', xticklabels=labels_list, yticklabels=labels_list)\n",
        "plt.xlabel('Predicted Sentiment')\n",
        "plt.ylabel('True Sentiment')\n",
        "plt.title('Confusion Matrix - Validation Set (Including Hindi)')\n",
        "plt.show()"
    ]
}

nb['cells'].extend([cell_md_9, cell_code_9, cell_md_10, cell_code_10])

with open('g:/Final_year_project_ysf/experiments/train_3class_lora.ipynb', 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=2)

print("Cells appended successfully!")
