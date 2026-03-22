# Multimodal Sentiment Analysis: Model Architecture & Parameters

This document outlines the three primary models utilized in our multimodal sentiment analysis system, detailing their underlying architectures, training paradigms, sentiment taxonomies, and cross-lingual accuracies.

---

## 1. Text Modality: Multilingual NLP
The text classification engine analyzes written spoken language (e.g., transcripts or direct text inputs). It is designed to be highly robust across language barriers (specifically English and Hindi).

### Base Model
* **Architecture:** `xlm-roberta-base`
* **Adapter / Fine-Tuning Strategy:** Parameter-Efficient Fine-Tuning (PEFT) using **LoRA** (Low-Rank Adaptation) on the `query` and `value` attention layers.
* **Trainable Parameters:** ~887k (0.3% of total model parameters).

### Supported Taxonomies & Accuracy
We maintain two distinct LoRA adapters mapped to different sentiment granularity levels:

#### Model A: 6-Class Emotion Recognition (Original Phase)
* **Parameters (Classes):** `Sadness` (0), `Joy` (1), `Love` (2), `Anger` (3), `Fear` (4), `Surprise` (5).
* **Dataset:** Iterative blend of `dair-ai/emotion` (English) and translated Kaggle Hindi Sentiment entries (`robust_6_emotions`).
* **Test Accuracy (English):** ~81.7%
* **Test Accuracy (Hindi/Validation):** ~81.7%
* **F1 Macro Score:** ~0.72

#### Model B: 3-Class Sentiment Polarity (New Active Phase)
* **Parameters (Classes):** `Negative` (0), `Positive` (1), `Neutral` (2).
* **Dataset:** Augmented version of the 6-class dataset mapped dynamically combined with class weighting (Negative: 0.625, Positive: 0.829, Neutral: 5.133). 
* **Validation Accuracy:** **~83.4%**
* **F1 Macro Score:** **~0.77**

---

## 2. Audio Modality: Speech Emotion Recognition (SER)
The audio analysis engine processes raw voice samples to detect tonal qualities, pitch, and prosody.

* **Base Model:** `ehcalabres/wav2vec2-lg-xlsr-en-speech-emotion-recognition`
* **Underlying Architecture:** `facebook/wav2vec2-large-xlsr-53` (Cross-lingual Speech Representations)
* **Sampling Rate:** 16kHz
* **Max Processing Duration:** 5 Seconds
* **Native Parameters (Classes):** `Happy`, `Sad`, `Angry`, `Fear`, `Disgust`, `Surprise`.

---

## 3. Vision Modality: Facial Expression Recognition (FER)
The vision engine extracts facial expressions from structured image frames (extracted dynamically from video feeds).

* **Base Model:** `dima806/facial_emotions_image_detection`
* **Underlying Architecture:** Vision Transformer (ViT) pipeline
* **Image Transform Config:** 224x224 Center Cropped, normalized against RGB Means.
* **Native Parameters (Classes):** `Happy`, `Sad`, `Angry`, `Fear`, `Disgust`, `Surprise`, `Neutral`.

---

## 4. Multimodal Fusion Strategy
Because each domain (Text, Audio, Vision) possesses distinct sentiment taxonomies, our pipeline executes a **Unification Mapping** algorithm at the aggregator level to standardize all outputs into three primary emotion bins:

* **Positive Synthesis:** Combines Text (`Joy`, `Love`), Audio (`Happy`), and Vision (`Happy`).
* **Negative Synthesis:** Combines Text (`Sadness`, `Anger`, `Fear`), Audio (`Sad`, `Angry`, `Fear`, `Disgust`), and Vision (`Sad`, `Angry`, `Fear`, `Disgust`).
* **Neutral Synthesis:** Combines Text (`Surprise`), Audio (`Surprise`), and Vision (`Surprise`, `Neutral`).

The final inference output combines the weighted probabilities of these unified poles to return the overall multimodal sentiment of the subject.
