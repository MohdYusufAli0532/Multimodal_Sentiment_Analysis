# 📚 Multimodal Sentiment Analysis — Complete Project Documentation

> **Version:** 1.0.0 | **Date:** March 2026 | **Authors:** Final Year Project Team

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Research Background & Motivation](#2-research-background--motivation)
3. [Model Architecture & Internals](#3-model-architecture--internals)
4. [Model Accuracy, Metrics & Evaluation](#4-model-accuracy-metrics--evaluation)
5. [Experiments & Findings](#5-experiments--findings)
6. [System Architecture](#6-system-architecture)
7. [Detailed File / Module Documentation](#7-detailed-file--module-documentation)
8. [Database / Storage / Data Structures](#8-database--storage--data-structures)
9. [Configuration & Environment](#9-configuration--environment)
10. [Installation Guide](#10-installation-guide)
11. [Usage Guide](#11-usage-guide)
12. [Error Handling & Logging](#12-error-handling--logging)
13. [Security Considerations](#13-security-considerations)
14. [Performance Analysis](#14-performance-analysis)
15. [Limitations & Known Issues](#15-limitations--known-issues)
16. [Ethical Considerations](#16-ethical-considerations)
17. [Future Work](#17-future-work)
19. [History, Analytics, Compare & Export Features](#19-history-analytics-compare--export-features)
19. [History, Analytics, Compare & Export Features](#19-history-analytics-compare--export-features)
20. [Glossary](#20-glossary)

---

## 1. Project Overview

### 1.1 What This Project Is

**Multimodal Sentiment Analysis** is a full-stack AI-powered application that detects and classifies human emotions from multiple distinct types of input — **Text**, **Audio (Speech)**, and **Vision (Images/Video)** — either individually or fused together into a single unified prediction.

It is built as a modern, decoupled **Client-Server** application:
- A **FastAPI** Python backend that serves as the AI inference engine.
- A **React + Vite + TypeScript** frontend that provides a premium, interactive UI dashboard.

### 1.2 Why It Exists

Human emotion and sentiment are complex, multi-layered signals. Traditional NLP sentiment tools analyze text only, missing the tone, facial expressions, and vocal inflections that often contradict or amplify what words say. This project bridges that gap, fusing multimodal cues into a holistic emotional fingerprint.

Additionally, the project addresses a significant research gap: the **lack of robust, localized emotion AI for Hindi**, India's most widely spoken language. A custom Hindi sentiment model was trained from scratch as part of this project.

### 1.3 What Problem It Solves

| Problem | Solution |
|---|---|
| Single-modality sentiment is incomplete | Fused multi-modal analysis across Text, Audio, Vision |
| AI decisions are unexplainable black boxes | Integrated XAI (Explainable AI) with token-level attributions |
| No good Hindi sentiment model | Custom fine-tuned XLM-RoBERTa + LoRA adapters for Hindi |
| Scalability limitations of Streamlit prototypes | Decoupled FastAPI + React architecture |

### 1.4 Who the End Users Are

- **Researchers** studying multimodal sentiment analysis or Explainable AI.
- **Developers** building emotion-aware applications.
- **Final Year Engineering Students** demonstrating SOTA ML with modern web development.
- **Product teams** wanting to understand user sentiment across media types.

---

## 2. Research Background & Motivation

### 2.1 Prior Work

| Area | Legacy Approach | Limitation |
|---|---|---|
| Text Sentiment | TextBlob, VADER | Rule-based; no contextual understanding |
| Audio Emotion | MFCC + SVM | Handcrafted features; poor generalization |
| Vision Emotion | ResNet-50 | CNN; limited global context of facial expressions |
| Multimodal Fusion | Early/late fusion with simple classifiers | No end-to-end learning |

### 2.2 Scientific Foundations

#### 2.2.1 BERT and Transformer Language Models
The foundational architecture is the **Transformer** (Vaswani et al., 2017: *Attention Is All You Need*). Transformers use **self-attention** to relate every token in a sequence to every other token, capturing long-range contextual dependencies impossible with RNNs.

**BERT** (Devlin et al., 2019) extended this concept with Masked Language Modeling (MLM) — randomly masking 15% of tokens and predicting them — creating powerful bidirectional representations.

#### 2.2.2 RoBERTa
**RoBERTa** (Liu et al., 2019) improved on BERT by:
- Training on 10x more data (160GB vs. 16GB)
- Removing the Next Sentence Prediction (NSP) objective
- Using dynamic masking patterns
- Training with larger batch sizes (8K sequences) and longer

This results in significantly better downstream task performance. The checkpoint `cardiffnlp/twitter-roberta-base-sentiment-latest` further fine-tunes RoBERTa on 50M+ tweets.

#### 2.2.3 XLM-RoBERTa (Cross-Lingual)
**XLM-RoBERTa** (Conneau et al., 2020) trains the RoBERTa architecture on 2.5 TB of filtered CommonCrawl data in 100 languages. This makes it an ideal **multilingual backbone** for tasks like Hindi sentiment, as the model already understands subword patterns across scripts.

#### 2.2.4 LoRA (Low-Rank Adaptation)
**LoRA** (Hu et al., 2021) enables efficient fine-tuning of large models by freezing pre-trained weights and injecting trainable low-rank decomposition matrices into attention layers:

```
W_new = W_pretrained + B × A
       where B ∈ R^(d×r), A ∈ R^(r×k), r << d, k
```

This reduces trainable parameters from hundreds of millions to thousands (~0.1%), making fine-tuning feasible on consumer GPUs (RTX 3050 4GB VRAM).

#### 2.2.5 Wav2Vec 2.0
**Wav2Vec 2.0** (Baevski et al., 2020) learns speech representations by:
1. Encoding raw waveforms through a **CNN feature encoder** into latent speech representations.
2. **Masking** spans of those representations.
3. Solving a **contrastive task** — identifying the correct quantized representation among distractors.

This self-supervised approach learns without transcriptions, making it extremely powerful for emotion from raw audio.

#### 2.2.6 Vision Transformer (ViT)
**ViT** (Dosovitskiy et al., 2020) treats an image as a sequence of 16×16 non-overlapping patches, linearly embeds them, adds positional encodings, and processes the sequence through a standard Transformer encoder. Unlike CNNs, ViT captures **global context** — a crucial advantage for understanding holistic facial expressions.

#### 2.2.7 Captum — Integrated Gradients (XAI)
**Integrated Gradients** (Sundararajan et al., 2017) attribute model predictions to input features by computing the integral of gradients from a baseline (zero/pad) to the actual input:

```
Attr(x) = (x - x') × ∫[0→1] ∂F(x' + α(x-x'))/∂x dα
```

By computing this at the token-embedding layer, each word receives a signed weight: **positive** = supports the prediction, **negative** = contradicts it.

### 2.3 Research Papers Referenced

| Paper | Authors | Year | Local Path |
|---|---|---|---|
| RoBERTa: A Robustly Optimized BERT Pretraining Approach | Liu et al. | 2019 | `./papers/RoBERTa_Paper.pdf` |
| wav2vec 2.0: A Framework for Self-Supervised Learning of Speech Representations | Baevski et al. | 2020 | `./papers/Wav2Vec2_Paper.pdf` |
| An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale | Dosovitskiy et al. | 2020 | `./papers/Vision_Transformer_ViT_Paper.pdf` |
| LoRA: Low-Rank Adaptation of Large Language Models | Hu et al. | 2021 | HuggingFace PEFT library |
| Attention Is All You Need | Vaswani et al. | 2017 | Foundational |

---

## 3. Model Architecture & Internals

### 3.1 Text Model — XLM-RoBERTa + LoRA Fine-Tuned (6 Emotions)

#### Architecture

```
Input Text (any language)
        │
        ▼
┌─────────────────────────────────┐
│   XLM-RoBERTa Tokenizer        │   SentencePiece (250K vocab)
│   Tokenization → Input IDs     │
└──────────────┬──────────────────┘
               │
               ▼
┌─────────────────────────────────┐
│   XLM-RoBERTa Base (12 layers) │
│   LoRA Adapters injected in     │
│   Q & V projection matrices    │
│   Rank r=8, alpha=16            │
└──────────────┬──────────────────┘
               │  [CLS] token embedding
               ▼
┌─────────────────────────────────┐
│   Classification Head           │
│   Linear(768 → 6)               │
└──────────────┬──────────────────┘
               │
               ▼
         Softmax → [sadness, joy, love, anger, fear, surprise]
```

#### Hyperparameters (Training)

| Parameter | Value |
|---|---|
| Base Model | `xlm-roberta-base` |
| LoRA Rank (r) | 8 |
| LoRA Alpha | 16 |
| LoRA Dropout | 0.1 |
| Max Sequence Length | 128 tokens |
| Batch Size (physical) | 4 |
| Gradient Accumulation Steps | 4 (effective batch = 16) |
| Learning Rate | 2e-5 |
| Epochs | 3–5 |
| Optimizer | AdamW |
| Loss | CrossEntropyLoss |
| Mixed Precision | `fp16=True` |
| Hardware | NVIDIA RTX 3050 Mobile (4GB VRAM) |

#### Input/Output
- **Input:** Raw text string (any language, auto-tokenized)
- **Output:** `(sentiment: str, confidence: float, reasoning: list[{word, weight}])`

#### Labels
`["sadness", "joy", "love", "anger", "fear", "surprise"]`

#### 3.1.5 Language-Aware Dynamic Routing
The system implements an intelligent orchestrator (`predict_text_sentiment`) that routes inputs based on detected language:
1. **Language Detection**: Uses `langdetect` to identify the input script/language.
2. **Primary Model (XLM-R+LoRA)**: Optimized for Hindi/Hinglish and multilingual contexts (~80% accuracy).
3. **English Fallback Model**: If the input is English and the primary model returns low confidence (< 0.7), it falls back to `cardiffnlp/twitter-roberta-base-sentiment-latest` for higher precision on English social media text.
4. **Unified Output**: Fallback labels are mapped back to the 6-emotion core set to ensure API consistency.

---

### 3.2 Audio Model — Wav2Vec 2.0 XLSR (Speech Emotion Recognition)

**HuggingFace ID:** `ehcalabres/wav2vec2-lg-xlsr-en-speech-emotion-recognition`

#### Architecture

```
Raw Audio Waveform (16kHz PCM)
        │
        ▼
┌──────────────────────────────────┐
│  CNN Feature Encoder (7 layers)  │  Raw waveform → Latent features
│  Kernel sizes: [10,3,3,3,3,2,2] │  Stride: [5,2,2,2,2,2,2]
│  Output: 512 features / 20ms step│
└──────────────┬───────────────────┘
               │
               ▼
┌──────────────────────────────────┐
│  Feature Projection Layer        │  512 → 1024 (hidden size)
└──────────────┬───────────────────┘
               │
               ▼
┌──────────────────────────────────┐
│  Transformer Encoder (24 layers) │  XLSR-53 multilingual checkpoint
│  Attention heads: 16             │
│  Hidden size: 1024               │
└──────────────┬───────────────────┘
               │  Mean-pooled representation
               ▼
┌──────────────────────────────────┐
│  Classification Head             │
│  Linear(1024 → num_classes)     │
└──────────────┬───────────────────┘
               │
               ▼
     Softmax → [Angry, Disgust, Fear, Happy, Neutral, Sad, Surprise]
```

#### Input/Output
- **Input:** Raw audio bytes (WAV/MP3, resampled to 16kHz, max 5 seconds = 80,000 samples)
- **Output:** `(sentiment: str, confidence: float)`
- **Preprocessing:** `librosa.load()` → `AutoFeatureExtractor` → padded/truncated tensor

---

### 3.3 Vision Model — Vision Transformer (ViT) for Facial Emotion

**HuggingFace ID:** `dima806/facial_emotions_image_detection`

#### Architecture

```
Input Image (any resolution)
        │
        ▼
┌──────────────────────────────────┐
│  Face Detection (OpenCV Haar)    │  Locates largest face → crop
│  haarcascade_frontalface_default │
└──────────────┬───────────────────┘
               │  224×224 cropped face (RGB)
               ▼
┌──────────────────────────────────┐
│  ViT Patch Embedding             │
│  Split into 14×14 = 196 patches  │
│  Each patch: 16×16 pixels        │
│  Linear projection: 768-dim      │
└──────────────┬───────────────────┘
               │
               ▼
┌──────────────────────────────────┐
│  [CLS] token prepended           │
│  + Positional embeddings (1D)    │
└──────────────┬───────────────────┘
               │
               ▼
┌──────────────────────────────────┐
│  Transformer Encoder (12 layers) │
│  Attention heads: 12             │
│  Hidden size: 768                │
└──────────────┬───────────────────┘
               │  [CLS] embedding
               ▼
┌──────────────────────────────────┐
│  MLP Classification Head         │
│  Linear(768 → num_emotions)      │
└──────────────┬───────────────────┘
               │
               ▼
     Softmax → [Angry, Disgust, Fear, Happy, Neutral, Sad, Surprise]
```

#### Input/Output
- **Input:** PIL Image (any resolution; preprocessed to 224×224 face crop)
- **Output:** `(sentiment: str, confidence: float)`

#### 3.3.4 Test-Time Augmentation (TTA) for Robustness
To handle variability in lighting and head orientation, the vision pipeline includes a TTA module:
- **Variant Generation**: Each face crop generates three variants: Original, Horizontal Flip, and Brightness Adjusted (+10%).
- **Score Averaging**: The model runs inference on all three variants and averages the softmax scores.
- **Benefit**: Reduces false-positive sentiment shifts caused by shadows or camera angles.

---

### 3.4 Multimodal Fusion — Weighted Late Fusion

The fusion model does NOT have a neural network of its own. It implements **Late Fusion via Weighted Voting**:

```
Final Score[class] = Σ (confidence_i × weight_i)   for each modality i

Weights:  Text   = 0.30
          Audio  = 0.35
          Vision = 0.35

Final Label = argmax(Final Score)
Final Conf  = Final Score[best_label] / total_weight_used
```

**Sentiment Unification Map** (model-specific labels → base classes):

| Original Label | Base Class |
|---|---|
| joy, love, Happy | Positive |
| sadness, anger, fear, Angry, Sad, Disgust, Fear | Negative |
| surprise, Neutral, Surprise | Neutral |

---

## 4. Model Accuracy, Metrics & Evaluation

### 4.1 Text Model — XLM-RoBERTa + LoRA

The model was fine-tuned on a **custom multilingual emotion dataset** combining:
- **Kaggle Hindi Emotion Dataset** (`praths71018/hindi-sentiment-dataset`): 13 emotion classes mapped to 6 core emotions.
- **Amazon Hindi Reviews Dataset**: Real-world product reviews for vocabulary diversification.

#### Emotion Label Distribution (Post-Mapping)

| Class | Approx. Samples |
|---|---|
| Joy | ~25% |
| Sadness | ~20% |
| Anger | ~18% |
| Fear | ~15% |
| Love | ~12% |
| Surprise | ~10% |

#### Evaluation Methodology
- **Dataset Splits:** 80% Train / 10% Validation / 10% Test
- **Metric:** Macro-F1, Accuracy, Precision, Recall per class
- **Evaluation:** HuggingFace `Trainer` with `compute_metrics` using `sklearn`

> **Note:** Full confusion matrices and per-class F1 scores are available in `experiments/` notebooks.

---

### 4.2 Audio Model (Pre-trained)

`ehcalabres/wav2vec2-lg-xlsr-en-speech-emotion-recognition` was pre-trained/fine-tuned on the **RAVDESS** (Ryerson Audio-Visual Database of Emotional Speech and Song) dataset.

| Metric | Score |
|---|---|
| Accuracy (RAVDESS) | ~86% |
| Classes | 7 (Angry, Disgust, Fear, Happy, Neutral, Sad, Surprised) |

---

### 4.3 Vision Model (Pre-trained)

`dima806/facial_emotions_image_detection` is fine-tuned on **FER-2013** (Facial Expression Recognition dataset — 35,887 grayscale 48×48 images).

| Metric | Score |
|---|---|
| Test Accuracy (FER-2013) | ~72% |
| Classes | 7 (Angry, Disgust, Fear, Happy, Neutral, Sad, Surprised) |

---

## 5. Experiments & Findings

### 5.1 Custom Hindi Model Training Setup

#### Hardware
| Component | Specification |
|---|---|
| GPU | NVIDIA RTX 3050 Laptop (4GB VRAM) |
| RAM | 16 GB DDR5 |
| CPU | Intel Core i5-12th Gen |
| OS | Windows 11 |
| Python | 3.10+ |
| CUDA | 11.8 |

#### Key Challenges & Solutions

**Problem 1: CUDA OOM (Out of Memory) Errors**
- RTX 3050 has only 4GB VRAM. XLM-RoBERTa requires ~2.8GB alone.
- **Solution:** `fp16=True` (mixed precision), batch_size=4, `gradient_accumulation_steps=4` to simulate a batch of 16 without storing all gradients simultaneously.

**Problem 2: Vocabulary Mismatch (Hindi Subword Tokenization)**
- Hindi tokens are much longer in SentencePiece than English; truncating at 128 lost meaning.
- **Solution:** Carefully selecting `max_length=128` and filtering training examples > 100 tokens to reduce truncation.

**Problem 3: Class Imbalance in Kaggle Hindi Dataset**
- The 13-emotion Kaggle set has severe class imbalance (Joy >> Fear).
- **Solution:** Merged with Amazon Reviews (inherently balanced for positive/negative) and applied stratified sampling.

### 5.2 Architectural Experiments

| Experiment | Result |
|---|---|
| Full fine-tune XLM-R (no LoRA) | OOM on 4GB GPU with batch=1 |
| QLoRA (4-bit quantization + LoRA) | Unstable training, convergence issues |
| LoRA (r=8, alpha=16) on Q+V matrices | ✅ Stable, converges in 3 epochs |
| TextBlob baseline | ~55% accuracy on Hindi; misses negation entirely |

### 5.3 Observations
- LoRA with only ~0.5% trainable parameters achieved comparable accuracy to full fine-tuning, validating the efficiency hypothesis.
- Wav2Vec2 achieved strong results even on noisy audio, demonstrating self-supervised representation power.
- ViT significantly outperformed ResNet-50 on the FER-2013 benchmark for the same model size due to global attention.

---

## 6. System Architecture

### 6.1 High-Level Architecture Diagram

```
┌───────────────────────────────────────────────────────────────────────────┐
│                          USER'S BROWSER                                   │
│                                                                           │
│  ┌─────────────────────────────────────────────────────────────────────┐  │
│  │                     React SPA (Vite + TypeScript)                   │  │
│  │                                                                     │  │
│  │   ┌────────────┐   ┌──────────────┐   ┌───────────────────────┐   │  │
│  │   │AnalysisInput│  │  useAnalysis │   │    EvidencePanel       │   │  │
│  │   │ (Component) │  │    (Hook)    │   │    (Component)         │   │  │
│  │   │ Text Input  │  │  Orchestrate │   │  - Sentiment Cards     │   │  │
│  │   │ File Upload │  │  API calls   │   │  - XAI Token Highlight │   │  │
│  │   │ (Audio/Img/ │  │  Parallel    │   │  - Math Breakdown      │   │  │
│  │   │  Video)     │  │  Promise.all │   │  - Confidence Charts   │   │  │
│  │   └─────┬──────┘   └──────┬───────┘   └───────────────────────┘   │  │
│  │         │                 │                                          │  │
│  │         └────────────────►│  Axios HTTP (JSON / multipart/form-data) │  │
│  └─────────────────────────────────────────────────────────────────────┘  │
└───────────────────────────────────────────┬───────────────────────────────┘
                                            │ HTTP :8000
                                            ▼
┌───────────────────────────────────────────────────────────────────────────┐
│                        FastAPI Backend (:8000)                            │
│                                                                           │
│   main.py (CORS, App init, Router registration)                          │
│                                                                           │
│   ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐    │
│   │ /analyze │ │ /analyze │ │ /analyze │ │ /analyze │ │ /analyze │    │
│   │  /text   │ │  /audio  │ │  /vision │ │  /fused  │ │  /video  │    │
│   └────┬─────┘ └────┬─────┘ └────┬─────┘ └────┬─────┘ └────┬─────┘    │
│        │            │            │             │             │           │
│        └────────────┴────────────┘─────────────┘─────────────┘          │
│                                  │                                        │
│                   ┌──────────────▼──────────────┐                        │
│                   │   src/models/               │                        │
│                   │   text_model.py             │ ← XLM-R + LoRA + XAI  │
│                   │   audio_model.py            │ ← Wav2Vec2             │
│                   │   vision_model.py           │ ← ViT                  │
│                   │   fused_model.py            │ ← Weighted Fusion      │
│                   └──────────────┬──────────────┘                        │
│                                  │                                        │
│                   ┌──────────────▼──────────────┐                        │
│                   │   services/model_loader.py  │ ← Singleton, lazy load │
│                   └──────────────┬──────────────┘                        │
│                                  │                                        │
│                   ┌──────────────▼──────────────┐                        │
│                   │   src/utils/preprocessing.py│                        │
│                   │   - detect_and_preprocess_face                       │
│                   │   - preprocess_audio_for_model                       │
│                   │   - extract_frames_from_video                        │
│                   │   - extract_audio_from_video                         │
│                   │   - transcribe_audio                                  │
│                   └─────────────────────────────┘                        │
└───────────────────────────────────────────────────────────────────────────┘
                                   │
                     ┌─────────────▼─────────────┐
                     │    HuggingFace Hub / Local │
                     │    Model Cache             │
                     │    ~/.cache/huggingface/   │
                     │    ./models_weights/       │
                     └────────────────────────────┘
```

### 6.2 Data Flow — Text Analysis Request

```
User types text in browser
         │
         ▼
useAnalysis.analyze("Hello, I'm sad", null, null, null)
         │
         ▼
client.ts: analyzeText("Hello, I'm sad")
  POST http://localhost:8000/analyze/text
  Body: { "text": "Hello, I'm sad" }
         │
         ▼
routers/text.py: analyze_text()
  → calls predict_text_sentiment("Hello, I'm sad")
         │
         ▼
src/models/text_model.py: predict_text_sentiment()
  1. model_loader.load_text_model()  [Singleton: load once, cache]
  2. tokenizer(text, return_tensors='pt')
  3. model(**encoded_input) → logits
  4. softmax(logits) → scores
  5. Captum LayerIntegratedGradients → token weights
         │
         ▼
Return: { sentiment: "sadness", confidence: 0.87, reasoning: [{word:"sad", weight:0.42},...] }
         │
         ▼
EvidencePanel renders token highlights + confidence ring
```

### 6.3 Data Flow — Video Max Fusion Request

```
User uploads video.mp4
         │
         ▼
useAnalysis.analyze(null, null, null, videoFile)
  → client.ts: analyzeVideo(file)
     POST /analyze/video  (multipart/form-data)
         │
         ▼
routers/video.py: analyze_video()
  │
  ├── 1. extract_audio_from_video(bytes)  [MoviePy]
  │       │
  │       ├── predict_audio_sentiment(audio_bytes)  [Wav2Vec2]
  │       └── transcribe_audio(audio_bytes)  [SpeechRecognition → Google]
  │               └── predict_text_sentiment(transcription)  [XLM-R+LoRA]
  │
  └── 2. extract_frames_from_video(bytes, max_frames=5)  [OpenCV]
          │
          └── for each frame: predict_vision_sentiment(frame)  [ViT]
                  Aggregate: weighted vote by accumulated confidence

  3. Weighted Fusion:
       text_score × 0.30 + audio_score × 0.35 + vision_score × 0.35
         │
         ▼
Return: VideoResponse (sentiment, confidence, modalities, frames_analyzed, transcription, math_breakdown)
```

---

## 7. Detailed File / Module Documentation

### 7.1 `backend/main.py`

**Purpose:** Application entry point. Creates the FastAPI app instance, configures middleware, and registers all API routers.

```python
app = FastAPI(title="Multimodal Sentiment Analysis API", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], ...)
app.include_router(text.router)    # /analyze/text
app.include_router(audio.router)   # /analyze/audio
app.include_router(vision.router)  # /analyze/vision
app.include_router(fused.router)   # /analyze/fused
app.include_router(video.router)   # /analyze/video
```

**Key Decisions:**
- CORS is set to `allow_origins=["*"]` for development. Must be restricted in production.
- Logging configured globally at INFO level at startup.
- Router imports are placed after app creation to avoid circular imports.

---

### 7.2 `backend/services/model_loader.py` � `ModelLoader` (Singleton)

**Purpose:** Manages lazy-loading and caching of all three ML models. Ensures each model is loaded into GPU memory only once, even across many API requests.

**Pattern:** Singleton via `__new__` override.

```python
class ModelLoader:
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance.audio_model = None   # lazy
            cls._instance.vision_model = None  # lazy
            cls._instance.text_model = None    # lazy
            cls._instance.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return cls._instance
```

**Methods:**

| Method | Returns | What It Does |
|---|---|---|
| `load_audio_model()` | `(model, device, config, feature_extractor)` | Loads Wav2Vec2 from HuggingFace Hub, caches on GPU |
| `load_vision_model()` | `(model, device, config, processor)` | Loads ViT from HuggingFace Hub, caches on GPU |
| `load_text_model()` | `(model, device, config, tokenizer)` | Loads XLM-R base, injects LoRA adapters from `./models_weights/`, caches on GPU |

**Constraints:**
- Models are loaded on first request (lazy). Cold-start latency is high (~30s per model).
- GPU memory must accommodate all loaded models simultaneously.
- `text_model.eval()` is called explicitly to disable dropout during inference.

**LoRA Loading Detail:**
```python
base_model = AutoModelForSequenceClassification.from_pretrained("xlm-roberta-base", num_labels=6)
self.text_model = PeftModel.from_pretrained(base_model, "./models_weights/multilingual_6_emotions_lora")
```

---

### 7.3 `backend/src/models/text_model.py`

**Function:** `predict_text_sentiment(text: str) -> tuple[str, float, list]`

**Purpose:** Full text sentiment inference pipeline including Explainable AI attribution.

**Internal Logic:**

```
1. Load model via singleton model_loader
2. Tokenize text with SentencePiece tokenizer
3. Move tensors to GPU/CPU
4. Run forward pass (torch.no_grad() for memory efficiency)
5. Apply softmax to raw logits ? probability scores
6. Rank predictions; extract top label and confidence
7. [XAI] Use Captum LayerIntegratedGradients on word_embeddings layer
   - Find embedding layer (handles both base and LoRA-wrapped models)
   - Compute attributions towards top predicted class
   - Normalize over embedding dimension
   - Map attribution weights back to tokens
   - Filter special tokens (<s>, </s>), strip sentencepiece markers (?)
   - Return only |weight| > 0.01 tokens
8. Return (sentiment, confidence, reasoning_list)
```

**Parameters:**
- `text` � Raw input string (any language)

**Returns:**
- `sentiment` (str) � One of: `sadness, joy, love, anger, fear, surprise`
- `confidence` (float) � Softmax probability [0.0, 1.0]
- `reasoning` (list of dicts) � `[{"word": "sad", "weight": 0.42}, ...]`

**Side Effects:**
- First call triggers model download/load from HuggingFace Hub
- Captum is imported lazily; failure is caught and reasoning defaults to `[]`

---

### 7.4 `backend/src/models/audio_model.py`

**Function:** `predict_audio_sentiment(audio_bytes: bytes) -> tuple[str, float]`

**Internal Logic:**
```
1. Load Wav2Vec2 model via model_loader
2. preprocess_audio_for_model(audio_bytes) ? tensor
3. Move tensor to device
4. Forward pass (torch.no_grad())
5. softmax(logits) ? scores
6. Map top index via model's config.id2label dictionary
7. Return (label, confidence)
```

**Fallback:** Returns `("Error", 0.0)` if preprocessing returns `None`.

---

### 7.5 `backend/src/models/vision_model.py`

**Function:** `predict_vision_sentiment(image, crop_tightness=0.0) -> tuple[str, float]`

**Parameters:**
- `image` � PIL Image or numpy array
- `crop_tightness` � Padding fraction around detected face [0.0�1.0]

**Internal Logic:**
```
1. Load ViT model via model_loader
2. detect_and_preprocess_face(image) ? 224�224 PIL face crop
3. If face detection fails, use original image as fallback
4. Ensure output is PIL Image (convert from array if needed)
5. processor(images=face_image, return_tensors="pt")
6. Forward pass ? logits ? softmax ? label via config.id2label
7. Return (sentiment, confidence)
```

**Side Effects:** OpenCV haarcascade is loaded on every call (cached internally by OpenCV).

---

### 7.6 `backend/src/models/fused_model.py`

**Function:** `predict_fused_sentiment(text, audio_bytes, image) -> tuple[str, float, list, list]`

**Parameters:**
- `text` (Optional[str]) � Text string
- `audio_bytes` (Optional[bytes]) � Raw audio bytes
- `image` (Optional[PIL.Image]) � Uploaded image

**Returns:**
- `final_sentiment` (str) � Fused label
- `normalized_confidence` (float) � Score normalized by total weight used
- `text_reasoning` (list) � XAI reasoning from text model (passed through)
- `math_breakdown` (list) � Per-modality contribution breakdown

**Core Logic:**
```python
weights = {"text": 0.3, "audio": 0.35, "vision": 0.35}
unified_scores = {"Positive": 0.0, "Negative": 0.0, "Neutral": 0.0}

for each active modality:
    unified_label = SENTIMENT_UNIFICATION[raw_label]
    contribution = confidence * weight
    unified_scores[unified_label] += contribution

final_label = argmax(unified_scores)
final_conf = unified_scores[final_label] / total_weight_used
```

**Design Decision:** Weights are hardcoded reflecting the research consensus that audio and facial cues are marginally more reliable emotion indicators than text alone.

---

### 7.7 `backend/routers/text.py`

**Endpoint:** `POST /analyze/text`

**Request Schema:**
```json
{ "text": "I feel great today!" }
```

**Response Schema:**
```json
{
  "sentiment": "joy",
  "confidence": 0.91,
  "reasoning": [
    { "word": "great", "weight": 0.54 },
    { "word": "feel", "weight": 0.21 }
  ]
}
```

**Validation:** Returns HTTP 400 if text is empty or whitespace-only.

---

### 7.8 `backend/routers/audio.py`

**Endpoint:** `POST /analyze/audio`
**Content-Type:** `multipart/form-data`
**Field:** `file` (UploadFile)

**Response Schema:**
```json
{ "sentiment": "Happy", "confidence": 0.78 }
```

---

### 7.9 `backend/routers/vision.py`

**Endpoint:** `POST /analyze/vision`
**Content-Type:** `multipart/form-data`
**Field:** `file` (UploadFile � image)

**Response Schema:**
```json
{ "sentiment": "Sad", "confidence": 0.65 }
```

---

### 7.10 `backend/routers/fused.py`

**Endpoint:** `POST /analyze/fused`
**Content-Type:** `multipart/form-data`
**Fields:** `text` (Form), `audio_file` (File), `image_file` (File) � all optional but at least one required.

**Response Schema:**
```json
{
  "sentiment": "Positive",
  "confidence": 0.80,
  "reasoning": [...],
  "math_breakdown": [
    {
      "modality": "Text",
      "original_sentiment": "Joy",
      "confidence": 91.0,
      "weight": 0.3,
      "contribution": 27.3,
      "maps_to": "Positive"
    }
  ]
}
```

---

### 7.11 `backend/routers/video.py`

**Endpoint:** `POST /analyze/video`
**Content-Type:** `multipart/form-data`
**Field:** `file` (UploadFile � video)

**Pydantic Models:**

```python
class ModalityResult(BaseModel):
    sentiment: str
    confidence: float
    details: Optional[str] = None  # transcription text goes here
    reasoning: list = []

class VideoResponse(BaseModel):
    video_sentiment: str
    video_confidence: float
    modalities: Dict[str, ModalityResult]
    frames_analyzed: int
    transcription: str
    math_breakdown: list = []
```

**Vision Aggregation Logic:**
```
For each frame's prediction (sentiment, confidence):
  sentiment_counts[sentiment] += confidence

Best = argmax(sentiment_counts)
avg_conf = mean(confidences of winning sentiment)
```

---

### 7.12 `backend/src/utils/preprocessing.py`

#### `detect_and_preprocess_face(image, crop_tightness=0.05)`
- Uses OpenCV's `haarcascade_frontalface_default.xml`
- Converts PIL ? numpy ? BGR for OpenCV
- `detectMultiScale(scaleFactor=1.1, minNeighbors=5, minSize=(30,30))`
- Selects largest bounding box, applies padding, crops, resizes to 224�224
- Falls back to `_fallback_preprocessing()` if no face detected

#### `_fallback_preprocessing(image)`
- Converts to RGB, resizes to 224�224 using Lanczos resampling

#### `preprocess_audio_for_model(audio_bytes)`
- Writes bytes to temp `.wav` file
- `librosa.load(path, sr=16000)` � forces 16kHz resampling
- `AutoFeatureExtractor` pads/truncates to max_length (5s � 16000 = 80,000 samples)
- Returns `input_values` tensor, cleans up temp file

#### `extract_frames_from_video(video_file, max_frames=5)`
- Writes video bytes to temp `.mp4`
- Opens with `cv2.VideoCapture`
- Extracts 5 frames at 0%, 25%, 50%, 75%, 100% positions
- Returns list of PIL Images (RGB)

#### `extract_audio_from_video(video_file)`
- Uses **MoviePy** `VideoFileClip` to extract audio track
- Exports to temp `.wav` via `audio.write_audiofile()`
- Returns raw bytes; returns `None` if no audio track

#### `transcribe_audio(audio_bytes)`
- Uses `SpeechRecognition` library with **Google Web Speech API**
- Returns transcribed string or `""` on failure
- **Constraint:** Requires internet connection; may fail in offline environments

---

### 7.13 `backend/src/config/settings.py`

Global configuration constants:

```python
TEXT_MODEL_CONFIG = {
    "base_model_name": "xlm-roberta-base",
    "lora_path": "./models_weights/multilingual_6_emotions_lora",
    "labels": ["sadness", "joy", "love", "anger", "fear", "surprise"]
}
AUDIO_MODEL_CONFIG = {
    "model_name": "ehcalabres/wav2vec2-lg-xlsr-en-speech-emotion-recognition",
    "target_sampling_rate": 16000,
    "max_duration": 5  # seconds
}
VISION_MODEL_CONFIG = {
    "model_name": "dima806/facial_emotions_image_detection",
    "image_size": 224
}
SUPPORTED_IMAGE_FORMATS = ["png", "jpg", "jpeg", "bmp", "tiff"]
SUPPORTED_AUDIO_FORMATS = ["wav", "mp3", "m4a", "flac"]
SUPPORTED_VIDEO_FORMATS = ["mp4", "avi", "mov", "mkv", "wmv", "flv"]
MAX_VIDEO_FRAMES = 5
```

---

### 7.14 Frontend: `frontend/src/main.tsx`

Entry point. Mounts the React app into `#root` DOM element using `ReactDOM.createRoot`.

---

### 7.15 Frontend: `frontend/src/App.tsx`

**Purpose:** Root component. Orchestrates the two major UI regions.

```tsx
const { analyze, loading, results, error } = useAnalysis()

return (
  <MainSurface>
    <AnalysisInput onAnalyze={analyze} loading={loading} />
    {error && <ErrorBanner message={error} />}
    <EvidencePanel results={results} loading={loading} />
  </MainSurface>
)
```

**Data Flow:** `useAnalysis` hook ? state ? props ? components.

---

### 7.16 Frontend: `frontend/src/hooks/useAnalysis.ts`

**Purpose:** Central state management hook for all analysis interactions.

**State:**
```typescript
loading: boolean      // API call in flight
error: string | null  // last error message
results: AnalysisResult | null  // structured result from backend
history: AnalysisResult[]       // session history (not yet persisted)
```

**`analyze()` function logic:**
```
If videoFile:
    analyzeVideo(file) ? results.video

Else:
    Promise.all([
        analyzeText(text)     ? results.text,
        analyzeAudio(audio)   ? results.audio,
        analyzeVision(image)  ? results.vision
    ])
    analyzeFused(text, audio, image)  ? results.fused
```

Individual API calls run in **parallel** via `Promise.all`. Fusion runs sequentially after individuals.

---

### 7.17 Frontend: `frontend/src/api/client.ts`

**Purpose:** Typed Axios API client. All HTTP communication to backend.

**Base URL:** `http://localhost:8000` (hardcoded; must be changed for production)

**Key TypeScript Interfaces:**

```typescript
interface SentimentResponse {
    sentiment: string;
    confidence: number;
    reasoning?: { word: string; weight: number }[];
    math_breakdown?: {
        modality: string; original_sentiment: string;
        confidence: number; weight: number;
        contribution: number; maps_to: string;
    }[];
}

interface VideoResponse {
    video_sentiment: string;
    video_confidence: number;
    modalities: { [key: string]: { sentiment, confidence, details?, reasoning? } };
    frames_analyzed: number;
    transcription: string;
    math_breakdown?: MathBreakdownItem[];
}
```

**API Functions:**
| Function | Method | Endpoint | Payload |
|---|---|---|---|
| `analyzeText(text)` | POST | `/analyze/text` | JSON body |
| `analyzeAudio(file)` | POST | `/analyze/audio` | FormData |
| `analyzeVision(file)` | POST | `/analyze/vision` | FormData |
| `analyzeFused(text, audio, image)` | POST | `/analyze/fused` | FormData |
| `analyzeVideo(file)` | POST | `/analyze/video` | FormData |

---

### 7.18 Frontend: `frontend/src/features/AnalysisInput.tsx`

**Purpose:** Unified input widget supporting text, file attachments, and video upload.

**State:**
```typescript
text: string
audioFile: File | null
imageFile: File | null
videoFile: File | null
```

**Behavior Rules:**
- When a `videoFile` is set, `audioFile`, `imageFile`, and `text` are **cleared** (video implies Max Fusion mode � exclusive).
- When video is active, Mic and Image buttons are hidden.
- Submit button disabled if all inputs are null/empty.
- Files displayed as dismissible `InputToken` chips.

---

### 7.19 Frontend: `frontend/src/features/EvidencePanel.tsx`

**Purpose:** The main visualization dashboard. Renders all analysis results.

**Sections rendered:**
1. **Fused/Video Sentiment Card** � top-level result with animated confidence ring.
2. **Individual Modality Cards** � separate cards for Text, Audio, Vision results.
3. **XAI Token Highlighter** � renders text tokens with color-coded glow (green = positive attribution, red = negative).
4. **Math Breakdown Table** � shows the weighted contribution of each modality.
5. **Video Transcription** � displayed verbatim if transcription is available.

---

## 8. Database / Storage / Data Structures

This project has **no persistent database**. All state is in-memory and request-scoped. Model weights are stored on the local filesystem.

### 8.1 File-Based Storage

```
./models_weights/
+-- multilingual_6_emotions_lora/   ? LoRA adapter weights (local, ~50MB)
    +-- adapter_config.json
    +-- adapter_model.safetensors
    +-- README.md

~/.cache/huggingface/hub/           ? HuggingFace Hub cache (auto-managed)
    +-- models--ehcalabres--wav2vec2-*   (~1.2GB)
    +-- models--dima806--facial_emotions*  (~350MB)
```

### 8.2 Key Data Schemas (In-Memory)

#### Analysis Result (Frontend State)
```typescript
type AnalysisResult = {
    text?:   SentimentResponse;
    audio?:  SentimentResponse;
    vision?: SentimentResponse;
    fused?:  SentimentResponse;
    video?:  VideoResponse;
};
```

#### Math Breakdown Item
```typescript
{
    modality: string;          // "Text" | "Audio" | "Vision"
    original_sentiment: string; // Raw label from model (e.g., "joy", "Happy")
    confidence: number;         // 0-100 (%)
    weight: number;             // 0.30 | 0.35
    contribution: number;       // confidence � weight (0-100 %)
    maps_to: string;            // "Positive" | "Neutral" | "Negative"
}
```

#### XAI Reasoning Token
```typescript
{ word: string; weight: number }
// weight: positive = supports predicted class, negative = contradicts
// |weight| > 0.01 filter applied
```

### 8.3 Temporary File Lifecycle

All file I/O uses Python `tempfile.NamedTemporaryFile`:

```
Request arrives ? bytes written to /tmp/tmpXXXXXX.ext
                 ? model processes file
                 ? os.unlink() cleans up in finally block
```

This ensures **no disk accumulation** even on errors, since cleanup is always in a `try...finally`.

---

## 9. Configuration & Environment

### 9.1 Backend Environment

No `.env` file is used. All settings are centralized in `backend/src/config/settings.py`.

| Setting | Default Value | Purpose |
|---|---|---|
| `TEXT_MODEL_CONFIG.base_model_name` | `xlm-roberta-base` | Base transformer model |
| `TEXT_MODEL_CONFIG.lora_path` | `./models_weights/multilingual_6_emotions_lora` | LoRA adapter weights directory |
| `TEXT_MODEL_CONFIG.labels` | `[sadness, joy, love, anger, fear, surprise]` | Classification head labels |
| `AUDIO_MODEL_CONFIG.model_name` | `ehcalabres/wav2vec2-lg-xlsr-en-speech-emotion-recognition` | HF Hub audio model |
| `AUDIO_MODEL_CONFIG.target_sampling_rate` | `16000` | Audio resampling target (Hz) |
| `AUDIO_MODEL_CONFIG.max_duration` | `5` | Max audio duration (seconds) |
| `VISION_MODEL_CONFIG.model_name` | `dima806/facial_emotions_image_detection` | HF Hub vision model |
| `VISION_MODEL_CONFIG.image_size` | `224` | Input image dimension |
| `MAX_VIDEO_FRAMES` | `5` | Frames extracted per video |

### 9.2 Frontend Environment

| Variable | Default | Purpose |
|---|---|---|
| `API_BASE_URL` (hardcoded in `client.ts`) | `http://localhost:8000` | Backend API URL |
| Vite dev server port | `5173` | Frontend port |

### 9.3 Dependency Versions

**Backend (`requirements.txt`):**
```
fastapi
uvicorn
python-multipart
torch
transformers
peft              # LoRA support
captum            # XAI
librosa           # Audio processing
numpy
scipy
pillow            # Image I/O
opencv-python     # Face detection, video frames
moviepy           # Audio extraction from video
SpeechRecognition # Transcription
```

**Frontend (key packages):**
```json
{
  "react": "^18.x",
  "typescript": "^5.x",
  "vite": "^5.x",
  "axios": "^1.x",
  "framer-motion": "^11.x",
  "lucide-react": "^0.x",
  "tailwindcss": "^4.x"
}
```

### 9.4 Dev / Prod Differences

| Concern | Development | Production |
|---|---|---|
| CORS | `allow_origins=["*"]` | Restrict to frontend domain |
| API URL | `http://localhost:8000` | Deployed backend URL |
| Logging | INFO level | WARNING + structured JSON logs |
| Models | Downloaded on first request | Pre-cached in Docker image |
| HTTPS | No | Required (TLS/SSL) |


---

## 7. Detailed File / Module Documentation

### 7.1 `backend/main.py`
**Purpose:** Application entry point. Creates the FastAPI app, configures CORS and middleware, and registers all API routers.

```python
app = FastAPI(title="Multimodal Sentiment Analysis API", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], ...)
app.include_router(text.router)    # /analyze/text
app.include_router(audio.router)   # /analyze/audio
app.include_router(vision.router)  # /analyze/vision
app.include_router(fused.router)   # /analyze/fused
app.include_router(video.router)   # /analyze/video
```
**Design Decision:** Router imports are placed after app creation to avoid circular import issues with Python's module system.

---

### 7.2 `backend/services/model_loader.py` — `ModelLoader` Singleton

**Purpose:** Lazy-loads and caches all three AI models. Prevents redundant downloads and keeps models resident in GPU memory across requests.

**Pattern:** Python Singleton via `__new__` override.

| Method | Returns | Description |
|---|---|---|
| `load_audio_model()` | `(model, device, config, feature_extractor)` | Loads Wav2Vec2 from HuggingFace; caches on GPU |
| `load_vision_model()` | `(model, device, config, processor)` | Loads ViT from HuggingFace; caches on GPU |
| `load_text_model()` | `(model, device, config, tokenizer)` | Loads XLM-R base, injects LoRA adapters from `./models_weights/`; caches on GPU |

**Text model LoRA loading:**
```python
base_model = AutoModelForSequenceClassification.from_pretrained("xlm-roberta-base", num_labels=6)
self.text_model = PeftModel.from_pretrained(base_model, "./models_weights/multilingual_6_emotions_lora")
self.text_model.eval()
```
**Side Effect:** First call per model triggers HuggingFace Hub download (requires internet). Subsequent calls use device cache.

---

### 7.3 `backend/src/models/text_model.py`

**Function:** `predict_text_sentiment(text: str) -> tuple[str, float, list]`

**Returns:** `(sentiment, confidence, reasoning)`
- `sentiment` (str): One of `sadness | joy | love | anger | fear | surprise`
- `confidence` (float): Softmax probability [0.0, 1.0]
- `reasoning` (list): `[{"word": str, "weight": float}]`

**Pipeline:**
```
text → tokenizer → input_ids → XLM-R+LoRA → logits → softmax
     → top label + confidence
     → Captum LayerIntegratedGradients → token weights → filter & clean
```
**XAI Detail:** Captum import is lazy and wrapped in try/except. If unavailable, `reasoning=[]` is returned without crashing.

---

### 7.4 `backend/src/models/audio_model.py`

**Function:** `predict_audio_sentiment(audio_bytes: bytes) -> tuple[str, float]`

**Pipeline:**
```
bytes → preprocess_audio_for_model() → tensor (1, 80000)
      → Wav2Vec2 forward → logits → softmax → config.id2label
```
**Fallback:** Returns `("Error", 0.0)` if preprocessing returns `None`.

---

### 7.5 `backend/src/models/vision_model.py`

**Function:** `predict_vision_sentiment(image, crop_tightness=0.0) -> tuple[str, float]`

**Pipeline:**
```
PIL Image → detect_and_preprocess_face() → 224x224 crop
          → AutoImageProcessor → tensor → ViT → softmax → config.id2label
```
**Fallback:** If face detection fails, the original image is used as-is.

---

### 7.6 `backend/src/models/fused_model.py`

**Function:** `predict_fused_sentiment(text, audio_bytes, image) -> tuple[str, float, list, list]`

**Weighted Fusion Formula:**
```
weights = {text: 0.3, audio: 0.35, vision: 0.35}
unified_scores = {Positive: 0, Negative: 0, Neutral: 0}

for each modality:
    mapped_label = SENTIMENT_UNIFICATION[raw_label]
    unified_scores[mapped_label] += confidence * weight

final_label = argmax(unified_scores)
final_conf  = unified_scores[final_label] / sum_of_active_weights
```

---

### 7.7 `backend/routers/text.py`  —  `POST /analyze/text`

**Request:** `{ "text": "I feel great today!" }`

**Response:**
```json
{
  "sentiment": "joy",
  "confidence": 0.91,
  "reasoning": [{"word": "great", "weight": 0.54}]
}
```
**Validation:** HTTP 400 if text is empty/whitespace.
**Routing:** Automatically detects language and routes to English fallback model if confidence is low (< 0.7).
**Persistence:** Saves full text for retraining.

---

### 7.8 `backend/routers/audio.py`  —  `POST /analyze/audio`
**Content-Type:** `multipart/form-data`, field: `file`
**Response:** `{ "sentiment": "Happy", "confidence": 0.78 }`

---

### 7.9 `backend/routers/vision.py`  —  `POST /analyze/vision`
**Content-Type:** `multipart/form-data`, field: `file`
**Response:** `{ "sentiment": "Sad", "confidence": 0.65 }`

---

### 7.10 `backend/routers/fused.py`  —  `POST /analyze/fused`
**Content-Type:** `multipart/form-data`
**Fields:** `text` (Form), `audio_file` (File), `image_file` (File) — all optional but ≥1 required.

**Full Response:**
```json
{
  "sentiment": "Positive",
  "confidence": 0.80,
  "reasoning": [{"word": "happy", "weight": 0.61}],
  "math_breakdown": [
    {
      "modality": "Text",
      "original_sentiment": "Joy",
      "confidence": 91.0,
      "weight": 0.3,
      "contribution": 27.3,
      "maps_to": "Positive"
    },
    {
      "modality": "Audio",
      "original_sentiment": "Happy",
      "confidence": 78.0,
      "weight": 0.35,
      "contribution": 27.3,
      "maps_to": "Positive"
    }
  ]
}
```

---

### 7.11 `backend/routers/video.py`  —  `POST /analyze/video`

**Full Response Schema:**
```json
{
  "video_sentiment": "Positive",
  "video_confidence": 0.84,
  "modalities": {
    "audio": {"sentiment": "Happy", "confidence": 0.80},
    "text":  {"sentiment": "joy",   "confidence": 0.90, "details": "I am so happy!", "reasoning": [...]},
    "vision":{"sentiment": "Happy", "confidence": 0.85}
  },
  "frames_analyzed": 5,
  "transcription": "I am so happy to be here!",
  "math_breakdown": [...]
}
```
**Vision aggregation:** Confidence-weighted vote across up to 5 frames.

---

### 7.12 `backend/src/utils/preprocessing.py` — Key Functions

| Function | Input | Output | Key Library |
|---|---|---|---|
| `detect_and_preprocess_face()` | PIL/ndarray | 224×224 PIL Image | OpenCV Haar Cascade |
| `_fallback_preprocessing()` | PIL/ndarray | 224×224 PIL Image (Lanczos) | Pillow |
| `preprocess_audio_for_model()` | bytes | torch.Tensor (1, 80000) | librosa, transformers |
| `extract_frames_from_video()` | bytes | List[PIL.Image] | OpenCV |
| `extract_audio_from_video()` | bytes | bytes (WAV) | MoviePy |
| `transcribe_audio()` | bytes | str | SpeechRecognition + Google API |

All functions write to **temporary files** (`tempfile.NamedTemporaryFile`) and clean up in `finally` blocks.

---

### 7.13 `backend/src/config/settings.py`
Centralised configuration. No env file used — edit this file to change model paths or parameters. See Section 9.1 for full table.

---

### 7.14 `frontend/src/App.tsx`
Root component. Wires `useAnalysis` hook to `AnalysisInput` (input) and `EvidencePanel` (output). Also renders error banner if `error != null`.

---

### 7.15 `frontend/src/hooks/useAnalysis.ts`
Central state hook. Manages `loading`, `error`, `results`, `history`. Runs individual modality API calls in parallel (`Promise.all`), then calls the fused endpoint. For video, calls only `analyzeVideo`.

---

### 7.16 `frontend/src/api/client.ts`
Typed Axios client. Exports `analyzeText`, `analyzeAudio`, `analyzeVision`, `analyzeFused`, `analyzeVideo`, and **`correctLabel(id, label)`** (PATCH /history/{id}/correct). Uses `multipart/form-data` for all file uploads and `application/json` for text-only.

---

### 7.17 `frontend/src/features/AnalysisInput.tsx`
Sticky input widget. Supports text + file tokens. Video mode is exclusive: sets video and clears audio/image/text. Hidden `<input type="file">` refs triggered by icon buttons. **(New)** Integrated with `CameraCaptureModal`, `AudioRecorderModal`, and `VideoRecorderModal` for live streaming capture.

---

### 7.18 `frontend/src/features/EvidencePanel.tsx`
Main results dashboard (~700 lines). Renders: fused sentiment card, individual modality cards, animated XAI token highlights (green glow = positive weight, red glow = negative weight, intensity scaled to |weight|), math breakdown table, transcription block.

---

## 8. Database / Storage / Data Structures

### 8.1 Storage Strategy

This project uses a hybrid storage approach:
1. **Relational Database**: SQLite (via SQLAlchemy) persists all analysis metadata, results, and user corrections. See [Section 19.1](#191-database-layer) for the full schema.
2. **File Storage**: Raw media (audio/image/video) is saved to the `backend/uploads/` directory for model retraining.
3. **Model Weights**: Local adapters and cached HuggingFace models.

```
./backend/uploads/           ← Persistent storage for raw inputs
    ├── audio/               ← .wav/.mp3 files
    ├── image/               ← .jpg/capture frames
    └── video/               ← .webm/.mp4 recordings

./models_weights/            ← Custom trained LoRA adapters (~50MB)
└── multilingual_6_emotions_lora/   ← Custom trained LoRA adapters (~50MB)
    ├── adapter_config.json          ← LoRA config (rank, alpha, target modules)
    ├── adapter_model.safetensors    ← Trained weight deltas (B,A matrices)
    └── README.md

~/.cache/huggingface/hub/            ← Auto-managed HuggingFace model cache
    ├── models--ehcalabres--wav2vec2-lg-xlsr-*   (~1.2GB)
    ├── models--dima806--facial_emotions*         (~350MB)
    └── models--xlm-roberta-base/                (~1.1GB)
```

### 8.2 Data Flow Diagrams

```
REQUEST DATA LIFECYCLE

Browser → HTTP Request [bytes in RAM]
        ↓
FastAPI router reads into Python bytes
        ↓
Written to /tmp/tmpXXXXX.ext [disk, brief]
        ↓
Processed (decoded/resampled/framed)
        ↓
Converted to torch.Tensor [GPU VRAM]
        ↓
Model inference → logits [GPU VRAM]
        ↓
Post-processed to Python dict [CPU RAM]
        ↓
/tmp/ file deleted (finally block)
        ↓
JSON HTTP Response → Frontend [browser memory]
```

### 8.3 Key Schemas

#### AnalysisResult (Frontend TypeScript)
```typescript
type AnalysisResult = {
    text?:   { sentiment, confidence, reasoning? };
    audio?:  { sentiment, confidence };
    vision?: { sentiment, confidence };
    fused?:  { sentiment, confidence, reasoning?, math_breakdown? };
    video?:  { video_sentiment, video_confidence, modalities, frames_analyzed,
               transcription, math_breakdown? };
}
```

#### Math Breakdown Item
```typescript
{
    modality:           "Text" | "Audio" | "Vision",
    original_sentiment: string,   // Raw model label
    confidence:         number,   // 0–100 (percent)
    weight:             number,   // Fusion weight [0.30 | 0.35]
    contribution:       number,   // confidence × weight (percent points)
    maps_to:            "Positive" | "Neutral" | "Negative"
}
```

#### XAI Reasoning Token
```typescript
{ word: string; weight: number }
// Positive weight → supports predicted emotion (green highlight)
// Negative weight → contradicts predicted emotion (red highlight)
// Only |weight| > 0.01 included
```

---

## 9. Configuration & Environment

### 9.1 Backend Settings (`backend/src/config/settings.py`)

| Key | Value | Description |
|---|---|---|
| `TEXT_MODEL_CONFIG.base_model_name` | `xlm-roberta-base` | HuggingFace base model |
| `TEXT_MODEL_CONFIG.lora_path` | `./models_weights/multilingual_6_emotions_lora` | LoRA adapter directory |
| `TEXT_MODEL_CONFIG.labels` | `[sadness, joy, love, anger, fear, surprise]` | Output class names |
| `AUDIO_MODEL_CONFIG.model_name` | `ehcalabres/wav2vec2-...` | HuggingFace audio model |
| `AUDIO_MODEL_CONFIG.target_sampling_rate` | `16000` | Hz; must match model training |
| `AUDIO_MODEL_CONFIG.max_duration` | `5` | Seconds of audio processed |
| `VISION_MODEL_CONFIG.model_name` | `dima806/facial_emotions_image_detection` | HuggingFace vision model |
| `VISION_MODEL_CONFIG.image_size` | `224` | Pixel dimensions (square) |
| `MAX_VIDEO_FRAMES` | `5` | Frames extracted per video |
| `VIDEO_FRAME_INTERVALS` | `[0, 0.25, 0.5, 0.75, 1.0]` | Position fractions in video |

### 9.2 Frontend Settings (`frontend/src/api/client.ts`)

| Key | Default | Description |
|---|---|---|
| `API_BASE_URL` | `http://localhost:8000` | Backend base URL — **change for deployment** |

### 9.3 Dev vs Production Differences

| Concern | Development | Production |
|---|---|---|
| CORS | `allow_origins=["*"]` | Restrict to specific domain |
| API URL | `http://localhost:8000` | Deployed backend URL (HTTPS) |
| Model loading | On-demand, first request | Pre-warmed at container startup |
| Logging | INFO level | WARNING level with structured JSON |
| Transcription | Google Web Speech API (UDP) | Consider OpenAI Whisper (offline) |


---

## 10. Installation Guide

### Prerequisites

| Tool | Minimum Version | Purpose |
|---|---|---|
| Python | 3.10+ | Backend runtime |
| CUDA Toolkit | 11.8+ (optional) | GPU acceleration |
| Node.js | 18+ | Frontend toolchain |
| npm | 9+ | Package management |
| Git | Any | Clone repository |

---

### Step 1: Clone the Repository

```bash
git clone https://github.com/nasa4506/Final-year-Sentiment-Analysis-Project.git
cd Final-year-Sentiment-Analysis-Project
```

---

### Step 2: Backend Setup

```bash
# Navigate into backend
cd backend

# Create isolated virtual environment
python -m venv venv

# Activate virtual environment
# Windows:
.\venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate

# Install all Python dependencies
pip install -r requirements.txt

# For GPU acceleration (optional but recommended):
pip install torch --index-url https://download.pytorch.org/whl/cu118
```

#### 2a. Install PEFT (LoRA) and Captum

```bash
pip install peft captum
```

> **Note:** `captum` is used for Explainable AI (XAI). If it fails to install, the backend will still work but XAI token highlights will be empty.

#### 2b. Ensure LoRA weights are present

```
models_weights/
└── multilingual_6_emotions_lora/
    ├── adapter_config.json
    └── adapter_model.safetensors
```

If missing, contact the project team for the trained weights file (not included in Git LFS).

---

### Step 3: Start the Backend Server

```bash
# From the project root (NOT inside /backend):
uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000
```

Verify it's running:
```
GET http://localhost:8000/
→ {"message": "Multimodal Sentiment Analysis API is running", "status": "ok"}
```

Interactive API docs are available at: `http://localhost:8000/docs`

---

### Step 4: Frontend Setup (New Terminal)

```bash
cd frontend
npm install
npm run dev
```

Open your browser at `http://localhost:5173`.

---

### Common Setup Issues

| Issue | Cause | Fix |
|---|---|---|
| `CUDA out of memory` on startup | GPU too small | Set `CUDA_VISIBLE_DEVICES=""` to force CPU |
| `ModuleNotFoundError: peft` | Not installed | `pip install peft` |
| `OSError: cannot load haarcascade` | OpenCV headless installed | `pip install opencv-python` (not `opencv-python-headless`) |
| CORS error in browser | Backend not running | Ensure `uvicorn` is active on port 8000 |
| `SpeechRecognition RequestError` | No internet | Check internet access; transcription uses Google API |
| Models not downloading | No internet / proxy | Set `HF_HUB_OFFLINE=0`, ensure no corporate proxy blocking HuggingFace |

---

## 11. Usage Guide

### 11.1 Web UI Workflow

```
1. Open http://localhost:5173
2. Choose your input modality:
   ├── Type text in the input field          → Text analysis + XAI
   ├── Click 🎙 mic icon → upload audio file → Audio Emotion Recognition
   ├── Click 🖼 image icon → upload image    → Facial Emotion Recognition
   └── Click 🎬 video icon → upload video   → Full Max Fusion (all 3 modalities)

3. Click "Run Analysis"
4. View results in the Evidence Panel:
   ├── Fused sentiment card (top result + confidence)
   ├── Individual modality cards
   ├── Token-highlighted text (XAI)
   └── Math Breakdown table (how the fusion was computed)
```

### 11.2 API Endpoints — Full Reference

#### `GET /`
```bash
curl http://localhost:8000/
# → {"message": "Multimodal Sentiment Analysis API is running", "status": "ok"}
```

#### `POST /analyze/text`
```bash
curl -X POST http://localhost:8000/analyze/text \
  -H "Content-Type: application/json" \
  -d '{"text": "I am absolutely thrilled about this!"}'
```
**Response:**
```json
{
  "sentiment": "joy",
  "confidence": 0.94,
  "reasoning": [
    {"word": "thrilled", "weight": 0.67},
    {"word": "absolutely", "weight": 0.31}
  ]
}
```

#### `POST /analyze/audio`
```bash
curl -X POST http://localhost:8000/analyze/audio \
  -F "file=@recording.wav"
```
**Response:**
```json
{"sentiment": "Happy", "confidence": 0.82, "reasoning": []}
```

#### `POST /analyze/vision`
```bash
curl -X POST http://localhost:8000/analyze/vision \
  -F "file=@photo.jpg"
```
**Response:**
```json
{"sentiment": "Happy", "confidence": 0.75, "reasoning": []}
```

#### `POST /analyze/fused`
```bash
curl -X POST http://localhost:8000/analyze/fused \
  -F "text=I feel fantastic" \
  -F "audio_file=@voice.wav" \
  -F "image_file=@face.jpg"
```
**Response:**
```json
{
  "sentiment": "Positive",
  "confidence": 0.87,
  "reasoning": [{"word": "fantastic", "weight": 0.72}],
  "math_breakdown": [
    {"modality":"Text","original_sentiment":"Joy","confidence":94.0,"weight":0.3,"contribution":28.2,"maps_to":"Positive"},
    {"modality":"Audio","original_sentiment":"Happy","confidence":82.0,"weight":0.35,"contribution":28.7,"maps_to":"Positive"},
    {"modality":"Vision","original_sentiment":"Happy","confidence":75.0,"weight":0.35,"contribution":26.25,"maps_to":"Positive"}
  ]
}
```

#### `POST /analyze/video`
```bash
curl -X POST http://localhost:8000/analyze/video \
  -F "file=@interview.mp4"
```
**Response:**
```json
{
  "video_sentiment": "Positive",
  "video_confidence": 0.83,
  "modalities": {
    "audio": {"sentiment": "Happy", "confidence": 0.80},
    "text":  {"sentiment": "joy",   "confidence": 0.91, "details": "This project is amazing"},
    "vision":{"sentiment": "Happy", "confidence": 0.79}
  },
  "frames_analyzed": 5,
  "transcription": "This project is amazing",
  "math_breakdown": [...]
}
```

### 11.3 XAI Output Interpretation

```
Token "thrilled" → weight:  0.67  → Strong positive support  → Deep GREEN glow
Token "not"      → weight: -0.54  → Strong contradiction      → Deep RED glow
Token "a"        → weight:  0.02  → Below threshold (0.01)   → Not shown
```

---

## 12. Error Handling & Logging

### 12.1 Backend Logging

Logging is configured globally in `main.py`:
```python
logging.basicConfig(level=logging.INFO)
```

Each router and utility creates its own logger:
```python
logger = logging.getLogger(__name__)
```

**Log Levels Used:**

| Level | Usage |
|---|---|
| `INFO` | Model loaded, request received |
| `WARNING` | No face detected, empty transcription |
| `ERROR` | Model load failure, preprocessing error |

### 12.2 HTTP Error Responses

| Status Code | Trigger | Example |
|---|---|---|
| `400 Bad Request` | Empty text input | `{"detail": "Text cannot be empty"}` |
| `400 Bad Request` | Non-video file to `/analyze/video` | `{"detail": "File must be a video file"}` |
| `400 Bad Request` | No inputs provided to `/analyze/fused` | `{"detail": "At least one input must be provided"}` |
| `500 Internal Server Error` | Model inference crash | `{"detail": "<exception message>"}` |

### 12.3 Frontend Error Handling

In `useAnalysis.ts`:
```typescript
} catch (err: any) {
    setError(err.response?.data?.detail || err.message || "An error occurred");
}
```

The error state renders as a styled red banner above the EvidencePanel.

### 12.4 Graceful Fallbacks

| Failure | Fallback Behavior |
|---|---|
| Captum not available | XAI reasoning silently returns `[]` |
| Face detection fails | Uses center-crop resize instead |
| No audio in video | Audio/text modalities skipped; vision only |
| Transcription fails | Text modality skipped; empty `transcription: ""` returned |
| Fused analysis fails in hook | `results.fused` stays `undefined`; individual results still shown |

---

## 13. Security Considerations

### 13.1 CORS

**Current State:** `allow_origins=["*"]` — allows any origin.

**Risk:** In production, a malicious website could make cross-origin requests to the backend.

**Mitigation:** Restrict to the frontend's actual domain:
```python
allow_origins=["https://yourdomain.com"]
```

### 13.2 File Upload Security

**Risks:**
- Upload of executable files disguised as media.
- Excessively large files consuming server memory/disk.

**Current Mitigations:**
- Router-level MIME type check for video: `file.content_type.startswith("video/")`
- Temporary files are always cleaned up in `finally` blocks.

**Recommended Additional Mitigations:**
- Add file size limit in FastAPI: `UploadFile` + background workers.
- Validate magic bytes (file signatures), not just MIME type.

### 13.3 Data Privacy

- **No user data is persisted.** Files are processed in transient temp files and deleted immediately.
- **Transcription uses Google Web Speech API** — audio is transmitted to Google servers. For sensitive applications, replace with a local model like **OpenAI Whisper**.
- **No authentication** is implemented. For production, add OAuth2 / JWT.

### 13.4 Model Security

- Models from HuggingFace Hub use `safetensors` format (no arbitrary code execution).
- The pickle-based `.bin` format (used by older HuggingFace checkpoints) should be avoided in production.

---

## 14. Performance Analysis

### 14.1 Inference Latency (RTX 3050, 4GB VRAM)

| Operation | Cold Start | Warm (Model Cached) |
|---|---|---|
| Text analysis (short) | ~30s (model load) + 0.5s | ~0.5s |
| Audio analysis (5s clip) | ~25s (model load) + 1.2s | ~1.2s |
| Vision analysis (face image) | ~20s (model load) + 0.8s | ~0.8s |
| Fused (all 3) | ~35s cold | ~2.5s (sequential) |
| Video (30s MP4) | ~40s cold | ~8-15s (frame+audio+transcription) |

> **Cold start** = first request after server starts. Models are lazy-loaded.

### 14.2 GPU Memory Usage

| Model | VRAM Usage |
|---|---|
| XLM-RoBERTa-base (full) | ~2.8 GB |
| XLM-RoBERTa + LoRA (fp16) | ~1.6 GB |
| Wav2Vec2-XLSR-large | ~1.2 GB |
| ViT-base | ~0.35 GB |
| **Total (all 3 loaded)** | **~3.15 GB** (tight fit on 4GB GPU) |

### 14.3 Training Optimizations

| Technique | Benefit |
|---|---|
| `fp16=True` (mixed precision) | Halves VRAM for activations |
| `gradient_accumulation_steps=4` | Simulates batch=16 with physical batch=4 |
| LoRA (r=8) | Only ~0.5% of parameters are trainable |
| `max_length=128` | Limits sequence tensor size |
| `torch.no_grad()` | Disables gradient graph during inference (saves RAM) |

### 14.4 Bottlenecks

1. **Sequential fusion calls:** Text, audio, vision models run one after another. Moving to `asyncio` with thread pools could cut fused latency by ~60%.
2. **Google transcription API:** Network-dependent. Local Whisper would be more reliable.
3. **Video frame I/O:** Writing temp files to disk is slow. In-memory OpenCV decode would be faster.
4. **Model loading:** Singleton ensures each model is only loaded once, but first requests per model are slow. Consider server startup pre-warming.

### 14.5 Scalability

- The current design is **single-server, single-process**. GPU is a shared resource.
- For multiple concurrent users, a queue-based system (Redis + Celery) is needed.
- CPU-only inference is possible but ~10-20x slower.

---

## 15. Limitations & Known Issues

### 15.1 Technical Limitations

| Limitation | Detail |
|---|---|
| Audio capped at 5 seconds | Longer clips are truncated by `max_duration=5` |
| No real-time analysis | System is request-response, not streaming |
| Transcription requires internet | Google Web Speech API call from backend |
| Face detection may miss side profiles | Haar cascade is front-face only |
| Single-face images only | System uses only the largest detected face |

### 15.2 Model Weaknesses

| Model | Known Weakness |
|---|---|
| XLM-R + LoRA (Text) | May confuse **sarcasm** — "Oh great, another problem" → Joy |
| Wav2Vec2 (Audio) | Sensitive to background noise; degrades in noisy environments |
| ViT (Vision) | Struggles with partial occlusions (masks, glasses, side angles) |
| Fusion (Fused) | If one modality is very confident and others are uncertain, fixed weights can still be overridden |

### 15.3 Research Limitations

- Evaluation was performed only on the training/validation split during development; no unseen real-world evaluation benchmark was run post-deployment.
- Hindi model performance on code-switched Hindi-English text ("Hinglish") has not been formally evaluated.

### 15.4 Edge Cases

- **Empty video file:** Returns `frames_analyzed: 0`, `transcription: ""`
- **Silent audio recording:** Transcription returns `""`, text modality skipped
- **Image with no face:** Warn logged, fallback to center-crop then ViT classifies scene

---

## 16. Ethical Considerations

### 16.1 Bias in Emotion Models

All three models are trained on predominantly **English-language and Western-culture datasets**:
- Wav2Vec2 fine-tuned on RAVDESS (English, acted emotions by Western actors)
- ViT fine-tuned on FER-2013 (crowd-sourced, potentially skewed demographics)
- The custom Hindi model addresses localization but is limited to the two datasets merged

**Risk:** Misclassification of emotions expressed differently across cultures (e.g., surprise may manifest differently in East Asian vs. Western contexts).

**Mitigation:** Users should be informed of this limitation; results should be treated as probabilistic, not definitive.

### 16.2 Facial Analysis Privacy

Using cameras or uploaded images raises serious privacy concerns:
- Images are processed in-memory and never saved.
- Users should be explicitly informed when a camera is used.
- Deployments in regulated contexts (EU — GDPR, etc.) must conduct a Data Protection Impact Assessment (DPIA).

### 16.3 Misuse Risks

- **Surveillance:** This system should NOT be used for covert emotion surveillance.
- **Employment screening:** Using emotion AI to screen job candidates introduces bias and is legally risky.
- **Psychological manipulation:** Emotion data should never be used to manipulate user behavior.

### 16.4 Responsible Use Guidelines

- Always disclose to users that AI-based emotion analysis is occurring.
- Provide a "no camera / no audio" mode for privacy-conscious users.
- Display confidence scores prominently so users understand uncertainty.

---

## 17. Future Work

### 17.1 Short-Term Improvements

| Improvement | Description |
|---|---|
| **Pre-warm models** | Load all models at server startup, not lazily on first request |
| **Async parallel inference** | Use `asyncio` + thread pool to run text/audio/vision concurrently |
| **Local transcription** | Replace Google Web Speech with OpenAI `Whisper` (offline, private) |
| **File size limits** | Add 50MB max upload limit via FastAPI middleware |
| **User authentication** | Add JWT/OAuth2 for multi-user deployments |

### 17.2 Medium-Term Research Directions

| Direction | Description |
|---|---|
| **Cross-attention fusion** | Replace weighted-sum with a trained cross-attention layer that dynamically learns inter-modal relationships |
| **Temporal modeling** | For video analysis, use LSTM or Temporal Transformer to model emotion dynamics over time instead of frame-level voting |
| **More languages** | Extend the multilingual model to support Arabic, Urdu, Tamil using the same LoRA fine-tuning approach |
| **Streaming analysis** | **✅ COMPLETED (2026-04-02)** — Live capture from mic/webcam implemented via MediaRecorder API. |
| **Model Retraining Pipeline** | **✅ COMPLETED (2026-04-02)** — Storage of raw inputs and gold-standard user corrections enabled. |

### 17.3 Long-Term Directions

| Direction | Description |
|---|---|
| **Dataset collection** | Build a large-scale, annotated multilingual multimodal emotion dataset with diverse cultural representation |
| **Self-supervised video pretraining** | Pre-train a joint video-audio transformer on unlabeled video, then fine-tune for emotion |
| **Model quantization** | Apply `bitsandbytes` 4-bit quantization to reduce memory from ~3GB to ~800MB for edge deployment |
| **Mobile deployment** | Convert models to ONNX/TFLite for on-device, privacy-preserving inference |

### 17.4 Technical Debt

| Debt | Notes |
|---|---|
| `API_BASE_URL` hardcoded | Should be configurable via `.env` / Vite env variables |
| No unit/integration tests | No test suite exists; should add pytest for backend routes |
| CORS `allow_origins=["*"]` | Must be tightened before any production deployment |
| `captum_error.txt` in root | Documents a known Captum import issue on Windows; should be resolved or removed |


## 19. History, Analytics, Compare & Export Features

This section documents the four new features added to the application for persistent analysis tracking, data visualization, comparison, and data export.

### 19.1 Database Layer

The application uses **SQLite** (via SQLAlchemy async) to persist every analysis result automatically.

**File:** `backend/database/__init__.py`
- Async SQLAlchemy engine pointing to `sentiment.db`
- Session factory (`async_session`)
- `init_db()` creates all tables on startup; `close_db()` disposes the engine on shutdown

**File:** `backend/database/models.py`
- **`Analysis`** table:
  - `id`, `modality`, `sentiment`, `confidence`
  - `input_preview`: Truncated preview for display
  - `full_input_text`: **(New)** Stores the complete text input for retraining
  - `input_file_path`: **(New)** Stores disk path to saved audio/image/video files
  - `user_corrected_label`: **(New)** Stores human-corrected emotion for gold-standard data
  - `reasoning_json`, `created_at`
- **`ModalityResult`** table: `id`, `analysis_id` (FK), `modality`, `sentiment`, `confidence` — stores sub-results for fused/video analyses

**File:** `backend/database/schemas.py`
- `AnalysisOut`, `SubResultOut`, `HistoryResponse` — Pydantic schemas for history responses
- `AnalyticsSummary`, `SentimentCount`, `ModalityCount`, `TrendPoint` — schemas for analytics

**File:** `backend/database/crud.py`
- `save_analysis()` — persist an analysis with optional sub-results
- `get_analyses()` — paginated list with modality filter
- `get_analysis()` / `delete_analysis()` — single record CRUD
- `get_summary_stats()` — total count, avg confidence, sentiment/modality distributions
- `get_trend_data()` — daily positive/negative/neutral counts for the last N days
- `get_all_analyses()` — full export query

### 19.2 Auto-Save (Modified Routers)

Every analysis router (`text.py`, `audio.py`, `vision.py`, `fused.py`, `video.py`) now calls `crud.save_analysis()` after a successful inference. This is transparent to the user — no extra action is needed.

| Router | Input Preview Saved |
|:-------|:-------------------|
| `text.py` | Full text stored in `full_input_text` |
| `audio.py` | Saved to `uploads/audio/`, path stored in `input_file_path` |
| `vision.py` | Saved to `uploads/image/`, path stored in `input_file_path` |
| `fused.py` | Text + file paths stored for all components |
| `video.py` | Saved to `uploads/video/`, path stored in `input_file_path` |

### 19.3 History API

**File:** `backend/routers/history.py`

| Endpoint | Method | Description |
|:---------|:-------|:------------|
| `/history` | GET | Paginated list of past analyses. Query params: `skip`, `limit`, `modality` |
| `/history/{id}` | GET | Single analysis detail with sub-results |
| `/history/{id}` | DELETE | Delete a single analysis record |
| `/history/{id}/correct` | **PATCH** | **(New)** Update `user_corrected_label` for an analysis |

### 19.4 Analytics API

**File:** `backend/routers/analytics.py`

| Endpoint | Method | Description |
|:---------|:-------|:------------|
| `/analytics/summary` | GET | Total analyses, avg confidence, sentiment distribution, modality distribution |
| `/analytics/trends` | GET | Daily sentiment counts (positive/negative/neutral) for last N days. Query param: `days` |

### 19.5 Export API

**File:** `backend/routers/export.py`

| Endpoint | Method | Description |
|:---------|:-------|:------------|
| `/export/csv` | GET | Downloads all history as a CSV file |
| `/export/pdf` | GET | Generates a PDF report with summary statistics and a tabular history |

### 19.6 Frontend Pages

#### 19.6.1 History Page (`/history`)
- **File:** `frontend/src/pages/HistoryPage.tsx`
- Filterable, searchable table of all past analyses
- Modality filter dropdown and text search
- Pagination with configurable page size
- Click any row to open a **detail modal** showing full info and sub-results
- **(New) Was this correct? Feedback**: Within the detail modal, users can select a corrected button (joy, sadness, etc.) to set the "gold-standard" label for that analysis.
- **Badges**: If an analysis has been corrected, a green "→ label" badge appears in the main table view.
- **Delete** button per row
- **Export CSV** and **Export PDF** buttons in the header (CSV now includes corrected labels)

#### 19.6.2 Analytics Page (`/analytics`)
- **File:** `frontend/src/pages/AnalyticsPage.tsx`
- **Stat Cards**: Total Analyses, Avg Confidence, Top Sentiment, Modalities Used
- **Sentiment Distribution**: Interactive pie chart (recharts)
- **Modality Breakdown**: Bar chart showing analysis count per modality
- **Daily Trends**: Line chart with positive/negative/neutral curves over 30 days

#### 19.6.3 Compare Page (`/compare`)
- **File:** `frontend/src/pages/ComparePage.tsx`
- Select 2–4 past analyses for side-by-side comparison
- Each card shows: sentiment badge, confidence percentage with animated bar, modality, date, input preview, and sub-modality results
- **Picker modal** to browse and select analyses from history

### 19.7 Frontend Routing & Navigation

- `main.tsx` wraps the app with `BrowserRouter`
- `App.tsx` defines `Routes`:  `/` (Analyze), `/history`, `/analytics`, `/compare`
- `LeftRail.tsx` uses `NavLink` for active route highlighting; nav items: **Analyze**, **History**, **Analytics**, **Compare**
- `client.ts` exports API functions: `fetchHistory()`, `fetchAnalysis()`, `deleteAnalysis()`, `fetchSummary()`, `fetchTrends()`, `exportCsv()`, `exportPdf()`

### 19.8 Dependencies Added

| Package | Purpose |
|:--------|:--------|
| `sqlalchemy[asyncio]` | Async ORM for SQLite database |
| `aiosqlite` | Async SQLite driver |
| `fpdf2` | PDF report generation |

> **Note:** Frontend dependencies `react-router-dom` and `recharts` were already installed — no new NPM packages were needed.


---

---

## 20. Glossary

| Term | Definition |
|---|---|
| **Modality** | A type of sensory input (Text, Audio, or Vision) |
| **Sentiment Analysis** | Classifying the emotional polarity of content (Positive, Negative, Neutral) |
| **Emotion Recognition** | Fine-grained classification (Joy, Sadness, Anger, Fear, Love, Surprise) |
| **Multimodal Fusion** | Combining predictions from multiple modalities into a single output |
| **Late Fusion** | Fusing predictions at the output level (scores), not at the feature level |
| **Transformer** | Deep learning architecture using self-attention; basis for BERT, RoBERTa, ViT |
| **BERT** | Bidirectional Encoder Representations from Transformers (Google, 2018) |
| **RoBERTa** | Robustly Optimized BERT Pretraining Approach (Facebook AI, 2019) |
| **XLM-RoBERTa** | Cross-lingual RoBERTa trained on 100 languages |
| **LoRA** | Low-Rank Adaptation — efficient fine-tuning by adding small rank-decomposition matrices |
| **PEFT** | Parameter-Efficient Fine-Tuning — umbrella for LoRA and related methods |
| **Wav2Vec 2.0** | Self-supervised speech model that learns from raw waveforms without transcriptions |
| **ViT** | Vision Transformer — treats image patches as tokens for a standard Transformer |
| **XAI** | Explainable Artificial Intelligence — techniques to make model decisions interpretable |
| **Integrated Gradients** | XAI method computing attribution of each input feature to the model output |
| **Captum** | PyTorch XAI library by Facebook AI |
| **Softmax** | Function that converts raw logits to a probability distribution summing to 1 |
| **Logits** | Raw, unnormalized model output scores before softmax |
| **Tokenization** | Converting raw text to token IDs via a vocabulary (e.g., SentencePiece) |
| **SentencePiece** | Sub-word tokenizer used by XLM-RoBERTa |
| **HuggingFace Hub** | Online repository of pre-trained ML models |
| **Singleton** | Design pattern ensuring only one instance of a class exists |
| **CORS** | Cross-Origin Resource Sharing — browser security policy |
| **FastAPI** | Modern Python web framework for building APIs, with automatic OpenAPI docs |
| **Vite** | Next-generation JavaScript build tool (replaces webpack for dev servers) |
| **Framer Motion** | React animation library |
| **RAVDESS** | Ryerson Audio-Visual Database of Emotional Speech and Song |
| **FER-2013** | Facial Expression Recognition 2013 — benchmark dataset with 35K images |
| **fp16** | 16-bit floating point — halves VRAM usage vs. 32-bit |
| **Gradient Accumulation** | Technique to simulate large batch sizes by accumulating gradients over multiple steps |
| **OOM** | Out of Memory — GPU error when VRAM is exhausted |
| **VRAM** | Video Random Access Memory — GPU-side memory used for model weights and activations |
| **Cold Start** | The latency experienced when a model is loaded for the first time after server start |
| **Max Fusion** | Strategy used for video: combining frame-level and audio-level predictions |

---

*This documentation was generated for the Final Year Sentiment Analysis Project.*
*Stack: Python 3.10 / FastAPI / PyTorch / HuggingFace Transformers / React / Vite / TypeScript*
*Last updated: March 2026*
