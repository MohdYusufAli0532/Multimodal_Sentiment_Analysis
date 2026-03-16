# 🧠 Multimodal Sentiment Analysis - Comprehensive Documentation

Welcome to the exhaustive documentation for the **Multimodal Sentiment Analysis** project. This project is a state-of-the-art, decoupled Client-Server application designed to analyze emotions across Text, Audio, and Vision (Image/Video) modalities.

---

## 1. Project Overview
### 1.1 What it is
A full-stack application that leverages deep learning Transformers to analyze sentiment from multiple input sources. It provides individual analysis for specific modalities and a "Fused" analysis that intelligently combines cues from all active inputs.

### 1.2 Why it exists
Traditional sentiment analysis is often limited to a single modality (usually text). However, human communication is multi-layered. This project exists to provide a more holistic understanding of human emotion by synchronizing text, vocal inflections, and facial expressions.

### 1.3 Problems Solved
- **Modality Isolation**: Bridges the gap between disparate emotional signals.
- **Explainability**: Answers "Why did the AI think I was sad?" using Token-Level Attribution (XAI).
- **Localized Sentiment**: Includes a custom-trained model for Hindi sentiment, addressing the lack of robust localized emotion AI.

---

## 2. High-Level Architecture
The system follows a modern **Decoupled Architecture**, separating the heavy inference lifting (Backend) from the interactive presentation layer (Frontend).

### 2.1 System structure
- **Backend (FastAPI)**: A Python-based REST API that serves as the inference engine. It handles model loading, preprocessing, and execution.
- **Frontend (React + Vite)**: A TypeScript-based Single Page Application (SPA) that provides a premium dashboard for real-time analysis and data visualization.

### 2.2 Data Flow
1. **Input**: User uploads a file (Audio/Image/Video) or types text.
2. **Transmission**: The Frontend sends a `multipart/form-data` request to the Backend.
3. **Processing**:
   - The Backend extracts raw signals (Audio waveforms, Video frames).
   - Preprocessing utilities normalize inputs (Resampling, Resizing).
   - Models run inference on the GPU/CPU.
4. **Fusion**: Scores are aggregated using a weighted voting strategy.
5. **Response**: A JSON object containing sentiment labels, confidence scores, and XAI reasoning is sent back.
6. **UI Update**: Frontend renders dynamic charts, highlighted tokens, and math breakdowns.

---

## 3. Detailed Component Documentation

### 3.1 Backend Components

#### `main.py`
- **Purpose**: Entry point for the FastAPI application.
- **Functionality**: Configures CORS, initializes routers, and sets up middleware.

#### `backend/routers/`
- **`text.py`**: Handles `/analyze/text`. Uses RoBERTa for 6-emotion classification.
- **`audio.py`**: Handles `/analyze/audio`. Processes WAV/MP3 files via Wav2Vec 2.0.
- **`vision.py`**: Handles `/analyze/vision`. Processes image uploads or camera snapshots via ViT.
- **`fused.py`**: Handles `/analyze/fused`. Accepts multiple files/text and returns a unified sentiment.
- **`video.py`**: Handles `/analyze/video`. Implements "Max Fusion" by extracting frames and audio from a video file.

#### `backend/src/models/`
- **`text_model.py`**:
  - **Function**: `predict_text_sentiment(text: str)`
  - **Logic**: Tokens are processed through XLM-RoBERTa with LoRA adapters.
  - **XAI**: Uses **Captum (Integrated Gradients)** to calculate token-level importance weights.
- **`audio_model.py`**:
  - **Logic**: Normalizes audio to 16kHz and runs Wav2Vec2-XLSR.
- **`vision_model.py`**:
  - **Logic**: Resizes images to 224x224 and runs Vision Transformer (ViT).
- **`fused_model.py`**:
  - **Logic**: Aggregates scores using weights (Text: 30%, Audio: 35%, Vision: 35%).

#### `backend/src/utils/preprocessing.py`
- **`extract_frames_from_video`**: Uses OpenCV to sample 5 frames at specific intervals.
- **`extract_audio_from_video`**: Uses MoviePy to strip audio for sentiment and transcription.

---

## 4. Configuration & Environment

### 4.1 Environment Variables
Currently, the project uses local configurations in `backend/src/config/settings.py`. Keys include:
- `TEXT_MODEL_CONFIG`: Paths to LoRA adapters.
- `SENTIMENT_UNIFICATION`: Mapping of model-specific labels (e.g., "Happy") to base classes ("Positive").

### 4.2 Dependencies
- **Backend**: Python 3.10+, `fastapi`, `torch`, `transformers`, `captum`, `librosa`, `opencv-python`.
- **Frontend**: Node.js 18+, `vite`, `react`, `framer-motion`, `axios`, `lucide-react`.

---

## 5. Installation Guide

### Backend Setup
1. Navigate to `/backend`.
2. Create venv: `python -m venv venv`.
3. Activate: `.\venv\Scripts\activate`.
4. Install: `pip install -r requirements.txt`.
5. Run: `python main.py` or `uvicorn main:app --reload`.

### Frontend Setup
1. Navigate to `/frontend`.
2. Install: `npm install`.
3. Run: `npm run dev`.

---

## 6. Usage Guide
- **Text Analysis**: Type text in the dashboard. Highlights will show which words influenced the decision.
- **File Upload**: Drag and drop Audio/Images. The system will process them and show detailed modal breakdowns.
- **Video Max Fusion**: Upload a video to see how the system synchronizes visual cues and spoken words into one unified timeline sentiment.

---

## 7. Data Structures

### API Response (`VideoResponse`)
```json
{
  "video_sentiment": "Positive",
  "video_confidence": 0.85,
  "modalities": {
    "text": { "sentiment": "joy", "confidence": 0.9, "reasoning": [...] },
    "audio": { "sentiment": "Happy", "confidence": 0.8 },
    "vision": { "sentiment": "Happy", "confidence": 0.85 }
  },
  "transcription": "I am so happy to be here!"
}
```

---

## 8. Workflows: The Life of a Request
1. **Frontend**: `useAnalysis` hook captures files -> sends to `/analyze/fused`.
2. **Backend**: `fused.py` calls individual model predictors in parallel (via threads or serial try-except).
3. **Logic**: `fused_model.py` maps "joy" (text) and "Happy" (audio) to "Positive".
4. **Aggregation**: Calculates `(0.9 * 0.3) + (0.8 * 0.35) + (0.85 * 0.35)`.
5. **Output**: Result returned to UI.

---

## 9. Error Handling
- **CORS**: Managed in `main.py` to allow frontend communication.
- **OOM (Out of Memory)**: Training used `gradient_accumulation_steps` to handle 4GB VRAM limits.
- **Graceful Fallback**: If a modality fails (e.g., no audio in video), the system re-adjusts weights to the available modalities.

---

## 10. Testing Documentation
- **Unit Tests**: Found in `scripts/`.
- **Key Test**: `test_captum.py` verifies that Integrated Gradients correctly identifies word weights in Hindi and English text.
- **Run command**: `python scripts/test_captum.py`

---

## 11. Performance & Security
- **Optimization**: ViT is used for image patches (efficient global context). Multi-threading is recommended for concurrent modality processing in production.
- **Validation**: Strict file type checks (WAV, MP4, PNG) ensure no malicious files are processed.

---

## 12. Future Improvements
- **Live Streaming**: Real-time websocket-based multimodal analysis.
- **Model Quantization**: Using `bitsandbytes` (4-bit/8-bit) to reduce VRAM usage on the backend.
- **Temporal Fusion**: Moving from "Max Fusion" to "Cross-Attention Transformers" for better time-sync between modalities.

---

## 13. Glossary
- **Modality**: A specific type of input (Text, Audio, or Image).
- **Fusion**: The process of merging multiple AI predictions into one.
- **XAI**: Explainable Artificial Intelligence.
- **LoRA**: Low-Rank Adaptation (technique for efficient model fine-tuning).

---
© 2026 Multimodal Sentiment Analysis Project
