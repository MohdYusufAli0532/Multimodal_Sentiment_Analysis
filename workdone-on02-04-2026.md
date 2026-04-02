# Work Done on 2026-04-02

## 1. Vision Pipeline Improvements (TTA)
- **Implemented Test-Time Augmentation (TTA):** 
  - To handle variability in lighting and head orientation, the vision model now generates three variants of each face crop: Original, Brighter (+10%), and Horizontal Flip.
  - Predictions are averaged across all three variants, significantly improving robustness and reducing confidence fluctuations.
  - Added `TTA_CONFIG` in `settings.py` for easy toggling and parameter adjustment.

## 2. Dual-Model Language-Aware Text Routing
- **Integrated Language Detection:** 
  - Added `langdetect` to the backend to automatically identify input language (English vs. Hindi/Other).
- **Hybrid Routing Logic:**
  - **English Text:** If the primary XLM-R+LoRA model returns confidence < 0.7, the system automatically falls back to `cardiffnlp/twitter-roberta-base-sentiment-latest`, which is optimized for English social media text.
  - **Multilingual Support:** Hindi and Hinglish continue to use the fine-tuned custom XLM-R model for maximum accuracy (~80%).
- **XAI Compatibility:** Refactored the Captum-based explainable AI module to work with both models by identifying the correct embedding layers dynamically.

## 3. Frontend Live Capture & Recording
- **New Live Input Modals:**
  - **Camera Capture:** Real-time webcam preview with frame-to-JPEG capture logic.
  - **Audio Recording:** Microphone capture using MediaRecorder API, producing a 16kHz WAV blob.
  - **Video Recording:** Combined camera/mic recording producing WebM/MP4 blobs.
- **Workflow Integration:** All captured media is converted to standard JavaScript `File` objects and injected directly into the existing context state, allowing immediate analysis without manual upload.

## 4. Retraining Data Pipeline & User Corrections
- **Database Schema Expansion:** 
  - Added `full_input_text` (Text), `input_file_path` (String), and `user_corrected_label` (String) to the `Analysis` model via SQLite ALTER TABLE migrations.
- **Binary Persistence:** 
  - All uploaded/captured media files are now persisted to `backend/uploads/` instead of just being processed in-memory, creating a rich dataset for model retraining.
- **Human-in-the-Loop Feedback:**
  - Created a `PATCH /history/{id}/correct` endpoint to allow users to provide "gold-standard" labels.
  - Added a "Was this correct?" button group in the History detail modal with a dropdown of the 6 core emotions.
- **Export Enhancement:** Updated CSV export logic to include the corrected label and full text columns for easy extraction of retraining sets.

## 5. Technical Validation
- **Backend:** Verified that `init_db()` correctly applies idempotent migrations to existing SQLite databases.
- **Frontend:** Confirmed that the `AnalysisRecord` interface and API client are fully synchronized with the new backend fields.
- **Performance:** Ensured that file saving occurs asynchronously or efficiently enough to not block the main inference response.
