import axios from 'axios';

const API_BASE_URL = 'http://localhost:8000'; // Adjust if backend runs on different port

const api = axios.create({
      baseURL: API_BASE_URL,
      headers: {
            'Content-Type': 'application/json',
      },
});

// ── Interfaces ──────────────────────────────────────

export interface SentimentResponse {
      sentiment: string;
      confidence: number;
      details?: any;
      reasoning?: { word: string; weight: number }[];
      math_breakdown?: {
            modality: string;
            original_sentiment: string;
            confidence: number;
            weight: number;
            contribution: number;
            maps_to: string;
      }[];
}

export type TextResponse = SentimentResponse;
export type AudioResponse = SentimentResponse;
export type VisionResponse = SentimentResponse;
export type FusedResponse = SentimentResponse;

export interface VideoResponse {
      video_sentiment: string;
      video_confidence: number;
      modalities: {
            [key: string]: {
                  sentiment: string;
                  confidence: number;
                  details?: string;
                  reasoning?: { word: string; weight: number }[];
            };
      };
      frames_analyzed: number;
      transcription: string;
      math_breakdown?: {
            modality: string;
            original_sentiment: string;
            confidence: number;
            weight: number;
            contribution: number;
            maps_to: string;
      }[];
}

// ── History / Analytics types ────────────────────────

export interface SubResult {
      modality: string;
      sentiment: string;
      confidence: number;
}

export interface AnalysisRecord {
      id: number;
      modality: string;
      sentiment: string;
      confidence: number;
      input_preview: string;
      full_input_text: string | null;
      input_file_path: string | null;
      reasoning_json: string;
      user_corrected_label: string | null;
      created_at: string;
      sub_results: SubResult[];
}

export interface HistoryResponse {
      items: AnalysisRecord[];
      total: number;
}

export interface SentimentCount {
      sentiment: string;
      count: number;
}

export interface ModalityCount {
      modality: string;
      count: number;
}

export interface AnalyticsSummary {
      total_analyses: number;
      avg_confidence: number;
      sentiment_distribution: SentimentCount[];
      modality_distribution: ModalityCount[];
}

export interface TrendPoint {
      date: string;
      positive: number;
      negative: number;
      neutral: number;
}

// ── Analysis endpoints ──────────────────────────────

export const analyzeText = async (text: string): Promise<SentimentResponse> => {
      const response = await api.post<SentimentResponse>('/analyze/text', { text });
      return response.data;
};

export const analyzeAudio = async (file: File): Promise<SentimentResponse> => {
      const formData = new FormData();
      formData.append('file', file);
      const response = await api.post<SentimentResponse>('/analyze/audio', formData, {
            headers: { 'Content-Type': 'multipart/form-data' },
      });
      return response.data;
};

export const analyzeVision = async (file: File): Promise<SentimentResponse> => {
      const formData = new FormData();
      formData.append('file', file);
      const response = await api.post<SentimentResponse>('/analyze/vision', formData, {
            headers: { 'Content-Type': 'multipart/form-data' },
      });
      return response.data;
};

export const analyzeFused = async (
      text: string | null,
      audioFile: File | null,
      imageFile: File | null
): Promise<SentimentResponse> => {
      const formData = new FormData();
      if (text) formData.append('text', text);
      if (audioFile) formData.append('audio_file', audioFile);
      if (imageFile) formData.append('image_file', imageFile);

      const response = await api.post<SentimentResponse>('/analyze/fused', formData, {
            headers: { 'Content-Type': 'multipart/form-data' },
      });
      return response.data;
};

export const analyzeVideo = async (file: File): Promise<VideoResponse> => {
      const formData = new FormData();
      formData.append('file', file);
      const response = await api.post<VideoResponse>('/analyze/video', formData, {
            headers: { 'Content-Type': 'multipart/form-data' },
      });
      return response.data;
};

// ── History endpoints ───────────────────────────────

export const fetchHistory = async (
      skip = 0,
      limit = 50,
      modality?: string,
): Promise<HistoryResponse> => {
      const params: Record<string, any> = { skip, limit };
      if (modality) params.modality = modality;
      const response = await api.get<HistoryResponse>('/history', { params });
      return response.data;
};

export const fetchAnalysis = async (id: number): Promise<AnalysisRecord> => {
      const response = await api.get<AnalysisRecord>(`/history/${id}`);
      return response.data;
};

export const deleteAnalysis = async (id: number): Promise<void> => {
      await api.delete(`/history/${id}`);
};

export const correctLabel = async (id: number, correct_label: string): Promise<AnalysisRecord> => {
      const response = await api.patch<AnalysisRecord>(`/history/${id}/correct`, { correct_label });
      return response.data;
};

// ── Analytics endpoints ─────────────────────────────

export const fetchSummary = async (): Promise<AnalyticsSummary> => {
      const response = await api.get<AnalyticsSummary>('/analytics/summary');
      return response.data;
};

export const fetchTrends = async (days = 30): Promise<TrendPoint[]> => {
      const response = await api.get<TrendPoint[]>('/analytics/trends', { params: { days } });
      return response.data;
};

// ── Export endpoints ────────────────────────────────

export const exportCsv = (): string => `${API_BASE_URL}/export/csv`;
export const exportPdf = (): string => `${API_BASE_URL}/export/pdf`;

export default api;
