import axios from "axios";

const api = axios.create({ baseURL: "http://localhost:8001" });

export default api;

// ── Types ────────────────────────────────────────────────────────

export interface UserProfile {
  user_id: number;
  genres: string[];
  artists: string[];
  language: string;
  audio_pref: number[];
  valence_sensitivity: number;
  arousal_sensitivity: number;
  skip_rate: number;
  like_ratio: number;
  novelty_preference: number;
  fatigue_level: number;
  n_played: number;
  onboarding_complete: boolean;
}

export interface LoginResponse {
  user_id: number;
  name: string;
  onboarding_complete: boolean;
  profile: UserProfile;
}

export interface Song {
  track_name: string;
  artist_name: string;
  genre: string;
  valence: number;
  energy: number;
  danceability: number;
  acousticness: number;
  tempo: number;
  popularity: number;
  q_value: number;
  method: "cold" | "profile" | "sac";
}

export interface SessionStatus {
  current_v: number;
  current_a: number;
  target_v: number;
  target_a: number;
  distance: number;
  initial_dist: number;
  progress: number;
  round_num: number;
  songs_played: number;
  buffer_size: number;
  target_emotion: string;
  emotion_history: [number, number][];
  reached_target: boolean;
  sac_params: Record<string, number>;
  last_update_info: Record<string, unknown> | null;
  profile: UserProfile;
}

export interface DashboardData {
  has_data: boolean;
  n?: number;
  episodes?: number[];
  rewards?: number[];
  cumulative_reward?: number[];
  moving_avg?: number[];
  q_values?: number[];
  entropies?: number[];
  improvements?: number[];
  old_dists?: number[];
  new_dists?: number[];
  success_flags?: number[];
  success_rate?: number;
  precision_at_k?: number;
  ndcg_at_k?: number;
  diversity?: number;
  cumul_reward_total?: number;
  avg_reward?: number;
  avg_dist_reduction?: number;
  genre_dist?: Record<string, number>;
  emotion_history?: { valence: number; arousal: number; expression: string }[];
  heatmap?: {
    grid: number[][];
    visited_cells: number;
    dead_zones: number;
    over_visited: number;
    coverage_pct: number;
    va_points: [number, number][];
  };
  sac_params?: Record<string, number>;
}
