export interface User {
  id: number;
  email: string;
  full_name: string;
  role: "farmer" | "agronomist" | "admin";
  is_active: boolean;
  email_verified?: boolean;
  created_at: string;
}

export interface TokenResponse {
  access_token: string;
  token_type: string;
  user: User;
}

export interface TopPrediction {
  label: string;
  crop: string;
  disease: string;
  is_healthy: boolean;
  confidence_pct: number;
}

export interface SeverityEstimate {
  healthy_leaf_area_pct: number;
  affected_leaf_area_pct: number;
  visible_damage_pct: number;
  severity_category: "Healthy" | "Mild" | "Moderate" | "Severe" | string;
  leaf_coverage_pct: number;
  segmentation_method?: string;
  segmentation_confidence?: number;
  overlay_mask_base64?: string | null;
  is_experimental: boolean;
  disclaimer: string;
}

export interface QualityReport {
  width: number;
  height: number;
  laplacian_variance: number;
  mean_brightness: number;
  std_brightness: number;
  plant_pixel_ratio: number;
  is_acceptable: boolean;
  rejection_reason?: string | null;
}

export interface Recommendation {
  label: string;
  crop: string;
  disease: string;
  is_healthy: boolean;
  description: string;
  symptoms: string[];
  possible_causes: string[];
  prevention_methods: string[];
  cultural_controls: string[];
  ipm_recommendations: string[];
  treatment_options: string[];
  suitable_practices: string[];
  sources: string[];
  disclaimer: string;
  is_supported?: boolean;
  status?: "active" | "coming_soon";
}

export interface PredictionResult {
  scan_id: number;
  filename: string;
  is_supported: boolean;
  status: "predicted" | "unknown_or_unsupported";
  rejection_reason?: string | null;
  label?: string | null;
  crop?: string | null;
  disease?: string | null;
  is_healthy?: boolean | null;
  confidence_pct: number;
  top_predictions: TopPrediction[];
  co_infections?: TopPrediction[];
  severity?: SeverityEstimate | null;
  saliency_map_base64?: string | null;
  quality: QualityReport;
  ood_diagnostics?: Record<string, unknown> | null;
  recommendations?: Recommendation | null;
  has_saved_image?: boolean;
  has_saved_overlay?: boolean;
  review_status?: "pending_review" | "verified" | "overridden" | string;
  reviewed_by_user_id?: number | null;
  reviewed_at?: string | null;
  agronomist_diagnosis?: string | null;
  agronomist_notes?: string | null;
  model_version: string;
  created_at: string;
}

export interface HistoryItem {
  id: number;
  filename: string;
  status: "predicted" | "unknown_or_unsupported";
  rejection_reason?: string | null;
  label?: string | null;
  crop?: string | null;
  disease?: string | null;
  is_healthy?: boolean | null;
  confidence_pct: number;
  top_predictions: TopPrediction[];
  co_infections?: TopPrediction[];
  severity_category?: string | null;
  visible_damage_pct?: number | null;
  healthy_leaf_area_pct?: number | null;
  affected_leaf_area_pct?: number | null;
  segmentation_method?: string | null;
  segmentation_confidence?: number | null;
  leaf_coverage_pct?: number | null;
  ood_diagnostics?: Record<string, unknown> | null;
  has_saved_image?: boolean;
  has_saved_overlay?: boolean;
  review_status?: "pending_review" | "verified" | "overridden" | string;
  reviewed_by_user_id?: number | null;
  reviewed_at?: string | null;
  agronomist_diagnosis?: string | null;
  agronomist_notes?: string | null;
  model_version: string;
  created_at: string;
  recommendations?: Recommendation | null;
}

export interface HistoryListResponse {
  total: number;
  items: HistoryItem[];
}

export interface CropSummary {
  crop: string;
  disease_count: number;
  diseases: string[];
  is_supported?: boolean;
  status?: "active" | "coming_soon";
}

export interface AnalyticsResponse {
  total_scans: number;
  supported_scans: number;
  rejected_scans: number;
  healthy_count: number;
  diseased_count: number;
  average_confidence_pct: number;
  by_crop: { name: string; count: number }[];
  by_disease: { name: string; count: number }[];
  by_severity: { name: string; count: number }[];
  recent_scans: HistoryItem[];
}

export interface AdminOverview {
  user_stats: {
    total_users: number;
    active_users: number;
    admin_users: number;
  };
  prediction_stats: {
    total_scans: number;
    supported_scans: number;
    rejected_scans: number;
    healthy_scans: number;
    diseased_scans: number;
  };
  review_telemetry?: {
    total_reviewed: number;
    verified_count: number;
    overridden_count: number;
    pending_review_count: number;
    override_rate_pct: number;
    top_overridden_classes: {
      predicted_label: string | null;
      corrected_label: string | null;
      count: number;
    }[];
  };
  model_info: {
    model_version: string | null;
    arch: string | null;
    temperature: number | null;
    confidence_threshold: number | null;
    entropy_threshold: number | null;
    supported_classes: number;
    test_metrics: {
      accuracy: number;
      precision_macro: number;
      recall_macro: number;
      f1_macro: number;
      f1_weighted: number;
      roc_auc_ovr_macro: number | null;
      ece_before_calibration: number;
      ece_after_calibration: number;
    } | null;
    ood_benchmark?: {
      energy_auroc?: number;
      mahalanobis_auroc?: number;
      combined_auroc?: number;
      ood_samples?: number;
    } | null;
    per_class?: Record<
      string,
      {
        precision: number;
        recall: number;
        f1_score: number;
        support: number;
      }
    > | null;
    has_confusion_matrix?: boolean;
  };
  dataset_info: {
    dataset_version: string | null;
    total_images: number | null;
    split_totals: { train: number; val: number; test: number } | null;
    corrupted_images_removed: number | null;
    leakage_verified_zero_overlap: boolean | null;
  };
}

export interface HealthStatus {
  status: string;
  database: string;
  redis: string;
  storage: string;
  storage_backend: string;
  model_loaded: boolean;
  model_version: string | null;
  supported_classes: number;
  ml_runtime: {
    loaded: boolean;
    arch: string | null;
    model_version: string | null;
    runtime_backend: string | null;
    supported_classes: number;
    leaf_detector_mode: string | null;
    severity_mode: string | null;
  } | null;
}
