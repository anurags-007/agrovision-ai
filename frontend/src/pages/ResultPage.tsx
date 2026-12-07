import { useEffect, useState } from "react";
import { Link, useParams } from "react-router-dom";
import { ArrowLeft } from "lucide-react";
import { ResultView } from "../components/ResultView";
import { api } from "../services/api";
import type { HistoryItem } from "../types/api";

export function ResultPage() {
  const { id } = useParams<{ id: string }>();
  const [item, setItem] = useState<HistoryItem | null>(null);
  const [imageUrl, setImageUrl] = useState<string | null>(null);
  const [overlayUrl, setOverlayUrl] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!id) return;
    let active = true;
    const revokers: string[] = [];

    api
      .getHistoryDetail(Number(id))
      .then(async (detail) => {
        if (!active) return;
        setItem(detail);
        if (detail.has_saved_image) {
          const img = await api.fetchAuthedBlobUrl(`/history/${detail.id}/image`);
          if (active && img) {
            revokers.push(img);
            setImageUrl(img);
          }
        }
        if (detail.has_saved_overlay) {
          const ov = await api.fetchAuthedBlobUrl(`/history/${detail.id}/overlay`);
          if (active && ov) {
            revokers.push(ov);
            setOverlayUrl(ov);
          }
        }
      })
      .catch((err) => {
        if (active) setError(err instanceof Error ? err.message : "Scan not found.");
      })
      .finally(() => {
        if (active) setLoading(false);
      });

    return () => {
      active = false;
      revokers.forEach((u) => URL.revokeObjectURL(u));
    };
  }, [id]);

  if (loading) {
    return (
      <div className="flex min-h-[50vh] items-center justify-center">
        <div className="h-8 w-8 animate-spin rounded-full border-4 border-brand-200 border-t-brand-600" />
      </div>
    );
  }

  if (error || !item) {
    return (
      <div className="mx-auto max-w-4xl px-4 py-10">
        <div className="rounded-xl border border-rose-200 bg-rose-50 p-4 text-sm text-rose-800">
          {error || "Record unavailable."}
        </div>
      </div>
    );
  }

  const severityObj =
    item.status === "predicted" && item.severity_category
      ? {
          healthy_leaf_area_pct: item.healthy_leaf_area_pct ?? 0,
          affected_leaf_area_pct: item.affected_leaf_area_pct ?? 0,
          visible_damage_pct: item.visible_damage_pct ?? 0,
          severity_category: item.severity_category,
          leaf_coverage_pct: item.leaf_coverage_pct ?? 0,
          segmentation_method: item.segmentation_method ?? "opencv_hsv_fallback",
          segmentation_confidence: item.segmentation_confidence ?? 0,
          overlay_mask_base64: overlayUrl,
          is_experimental: !(item.segmentation_method || "").startsWith("learned_unet"),
          disclaimer:
            "Visual severity estimate based on leaf vs. lesion segmentation. This is not a laboratory diagnosis and is independent of classification confidence.",
        }
      : null;

  return (
    <div className="mx-auto max-w-5xl space-y-6 px-4 py-8 sm:px-6 lg:px-8">
      <div className="flex items-center justify-between">
        <Link
          to="/history"
          className="inline-flex items-center gap-1.5 text-sm font-semibold text-slate-600 hover:text-slate-900"
        >
          <ArrowLeft className="h-4 w-4" /> Back to Scan History
        </Link>
        <span className="text-xs font-medium text-slate-500">Scan #{item.id}</span>
      </div>

      <ResultView
        scanId={item.id}
        filename={item.filename}
        imageUrl={imageUrl}
        overlayUrl={overlayUrl}
        isSupported={item.status === "predicted"}
        rejectionReason={item.rejection_reason}
        crop={item.crop}
        disease={item.disease}
        isHealthy={item.is_healthy}
        confidencePct={item.confidence_pct}
        topPredictions={item.top_predictions}
        coInfections={item.co_infections || []}
        severity={severityObj}
        recommendations={item.recommendations}
        reviewStatus={item.review_status}
        agronomistDiagnosis={item.agronomist_diagnosis}
        agronomistNotes={item.agronomist_notes}
        modelVersion={item.model_version}
        createdAt={item.created_at}
      />
    </div>
  );
}
