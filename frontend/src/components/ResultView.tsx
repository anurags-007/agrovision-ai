import { memo, useState } from "react";
import { useTranslation } from "react-i18next";
import {
  AlertTriangle,
  CheckCircle2,
  FileDown,
  FlaskConical,
  Info,
  Layers,
  ShieldAlert,
  Sprout,
} from "lucide-react";
import { api } from "../services/api";
import type { Recommendation, SeverityEstimate, TopPrediction } from "../types/api";

interface ResultViewProps {
  scanId?: number;
  filename: string;
  imageUrl?: string | null;
  overlayUrl?: string | null;
  saliencyMapUrl?: string | null;
  isSupported: boolean;
  rejectionReason?: string | null;
  crop?: string | null;
  disease?: string | null;
  isHealthy?: boolean | null;
  confidencePct: number;
  topPredictions: TopPrediction[];
  coInfections?: TopPrediction[];
  severity?: SeverityEstimate | null;
  recommendations?: Recommendation | null;
  reviewStatus?: string;
  agronomistDiagnosis?: string | null;
  agronomistNotes?: string | null;
  modelVersion: string;
  createdAt?: string;
}

const severityStyles: Record<string, string> = {
  Healthy: "bg-emerald-100 text-emerald-800 border-emerald-200",
  Mild: "bg-amber-100 text-amber-800 border-amber-200",
  Moderate: "bg-orange-100 text-orange-800 border-orange-200",
  Severe: "bg-rose-100 text-rose-800 border-rose-200",
};

export const ResultView = memo(function ResultView({
  scanId,
  filename,
  imageUrl,
  overlayUrl,
  saliencyMapUrl,
  isSupported,
  rejectionReason,
  crop,
  disease,
  isHealthy,
  confidencePct,
  topPredictions,
  coInfections = [],
  severity,
  recommendations,
  reviewStatus,
  agronomistDiagnosis,
  agronomistNotes,
  modelVersion,
  createdAt,
}: ResultViewProps) {
  const { t, i18n } = useTranslation();
  const [visualMode, setVisualMode] = useState<"original" | "mask" | "saliency">("original");
  const [downloadingPdf, setDownloadingPdf] = useState(false);
  const [pdfError, setPdfError] = useState<string | null>(null);

  const effectiveOverlay = overlayUrl || severity?.overlay_mask_base64 || null;
  const displayedMainImage =
    visualMode === "mask" && effectiveOverlay
      ? effectiveOverlay
      : visualMode === "saliency" && saliencyMapUrl
        ? saliencyMapUrl
        : imageUrl;

  const handleDownloadPdf = async () => {
    if (!scanId) return;
    setDownloadingPdf(true);
    setPdfError(null);
    try {
      const lang = encodeURIComponent((i18n.language || "en").split("-")[0]);
      await api.downloadAuthedFile(
        `/history/${scanId}/report.pdf?lang=${lang}`,
        `agrovision_scan_${scanId}.pdf`
      );
    } catch (err) {
      setPdfError(err instanceof Error ? err.message : "Unable to generate PDF report.");
    } finally {
      setDownloadingPdf(false);
    }
  };

  if (!isSupported) {
    return (
      <div className="rounded-2xl border border-amber-300 bg-amber-50 p-6 shadow-sm">
        <div className="flex flex-col gap-5 md:flex-row md:items-start">
          {imageUrl && (
            <img
              src={imageUrl}
              alt={filename}
              className="h-48 w-48 shrink-0 rounded-xl border border-amber-200 object-cover"
            />
          )}
          <div className="flex-1 space-y-3">
            <div className="inline-flex items-center gap-2 rounded-full bg-amber-200/70 px-3 py-1 text-xs font-semibold text-amber-900">
              <AlertTriangle className="h-4 w-4" /> {t("result.unsupportedBadge")}
            </div>
            <h2 className="text-xl font-bold text-slate-900">
              {t("result.unsupportedTitle")}
            </h2>
            <p className="text-sm text-slate-700">
              {rejectionReason ||
                "The uploaded image did not meet confidence or visual quality thresholds for supported crop leaves."}
            </p>
            <div className="rounded-xl bg-white/80 p-4 text-xs text-slate-600">
              <p className="font-semibold text-slate-800">Tips for an accurate scan:</p>
              <ul className="mt-1.5 list-disc space-y-1 pl-4">
                <li>Center a single crop leaf in the frame.</li>
                <li>Use bright, even daylight and avoid heavy shadows or motion blur.</li>
                <li>Avoid photos of non-plant objects, text screenshots, or distant field views.</li>
              </ul>
            </div>
            <p className="text-xs text-slate-500">
              File: {filename} · Model: {modelVersion}
            </p>
          </div>
        </div>
      </div>
    );
  }

  return (
    <div className="space-y-6">
      <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
        <div className="flex flex-col gap-6 lg:flex-row">
          {displayedMainImage && (
            <div className="shrink-0">
              <img
                src={displayedMainImage}
                alt={filename}
                className="h-60 w-full rounded-xl border border-slate-200 object-cover lg:w-64"
              />
              <div className="mt-2 flex flex-wrap items-center justify-between gap-2 lg:w-64">
                <p className="truncate text-xs text-slate-500">{filename}</p>
                {(effectiveOverlay || saliencyMapUrl) && imageUrl && (
                  <div className="flex flex-wrap items-center gap-1">
                    {visualMode !== "original" && (
                      <button
                        type="button"
                        onClick={() => setVisualMode("original")}
                        className="inline-flex shrink-0 items-center gap-1 rounded-lg border border-slate-200 px-2 py-1 text-[11px] font-semibold text-slate-700 hover:bg-slate-50"
                      >
                        <Layers className="h-3 w-3" />
                        {t("result.showOriginal")}
                      </button>
                    )}
                    {effectiveOverlay && visualMode !== "mask" && (
                      <button
                        type="button"
                        onClick={() => setVisualMode("mask")}
                        className="inline-flex shrink-0 items-center gap-1 rounded-lg border border-slate-200 px-2 py-1 text-[11px] font-semibold text-slate-700 hover:bg-slate-50"
                      >
                        <Layers className="h-3 w-3" />
                        {t("result.showMask")}
                      </button>
                    )}
                    {saliencyMapUrl && visualMode !== "saliency" && (
                      <button
                        type="button"
                        onClick={() => setVisualMode("saliency")}
                        className="inline-flex shrink-0 items-center gap-1 rounded-lg border border-indigo-200 bg-indigo-50/70 px-2 py-1 text-[11px] font-semibold text-indigo-700 hover:bg-indigo-100"
                      >
                        <Layers className="h-3 w-3" />
                        {t("result.showSaliency")}
                      </button>
                    )}
                  </div>
                )}
              </div>
            </div>
          )}

          <div className="flex-1 space-y-4">
            {pdfError && (
              <div className="rounded-xl border border-rose-200 bg-rose-50 px-3 py-2 text-xs text-rose-800">
                {pdfError}
              </div>
            )}
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex flex-wrap items-center gap-2">
                <span className="rounded-full bg-slate-100 px-3 py-1 text-xs font-semibold text-slate-700">
                  {crop ? t(`crops.${crop}`, crop) : crop}
                </span>
                {isHealthy ? (
                  <span className="inline-flex items-center gap-1.5 rounded-full bg-emerald-100 px-3 py-1 text-xs font-semibold text-emerald-800">
                    <CheckCircle2 className="h-3.5 w-3.5" /> {t("result.healthyLeaf")}
                  </span>
                ) : (
                  <span className="inline-flex items-center gap-1.5 rounded-full bg-rose-100 px-3 py-1 text-xs font-semibold text-rose-800">
                    <ShieldAlert className="h-3.5 w-3.5" /> {t("result.diseaseDetected")}
                  </span>
                )}
              </div>
              <div className="flex items-center gap-3">
                {scanId && (
                  <button
                    type="button"
                    disabled={downloadingPdf}
                    onClick={handleDownloadPdf}
                    className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-slate-50 px-3 py-1 text-xs font-semibold text-slate-700 hover:bg-slate-100 disabled:opacity-60"
                  >
                    <FileDown className="h-3.5 w-3.5" />
                    {downloadingPdf ? t("result.downloadingPdf") : t("result.pdfReport")}
                  </button>
                )}
                <span className="text-xs text-slate-500">
                  Model: {modelVersion}
                  {createdAt ? ` · ${new Date(createdAt).toLocaleString()}` : ""}
                </span>
              </div>
            </div>

            <div>
              <h2 className="text-2xl font-bold text-slate-900">
                {crop} — {disease}
              </h2>
              {(reviewStatus === "verified" || reviewStatus === "overridden") && (
                <div
                  className={`mt-2 rounded-xl border p-3 text-xs ${
                    reviewStatus === "overridden"
                      ? "border-indigo-200 bg-indigo-50 text-indigo-950"
                      : "border-emerald-200 bg-emerald-50 text-emerald-950"
                  }`}
                >
                  <p className="font-bold">
                    {reviewStatus === "overridden"
                      ? t("reviews.overridden")
                      : t("reviews.verified")}
                    {reviewStatus === "overridden" && agronomistDiagnosis
                      ? `: ${agronomistDiagnosis}`
                      : ""}
                  </p>
                  {agronomistNotes && <p className="mt-1">{agronomistNotes}</p>}
                </div>
              )}
              {recommendations?.description && (
                <p className="mt-1.5 text-sm leading-relaxed text-slate-600">
                  {recommendations.description}
                </p>
              )}
            </div>

            <div className="rounded-xl bg-slate-50 p-4">
              <div className="flex items-center justify-between text-sm">
                <span className="font-medium text-slate-700">
                  {t("result.confidence")}
                </span>
                <span className="text-lg font-bold text-brand-700">
                  {confidencePct.toFixed(1)}%
                </span>
              </div>
              <div className="mt-2 h-2.5 w-full overflow-hidden rounded-full bg-slate-200">
                <div
                  className="h-full rounded-full bg-brand-600 transition-all"
                  style={{ width: `${Math.min(confidencePct, 100)}%` }}
                />
              </div>
            </div>

            {topPredictions.length > 0 && (
              <div>
                <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                  {t("result.topPredictions")}
                </h3>
                <div className="mt-2 space-y-2">
                  {topPredictions.map((item) => (
                    <div key={item.label} className="flex items-center gap-3 text-sm">
                      <span className="w-48 truncate font-medium text-slate-700">
                        {item.crop} · {item.disease}
                      </span>
                      <div className="h-2 flex-1 overflow-hidden rounded-full bg-slate-100">
                        <div
                          className="h-full rounded-full bg-brand-500"
                          style={{ width: `${Math.min(item.confidence_pct, 100)}%` }}
                        />
                      </div>
                      <span className="w-14 text-right font-mono text-xs font-semibold text-slate-700">
                        {item.confidence_pct.toFixed(1)}%
                      </span>
                    </div>
                  ))}
                </div>
              </div>
            )}

            {coInfections.length > 0 && (
              <div className="rounded-xl border border-amber-200 bg-amber-50 p-3 text-xs text-amber-900">
                <p className="font-semibold">{t("result.coInfections")}:</p>
                <ul className="mt-1 list-disc pl-4">
                  {coInfections.map((ci) => (
                    <li key={ci.label}>
                      {ci.crop} — {ci.disease} ({ci.confidence_pct.toFixed(1)}%)
                    </li>
                  ))}
                </ul>
              </div>
            )}
          </div>
        </div>
      </div>

      {severity && (
        <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <FlaskConical className="h-5 w-5 text-brand-600" />
              <h3 className="text-lg font-bold text-slate-900">
                {t("result.severityHeading")}
              </h3>
              {severity.segmentation_method && (
                <span className="rounded-md bg-slate-100 px-2 py-0.5 text-[11px] font-medium text-slate-600">
                  {severity.segmentation_method.includes("unet") ? "U-Net" : "HSV Fallback"}
                </span>
              )}
            </div>
            <span
              className={`rounded-full border px-3 py-1 text-xs font-semibold ${
                severityStyles[severity.severity_category] || "bg-slate-100 text-slate-700"
              }`}
            >
              {t("result.severityPrefix")}: {t(`severity.${severity.severity_category}`, severity.severity_category)}
            </span>
          </div>

          <div className="mt-4 flex flex-col gap-5 sm:flex-row sm:items-center">
            {effectiveOverlay && (
              <div className="shrink-0">
                <img
                  src={effectiveOverlay}
                  alt="Lesion segmentation overlay mask"
                  className="h-36 w-36 rounded-xl border border-slate-200 object-cover"
                />
                <p className="mt-1 text-center text-[11px] text-slate-500">
                  {t("result.maskLegend")}
                </p>
              </div>
            )}
            <div className="grid flex-1 grid-cols-1 gap-4 sm:grid-cols-3">
              <div className="rounded-xl border border-emerald-100 bg-emerald-50/70 p-4">
                <p className="text-xs font-medium text-emerald-700">{t("result.healthyArea")}</p>
                <p className="mt-1 text-2xl font-bold text-emerald-900">
                  {severity.healthy_leaf_area_pct.toFixed(1)}%
                </p>
              </div>
              <div className="rounded-xl border border-orange-100 bg-orange-50/70 p-4">
                <p className="text-xs font-medium text-orange-700">{t("result.affectedArea")}</p>
                <p className="mt-1 text-2xl font-bold text-orange-900">
                  {severity.affected_leaf_area_pct.toFixed(1)}%
                </p>
              </div>
              <div className="rounded-xl border border-slate-200 bg-slate-50 p-4">
                <p className="text-xs font-medium text-slate-600">{t("result.visibleDamage")}</p>
                <p className="mt-1 text-2xl font-bold text-slate-900">
                  {severity.visible_damage_pct.toFixed(1)}%
                </p>
              </div>
            </div>
          </div>

          <p className="mt-3 flex items-start gap-2 rounded-xl bg-slate-50 p-3 text-xs text-slate-600">
            <Info className="mt-0.5 h-4 w-4 shrink-0 text-slate-500" />
            <span>{severity.disclaimer}</span>
          </p>
        </div>
      )}

      {recommendations && (
        <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
          <div className="flex items-center gap-2">
            <Sprout className="h-5 w-5 text-brand-600" />
            <h3 className="text-lg font-bold text-slate-900">
              {t("result.guidanceHeading")}
            </h3>
          </div>

          <div className="mt-5 grid grid-cols-1 gap-5 md:grid-cols-2">
            <GuidanceList title={t("result.symptoms")} items={recommendations.symptoms} />
            <GuidanceList title={t("result.causes")} items={recommendations.possible_causes} />
            <GuidanceList title={t("result.treatment")} items={recommendations.treatment_options} />
            <GuidanceList title={t("result.prevention")} items={recommendations.prevention_methods} />
            <GuidanceList title={t("result.cultural")} items={recommendations.cultural_controls} />
            <GuidanceList
              title={t("result.ipm")}
              items={[...recommendations.ipm_recommendations, ...recommendations.suitable_practices]}
            />
          </div>

          <div className="mt-5 rounded-xl border border-amber-200 bg-amber-50 p-4 text-xs text-amber-900">
            <p className="font-semibold">{recommendations.disclaimer}</p>
            <p className="mt-1.5 text-amber-800">
              {t("result.sources")}: {recommendations.sources.join(" · ")}
            </p>
          </div>
        </div>
      )}
    </div>
  );
});

function GuidanceList({ title, items }: { title: string; items: string[] }) {
  return (
    <div className="rounded-xl border border-slate-100 bg-slate-50/70 p-4">
      <h4 className="text-sm font-bold text-slate-800">{title}</h4>
      <ul className="mt-2 list-disc space-y-1.5 pl-4 text-sm text-slate-600">
        {items.map((item, idx) => (
          <li key={idx}>{item}</li>
        ))}
      </ul>
    </div>
  );
}
