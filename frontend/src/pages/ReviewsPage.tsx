import { useEffect, useState } from "react";
import { useTranslation } from "react-i18next";
import { CheckCircle2, ClipboardCheck, Edit3, X } from "lucide-react";
import { api } from "../services/api";
import type { HistoryItem } from "../types/api";

export function ReviewsPage() {
  const { t } = useTranslation();
  const [items, setItems] = useState<HistoryItem[]>([]);
  const [total, setTotal] = useState(0);
  const [statusFilter, setStatusFilter] = useState("pending_review");
  const [maxConfidence, setMaxConfidence] = useState("");
  const [submittedMaxConf, setSubmittedMaxConf] = useState("");
  const [refreshTick, setRefreshTick] = useState(0);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const [selected, setSelected] = useState<HistoryItem | null>(null);
  const [imageUrl, setImageUrl] = useState<string | null>(null);
  const [overlayUrl, setOverlayUrl] = useState<string | null>(null);
  const [overrideDiagnosis, setOverrideDiagnosis] = useState("");
  const [notes, setNotes] = useState("");
  const [submitting, setSubmitting] = useState(false);

  useEffect(() => {
    let active = true;
    api
      .getReviewQueue({
        review_status: statusFilter,
        max_confidence: submittedMaxConf ? Number(submittedMaxConf) : undefined,
      })
      .then((res) => {
        if (!active) return;
        setItems(res.items);
        setTotal(res.total);
        setError(null);
      })
      .catch((err) => {
        if (active) setError(err instanceof Error ? err.message : "Failed to load review queue.");
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, [statusFilter, submittedMaxConf, refreshTick]);

  const triggerFilter = () => {
    setError(null);
    setLoading(true);
    setSubmittedMaxConf(maxConfidence);
    setRefreshTick((n) => n + 1);
  };

  useEffect(() => {
    let active = true;
    const revokers: string[] = [];

    if (selected) {
      if (selected.has_saved_image) {
        api.fetchAuthedBlobUrl(`/history/${selected.id}/image`).then((u) => {
          if (active && u) {
            revokers.push(u);
            setImageUrl(u);
          } else if (u) {
            URL.revokeObjectURL(u);
          }
        });
      }
      if (selected.has_saved_overlay) {
        api.fetchAuthedBlobUrl(`/history/${selected.id}/overlay`).then((u) => {
          if (active && u) {
            revokers.push(u);
            setOverlayUrl(u);
          } else if (u) {
            URL.revokeObjectURL(u);
          }
        });
      }
    }

    return () => {
      active = false;
      revokers.forEach((u) => URL.revokeObjectURL(u));
    };
  }, [selected]);

  const openModal = (item: HistoryItem) => {
    setImageUrl(null);
    setOverlayUrl(null);
    setOverrideDiagnosis(item.agronomist_diagnosis || item.label || "");
    setNotes(item.agronomist_notes || "");
    setSelected(item);
  };

  const handleSubmitReview = async (mode: "verified" | "overridden") => {
    if (!selected) return;
    setSubmitting(true);
    setError(null);
    try {
      await api.submitReview(selected.id, {
        review_status: mode,
        agronomist_diagnosis: overrideDiagnosis || undefined,
        agronomist_notes: notes || undefined,
      });
      setSelected(null);
      setLoading(true);
      setRefreshTick((n) => n + 1);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to submit expert review.");
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="mx-auto max-w-7xl space-y-6 px-4 py-8 sm:px-6 lg:px-8">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="flex items-center gap-2 text-2xl font-bold text-slate-900">
            <ClipboardCheck className="h-6 w-6 text-brand-600" />
            {t("reviews.title")}
          </h1>
          <p className="mt-1 text-sm text-slate-600">
            {t("reviews.subtitle")} ({total} scans)
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <select
            id="reviews-status-filter"
            name="reviewStatusFilter"
            aria-label="Review status filter"
            value={statusFilter}
            onChange={(e) => {
              setLoading(true);
              setStatusFilter(e.target.value);
            }}
            className="rounded-xl border border-slate-300 bg-white px-3 py-2 text-sm"
          >
            <option value="pending_review">{t("reviews.pending")}</option>
            <option value="verified">{t("reviews.verified")}</option>
            <option value="overridden">{t("reviews.overridden")}</option>
            <option value="all">{t("reviews.allStatuses")}</option>
          </select>

          <input
            id="reviews-max-confidence"
            name="maxConfidence"
            aria-label="Max confidence percentage"
            type="number"
            min={0}
            max={100}
            value={maxConfidence}
            onChange={(e) => setMaxConfidence(e.target.value)}
            placeholder="Max conf %"
            className="w-32 rounded-xl border border-slate-300 bg-white px-3 py-2 text-sm"
          />
          <button
            type="button"
            onClick={triggerFilter}
            className="rounded-xl bg-brand-600 px-4 py-2 text-sm font-semibold text-white hover:bg-brand-700"
          >
            {t("history.search")}
          </button>
        </div>
      </div>

      {error && (
        <div className="rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-800">
          {error}
        </div>
      )}

      <div className="overflow-hidden rounded-2xl border border-slate-200 bg-white shadow-sm">
        {loading ? (
          <div className="py-12 text-center text-sm text-slate-500">{t("history.loading")}</div>
        ) : items.length === 0 ? (
          <div className="py-12 text-center text-sm text-slate-500">{t("history.empty")}</div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-sm">
              <thead className="border-b border-slate-200 bg-slate-50 text-xs uppercase text-slate-500">
                <tr>
                  <th className="px-4 py-3">ID / {t("history.date")}</th>
                  <th className="px-4 py-3">{t("history.diagnosis")}</th>
                  <th className="px-4 py-3">{t("history.confidence")}</th>
                  <th className="px-4 py-3">{t("history.severity")}</th>
                  <th className="px-4 py-3">{t("admin.status")}</th>
                  <th className="px-4 py-3 text-right">{t("admin.action")}</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {items.map((item) => (
                  <tr key={item.id} className="hover:bg-slate-50">
                    <td className="px-4 py-3 text-xs text-slate-500">
                      <span className="font-semibold text-slate-800">#{item.id}</span> ·{" "}
                      {new Date(item.created_at).toLocaleString()}
                    </td>
                    <td className="px-4 py-3 font-medium text-slate-900">
                      {item.status === "predicted"
                        ? `${item.crop} — ${item.disease}`
                        : t("history.unsupported")}
                    </td>
                    <td className="px-4 py-3 font-mono text-xs">{item.confidence_pct.toFixed(1)}%</td>
                    <td className="px-4 py-3 text-xs">
                      {item.severity_category ? `${item.severity_category}` : "—"}
                    </td>
                    <td className="px-4 py-3">
                      <ReviewStatusBadge status={item.review_status} />
                    </td>
                    <td className="px-4 py-3 text-right">
                      <button
                        type="button"
                        onClick={() => openModal(item)}
                        className="rounded-lg border border-brand-200 bg-brand-50 px-3 py-1 text-xs font-semibold text-brand-700 hover:bg-brand-100"
                      >
                        {t("reviews.inspectScan")}
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {/* Quick-Review Modal */}
      {selected && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/50 p-4">
          <div className="max-h-[90vh] w-full max-w-2xl overflow-y-auto rounded-2xl bg-white p-6 shadow-xl">
            <div className="flex items-center justify-between border-b border-slate-200 pb-3">
              <h2 className="text-lg font-bold text-slate-900">
                Scan #{selected.id}: {selected.crop || "Unknown"} — {selected.disease || "Unconfirmed"}
              </h2>
              <button
                type="button"
                aria-label="Close review modal"
                onClick={() => setSelected(null)}
                className="rounded-lg p-1 text-slate-500 hover:bg-slate-100"
              >
                <X className="h-5 w-5" />
              </button>
            </div>

            <div className="mt-4 grid grid-cols-2 gap-4">
              {imageUrl && (
                <div>
                  <p className="mb-1 text-xs font-semibold text-slate-500">Original Leaf</p>
                  <img
                    src={imageUrl}
                    alt={selected.filename}
                    className="h-44 w-full rounded-xl border border-slate-200 object-cover"
                  />
                </div>
              )}
              {overlayUrl && (
                <div>
                  <p className="mb-1 text-xs font-semibold text-slate-500">Lesion Overlay</p>
                  <img
                    src={overlayUrl}
                    alt="Lesion segmentation overlay"
                    className="h-44 w-full rounded-xl border border-slate-200 object-cover"
                  />
                </div>
              )}
            </div>

            <div className="mt-4 space-y-4">
              <div>
                <label className="block text-xs font-semibold text-slate-700" htmlFor="diagOverride">
                  {t("reviews.diagnosisLabel")}
                </label>
                <input
                  id="diagOverride"
                  type="text"
                  value={overrideDiagnosis}
                  onChange={(e) => setOverrideDiagnosis(e.target.value)}
                  placeholder="e.g., Tomato___Septoria_leaf_spot"
                  className="mt-1 w-full rounded-xl border border-slate-300 px-3 py-2 text-sm"
                />
              </div>

              <div>
                <label className="block text-xs font-semibold text-slate-700" htmlFor="agroNotes">
                  {t("reviews.notesLabel")}
                </label>
                <textarea
                  id="agroNotes"
                  rows={3}
                  value={notes}
                  onChange={(e) => setNotes(e.target.value)}
                  placeholder="Field observations, differential check, and extension officer notes..."
                  className="mt-1 w-full rounded-xl border border-slate-300 px-3 py-2 text-sm"
                />
              </div>

              <div className="flex flex-wrap justify-end gap-3 pt-2">
                <button
                  type="button"
                  disabled={submitting}
                  onClick={() => void handleSubmitReview("verified")}
                  className="inline-flex items-center gap-1.5 rounded-xl bg-emerald-600 px-4 py-2 text-sm font-semibold text-white hover:bg-emerald-700 disabled:opacity-60"
                >
                  <CheckCircle2 className="h-4 w-4" />
                  {t("reviews.verifyBtn")}
                </button>
                <button
                  type="button"
                  disabled={submitting || !overrideDiagnosis.trim()}
                  onClick={() => void handleSubmitReview("overridden")}
                  className="inline-flex items-center gap-1.5 rounded-xl bg-indigo-600 px-4 py-2 text-sm font-semibold text-white hover:bg-indigo-700 disabled:opacity-50"
                >
                  <Edit3 className="h-4 w-4" />
                  {t("reviews.overrideBtn")}
                </button>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

function ReviewStatusBadge({ status }: { status?: string }) {
  if (status === "verified") {
    return (
      <span className="rounded-full bg-emerald-100 px-2.5 py-0.5 text-xs font-semibold text-emerald-800">
        Agronomist Verified
      </span>
    );
  }
  if (status === "overridden") {
    return (
      <span className="rounded-full bg-indigo-100 px-2.5 py-0.5 text-xs font-semibold text-indigo-800">
        Agronomist Adjusted Diagnosis
      </span>
    );
  }
  return (
    <span className="rounded-full bg-amber-100 px-2.5 py-0.5 text-xs font-semibold text-amber-800">
      Pending Review
    </span>
  );
}
