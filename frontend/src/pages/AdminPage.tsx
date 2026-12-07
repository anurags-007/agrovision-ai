import { useEffect, useMemo, useState } from "react";
import { useTranslation } from "react-i18next";
import { Cpu, Database, Download, ShieldCheck, Users } from "lucide-react";
import { api } from "../services/api";
import type { AdminOverview, HealthStatus, User } from "../types/api";

export function AdminPage() {
  const { t } = useTranslation();
  const [overview, setOverview] = useState<AdminOverview | null>(null);
  const [users, setUsers] = useState<User[]>([]);
  const [health, setHealth] = useState<HealthStatus | null>(null);
  const [cmImageUrl, setCmImageUrl] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [actionError, setActionError] = useState<string | null>(null);
  const [exportingBundle, setExportingBundle] = useState(false);

  useEffect(() => {
    let active = true;
    let allocatedUrl: string | null = null;
    Promise.all([
      api.getAdminOverview(),
      api.getAdminUsers(),
      api.getHealth().catch(() => null),
    ])
      .then(async ([ov, us, hl]) => {
        if (!active) return;
        setOverview(ov);
        setUsers(us);
        setHealth(hl);
        if (ov.model_info.has_confusion_matrix) {
          const blobUrl = await api.fetchAuthedBlobUrl("/admin/confusion-matrix");
          if (active && blobUrl) {
            allocatedUrl = blobUrl;
            setCmImageUrl(blobUrl);
          } else if (blobUrl) {
            URL.revokeObjectURL(blobUrl);
          }
        }
      })
      .catch((err) => {
        if (active) setError(err instanceof Error ? err.message : "Failed to load admin data.");
      })
      .finally(() => {
        if (active) setLoading(false);
      });

    return () => {
      active = false;
      if (allocatedUrl) URL.revokeObjectURL(allocatedUrl);
    };
  }, []);

  const toggleActive = async (u: User) => {
    setActionError(null);
    try {
      const updated = await api.updateAdminUser(u.id, { is_active: !u.is_active });
      setUsers((prev) => prev.map((x) => (x.id === u.id ? updated : x)));
    } catch (err) {
      setActionError(err instanceof Error ? err.message : "Could not update user status.");
    }
  };

  const changeRole = async (u: User, nextRole: "farmer" | "agronomist" | "admin") => {
    if (nextRole === u.role) return;
    setActionError(null);
    try {
      const updated = await api.updateAdminUser(u.id, { role: nextRole });
      setUsers((prev) => prev.map((x) => (x.id === u.id ? updated : x)));
    } catch (err) {
      setActionError(err instanceof Error ? err.message : "Could not update user role.");
    }
  };

  const handleExportActiveLearning = async () => {
    setExportingBundle(true);
    setActionError(null);
    try {
      await api.downloadAuthedFile(
        "/admin/active-learning/export",
        "agrovision_active_learning_bundle.zip"
      );
    } catch (err) {
      setActionError(
        err instanceof Error ? err.message : "Failed to export active-learning dataset bundle."
      );
    } finally {
      setExportingBundle(false);
    }
  };

  const metrics = overview?.model_info.test_metrics ?? null;
  const perClassEntries = useMemo(
    () => (overview?.model_info.per_class ? Object.entries(overview.model_info.per_class) : []),
    [overview]
  );

  if (loading) {
    return (
      <div className="flex min-h-[50vh] items-center justify-center">
        <div className="h-8 w-8 animate-spin rounded-full border-4 border-brand-200 border-t-brand-600" />
      </div>
    );
  }

  if (error || !overview) {
    return (
      <div className="mx-auto max-w-4xl px-4 py-10">
        <div className="rounded-xl border border-rose-200 bg-rose-50 p-4 text-sm text-rose-800">
          {error || t("admin.unavailable")}
        </div>
      </div>
    );
  }

  const runtime = health?.ml_runtime ?? null;
  const hasFallback =
    overview.model_info.supported_classes < 38 ||
    runtime?.leaf_detector_mode === "contour_foliage_prefilter" ||
    runtime?.severity_mode === "opencv_hsv_fallback" ||
    runtime?.runtime_backend === "pytorch";

  return (
    <div className="mx-auto max-w-7xl space-y-8 px-4 py-8 sm:px-6 lg:px-8">
      <div>
        <h1 className="text-2xl font-bold text-slate-900">{t("admin.title")}</h1>
        <p className="mt-1 text-sm text-slate-600">{t("admin.subtitle")}</p>
      </div>

      {/* ML Runtime & Deployment Readiness Banner */}
      <div
        className={`rounded-2xl border p-5 shadow-sm ${
          hasFallback
            ? "border-amber-200 bg-amber-50/70"
            : "border-emerald-200 bg-emerald-50/60"
        }`}
      >
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h2 className="text-sm font-bold text-slate-900">{t("admin.runtimeBannerTitle")}</h2>
          <span
            className={`rounded-full px-2.5 py-0.5 text-xs font-semibold ${
              runtime?.runtime_backend === "onnxruntime"
                ? "bg-emerald-100 text-emerald-800"
                : "bg-amber-100 text-amber-800"
            }`}
          >
            {runtime?.runtime_backend ?? "unknown"}
          </span>
        </div>
        <div className="mt-3 grid grid-cols-1 gap-3 text-xs sm:grid-cols-3">
          <div className="rounded-xl bg-white/80 px-3 py-2">
            <span className="text-slate-500">{t("admin.classifierRuntime")}: </span>
            <span className="font-mono font-semibold text-slate-900">
              {runtime?.runtime_backend ?? overview.model_info.arch ?? "N/A"} ({overview.model_info.supported_classes} cls)
            </span>
          </div>
          <div className="rounded-xl bg-white/80 px-3 py-2">
            <span className="text-slate-500">{t("admin.leafGate")}: </span>
            <span className="font-mono font-semibold text-slate-900">
              {runtime?.leaf_detector_mode ?? "contour_foliage_prefilter"}
            </span>
          </div>
          <div className="rounded-xl bg-white/80 px-3 py-2">
            <span className="text-slate-500">{t("admin.severitySeg")}: </span>
            <span className="font-mono font-semibold text-slate-900">
              {runtime?.severity_mode ?? "opencv_hsv_fallback"}
            </span>
          </div>
        </div>
        {hasFallback && (
          <div className="mt-3 flex flex-wrap items-center gap-2 text-xs text-amber-900">
            <span>{t("admin.installHint")}</span>
            <code className="rounded bg-amber-100 px-2 py-0.5 font-mono text-[11px] font-semibold">
              python scripts/install_trained_weights.py --zip-path &lt;agrovision_gpu_artifacts.zip&gt;
            </code>
          </div>
        )}
      </div>

      {/* Platform Summary */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <AdminStat icon={<Users className="h-5 w-5 text-brand-600" />} label={t("admin.registeredUsers")} value={overview.user_stats.total_users} />
        <AdminStat icon={<ShieldCheck className="h-5 w-5 text-emerald-600" />} label={t("admin.totalScans")} value={overview.prediction_stats.total_scans} />
        <AdminStat icon={<Cpu className="h-5 w-5 text-sky-600" />} label={t("admin.modelAccuracy")} value={metrics ? `${(metrics.accuracy * 100).toFixed(2)}%` : "N/A"} />
        <AdminStat icon={<Database className="h-5 w-5 text-amber-600" />} label={t("admin.datasetSamples")} value={overview.dataset_info.total_images ?? "N/A"} />
      </div>

      {/* Model & Dataset Info */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
          <h2 className="text-base font-bold text-slate-900">{t("admin.modelPerf")}</h2>
          <dl className="mt-4 grid grid-cols-2 gap-3 text-sm">
            <InfoRow label={t("admin.modelVersion")} value={overview.model_info.model_version || "N/A"} />
            <InfoRow label={t("admin.architecture")} value={overview.model_info.arch || "N/A"} />
            <InfoRow label={t("admin.macroF1")} value={metrics ? metrics.f1_macro.toFixed(4) : "N/A"} />
            <InfoRow label={t("admin.macroPrecision")} value={metrics ? metrics.precision_macro.toFixed(4) : "N/A"} />
            <InfoRow label={t("admin.macroRecall")} value={metrics ? metrics.recall_macro.toFixed(4) : "N/A"} />
            <InfoRow
              label={t("admin.rocAuc")}
              value={metrics?.roc_auc_ovr_macro != null ? metrics.roc_auc_ovr_macro.toFixed(4) : "N/A"}
            />
            <InfoRow label={t("admin.calibratedTemp")} value={overview.model_info.temperature?.toString() || "N/A"} />
            <InfoRow
              label={t("admin.eceShift")}
              value={
                metrics
                  ? `${metrics.ece_before_calibration.toFixed(4)} -> ${metrics.ece_after_calibration.toFixed(4)}`
                  : "N/A"
              }
            />
            <InfoRow
              label={t("admin.oodAuroc")}
              value={
                overview.model_info.ood_benchmark?.combined_auroc != null
                  ? `${overview.model_info.ood_benchmark.combined_auroc.toFixed(4)} (${overview.model_info.ood_benchmark.energy_auroc?.toFixed(3)} / ${overview.model_info.ood_benchmark.mahalanobis_auroc?.toFixed(3)})`
                  : t("admin.notCalibrated")
              }
            />
          </dl>
        </div>

        <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
          <h2 className="text-base font-bold text-slate-900">{t("admin.datasetProvenance")}</h2>
          <dl className="mt-4 grid grid-cols-2 gap-3 text-sm">
            <InfoRow label={t("admin.datasetVersion")} value={overview.dataset_info.dataset_version || "N/A"} />
            <InfoRow label={t("admin.supportedClasses")} value={String(overview.model_info.supported_classes)} />
            <InfoRow
              label={t("admin.splitTotals")}
              value={
                overview.dataset_info.split_totals
                  ? `${overview.dataset_info.split_totals.train} / ${overview.dataset_info.split_totals.val} / ${overview.dataset_info.split_totals.test}`
                  : "N/A"
              }
            />
            <InfoRow
              label={t("admin.corruptedRemoved")}
              value={String(overview.dataset_info.corrupted_images_removed ?? "N/A")}
            />
            <InfoRow
              label={t("admin.zeroSplitLeakage")}
              value={overview.dataset_info.leakage_verified_zero_overlap ? t("admin.verifiedDhash") : t("admin.unknown")}
            />
            <InfoRow
              label={t("admin.rejectedOodScans")}
              value={String(overview.prediction_stats.rejected_scans)}
            />
          </dl>
        </div>
      </div>

      {/* Confusion Matrix & Per-Class Breakdown */}
      {(cmImageUrl || perClassEntries.length > 0) && (
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
          {cmImageUrl && (
            <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
              <h2 className="text-base font-bold text-slate-900">{t("admin.confusionMatrix")}</h2>
              <img
                src={cmImageUrl}
                alt={t("admin.confusionMatrix")}
                className="mt-4 w-full rounded-xl border border-slate-100 object-contain"
              />
            </div>
          )}

          {perClassEntries.length > 0 && (
            <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
              <h2 className="text-base font-bold text-slate-900">{t("admin.perClassMetrics")}</h2>
              <div className="mt-4 max-h-[420px] overflow-auto">
                <table className="w-full text-left text-xs">
                  <thead className="border-b border-slate-200 text-slate-500">
                    <tr>
                      <th className="py-2 pr-3">{t("admin.colClass")}</th>
                      <th className="py-2 pr-3 text-right">{t("admin.colPrecision")}</th>
                      <th className="py-2 pr-3 text-right">{t("admin.colRecall")}</th>
                      <th className="py-2 pr-3 text-right">{t("admin.colF1")}</th>
                      <th className="py-2 text-right">{t("admin.colSupport")}</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {perClassEntries.map(([label, stats]) => (
                      <tr key={label}>
                        <td className="py-2 pr-3 font-medium text-slate-800">{label}</td>
                        <td className="py-2 pr-3 text-right font-mono">{stats.precision.toFixed(3)}</td>
                        <td className="py-2 pr-3 text-right font-mono">{stats.recall.toFixed(3)}</td>
                        <td className="py-2 pr-3 text-right font-mono font-semibold text-brand-700">
                          {stats.f1_score.toFixed(3)}
                        </td>
                        <td className="py-2 text-right font-mono text-slate-500">{stats.support}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </div>
      )}

      {/* Active Learning & Agronomist Drift Telemetry */}
      {overview.review_telemetry && (
        <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <h2 className="text-base font-bold text-slate-900">
                {t("admin.activeLearningTitle")}
              </h2>
              <p className="mt-0.5 text-xs text-slate-500">
                {t("admin.activeLearningDesc")}
              </p>
            </div>
            <button
              type="button"
              disabled={exportingBundle}
              onClick={() => void handleExportActiveLearning()}
              className="inline-flex items-center gap-1.5 rounded-xl bg-brand-600 px-3.5 py-2 text-xs font-semibold text-white hover:bg-brand-700 disabled:opacity-60"
            >
              <Download className="h-3.5 w-3.5" />
              {exportingBundle ? t("admin.exportingBundle") : t("admin.exportActiveLearning")}
            </button>
          </div>
          <dl className="mt-4 grid grid-cols-2 gap-3 text-sm sm:grid-cols-4">
            <InfoRow
              label={t("admin.overrideRate")}
              value={`${overview.review_telemetry.override_rate_pct.toFixed(1)}%`}
            />
            <InfoRow
              label={t("admin.reviewedCount")}
              value={String(overview.review_telemetry.total_reviewed)}
            />
            <InfoRow
              label={t("admin.overriddenCount")}
              value={String(overview.review_telemetry.overridden_count)}
            />
            <InfoRow
              label={t("admin.pendingReviewCount")}
              value={String(overview.review_telemetry.pending_review_count)}
            />
          </dl>
          {overview.review_telemetry.top_overridden_classes.length > 0 && (
            <div className="mt-4">
              <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-500">
                {t("admin.topOverriddenClasses")}
              </h3>
              <ul className="mt-2 space-y-1.5 text-xs">
                {overview.review_telemetry.top_overridden_classes.map((item, idx) => (
                  <li
                    key={`${item.predicted_label}-${item.corrected_label}-${idx}`}
                    className="flex items-center justify-between rounded-lg bg-slate-50 px-3 py-2"
                  >
                    <span className="font-medium text-slate-700">
                      {item.predicted_label || "Unknown"} -&gt;{" "}
                      <span className="font-semibold text-indigo-700">
                        {item.corrected_label || "Unspecified"}
                      </span>
                    </span>
                    <span className="font-mono font-semibold text-slate-600">
                      {item.count}
                    </span>
                  </li>
                ))}
              </ul>
            </div>
          )}
        </div>
      )}

      {/* User Management Table */}
      <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
        <h2 className="text-base font-bold text-slate-900">{t("admin.userManagement")}</h2>
        {actionError && (
          <div className="mt-3 rounded-xl border border-rose-200 bg-rose-50 px-4 py-2 text-xs text-rose-800">
            {actionError}
          </div>
        )}
        <div className="mt-4 overflow-x-auto">
          <table className="w-full text-left text-sm">
            <thead className="border-b border-slate-200 text-xs uppercase text-slate-500">
              <tr>
                <th className="py-3 pr-4">{t("admin.name")}</th>
                <th className="py-3 pr-4">{t("admin.email")}</th>
                <th className="py-3 pr-4">{t("admin.role")}</th>
                <th className="py-3 pr-4">{t("admin.status")}</th>
                <th className="py-3 text-right">{t("admin.action")}</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {users.map((u) => (
                <tr key={u.id}>
                  <td className="py-3 pr-4 font-medium text-slate-900">{u.full_name}</td>
                  <td className="py-3 pr-4 text-slate-600">{u.email}</td>
                  <td className="py-3 pr-4">
                    <select
                      id={`user-role-${u.id}`}
                      name={`role_${u.id}`}
                      aria-label={`Role for ${u.email}`}
                      value={u.role}
                      onChange={(e) =>
                        void changeRole(u, e.target.value as "farmer" | "agronomist" | "admin")
                      }
                      className="rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-1 text-xs font-semibold uppercase text-slate-700"
                    >
                      <option value="farmer">{t("admin.roleFarmer")}</option>
                      <option value="agronomist">{t("admin.roleAgronomist")}</option>
                      <option value="admin">{t("admin.roleAdmin")}</option>
                    </select>
                  </td>
                  <td className="py-3 pr-4">
                    <span
                      className={`rounded-full px-2.5 py-0.5 text-xs font-semibold ${
                        u.is_active
                          ? "bg-emerald-100 text-emerald-800"
                          : "bg-rose-100 text-rose-800"
                      }`}
                    >
                      {u.is_active ? t("admin.active") : t("admin.disabled")}
                    </span>
                  </td>
                  <td className="py-3 text-right">
                    <button
                      type="button"
                      onClick={() => void toggleActive(u)}
                      className="rounded-lg border border-slate-200 px-3 py-1 text-xs font-semibold text-slate-700 hover:bg-slate-100"
                    >
                      {u.is_active ? t("admin.deactivate") : t("admin.activate")}
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}

function AdminStat({
  icon,
  label,
  value,
}: {
  icon: React.ReactNode;
  label: string;
  value: string | number;
}) {
  return (
    <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
      <div className="flex items-center justify-between">
        <span className="text-xs font-semibold uppercase text-slate-500">{label}</span>
        {icon}
      </div>
      <p className="mt-2 text-2xl font-bold text-slate-900">{value}</p>
    </div>
  );
}

function InfoRow({ label, value }: { label: string; value: string }) {
  return (
    <div className="rounded-xl bg-slate-50 p-3">
      <dt className="text-xs text-slate-500">{label}</dt>
      <dd className="mt-0.5 font-semibold text-slate-900">{value}</dd>
    </div>
  );
}
