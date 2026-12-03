import { useEffect, useState } from "react";
import { useTranslation } from "react-i18next";
import { Link } from "react-router-dom";
import {
  Activity,
  AlertCircle,
  Camera,
  CheckCircle2,
  MailWarning,
  ScanLine,
} from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { useAuth } from "../context/AuthContext";
import { api } from "../services/api";
import type { AnalyticsResponse } from "../types/api";

const PIE_COLORS = ["#16a34a", "#e11d48", "#f59e0b"];

export function DashboardPage() {
  const { t } = useTranslation();
  const { user } = useAuth();
  const [data, setData] = useState<AnalyticsResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [resending, setResending] = useState(false);
  const [verificationNotice, setVerificationNotice] = useState<string | null>(null);

  useEffect(() => {
    api
      .getAnalytics()
      .then(setData)
      .catch((err) => setError(err instanceof Error ? err.message : "Failed to load dashboard."))
      .finally(() => setLoading(false));
  }, []);

  if (loading) {
    return (
      <div className="flex min-h-[50vh] items-center justify-center">
        <div className="h-8 w-8 animate-spin rounded-full border-4 border-brand-200 border-t-brand-600" />
      </div>
    );
  }

  if (error || !data) {
    return (
      <div className="mx-auto max-w-4xl px-4 py-10">
        <div className="rounded-xl border border-rose-200 bg-rose-50 p-4 text-sm text-rose-800">
          {error || "Unable to load analytics."}
        </div>
      </div>
    );
  }

  const healthPie = [
    { name: "Healthy", value: data.healthy_count },
    { name: "Diseased", value: data.diseased_count },
    { name: "Rejected/OOD", value: data.rejected_scans },
  ].filter((d) => d.value > 0);

  const handleResendVerification = async () => {
    setResending(true);
    setVerificationNotice(null);
    try {
      await api.resendVerification();
      setVerificationNotice(t("dashboard.verificationSent"));
    } catch (err) {
      setVerificationNotice(err instanceof Error ? err.message : "Failed to resend verification email.");
    } finally {
      setResending(false);
    }
  };

  return (
    <div className="mx-auto max-w-7xl space-y-8 px-4 py-8 sm:px-6 lg:px-8">
      {user && user.email_verified === false && (
        <div className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-amber-300 bg-amber-50 px-5 py-4 text-sm text-amber-950">
          <div className="flex items-start gap-3">
            <MailWarning className="mt-0.5 h-5 w-5 shrink-0 text-amber-700" />
            <div>
              <p className="font-semibold">{t("dashboard.unverifiedTitle")}</p>
              <p className="text-xs text-amber-800">{t("dashboard.unverifiedDesc")}</p>
              {verificationNotice && (
                <p className="mt-1 text-xs font-medium text-brand-800">{verificationNotice}</p>
              )}
            </div>
          </div>
          <button
            type="button"
            disabled={resending}
            onClick={handleResendVerification}
            className="rounded-xl border border-amber-400 bg-white px-3.5 py-2 text-xs font-semibold text-amber-900 hover:bg-amber-100 disabled:opacity-60"
          >
            {resending ? "..." : t("dashboard.resendVerification")}
          </button>
        </div>
      )}

      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-slate-900">{t("dashboard.title")}</h1>
          <p className="mt-1 text-sm text-slate-600">{t("dashboard.subtitle")}</p>
        </div>
        <Link
          to="/detect"
          className="inline-flex items-center gap-2 rounded-xl bg-brand-600 px-4 py-2.5 text-sm font-semibold text-white shadow-sm hover:bg-brand-700"
        >
          <Camera className="h-4 w-4" /> {t("dashboard.newScan")}
        </Link>
      </div>

      {/* KPI Cards */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <StatCard
          label={t("dashboard.totalScans")}
          value={data.total_scans}
          icon={<ScanLine className="h-5 w-5 text-brand-600" />}
        />
        <StatCard
          label={t("dashboard.healthyCrops")}
          value={data.healthy_count}
          icon={<CheckCircle2 className="h-5 w-5 text-emerald-600" />}
          accent="text-emerald-700"
        />
        <StatCard
          label={t("dashboard.diseasedCrops")}
          value={data.diseased_count}
          icon={<AlertCircle className="h-5 w-5 text-rose-600" />}
          accent="text-rose-700"
        />
        <StatCard
          label={t("dashboard.avgConfidence")}
          value={`${data.average_confidence_pct.toFixed(1)}%`}
          icon={<Activity className="h-5 w-5 text-sky-600" />}
        />
      </div>

      {/* Charts */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
          <h2 className="text-base font-bold text-slate-900">{t("dashboard.diseaseDistribution")}</h2>
          {data.by_disease.length === 0 ? (
            <EmptyChart message={t("dashboard.emptyRecent")} />
          ) : (
            <div className="mt-4 h-72">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={data.by_disease.slice(0, 7)} layout="vertical" margin={{ left: 20 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis type="number" allowDecimals={false} tick={{ fontSize: 12 }} />
                  <YAxis dataKey="name" type="category" width={145} tick={{ fontSize: 11 }} />
                  <Tooltip />
                  <Bar dataKey="count" fill="#16a34a" radius={[0, 6, 6, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          )}
        </div>

        <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
          <h2 className="text-base font-bold text-slate-900">{t("dashboard.healthBreakdown")}</h2>
          {healthPie.length === 0 ? (
            <EmptyChart message={t("history.empty")} />
          ) : (
            <div className="mt-4 h-72">
              <ResponsiveContainer width="100%" height="100%">
                <PieChart>
                  <Pie
                    data={healthPie}
                    dataKey="value"
                    nameKey="name"
                    cx="50%"
                    cy="50%"
                    outerRadius={95}
                    label={({ name, value }) => `${name}: ${value}`}
                  >
                    {healthPie.map((entry, idx) => (
                      <Cell key={entry.name} fill={PIE_COLORS[idx % PIE_COLORS.length]} />
                    ))}
                  </Pie>
                  <Tooltip />
                </PieChart>
              </ResponsiveContainer>
            </div>
          )}
        </div>
      </div>

      {/* Recent Predictions */}
      <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
        <div className="flex items-center justify-between">
          <h2 className="text-base font-bold text-slate-900">{t("dashboard.recentPredictions")}</h2>
          <Link to="/history" className="text-sm font-semibold text-brand-700 hover:underline">
            {t("dashboard.viewAll")}
          </Link>
        </div>

        {data.recent_scans.length === 0 ? (
          <div className="py-10 text-center text-sm text-slate-500">
            {t("dashboard.emptyRecent")}
          </div>
        ) : (
          <div className="mt-4 overflow-x-auto">
            <table className="w-full text-left text-sm">
              <thead className="border-b border-slate-200 text-xs uppercase text-slate-500">
                <tr>
                  <th className="py-3 pr-4">{t("history.date")}</th>
                  <th className="py-3 pr-4">{t("history.diagnosis")}</th>
                  <th className="py-3 pr-4">{t("history.confidence")}</th>
                  <th className="py-3 pr-4">{t("history.severity")}</th>
                  <th className="py-3 text-right">{t("dashboard.inspect")}</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {data.recent_scans.map((scan) => (
                  <tr key={scan.id} className="hover:bg-slate-50">
                    <td className="py-3 pr-4 text-xs text-slate-500">
                      {new Date(scan.created_at).toLocaleString()}
                    </td>
                    <td className="py-3 pr-4 font-medium text-slate-900">
                      {scan.status === "predicted"
                        ? `${scan.crop} — ${scan.disease}`
                        : t("history.unsupported")}
                    </td>
                    <td className="py-3 pr-4 font-mono text-xs">
                      {scan.confidence_pct.toFixed(1)}%
                    </td>
                    <td className="py-3 pr-4">
                      {scan.severity_category ? (
                        <span className="rounded-full bg-slate-100 px-2.5 py-0.5 text-xs font-medium text-slate-700">
                          {t(`severity.${scan.severity_category}`, scan.severity_category)}
                        </span>
                      ) : (
                        <span className="text-xs text-slate-400">—</span>
                      )}
                    </td>
                    <td className="py-3 text-right">
                      <Link
                        to={`/results/${scan.id}`}
                        className="text-xs font-semibold text-brand-700 hover:underline"
                      >
                        {t("dashboard.inspect")}
                      </Link>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
}

function StatCard({
  label,
  value,
  icon,
  accent = "text-slate-900",
}: {
  label: string;
  value: string | number;
  icon: React.ReactNode;
  accent?: string;
}) {
  return (
    <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
      <div className="flex items-center justify-between">
        <span className="text-xs font-semibold uppercase tracking-wide text-slate-500">
          {label}
        </span>
        {icon}
      </div>
      <p className={`mt-2 text-3xl font-bold ${accent}`}>{value}</p>
    </div>
  );
}

function EmptyChart({ message }: { message: string }) {
  return (
    <div className="flex h-64 items-center justify-center rounded-xl bg-slate-50 text-sm text-slate-500">
      {message}
    </div>
  );
}
