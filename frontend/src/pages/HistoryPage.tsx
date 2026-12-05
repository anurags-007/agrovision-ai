import { useEffect, useState } from "react";
import { useTranslation } from "react-i18next";
import { Link } from "react-router-dom";
import { Download, Search, Trash2 } from "lucide-react";
import { api } from "../services/api";
import type { HistoryItem } from "../types/api";

export function HistoryPage() {
  const { t } = useTranslation();
  const [items, setItems] = useState<HistoryItem[]>([]);
  const [total, setTotal] = useState(0);
  const [query, setQuery] = useState("");
  const [submittedQuery, setSubmittedQuery] = useState("");
  const [refreshTick, setRefreshTick] = useState(0);
  const [cropFilter, setCropFilter] = useState("");
  const [healthFilter, setHealthFilter] = useState("");
  const [selectedIds, setSelectedIds] = useState<number[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    api
      .getHistory({
        q: submittedQuery || undefined,
        crop: cropFilter || undefined,
        health: healthFilter || undefined,
      })
      .then((res) => {
        if (!active) return;
        setItems(res.items);
        setTotal(res.total);
        setSelectedIds([]);
        setError(null);
      })
      .catch((err) => {
        if (active) setError(err instanceof Error ? err.message : "Failed to load scan history.");
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, [cropFilter, healthFilter, submittedQuery, refreshTick]);

  const triggerSearch = () => {
    setError(null);
    setLoading(true);
    setSubmittedQuery(query);
    setRefreshTick((n) => n + 1);
  };

  const toggleSelect = (id: number) => {
    setSelectedIds((prev) =>
      prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id]
    );
  };

  const handleDeleteOne = async (id: number) => {
    setError(null);
    try {
      await api.deleteHistory(id);
      setItems((prev) => prev.filter((x) => x.id !== id));
      setTotal((prev) => Math.max(0, prev - 1));
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to delete scan record.");
    }
  };

  const handleBulkDelete = async () => {
    if (selectedIds.length === 0) return;
    setError(null);
    try {
      await api.bulkDeleteHistory(selectedIds);
      setLoading(true);
      setRefreshTick((n) => n + 1);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to delete selected scan records.");
    }
  };

  const handleExportCsv = async () => {
    setError(null);
    try {
      await api.downloadAuthedFile("/history/export/csv", "agrovision_scan_history.csv");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to export CSV.");
    }
  };

  return (
    <div className="mx-auto max-w-7xl space-y-6 px-4 py-8 sm:px-6 lg:px-8">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-slate-900">{t("history.title")}</h1>
          <p className="mt-1 text-sm text-slate-600">
            Showing {items.length} of {total} recorded leaf diagnostics.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {selectedIds.length > 0 && (
            <button
              type="button"
              onClick={handleBulkDelete}
              className="inline-flex items-center gap-1.5 rounded-xl border border-rose-200 bg-rose-50 px-3.5 py-2 text-xs font-semibold text-rose-700 hover:bg-rose-100"
            >
              <Trash2 className="h-3.5 w-3.5" /> {t("history.deleteSelected")} ({selectedIds.length})
            </button>
          )}
          <button
            type="button"
            onClick={handleExportCsv}
            className="inline-flex items-center gap-1.5 rounded-xl border border-slate-200 bg-white px-3.5 py-2 text-xs font-semibold text-slate-700 shadow-sm hover:bg-slate-50"
          >
            <Download className="h-3.5 w-3.5" /> {t("history.exportCsv")}
          </button>
        </div>
      </div>

      {error && (
        <div className="rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-800">
          {error}
        </div>
      )}

      <div className="flex flex-wrap items-center gap-3 rounded-2xl border border-slate-200 bg-white p-4 shadow-sm">
        <div className="relative min-w-[220px] flex-1">
          <Search className="absolute left-3 top-2.5 h-4 w-4 text-slate-400" />
          <input
            id="history-search-input"
            name="searchQuery"
            aria-label={t("history.searchPlaceholder")}
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            onKeyDown={(e) => e.key === "Enter" && triggerSearch()}
            placeholder={t("history.searchPlaceholder")}
            className="w-full rounded-xl border border-slate-300 py-2 pl-9 pr-3 text-sm focus:border-brand-500 focus:outline-none"
          />
        </div>

        <select
          id="history-crop-filter"
          name="cropFilter"
          aria-label={t("history.allCrops")}
          value={cropFilter}
          onChange={(e) => {
            setLoading(true);
            setCropFilter(e.target.value);
          }}
          className="rounded-xl border border-slate-300 px-3 py-2 text-sm"
        >
          <option value="">{t("history.allCrops")}</option>
          <option value="Tomato">{t("crops.Tomato")}</option>
          <option value="Potato">{t("crops.Potato")}</option>
          <option value="Bell Pepper">{t("crops.Bell Pepper")}</option>
          <option value="Maize (Corn)">{t("crops.Maize (Corn)")}</option>
          <option value="Apple">{t("crops.Apple")}</option>
          <option value="Grape">{t("crops.Grape")}</option>
          <option value="Rice">{t("crops.Rice")}</option>
          <option value="Wheat">{t("crops.Wheat")}</option>
          <option value="Cotton">{t("crops.Cotton")}</option>
          <option value="Mango">{t("crops.Mango")}</option>
        </select>

        <select
          id="history-health-filter"
          name="healthFilter"
          aria-label={t("history.allStatuses")}
          value={healthFilter}
          onChange={(e) => {
            setLoading(true);
            setHealthFilter(e.target.value);
          }}
          className="rounded-xl border border-slate-300 px-3 py-2 text-sm"
        >
          <option value="">{t("history.allStatuses")}</option>
          <option value="healthy">{t("history.healthyOnly")}</option>
          <option value="diseased">{t("history.diseasedOnly")}</option>
        </select>

        <button
          type="button"
          onClick={triggerSearch}
          className="rounded-xl bg-brand-600 px-4 py-2 text-sm font-semibold text-white hover:bg-brand-700"
        >
          {t("history.search")}
        </button>
      </div>

      <div className="overflow-hidden rounded-2xl border border-slate-200 bg-white shadow-sm">
        {loading ? (
          <div className="py-12 text-center text-sm text-slate-500">{t("history.loading")}</div>
        ) : items.length === 0 ? (
          <div className="py-12 text-center text-sm text-slate-500">
            {t("history.empty")}
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-sm">
              <thead className="border-b border-slate-200 bg-slate-50 text-xs uppercase text-slate-500">
                <tr>
                  <th className="w-10 px-4 py-3.5">
                    <input
                      type="checkbox"
                      aria-label="Select all"
                      checked={selectedIds.length === items.length && items.length > 0}
                      onChange={(e) =>
                        setSelectedIds(e.target.checked ? items.map((i) => i.id) : [])
                      }
                    />
                  </th>
                  <th className="px-4 py-3.5">{t("history.date")}</th>
                  <th className="px-4 py-3.5">{t("history.filename")}</th>
                  <th className="px-4 py-3.5">{t("history.diagnosis")}</th>
                  <th className="px-4 py-3.5">{t("history.confidence")}</th>
                  <th className="px-4 py-3.5">{t("history.severity")}</th>
                  <th className="px-4 py-3.5 text-right">{t("history.actions")}</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {items.map((item) => (
                  <tr key={item.id} className="hover:bg-slate-50">
                    <td className="px-4 py-3.5">
                      <input
                        type="checkbox"
                        aria-label={`Select scan ${item.id}`}
                        checked={selectedIds.includes(item.id)}
                        onChange={() => toggleSelect(item.id)}
                      />
                    </td>
                    <td className="px-4 py-3.5 text-xs text-slate-500">
                      {new Date(item.created_at).toLocaleString()}
                    </td>
                    <td className="max-w-[180px] truncate px-4 py-3.5 text-xs text-slate-600">
                      {item.filename}
                    </td>
                    <td className="px-4 py-3.5 font-medium text-slate-900">
                      {item.status === "predicted" ? (
                        <span className="inline-flex items-center gap-2">
                          <span
                            className={`h-2 w-2 rounded-full ${
                              item.is_healthy ? "bg-emerald-500" : "bg-rose-500"
                            }`}
                          />
                          {item.crop} — {item.disease}
                          {item.review_status === "verified" && (
                            <span className="rounded-full bg-emerald-100 px-2 py-0.5 text-[10px] font-semibold text-emerald-800">
                              {t("reviews.verified")}
                            </span>
                          )}
                          {item.review_status === "overridden" && (
                            <span className="rounded-full bg-indigo-100 px-2 py-0.5 text-[10px] font-semibold text-indigo-800">
                              {t("reviews.overridden")}
                            </span>
                          )}
                        </span>
                      ) : (
                        <span className="text-amber-700">Unsupported / Rejected</span>
                      )}
                    </td>
                    <td className="px-4 py-3.5 font-mono text-xs">
                      {item.confidence_pct.toFixed(1)}%
                    </td>
                    <td className="px-4 py-3.5 text-xs">
                      {item.severity_category
                        ? `${item.severity_category} (${item.visible_damage_pct?.toFixed(1)}%)`
                        : "—"}
                    </td>
                    <td className="px-4 py-3.5 text-right">
                      <div className="inline-flex items-center gap-3">
                        <Link
                          to={`/results/${item.id}`}
                          className="font-semibold text-brand-700 hover:underline"
                        >
                          {t("history.viewReport")}
                        </Link>
                        <button
                          type="button"
                          onClick={() => handleDeleteOne(item.id)}
                          aria-label={`Delete scan ${item.id}`}
                          className="text-xs font-medium text-rose-600 hover:text-rose-800"
                        >
                          {t("history.delete")}
                        </button>
                      </div>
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
