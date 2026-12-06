import { useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

export function DiseaseDistributionChart({
  data,
}: {
  data: { name: string; count: number }[];
}) {
  const [showAll, setShowAll] = useState(false);
  const hasMore = data.length > 10;
  const visibleData = hasMore && !showAll ? data.slice(0, 10) : data;
  const chartHeight = Math.max(288, visibleData.length * 32);

  return (
    <div className="mt-4">
      {hasMore && (
        <div className="mb-2 flex items-center justify-end">
          <button
            type="button"
            onClick={() => setShowAll((prev) => !prev)}
            className="rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-1 text-xs font-semibold text-slate-700 hover:bg-slate-100"
          >
            {showAll ? "Top 10" : `Show All (${data.length})`}
          </button>
        </div>
      )}
      <div style={{ height: chartHeight }} className="w-full">
        <ResponsiveContainer width="100%" height="100%">
          <BarChart data={visibleData} layout="vertical" margin={{ left: 16, right: 16 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
            <XAxis type="number" allowDecimals={false} tick={{ fontSize: 12 }} />
            <YAxis dataKey="name" type="category" width={185} tick={{ fontSize: 11 }} />
            <Tooltip />
            <Bar dataKey="count" fill="#16a34a" radius={[0, 6, 6, 0]} />
          </BarChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}
