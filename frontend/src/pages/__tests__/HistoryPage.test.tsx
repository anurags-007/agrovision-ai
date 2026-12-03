import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { HistoryPage } from "../HistoryPage";
import { api } from "../../services/api";
import type { HistoryItem } from "../../types/api";

const sampleHistory: HistoryItem[] = [
  {
    id: 1,
    filename: "tomato_early.jpg",
    status: "predicted",
    crop: "Tomato",
    disease: "Early Blight",
    is_healthy: false,
    confidence_pct: 92.5,
    top_predictions: [],
    severity_category: "Moderate",
    visible_damage_pct: 19.2,
    review_status: "verified",
    model_version: "mobilenet_v3_large-v1.0.0",
    created_at: "2026-01-01T10:00:00Z",
  },
  {
    id: 2,
    filename: "potato_healthy.jpg",
    status: "predicted",
    crop: "Potato",
    disease: "Healthy",
    is_healthy: true,
    confidence_pct: 97.1,
    top_predictions: [],
    severity_category: "Healthy",
    visible_damage_pct: 0.4,
    review_status: "pending_review",
    model_version: "mobilenet_v3_large-v1.0.0",
    created_at: "2026-01-02T10:00:00Z",
  },
];

describe("HistoryPage", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
  });

  afterEach(() => {
    vi.clearAllMocks();
  });

  it("loads history rows and passes search and filter query parameters", async () => {
    const getHistorySpy = vi.spyOn(api, "getHistory").mockResolvedValue({
      total: 2,
      items: sampleHistory,
    });

    render(
      <MemoryRouter>
        <HistoryPage />
      </MemoryRouter>
    );

    expect(await screen.findByText(/Showing 2 of 2 recorded leaf diagnostics/i)).toBeInTheDocument();
    expect(screen.getByText(/Tomato — Early Blight/i)).toBeInTheDocument();

    fireEvent.change(screen.getByPlaceholderText(/Search crop, disease/i), {
      target: { value: "blight" },
    });
    fireEvent.click(screen.getByRole("button", { name: /^Search$/i }));

    await waitFor(() =>
      expect(getHistorySpy).toHaveBeenCalledWith({
        q: "blight",
        crop: undefined,
        health: undefined,
      })
    );
  });

  it("handles single scan delete and surfaces bulk delete API error", async () => {
    vi.spyOn(api, "getHistory").mockResolvedValue({
      total: 2,
      items: sampleHistory,
    });
    vi.spyOn(api, "deleteHistory").mockResolvedValue({ message: "Deleted" });
    vi.spyOn(api, "bulkDeleteHistory").mockRejectedValue(new Error("Bulk delete unauthorized"));

    render(
      <MemoryRouter>
        <HistoryPage />
      </MemoryRouter>
    );

    await screen.findByText("tomato_early.jpg");

    fireEvent.click(screen.getByRole("button", { name: "Delete scan 1" }));
    await waitFor(() => expect(screen.queryByText("tomato_early.jpg")).not.toBeInTheDocument());

    fireEvent.click(screen.getByLabelText("Select scan 2"));
    fireEvent.click(screen.getByRole("button", { name: /Delete Selected \(1\)/i }));
    expect(await screen.findByText(/Bulk delete unauthorized/i)).toBeInTheDocument();
  });

  it("triggers CSV export download cleanly", async () => {
    vi.spyOn(api, "getHistory").mockResolvedValue({ total: 1, items: [sampleHistory[0]] });
    const exportSpy = vi.spyOn(api, "downloadAuthedFile").mockResolvedValue();

    render(
      <MemoryRouter>
        <HistoryPage />
      </MemoryRouter>
    );

    await screen.findByText("tomato_early.jpg");
    fireEvent.click(screen.getByRole("button", { name: /Export CSV/i }));

    await waitFor(() =>
      expect(exportSpy).toHaveBeenCalledWith("/history/export/csv", "agrovision_scan_history.csv")
    );
  });
});
