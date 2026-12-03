import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { ResultPage } from "../ResultPage";
import { api } from "../../services/api";
import type { HistoryItem } from "../../types/api";

const baseScan: HistoryItem = {
  id: 12,
  filename: "field_tomato.jpg",
  status: "predicted",
  label: "Tomato___Early_blight",
  crop: "Tomato",
  disease: "Early Blight",
  is_healthy: false,
  confidence_pct: 93.4,
  top_predictions: [
    { label: "Tomato___Early_blight", crop: "Tomato", disease: "Early Blight", is_healthy: false, confidence_pct: 93.4 },
  ],
  severity_category: "Moderate",
  visible_damage_pct: 22.5,
  healthy_leaf_area_pct: 77.5,
  affected_leaf_area_pct: 22.5,
  segmentation_method: "learned_unet_onnx",
  segmentation_confidence: 0.91,
  leaf_coverage_pct: 48.0,
  has_saved_image: true,
  has_saved_overlay: true,
  review_status: "verified",
  agronomist_diagnosis: "Tomato___Early_blight",
  agronomist_notes: "Concentric target spots verified under field loupe.",
  model_version: "mobilenet_v3_large-v1.0.0",
  created_at: "2026-01-02T10:00:00Z",
};

describe("ResultPage", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
    Object.defineProperty(URL, "revokeObjectURL", {
      value: vi.fn(),
      configurable: true,
      writable: true,
    });
  });

  afterEach(() => {
    vi.clearAllMocks();
  });

  it("loads scan detail, renders Agronomist Verified badge, and cleans up blob URLs", async () => {
    vi.spyOn(api, "getHistoryDetail").mockResolvedValue(baseScan);
    vi.spyOn(api, "fetchAuthedBlobUrl")
      .mockResolvedValueOnce("blob:scan-img")
      .mockResolvedValueOnce("blob:overlay-img");

    const { unmount } = render(
      <MemoryRouter initialEntries={["/results/12"]}>
        <Routes>
          <Route path="/results/:id" element={<ResultPage />} />
        </Routes>
      </MemoryRouter>
    );

    expect(await screen.findByText(/Tomato — Early Blight/i)).toBeInTheDocument();
    expect(screen.getByText(/Agronomist Verified/i)).toBeInTheDocument();
    expect(screen.getByText(/Concentric target spots verified under field loupe/i)).toBeInTheDocument();
    expect(screen.getByText("U-Net")).toBeInTheDocument();

    unmount();
    expect(URL.revokeObjectURL).toHaveBeenCalledWith("blob:scan-img");
    expect(URL.revokeObjectURL).toHaveBeenCalledWith("blob:overlay-img");
  });

  it("renders Agronomist Adjusted Diagnosis badge and triggers PDF download", async () => {
    vi.spyOn(api, "getHistoryDetail").mockResolvedValue({
      ...baseScan,
      review_status: "overridden",
      agronomist_diagnosis: "Tomato___Septoria_leaf_spot",
      agronomist_notes: "Pycnidia present on lower leaves.",
    });
    vi.spyOn(api, "fetchAuthedBlobUrl").mockResolvedValue(null);
    const pdfSpy = vi.spyOn(api, "downloadAuthedFile").mockResolvedValue();

    render(
      <MemoryRouter initialEntries={["/results/12"]}>
        <Routes>
          <Route path="/results/:id" element={<ResultPage />} />
        </Routes>
      </MemoryRouter>
    );

    expect(
      await screen.findByText(/Agronomist Adjusted Diagnosis: Tomato___Septoria_leaf_spot/i)
    ).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /PDF Report/i }));
    await waitFor(() =>
      expect(pdfSpy).toHaveBeenCalledWith("/history/12/report.pdf?lang=en", "agrovision_scan_12.pdf")
    );
  });

  it("renders friendly error banner when scan detail fails to load", async () => {
    vi.spyOn(api, "getHistoryDetail").mockRejectedValue(new Error("Scan record not found."));

    render(
      <MemoryRouter initialEntries={["/results/999"]}>
        <Routes>
          <Route path="/results/:id" element={<ResultPage />} />
        </Routes>
      </MemoryRouter>
    );

    expect(await screen.findByText(/Scan record not found/i)).toBeInTheDocument();
  });
});
