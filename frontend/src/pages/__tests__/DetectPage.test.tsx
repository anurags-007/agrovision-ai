import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { DetectPage } from "../DetectPage";
import { api } from "../../services/api";
import * as offlineQueue from "../../utils/offlineQueue";

vi.mock("../../utils/offlineQueue", () => ({
  enqueueOfflineScan: vi.fn(),
  listOfflineScans: vi.fn(),
  removeOfflineScan: vi.fn(),
}));

const sampleCrops = [
  { crop: "Tomato", disease_count: 6, diseases: ["Early Blight"], is_supported: true, status: "active" as const },
  { crop: "Rice", disease_count: 2, diseases: ["Leaf Blast"], is_supported: false, status: "coming_soon" as const },
];

describe("DetectPage", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
    vi.mocked(offlineQueue.listOfflineScans).mockResolvedValue([]);
    vi.spyOn(api, "getCrops").mockResolvedValue(sampleCrops);
    Object.defineProperty(globalThis.navigator, "onLine", {
      value: true,
      configurable: true,
      writable: true,
    });
    Object.defineProperty(URL, "createObjectURL", {
      value: vi.fn(() => "blob:preview-leaf"),
      configurable: true,
      writable: true,
    });
    Object.defineProperty(URL, "revokeObjectURL", {
      value: vi.fn(),
      configurable: true,
      writable: true,
    });
  });

  afterEach(() => {
    vi.clearAllMocks();
  });

  it("renders supported crops with Coming Soon badge for untrained crops", async () => {
    render(
      <MemoryRouter>
        <DetectPage />
      </MemoryRouter>
    );

    expect(await screen.findByText("Tomato")).toBeInTheDocument();
    expect(screen.getByText("Rice")).toBeInTheDocument();
    expect(screen.getByText(/Coming Soon/i)).toBeInTheDocument();
  });

  it("analyzes uploaded leaf image, displays co-infections, and toggles segmentation overlay mask", async () => {
    vi.spyOn(api, "predict").mockResolvedValue({
      scan_id: 42,
      filename: "tomato_leaf.jpg",
      is_supported: true,
      status: "predicted",
      crop: "Tomato",
      disease: "Early Blight",
      is_healthy: false,
      confidence_pct: 91.4,
      top_predictions: [
        { label: "Tomato___Early_blight", crop: "Tomato", disease: "Early Blight", is_healthy: false, confidence_pct: 91.4 },
      ],
      co_infections: [
        { label: "Tomato___Septoria_leaf_spot", crop: "Tomato", disease: "Septoria Leaf Spot", is_healthy: false, confidence_pct: 28.5 },
      ],
      severity: {
        healthy_leaf_area_pct: 76.0,
        affected_leaf_area_pct: 24.0,
        visible_damage_pct: 24.0,
        severity_category: "Moderate",
        leaf_coverage_pct: 52.0,
        segmentation_method: "learned_unet_onnx",
        overlay_mask_base64: "data:image/png;base64,mask123",
        is_experimental: false,
        disclaimer: "Visual severity estimate.",
      },
      quality: {
        width: 224,
        height: 224,
        laplacian_variance: 180,
        mean_brightness: 128,
        std_brightness: 35,
        plant_pixel_ratio: 0.65,
        is_acceptable: true,
      },
      model_version: "mobilenet_v3_large-v1.0.0",
      created_at: "2026-01-01T12:00:00Z",
    });

    render(
      <MemoryRouter>
        <DetectPage />
      </MemoryRouter>
    );

    const input = document.getElementById("leaf-upload") as HTMLInputElement;
    const file = new File(["img"], "tomato_leaf.jpg", { type: "image/jpeg" });
    fireEvent.change(input, { target: { files: [file] } });

    const analyzeBtn = screen.getByRole("button", { name: /Analyze Leaf/i });
    fireEvent.click(analyzeBtn);

    expect(await screen.findByText(/Tomato — Early Blight/i)).toBeInTheDocument();
    expect(screen.getByText(/Tomato — Septoria Leaf Spot \(28\.5%\)/i)).toBeInTheDocument();

    const maskToggle = screen.getByRole("button", { name: /Show Mask/i });
    fireEvent.click(maskToggle);
    expect(screen.getByRole("button", { name: /Show Original/i })).toBeInTheDocument();
  });

  it("renders Stage-1/Stage-2 OOD rejection alert when sample is unsupported", async () => {
    vi.spyOn(api, "predict").mockResolvedValue({
      scan_id: 43,
      filename: "rock.jpg",
      is_supported: false,
      status: "unknown_or_unsupported",
      rejection_reason: "Stage-2 OOD detector flagged this sample as out-of-distribution.",
      confidence_pct: 12.0,
      top_predictions: [],
      quality: {
        width: 224,
        height: 224,
        laplacian_variance: 90,
        mean_brightness: 120,
        std_brightness: 25,
        plant_pixel_ratio: 0.02,
        is_acceptable: true,
      },
      model_version: "mobilenet_v3_large-v1.0.0",
      created_at: "2026-01-01T12:00:00Z",
    });

    render(
      <MemoryRouter>
        <DetectPage />
      </MemoryRouter>
    );

    const input = document.getElementById("leaf-upload") as HTMLInputElement;
    fireEvent.change(input, { target: { files: [new File(["img"], "rock.jpg", { type: "image/jpeg" })] } });
    fireEvent.click(screen.getByRole("button", { name: /Analyze Leaf/i }));

    expect(await screen.findByText(/Stage-2 OOD detector flagged this sample/i)).toBeInTheDocument();
  });

  it("queues scans locally when offline and syncs FIFO on reconnect", async () => {
    Object.defineProperty(globalThis.navigator, "onLine", { value: false, configurable: true });
    vi.mocked(offlineQueue.enqueueOfflineScan).mockResolvedValue(1);
    vi.mocked(offlineQueue.listOfflineScans)
      .mockResolvedValueOnce([])
      .mockResolvedValueOnce([
        { id: 1, filename: "offline.jpg", mimeType: "image/jpeg", blob: new Blob(["leaf"]), createdAt: "2026-01-01T00:00:00Z" },
      ]);

    render(
      <MemoryRouter>
        <DetectPage />
      </MemoryRouter>
    );

    const input = document.getElementById("leaf-upload") as HTMLInputElement;
    fireEvent.change(input, { target: { files: [new File(["leaf"], "offline.jpg", { type: "image/jpeg" })] } });
    fireEvent.click(screen.getByRole("button", { name: /Analyze Leaf/i }));

    expect(await screen.findByText(/Offline mode: leaf photo saved to local queue/i)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Pending offline scans: 1/i })).toBeInTheDocument();

    Object.defineProperty(globalThis.navigator, "onLine", { value: true, configurable: true });
    vi.mocked(offlineQueue.listOfflineScans).mockResolvedValueOnce([
      { id: 1, filename: "offline.jpg", mimeType: "image/jpeg", blob: new Blob(["leaf"]), createdAt: "2026-01-01T00:00:00Z" },
    ]).mockResolvedValueOnce([]);
    vi.mocked(offlineQueue.removeOfflineScan).mockResolvedValue();
    vi.spyOn(api, "predict").mockResolvedValue({
      scan_id: 99,
      filename: "offline.jpg",
      is_supported: true,
      status: "predicted",
      crop: "Potato",
      disease: "Healthy",
      is_healthy: true,
      confidence_pct: 96.0,
      top_predictions: [],
      quality: {
        width: 224,
        height: 224,
        laplacian_variance: 150,
        mean_brightness: 130,
        std_brightness: 30,
        plant_pixel_ratio: 0.7,
        is_acceptable: true,
      },
      model_version: "mobilenet_v3_large-v1.0.0",
      created_at: "2026-01-01T12:00:00Z",
    });

    fireEvent.click(screen.getByRole("button", { name: /Sync Now/i }));
    await waitFor(() => expect(offlineQueue.removeOfflineScan).toHaveBeenCalledWith(1));
    expect(await screen.findByText(/Synced 1 offline queued scan/i)).toBeInTheDocument();
  });

  it("shows explicit relogin error without dropping queued scans when sync returns 401", async () => {
    vi.mocked(offlineQueue.listOfflineScans).mockResolvedValue([
      { id: 7, filename: "queued.jpg", mimeType: "image/jpeg", blob: new Blob(["leaf"]), createdAt: "2026-01-01T00:00:00Z" },
    ]);
    vi.spyOn(api, "predict").mockRejectedValue(new Error("Could not validate credentials (401)"));

    render(
      <MemoryRouter>
        <DetectPage />
      </MemoryRouter>
    );

    const syncBtn = await screen.findByRole("button", { name: /Sync Now/i });
    fireEvent.click(syncBtn);

    expect(await screen.findByText(/session expired\. Please sign in again/i)).toBeInTheDocument();
    expect(offlineQueue.removeOfflineScan).not.toHaveBeenCalled();
  });
});
