import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { ProtectedRoute } from "../../components/ProtectedRoute";
import * as AuthCtx from "../../context/AuthContext";
import { AdminPage } from "../AdminPage";
import { api } from "../../services/api";
import type { AdminOverview, User } from "../../types/api";

const sampleOverview: AdminOverview = {
  user_stats: { total_users: 3, active_users: 2, admin_users: 1 },
  prediction_stats: { total_scans: 10, supported_scans: 9, rejected_scans: 1, healthy_scans: 4, diseased_scans: 5 },
  model_info: {
    model_version: "mobilenet_v3_large-v1.0.0",
    arch: "mobilenet_v3_large",
    temperature: 0.6298,
    confidence_threshold: 0.55,
    entropy_threshold: 0.65,
    supported_classes: 11,
    has_confusion_matrix: true,
    test_metrics: {
      accuracy: 0.9295,
      precision_macro: 0.9322,
      recall_macro: 0.9331,
      f1_macro: 0.9321,
      f1_weighted: 0.9296,
      roc_auc_ovr_macro: 0.9964,
      ece_before_calibration: 0.0792,
      ece_after_calibration: 0.0264,
    },
    per_class: {
      Tomato___Early_blight: { precision: 0.92, recall: 0.91, f1_score: 0.915, support: 45 },
    },
  },
  dataset_info: {
    dataset_version: "1.0.0",
    total_images: 3400,
    split_totals: { train: 2380, val: 510, test: 510 },
    corrupted_images_removed: 0,
    leakage_verified_zero_overlap: true,
  },
};

const sampleUsers: User[] = [
  { id: 1, email: "admin@agrovision.ai", full_name: "Root Admin", role: "admin", is_active: true, created_at: "2026-01-01T00:00:00Z" },
  { id: 2, email: "farmer@agrovision.ai", full_name: "Farmer One", role: "farmer", is_active: true, created_at: "2026-01-02T00:00:00Z" },
];

describe("AdminPage & admin RBAC", () => {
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

  it("blocks non-admin roles on /admin via ProtectedRoute requireAdmin", () => {
    vi.spyOn(AuthCtx, "useAuth").mockReturnValue({
      user: {
        id: 2,
        email: "agron@agrovision.ai",
        full_name: "Agron",
        role: "agronomist",
        is_active: true,
        created_at: "2026-01-01T00:00:00Z",
      },
      loading: false,
      login: vi.fn(),
      register: vi.fn(),
      logout: vi.fn(),
      refreshUser: vi.fn(),
    });

    render(
      <MemoryRouter initialEntries={["/admin"]}>
        <Routes>
          <Route
            path="/admin"
            element={
              <ProtectedRoute requireAdmin>
                <AdminPage />
              </ProtectedRoute>
            }
          />
          <Route path="/dashboard" element={<div>Redirected Non-Admin</div>} />
        </Routes>
      </MemoryRouter>
    );

    expect(screen.getByText("Redirected Non-Admin")).toBeInTheDocument();
  });

  it("renders model telemetry, confusion matrix, and updates user role & active state", async () => {
    vi.spyOn(AuthCtx, "useAuth").mockReturnValue({
      user: sampleUsers[0],
      loading: false,
      login: vi.fn(),
      register: vi.fn(),
      logout: vi.fn(),
      refreshUser: vi.fn(),
    });

    vi.spyOn(api, "getAdminOverview").mockResolvedValue(sampleOverview);
    vi.spyOn(api, "getAdminUsers").mockResolvedValue(sampleUsers);
    vi.spyOn(api, "getHealth").mockResolvedValue({
      status: "ok",
      database: "ok",
      redis: "fallback_memory",
      storage: "ok",
      storage_backend: "local",
      model_loaded: true,
      model_version: "mobilenet_v3_large-v1.0.0",
      supported_classes: 11,
      ml_runtime: {
        loaded: true,
        arch: "mobilenet_v3_large",
        model_version: "mobilenet_v3_large-v1.0.0",
        runtime_backend: "onnxruntime",
        supported_classes: 11,
        leaf_detector_mode: "contour_foliage_prefilter",
        severity_mode: "opencv_hsv_fallback",
      },
    });
    vi.spyOn(api, "fetchAuthedBlobUrl").mockResolvedValue("blob:cm-matrix");
    const updateSpy = vi.spyOn(api, "updateAdminUser").mockImplementation(async (id, payload) => ({
      ...sampleUsers[1],
      id,
      ...(payload.role ? { role: payload.role } : {}),
      ...(payload.is_active !== undefined ? { is_active: payload.is_active } : {}),
    }));

    render(
      <MemoryRouter>
        <AdminPage />
      </MemoryRouter>
    );

    expect(await screen.findByText(/92\.95%/)).toBeInTheDocument();
    expect(screen.getByText(/Inference Runtime & Weight Deployment Status/i)).toBeInTheDocument();
    expect(screen.getByText(/install_trained_weights\.py/i)).toBeInTheDocument();
    expect(screen.getByText(/Tomato___Early_blight/)).toBeInTheDocument();

    fireEvent.change(screen.getByLabelText("Role for farmer@agrovision.ai"), {
      target: { value: "agronomist" },
    });
    await waitFor(() => expect(updateSpy).toHaveBeenCalledWith(2, { role: "agronomist" }));

    const deactivateButtons = screen.getAllByRole("button", { name: /Deactivate/i });
    fireEvent.click(deactivateButtons[1]);
    await waitFor(() => expect(updateSpy).toHaveBeenCalledWith(2, { is_active: false }));
  });
});
