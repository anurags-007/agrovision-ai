import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { ProtectedRoute } from "../../components/ProtectedRoute";
import * as AuthCtx from "../../context/AuthContext";
import { ReviewsPage } from "../ReviewsPage";
import { api } from "../../services/api";
import type { HistoryItem } from "../../types/api";

const pendingItem: HistoryItem = {
  id: 21,
  filename: "uncertain_leaf.jpg",
  status: "predicted",
  label: "Tomato___Early_blight",
  crop: "Tomato",
  disease: "Early Blight",
  is_healthy: false,
  confidence_pct: 64.2,
  top_predictions: [],
  severity_category: "Mild",
  visible_damage_pct: 9.5,
  review_status: "pending_review",
  has_saved_image: true,
  has_saved_overlay: true,
  model_version: "mobilenet_v3_large-v1.0.0",
  created_at: "2026-01-03T08:00:00Z",
};

describe("ReviewsPage & reviewer RBAC", () => {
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

  it("blocks farmer role on /reviews via ProtectedRoute requireReviewer", () => {
    vi.spyOn(AuthCtx, "useAuth").mockReturnValue({
      user: {
        id: 5,
        email: "farmer@example.com",
        full_name: "Farmer",
        role: "farmer",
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
      <MemoryRouter initialEntries={["/reviews"]}>
        <Routes>
          <Route
            path="/reviews"
            element={
              <ProtectedRoute requireReviewer>
                <ReviewsPage />
              </ProtectedRoute>
            }
          />
          <Route path="/dashboard" element={<div>Farmer Dashboard Redirect</div>} />
        </Routes>
      </MemoryRouter>
    );

    expect(screen.getByText("Farmer Dashboard Redirect")).toBeInTheDocument();
  });

  it("allows agronomist role and submits verified & overridden reviews", async () => {
    vi.spyOn(AuthCtx, "useAuth").mockReturnValue({
      user: {
        id: 2,
        email: "agron@example.com",
        full_name: "Agronomist",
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

    vi.spyOn(api, "getReviewQueue").mockResolvedValue({ total: 1, items: [pendingItem] });
    vi.spyOn(api, "fetchAuthedBlobUrl").mockResolvedValue("blob:review-preview");
    const submitSpy = vi.spyOn(api, "submitReview").mockResolvedValue({
      ...pendingItem,
      review_status: "overridden",
    });

    render(
      <MemoryRouter initialEntries={["/reviews"]}>
        <Routes>
          <Route
            path="/reviews"
            element={
              <ProtectedRoute requireReviewer>
                <ReviewsPage />
              </ProtectedRoute>
            }
          />
        </Routes>
      </MemoryRouter>
    );

    expect(await screen.findByText("#21")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: /Review Scan/i }));

    const diagInput = screen.getByLabelText(/Expert Diagnosis Override/i);
    fireEvent.change(diagInput, { target: { value: "Tomato___Septoria_leaf_spot" } });
    fireEvent.change(screen.getByLabelText(/Agronomist Notes/i), {
      target: { value: "Distinctive pycnidia visible." },
    });

    fireEvent.click(screen.getByRole("button", { name: /Save Adjusted Diagnosis/i }));

    await waitFor(() =>
      expect(submitSpy).toHaveBeenCalledWith(21, {
        review_status: "overridden",
        agronomist_diagnosis: "Tomato___Septoria_leaf_spot",
        agronomist_notes: "Distinctive pycnidia visible.",
      })
    );

    fireEvent.click(await screen.findByRole("button", { name: /Review Scan/i }));
    fireEvent.click(screen.getByRole("button", { name: /Confirm AI Diagnosis/i }));
    await waitFor(() =>
      expect(submitSpy).toHaveBeenCalledWith(21, expect.objectContaining({ review_status: "verified" }))
    );
  });
});
