import { render, screen } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { describe, expect, it, vi } from "vitest";
import { ResultView } from "./components/ResultView";
import { AuthProvider } from "./context/AuthContext";
import { LandingPage } from "./pages/LandingPage";

describe("AgroVision AI Frontend Components", () => {
  it("renders LandingPage hero, features, and supported crops", () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValue({
      ok: true,
      json: async () => [],
    } as Response);

    render(
      <MemoryRouter>
        <AuthProvider>
          <LandingPage />
        </AuthProvider>
      </MemoryRouter>
    );

    expect(
      screen.getByText(/Detect Crop Leaf Diseases Early/i)
    ).toBeInTheDocument();
    expect(screen.getByText(/Tomato/i)).toBeInTheDocument();
    expect(screen.getByText(/Potato/i)).toBeInTheDocument();
    expect(screen.getByText(/Bell Pepper/i)).toBeInTheDocument();
  });

  it("renders ResultView with experimental severity disclaimer and recommendations", () => {
    render(
      <ResultView
        filename="leaf.jpg"
        isSupported={true}
        crop="Tomato"
        disease="Early Blight"
        isHealthy={false}
        confidencePct={94.2}
        topPredictions={[
          {
            label: "Tomato___Early_blight",
            crop: "Tomato",
            disease: "Early Blight",
            is_healthy: false,
            confidence_pct: 94.2,
          },
        ]}
        severity={{
          healthy_leaf_area_pct: 82.0,
          affected_leaf_area_pct: 18.0,
          visible_damage_pct: 18.0,
          severity_category: "Moderate",
          leaf_coverage_pct: 45.0,
          segmentation_method: "opencv_hsv_fallback",
          overlay_mask_base64: "data:image/png;base64,iVBORw0KGgo=",
          is_experimental: true,
          disclaimer:
            "Experimental visual estimate only: not a laboratory diagnosis.",
        }}
        recommendations={{
          label: "Tomato___Early_blight",
          crop: "Tomato",
          disease: "Early Blight",
          is_healthy: false,
          description: "Fungal disease caused by Alternaria.",
          symptoms: ["Concentric target rings"],
          possible_causes: ["Warm humid conditions"],
          prevention_methods: ["Rotate crops"],
          cultural_controls: ["Drip irrigation"],
          ipm_recommendations: ["Scout lower leaves"],
          treatment_options: ["Consult extension specialist"],
          suitable_practices: ["Trellising"],
          sources: ["Cornell Vegetable MD"],
          disclaimer: "Consult an agronomist before applying chemicals.",
        }}
        modelVersion="mobilenet_v3_large-v1.0.0"
      />
    );

    expect(screen.getByText(/Tomato — Early Blight/i)).toBeInTheDocument();
    expect(screen.getByText(/Severity: Moderate/i)).toBeInTheDocument();
    expect(
      screen.getByText(/Experimental visual estimate only/i)
    ).toBeInTheDocument();
    expect(
      screen.getByText(/Consult an agronomist before applying chemicals/i)
    ).toBeInTheDocument();
  });

  it("renders unknown/unsupported rejection banner cleanly", () => {
    render(
      <ResultView
        filename="car.jpg"
        isSupported={false}
        rejectionReason="Image does not appear to contain sufficient crop foliage."
        confidencePct={21.5}
        topPredictions={[]}
        modelVersion="mobilenet_v3_large-v1.0.0"
      />
    );

    expect(
      screen.getByText(/Unable to Confirm a Supported Crop Disease/i)
    ).toBeInTheDocument();
    expect(
      screen.getByText(/does not appear to contain sufficient crop foliage/i)
    ).toBeInTheDocument();
  });
});
