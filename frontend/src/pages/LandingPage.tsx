import { useEffect, useState } from "react";
import { useTranslation } from "react-i18next";
import { Link } from "react-router-dom";
import {
  ArrowRight,
  Camera,
  CheckCircle2,
  Leaf,
  Microscope,
  ShieldCheck,
  Sprout,
} from "lucide-react";
import { api } from "../services/api";
import type { CropSummary } from "../types/api";
import { useAuth } from "../context/AuthContext";

const FALLBACK_CROPS: CropSummary[] = [
  {
    crop: "Tomato",
    disease_count: 6,
    diseases: [
      "Bacterial Spot",
      "Early Blight",
      "Late Blight",
      "Leaf Mold",
      "Septoria Leaf Spot",
      "Healthy",
    ],
  },
  {
    crop: "Potato",
    disease_count: 3,
    diseases: ["Early Blight", "Late Blight", "Healthy"],
  },
  {
    crop: "Bell Pepper",
    disease_count: 2,
    diseases: ["Bacterial Spot", "Healthy"],
  },
];

export function LandingPage() {
  const { user } = useAuth();
  const { t, i18n } = useTranslation();
  const [crops, setCrops] = useState<CropSummary[]>(FALLBACK_CROPS);

  useEffect(() => {
    let active = true;
    api
      .getCrops()
      .then((data) => {
        if (active && data.length > 0) setCrops(data);
      })
      .catch(() => {
        // Keep fallback summary if backend is unreachable
      });
    return () => {
      active = false;
    };
  }, [i18n.language]);

  return (
    <div className="bg-slate-50">
      {/* Hero Section */}
      <section className="relative overflow-hidden bg-gradient-to-br from-brand-900 via-brand-800 to-emerald-900 py-20 text-white">
        <div className="mx-auto max-w-7xl px-4 sm:px-6 lg:px-8">
          <div className="max-w-3xl">
            <div className="inline-flex items-center gap-2 rounded-full bg-white/10 px-3.5 py-1 text-xs font-semibold text-brand-100 backdrop-blur">
              <Leaf className="h-3.5 w-3.5" /> {t("hero.badge")}
            </div>
            <h1 className="mt-5 text-4xl font-extrabold tracking-tight sm:text-5xl">
              {t("hero.title")}
            </h1>
            <p className="mt-4 text-lg leading-relaxed text-emerald-100">
              {t("hero.subtitle")}
            </p>
            <div className="mt-8 flex flex-wrap gap-4">
              <Link
                to={user ? "/detect" : "/register"}
                className="inline-flex items-center gap-2 rounded-xl bg-brand-400 px-6 py-3 text-sm font-bold text-slate-950 shadow-lg transition hover:bg-brand-300"
              >
                {user ? t("hero.ctaScan") : t("hero.ctaPrimary")}
                <ArrowRight className="h-4 w-4" />
              </Link>
              <Link
                to={user ? "/dashboard" : "/login"}
                className="inline-flex items-center gap-2 rounded-xl border border-white/25 bg-white/10 px-6 py-3 text-sm font-semibold text-white transition hover:bg-white/20"
              >
                {user ? t("hero.ctaSecondary") : t("nav.signIn")}
              </Link>
            </div>
          </div>
        </div>
      </section>

      {/* Key Features */}
      <section className="mx-auto max-w-7xl px-4 py-16 sm:px-6 lg:px-8">
        <div className="text-center">
          <h2 className="text-2xl font-bold text-slate-900 sm:text-3xl">
            Built for Practical Field Reliability
          </h2>
          <p className="mt-2 text-sm text-slate-600">
            Designed with confidence calibration, out-of-distribution rejection, and verified
            agricultural guidance.
          </p>
        </div>

        <div className="mt-10 grid grid-cols-1 gap-6 md:grid-cols-3">
          <FeatureCard
            icon={<Camera className="h-6 w-6 text-brand-600" />}
            title="Upload or Live Camera Capture"
            desc="Snap a leaf photo directly from your phone or desktop camera, or upload an image for instant visual quality checks and analysis."
          />
          <FeatureCard
            icon={<Microscope className="h-6 w-6 text-brand-600" />}
            title="Calibrated AI + Severity Estimate"
            desc="ConvNeXt / EfficientNetV2 ONNX transfer learning with temperature scaling returns top-3 predictions, multi-stage OOD rejection, and learned U-Net lesion severity segmentation."
          />
          <FeatureCard
            icon={<ShieldCheck className="h-6 w-6 text-brand-600" />}
            title="Verified IPM Recommendations"
            desc="Every diagnosis pairs symptoms, cultural controls, and IPM practices sourced from university extension & ICAR guides — never invented chemical dosages."
          />
        </div>
      </section>

      {/* How It Works */}
      <section className="border-y border-slate-200 bg-white py-16">
        <div className="mx-auto max-w-7xl px-4 sm:px-6 lg:px-8">
          <h2 className="text-center text-2xl font-bold text-slate-900 sm:text-3xl">
            How AgroVision AI Works
          </h2>
          <div className="mt-10 grid grid-cols-1 gap-6 sm:grid-cols-2 lg:grid-cols-4">
            {[
              { step: "1", title: "Capture Leaf", body: "Take a clear close-up photo of a single leaf in natural lighting." },
              { step: "2", title: "Quality & OOD Gate", body: "Checks sharpness, exposure, and rejects unsupported or non-leaf images." },
              { step: "3", title: "AI & Severity Scan", body: "Predicts crop & disease with calibrated confidence plus visible lesion %." },
              { step: "4", title: "IPM Action Plan", body: "Displays prevention, cultural practices, and history tracking." },
            ].map((item) => (
              <div key={item.step} className="rounded-2xl border border-slate-200 bg-slate-50 p-5">
                <span className="inline-flex h-8 w-8 items-center justify-center rounded-lg bg-brand-600 text-sm font-bold text-white">
                  {item.step}
                </span>
                <h3 className="mt-3 font-bold text-slate-900">{item.title}</h3>
                <p className="mt-1 text-sm text-slate-600">{item.body}</p>
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* Supported Crops */}
      <section className="mx-auto max-w-7xl px-4 py-16 sm:px-6 lg:px-8">
        <div className="flex flex-col items-start justify-between gap-2 sm:flex-row sm:items-end">
          <div>
            <h2 className="text-2xl font-bold text-slate-900">Supported Crops & Conditions</h2>
            <p className="mt-1 text-sm text-slate-600">
              Extensible multi-crop taxonomy trained on PlantVillage, field-sourced PlantDoc, and agricultural extension datasets across 10 major crops.
            </p>
          </div>
        </div>

        <div className="mt-8 grid grid-cols-1 gap-6 md:grid-cols-3">
          {crops.map((c) => {
            const isSupported = c.is_supported !== false;
            return (
              <div
                key={c.crop}
                className={`rounded-2xl border p-6 shadow-sm ${
                  isSupported
                    ? "border-slate-200 bg-white"
                    : "border-amber-200/80 bg-amber-50/30"
                }`}
              >
                <div className="flex items-center justify-between gap-2">
                  <div className="flex items-center gap-2.5">
                    <Sprout className={`h-5 w-5 ${isSupported ? "text-brand-600" : "text-amber-600"}`} />
                    <h3 className="text-lg font-bold text-slate-900">{c.crop}</h3>
                  </div>
                  <div className="flex items-center gap-1.5">
                    {!isSupported && (
                      <span className="rounded-full bg-amber-100 px-2.5 py-0.5 text-[11px] font-semibold text-amber-800">
                        {t("crops.comingSoon")}
                      </span>
                    )}
                    <span
                      className={`rounded-full px-2.5 py-0.5 text-xs font-semibold ${
                        isSupported
                          ? "bg-brand-50 text-brand-700"
                          : "bg-slate-100 text-slate-600"
                      }`}
                    >
                      {c.disease_count} classes
                    </span>
                  </div>
                </div>
                <ul className="mt-4 space-y-2">
                  {c.diseases.map((d) => (
                    <li key={d} className="flex items-center gap-2 text-sm text-slate-600">
                      <CheckCircle2
                        className={`h-4 w-4 shrink-0 ${
                          isSupported ? "text-brand-500" : "text-amber-500"
                        }`}
                      />
                      <span>{d}</span>
                    </li>
                  ))}
                </ul>
              </div>
            );
          })}
        </div>
      </section>
    </div>
  );
}

function FeatureCard({
  icon,
  title,
  desc,
}: {
  icon: React.ReactNode;
  title: string;
  desc: string;
}) {
  return (
    <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
      <div className="flex h-12 w-12 items-center justify-center rounded-xl bg-brand-50">
        {icon}
      </div>
      <h3 className="mt-4 text-lg font-bold text-slate-900">{title}</h3>
      <p className="mt-2 text-sm leading-relaxed text-slate-600">{desc}</p>
    </div>
  );
}
