import { useCallback, useEffect, useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import { Link } from "react-router-dom";
import { Camera, CloudOff, Loader2, RefreshCw, Sparkles, Upload, VideoOff } from "lucide-react";
import { ResultView } from "../components/ResultView";
import { api } from "../services/api";
import type { CropSummary, PredictionResult } from "../types/api";
import {
  enqueueOfflineScan,
  listOfflineScans,
  removeOfflineScan,
} from "../utils/offlineQueue";
import { compressLeafImage } from "../utils/imageCompress";

export function DetectPage() {
  const { t, i18n } = useTranslation();
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [analyzing, setAnalyzing] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [result, setResult] = useState<PredictionResult | null>(null);
  const [pendingCount, setPendingCount] = useState(0);
  const [crops, setCrops] = useState<CropSummary[]>([]);

  const [cameraOpen, setCameraOpen] = useState(false);
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);

  const refreshQueueCount = useCallback(async () => {
    try {
      const items = await listOfflineScans();
      setPendingCount(items.length);
    } catch {
      setPendingCount(0);
    }
  }, []);

  const syncQueue = useCallback(async () => {
    if (!navigator.onLine) return;
    try {
      const items = await listOfflineScans();
      if (items.length === 0) return;
      let latestResult: PredictionResult | null = null;
      for (const item of items) {
        const f = new File([item.blob], item.filename, { type: item.mimeType });
        latestResult = await api.predict(f);
        if (item.id !== undefined) await removeOfflineScan(item.id);
      }
      await refreshQueueCount();
      if (latestResult) {
        setResult(latestResult);
        setNotice(`Synced ${items.length} offline queued scan(s).`);
      }
    } catch (err) {
      const msg = err instanceof Error ? err.message : "";
      if (msg.includes("401") || msg.toLowerCase().includes("validate") || msg.toLowerCase().includes("credentials")) {
        setError(t("detect.reloginRequired"));
      }
    }
  }, [refreshQueueCount, t]);

  const stopCamera = useCallback(() => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((tr) => tr.stop());
      streamRef.current = null;
    }
    setCameraOpen(false);
  }, []);

  useEffect(() => {
    let active = true;
    api
      .getCrops()
      .then((list) => {
        if (active) setCrops(list);
      })
      .catch(() => {});
    return () => {
      active = false;
    };
  }, [i18n.language]);

  useEffect(() => {
    let active = true;
    listOfflineScans()
      .then((items) => {
        if (active) setPendingCount(items.length);
      })
      .catch(() => {
        if (active) setPendingCount(0);
      });
    const onOnline = () => {
      void syncQueue();
    };
    window.addEventListener("online", onOnline);
    return () => {
      active = false;
      window.removeEventListener("online", onOnline);
      stopCamera();
    };
  }, [syncQueue, stopCamera]);

  useEffect(() => {
    return () => {
      if (previewUrl) URL.revokeObjectURL(previewUrl);
    };
  }, [previewUrl]);

  const handleFileSelected = (file: File | undefined) => {
    if (!file) return;
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setSelectedFile(file);
    setPreviewUrl(URL.createObjectURL(file));
    setResult(null);
    setError(null);
    setNotice(null);
  };

  const startCamera = async () => {
    setError(null);
    if (!navigator.mediaDevices?.getUserMedia) {
      setError("Live camera capture is unavailable in this browser. Please upload a file instead.");
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: "environment" },
      });
      streamRef.current = stream;
      setCameraOpen(true);
      requestAnimationFrame(() => {
        if (videoRef.current) {
          videoRef.current.srcObject = stream;
        }
      });
    } catch {
      setError("Could not access camera permissions. You can still upload an image file.");
    }
  };

  const captureFromCamera = () => {
    const video = videoRef.current;
    if (!video) return;
    const canvas = document.createElement("canvas");
    canvas.width = video.videoWidth || 640;
    canvas.height = video.videoHeight || 480;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
    canvas.toBlob(
      (blob) => {
        if (blob) {
          const capturedFile = new File([blob], `camera-leaf-${Date.now()}.jpg`, {
            type: "image/jpeg",
          });
          handleFileSelected(capturedFile);
          stopCamera();
        }
      },
      "image/jpeg",
      0.85
    );
  };

  const handleAnalyze = async () => {
    if (!selectedFile) return;
    setError(null);
    setNotice(null);

    const uploadFile = await compressLeafImage(selectedFile, 1024, 0.85);

    if (!navigator.onLine) {
      try {
        await enqueueOfflineScan(uploadFile);
        await refreshQueueCount();
        setNotice(t("detect.offlineQueued"));
      } catch (err) {
        setError(
          err instanceof Error
            ? err.message
            : "Offline storage quota exceeded. Please sync or free space."
        );
      }
      return;
    }

    setAnalyzing(true);
    try {
      const prediction = await api.predict(uploadFile);
      setResult(prediction);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to analyze leaf image.");
    } finally {
      setAnalyzing(false);
    }
  };

  return (
    <div className="mx-auto max-w-5xl space-y-8 px-4 py-8 sm:px-6 lg:px-8">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-2xl font-bold text-slate-900">{t("detect.title")}</h1>
          <p className="mt-1 text-sm text-slate-600">{t("detect.subtitle")}</p>
        </div>
        {pendingCount > 0 && (
          <button
            type="button"
            onClick={syncQueue}
            className="inline-flex items-center gap-2 rounded-xl border border-amber-300 bg-amber-50 px-3.5 py-2 text-xs font-semibold text-amber-900"
          >
            <RefreshCw className="h-3.5 w-3.5" />
            {t("detect.syncPending")}: {pendingCount} · {t("detect.syncNow")}
          </button>
        )}
      </div>

      {crops.length > 0 && (
        <div className="flex flex-wrap items-center gap-2 rounded-2xl border border-slate-200 bg-white px-4 py-3 text-xs">
          <span className="font-semibold text-slate-700">Supported Crops:</span>
          {crops.map((c) => {
            const active = c.is_supported !== false;
            return (
              <span
                key={c.crop}
                className={`inline-flex items-center gap-1.5 rounded-full px-2.5 py-1 font-medium ${
                  active
                    ? "bg-emerald-50 text-emerald-800 border border-emerald-200"
                    : "bg-amber-50 text-amber-800 border border-amber-200"
                }`}
              >
                {c.crop}
                {!active && (
                  <span className="rounded bg-amber-200/70 px-1 text-[10px] font-semibold">
                    {t("crops.comingSoon")}
                  </span>
                )}
              </span>
            );
          })}
        </div>
      )}

      <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
        <div className="grid grid-cols-1 gap-6 md:grid-cols-2">
          <div className="space-y-4">
            <label
              htmlFor="leaf-upload"
              className="flex cursor-pointer flex-col items-center justify-center rounded-2xl border-2 border-dashed border-slate-300 bg-slate-50 px-6 py-10 text-center transition hover:border-brand-500 hover:bg-brand-50/40"
            >
              <Upload className="h-9 w-9 text-brand-600" />
              <span className="mt-3 text-sm font-semibold text-slate-800">
                {t("detect.uploadPrompt")}
              </span>
              <span className="mt-1 text-xs text-slate-500">
                JPG, PNG, WEBP or BMP · Max 10 MB
              </span>
              <input
                id="leaf-upload"
                type="file"
                accept="image/jpeg,image/png,image/webp,image/bmp"
                capture="environment"
                className="hidden"
                onChange={(e) => handleFileSelected(e.target.files?.[0])}
              />
            </label>

            <div className="flex flex-wrap gap-3">
              {!cameraOpen ? (
                <button
                  type="button"
                  onClick={startCamera}
                  className="inline-flex flex-1 items-center justify-center gap-2 rounded-xl border border-slate-300 bg-white px-4 py-2.5 text-sm font-semibold text-slate-700 hover:bg-slate-50"
                >
                  <Camera className="h-4 w-4" /> {t("detect.useCamera")}
                </button>
              ) : (
                <button
                  type="button"
                  onClick={stopCamera}
                  className="inline-flex flex-1 items-center justify-center gap-2 rounded-xl border border-rose-300 bg-rose-50 px-4 py-2.5 text-sm font-semibold text-rose-700"
                >
                  <VideoOff className="h-4 w-4" /> {t("detect.closeCamera")}
                </button>
              )}

              <button
                type="button"
                disabled={!selectedFile || analyzing}
                onClick={handleAnalyze}
                className="inline-flex flex-1 items-center justify-center gap-2 rounded-xl bg-brand-600 px-5 py-2.5 text-sm font-semibold text-white shadow-sm transition hover:bg-brand-700 disabled:cursor-not-allowed disabled:opacity-50"
              >
                {analyzing ? (
                  <>
                    <Loader2 className="h-4 w-4 animate-spin" /> {t("detect.analyzing")}
                  </>
                ) : (
                  <>
                    <Sparkles className="h-4 w-4" /> {t("detect.analyze")}
                  </>
                )}
              </button>
            </div>

            {notice && (
              <div className="flex items-center gap-2 rounded-xl border border-amber-200 bg-amber-50 px-4 py-3 text-sm text-amber-900">
                <CloudOff className="h-4 w-4 shrink-0" />
                <span>{notice}</span>
              </div>
            )}
            {error && (
              <div className="rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-800">
                {error}
              </div>
            )}
          </div>

          <div className="flex min-h-[260px] flex-col items-center justify-center overflow-hidden rounded-2xl border border-slate-200 bg-slate-100 p-3">
            {cameraOpen ? (
              <div className="w-full space-y-3">
                <video
                  ref={videoRef}
                  autoPlay
                  playsInline
                  muted
                  className="h-56 w-full rounded-xl bg-black object-cover"
                />
                <button
                  type="button"
                  onClick={captureFromCamera}
                  className="w-full rounded-xl bg-brand-600 py-2 text-sm font-semibold text-white hover:bg-brand-700"
                >
                  Capture Photo
                </button>
              </div>
            ) : previewUrl ? (
              <img
                src={previewUrl}
                alt="Selected leaf preview"
                className="max-h-72 w-full rounded-xl object-contain"
              />
            ) : (
              <p className="text-sm text-slate-500">Leaf image preview will appear here</p>
            )}
          </div>
        </div>
      </div>

      {result && (
        <div className="space-y-4">
          <div className="flex items-center justify-between">
            <h2 className="text-lg font-bold text-slate-900">Diagnostic Report</h2>
            <Link
              to={`/results/${result.scan_id}`}
              className="text-sm font-semibold text-brand-700 hover:underline"
            >
              Open Permalink Report #{result.scan_id}
            </Link>
          </div>
          <ResultView
            scanId={result.scan_id}
            filename={result.filename}
            imageUrl={previewUrl}
            isSupported={result.is_supported}
            rejectionReason={result.rejection_reason}
            crop={result.crop}
            disease={result.disease}
            isHealthy={result.is_healthy}
            confidencePct={result.confidence_pct}
            topPredictions={result.top_predictions}
            coInfections={result.co_infections || []}
            severity={result.severity}
            saliencyMapUrl={result.saliency_map_base64}
            recommendations={result.recommendations}
            modelVersion={result.model_version}
            createdAt={result.created_at}
          />
        </div>
      )}
    </div>
  );
}
