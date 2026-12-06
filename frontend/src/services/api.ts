import i18n from "../i18n";
import type {
  AdminOverview,
  AnalyticsResponse,
  CropSummary,
  HealthStatus,
  HistoryItem,
  HistoryListResponse,
  PredictionResult,
  Recommendation,
  TokenResponse,
  User,
} from "../types/api";

const API_BASE = (import.meta.env.VITE_API_BASE_URL as string | undefined) || "/api";
const SESSION_HINT_KEY = "agrovision_has_session";
const CSRF_COOKIE_NAME = "agrovision_csrf";
const REQUEST_TIMEOUT_MS = 20000;
let _inMemoryAccessToken: string | null = null;
let _refreshInFlight: Promise<TokenResponse | null> | null = null;

function readCookie(name: string): string | null {
  if (typeof document === "undefined") return null;
  const match = document.cookie.match(new RegExp(`(?:^|; )${name}=([^;]*)`));
  return match ? decodeURIComponent(match[1]) : null;
}

function csrfHeaders(): Record<string, string> {
  const token = readCookie(CSRF_COOKIE_NAME);
  return token ? { "X-CSRF-Token": token } : {};
}

async function fetchWithTimeout(input: string, init: RequestInit): Promise<Response> {
  const controller = new AbortController();
  const timeoutId = globalThis.setTimeout(() => controller.abort(), REQUEST_TIMEOUT_MS);
  try {
    return await fetch(input, { ...init, signal: init.signal || controller.signal });
  } catch (err) {
    if (err instanceof DOMException && err.name === "AbortError") {
      throw new Error("Request timed out on slow connection. Please retry or save scan offline.", {
        cause: err,
      });
    }
    throw err;
  } finally {
    globalThis.clearTimeout(timeoutId);
  }
}

// Ensure legacy localStorage JWTs are purged on load
if (typeof window !== "undefined") {
  localStorage.removeItem("agrovision_jwt");
}

export function getStoredToken(): string | null {
  return _inMemoryAccessToken;
}

export function setStoredToken(token: string | null): void {
  _inMemoryAccessToken = token;
  if (typeof window !== "undefined") {
    if (token) {
      localStorage.setItem(SESSION_HINT_KEY, "1");
    } else {
      localStorage.removeItem(SESSION_HINT_KEY);
    }
  }
}

export function hasSessionHint(): boolean {
  if (typeof window === "undefined") return false;
  return localStorage.getItem(SESSION_HINT_KEY) === "1";
}

export async function tryRefreshAccessToken(): Promise<TokenResponse | null> {
  if (_refreshInFlight) {
    return _refreshInFlight;
  }
  _refreshInFlight = (async () => {
    try {
      const res = await fetchWithTimeout(`${API_BASE}/auth/refresh`, {
        method: "POST",
        credentials: "include",
        headers: csrfHeaders(),
      });
      if (!res.ok) {
        setStoredToken(null);
        return null;
      }
      const data = (await res.json()) as TokenResponse;
      setStoredToken(data.access_token);
      return data;
    } catch {
      return null;
    } finally {
      _refreshInFlight = null;
    }
  })();
  return _refreshInFlight;
}

async function rawFetch(path: string, options: RequestInit = {}, allowRefresh = true): Promise<Response> {
  const token = getStoredToken();
  const headers = new Headers(options.headers || {});
  if (!headers.has("Accept-Language") && i18n.language) {
    headers.set("Accept-Language", i18n.language);
  }
  if (token) {
    headers.set("Authorization", `Bearer ${token}`);
  }
  if (!(options.body instanceof FormData) && !headers.has("Content-Type")) {
    headers.set("Content-Type", "application/json");
  }
  if (path === "/auth/logout" && !headers.has("X-CSRF-Token")) {
    const csrf = readCookie(CSRF_COOKIE_NAME);
    if (csrf) headers.set("X-CSRF-Token", csrf);
  }

  const res = await fetchWithTimeout(`${API_BASE}${path}`, {
    ...options,
    headers,
    credentials: "include",
  });

  if (res.status === 401 && allowRefresh && !path.startsWith("/auth/")) {
    const refreshed = await tryRefreshAccessToken();
    if (refreshed?.access_token) {
      return rawFetch(path, options, false);
    }
  }
  return res;
}

async function request<T>(path: string, options: RequestInit = {}): Promise<T> {
  const res = await rawFetch(path, options, true);
  if (!res.ok) {
    let message = `Request failed (${res.status})`;
    try {
      const err = await res.json();
      if (err?.detail) {
        message = typeof err.detail === "string" ? err.detail : JSON.stringify(err.detail);
      }
    } catch {
      // ignore non-json error bodies
    }
    throw new Error(message);
  }
  return res.json() as Promise<T>;
}

export const api = {
  register(payload: { email: string; full_name: string; password: string }): Promise<TokenResponse> {
    return request<TokenResponse>("/auth/register", {
      method: "POST",
      body: JSON.stringify(payload),
    });
  },
  login(payload: { email: string; password: string }): Promise<TokenResponse> {
    return request<TokenResponse>("/auth/login", {
      method: "POST",
      body: JSON.stringify(payload),
    });
  },
  logout(): Promise<{ message: string }> {
    return request<{ message: string }>("/auth/logout", { method: "POST" });
  },
  verifyEmail(token: string): Promise<{ message: string }> {
    return request<{ message: string }>("/auth/verify-email", {
      method: "POST",
      body: JSON.stringify({ token }),
    });
  },
  resendVerification(): Promise<{ message: string }> {
    return request<{ message: string }>("/auth/resend-verification", { method: "POST" });
  },
  forgotPassword(email: string): Promise<{ message: string }> {
    return request<{ message: string }>("/auth/forgot-password", {
      method: "POST",
      body: JSON.stringify({ email }),
    });
  },
  resetPassword(token: string, new_password: string): Promise<{ message: string }> {
    return request<{ message: string }>("/auth/reset-password", {
      method: "POST",
      body: JSON.stringify({ token, new_password }),
    });
  },
  me(): Promise<User> {
    return request<User>("/auth/me");
  },
  getCrops(activeOnly = false): Promise<CropSummary[]> {
    return request<CropSummary[]>(activeOnly ? "/crops?active_only=true" : "/crops");
  },
  getDiseases(activeOnly = false): Promise<Recommendation[]> {
    return request<Recommendation[]>(activeOnly ? "/diseases?active_only=true" : "/diseases");
  },
  predict(file: File): Promise<PredictionResult> {
    const form = new FormData();
    form.append("file", file);
    return request<PredictionResult>("/predict", {
      method: "POST",
      body: form,
    });
  },
  getAnalytics(): Promise<AnalyticsResponse> {
    return request<AnalyticsResponse>("/analytics");
  },
  getHistory(params: {
    q?: string;
    crop?: string;
    health?: string;
    status?: string;
  }): Promise<HistoryListResponse> {
    const sp = new URLSearchParams();
    if (params.q) sp.set("q", params.q);
    if (params.crop) sp.set("crop", params.crop);
    if (params.health) sp.set("health", params.health);
    if (params.status) sp.set("status", params.status);
    const qs = sp.toString();
    return request<HistoryListResponse>(`/history${qs ? `?${qs}` : ""}`);
  },
  getHistoryDetail(id: number): Promise<HistoryItem> {
    return request<HistoryItem>(`/history/${id}`);
  },
  deleteHistory(id: number): Promise<{ message: string }> {
    return request<{ message: string }>(`/history/${id}`, { method: "DELETE" });
  },
  bulkDeleteHistory(ids: number[]): Promise<{ message: string }> {
    return request<{ message: string }>("/history/bulk", {
      method: "DELETE",
      body: JSON.stringify({ ids }),
    });
  },
  async fetchAuthedBlobUrl(path: string): Promise<string | null> {
    const res = await rawFetch(path, { method: "GET" }, true);
    if (!res.ok) return null;
    const blob = await res.blob();
    return URL.createObjectURL(blob);
  },
  async downloadAuthedFile(path: string, fallbackName: string): Promise<void> {
    const res = await rawFetch(path, { method: "GET" }, true);
    if (!res.ok) throw new Error(`Download failed (${res.status})`);
    const blob = await res.blob();
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = fallbackName;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  },
  getHealth(): Promise<HealthStatus> {
    return request<HealthStatus>("/health");
  },
  getAdminOverview(): Promise<AdminOverview> {
    return request<AdminOverview>("/admin/overview");
  },
  getAdminUsers(): Promise<User[]> {
    return request<User[]>("/admin/users");
  },
  updateAdminUser(
    id: number,
    payload: { role?: "farmer" | "agronomist" | "admin"; is_active?: boolean }
  ): Promise<User> {
    return request<User>(`/admin/users/${id}`, {
      method: "PATCH",
      body: JSON.stringify(payload),
    });
  },
  getReviewQueue(params: {
    review_status?: string;
    max_confidence?: number;
    severity?: string;
    page?: number;
    page_size?: number;
  } = {}): Promise<HistoryListResponse> {
    const sp = new URLSearchParams();
    if (params.review_status) sp.set("review_status", params.review_status);
    if (params.max_confidence !== undefined) sp.set("max_confidence", String(params.max_confidence));
    if (params.severity) sp.set("severity", params.severity);
    if (params.page) sp.set("page", String(params.page));
    if (params.page_size) sp.set("page_size", String(params.page_size));
    const qs = sp.toString();
    return request<HistoryListResponse>(`/reviews/queue${qs ? `?${qs}` : ""}`);
  },
  submitReview(
    predictionId: number,
    payload: {
      review_status: "verified" | "overridden";
      agronomist_diagnosis?: string;
      agronomist_notes?: string;
    }
  ): Promise<HistoryItem> {
    return request<HistoryItem>(`/reviews/${predictionId}`, {
      method: "POST",
      body: JSON.stringify(payload),
    });
  },
};
