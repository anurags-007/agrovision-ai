import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { api, getStoredToken, hasSessionHint, setStoredToken } from "../api";

describe("api client auth, refresh rotation, and session clearing", () => {
  beforeEach(() => {
    setStoredToken(null);
    localStorage.clear();
    vi.restoreAllMocks();
  });

  afterEach(() => {
    setStoredToken(null);
    vi.restoreAllMocks();
  });

  it("attaches in-memory Bearer token and Accept-Language header", async () => {
    setStoredToken("access-tok-123");
    const fetchMock = vi.spyOn(globalThis, "fetch").mockResolvedValue({
      ok: true,
      status: 200,
      json: async () => ({ id: 1, email: "farmer@example.com", full_name: "Farmer", role: "farmer", is_active: true, created_at: "2026-01-01T00:00:00Z" }),
    } as Response);

    const me = await api.me();
    expect(me.email).toBe("farmer@example.com");
    expect(fetchMock).toHaveBeenCalledTimes(1);
    const [, init] = fetchMock.mock.calls[0];
    const headers = init?.headers as Headers;
    expect(headers.get("Authorization")).toBe("Bearer access-tok-123");
    expect(headers.get("Accept-Language")).toBeTruthy();
  });

  it("silently refreshes expired token on 401 and retries original request", async () => {
    setStoredToken("stale-access");
    const fetchMock = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValueOnce({
        ok: false,
        status: 401,
        json: async () => ({ detail: "Expired" }),
      } as Response)
      .mockResolvedValueOnce({
        ok: true,
        status: 200,
        json: async () => ({
          access_token: "fresh-access-456",
          token_type: "bearer",
          user: { id: 1, email: "farmer@example.com", full_name: "Farmer", role: "farmer", is_active: true, created_at: "2026-01-01T00:00:00Z" },
        }),
      } as Response)
      .mockResolvedValueOnce({
        ok: true,
        status: 200,
        json: async () => ({
          total_scans: 4,
          supported_scans: 4,
          rejected_scans: 0,
          healthy_count: 2,
          diseased_count: 2,
          average_confidence_pct: 91.5,
          by_crop: [],
          by_disease: [],
          by_severity: [],
          recent_scans: [],
        }),
      } as Response);

    const analytics = await api.getAnalytics();
    expect(analytics.total_scans).toBe(4);
    expect(getStoredToken()).toBe("fresh-access-456");
    expect(fetchMock).toHaveBeenCalledTimes(3);
    expect(fetchMock.mock.calls[1][0]).toContain("/auth/refresh");
    const retryHeaders = fetchMock.mock.calls[2][1]?.headers as Headers;
    expect(retryHeaders.get("Authorization")).toBe("Bearer fresh-access-456");
  });

  it("clears stored token and session hint when refresh fails", async () => {
    setStoredToken("expired-tok");
    expect(hasSessionHint()).toBe(true);

    vi.spyOn(globalThis, "fetch")
      .mockResolvedValueOnce({
        ok: false,
        status: 401,
        json: async () => ({ detail: "Invalid token" }),
      } as Response)
      .mockResolvedValueOnce({
        ok: false,
        status: 401,
        json: async () => ({ detail: "Refresh revoked" }),
      } as Response);

    await expect(api.getHistory({})).rejects.toThrow("Invalid token");
    expect(getStoredToken()).toBeNull();
    expect(hasSessionHint()).toBe(false);
  });

  it("propagates server detail error messages for failed mutations", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValue({
      ok: false,
      status: 400,
      json: async () => ({ detail: "Cannot deactivate yourself." }),
    } as Response);

    await expect(api.updateAdminUser(1, { is_active: false })).rejects.toThrow(
      "Cannot deactivate yourself."
    );
  });
});
