import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { enqueueOfflineScan, listOfflineScans, removeOfflineScan } from "../offlineQueue";

function installMockIndexedDb(failOpen = false) {
  let nextId = 1;
  const records = new Map<number, Record<string, unknown>>();
  let hasStore = false;

  const mockStore = {
    add(value: Record<string, unknown>) {
      const req: { result: number; onsuccess: (() => void) | null; onerror: (() => void) | null } = {
        result: 0,
        onsuccess: null,
        onerror: null,
      };
      const id = nextId++;
      records.set(id, { ...value, id });
      req.result = id;
      queueMicrotask(() => req.onsuccess?.());
      return req;
    },
    getAll() {
      const req: { result: unknown[]; onsuccess: (() => void) | null; onerror: (() => void) | null } = {
        result: Array.from(records.values()),
        onsuccess: null,
        onerror: null,
      };
      queueMicrotask(() => req.onsuccess?.());
      return req;
    },
    delete(id: number) {
      const req: { result: undefined; onsuccess: (() => void) | null; onerror: (() => void) | null } = {
        result: undefined,
        onsuccess: null,
        onerror: null,
      };
      records.delete(id);
      queueMicrotask(() => req.onsuccess?.());
      return req;
    },
  };

  const mockDb = {
    objectStoreNames: {
      contains: () => hasStore,
    },
    createObjectStore: () => {
      hasStore = true;
      return mockStore;
    },
    transaction: () => ({
      objectStore: () => mockStore,
    }),
  };

  const fakeIdb = {
    open: vi.fn(() => {
      const req: {
        result: typeof mockDb;
        error: Error | null;
        onupgradeneeded: (() => void) | null;
        onsuccess: (() => void) | null;
        onerror: (() => void) | null;
      } = {
        result: mockDb,
        error: failOpen ? new Error("IndexedDB quota error") : null,
        onupgradeneeded: null,
        onsuccess: null,
        onerror: null,
      };
      queueMicrotask(() => {
        if (failOpen) {
          req.onerror?.();
          return;
        }
        if (!hasStore) {
          req.onupgradeneeded?.();
        }
        req.onsuccess?.();
      });
      return req;
    }),
  };

  Object.defineProperty(globalThis, "indexedDB", {
    value: fakeIdb,
    configurable: true,
    writable: true,
  });
  return fakeIdb;
}

describe("offlineQueue IndexedDB storage", () => {
  const originalIdb = globalThis.indexedDB;

  beforeEach(() => {
    installMockIndexedDb(false);
  });

  afterEach(() => {
    Object.defineProperty(globalThis, "indexedDB", {
      value: originalIdb,
      configurable: true,
      writable: true,
    });
  });

  it("enqueues offline leaf scans and lists queued entries in FIFO order", async () => {
    const f1 = new File(["leaf-1"], "tomato_1.jpg", { type: "image/jpeg" });
    const f2 = new File(["leaf-2"], "potato_2.png", { type: "image/png" });

    const id1 = await enqueueOfflineScan(f1);
    const id2 = await enqueueOfflineScan(f2);

    expect(id1).toBe(1);
    expect(id2).toBe(2);

    const queued = await listOfflineScans();
    expect(queued).toHaveLength(2);
    expect(queued[0].filename).toBe("tomato_1.jpg");
    expect(queued[1].filename).toBe("potato_2.png");
    expect(queued[1].mimeType).toBe("image/png");
  });

  it("removes synced entries by id without disturbing remaining queued scans", async () => {
    const id1 = await enqueueOfflineScan(new File(["a"], "first.jpg", { type: "image/jpeg" }));
    await enqueueOfflineScan(new File(["b"], "second.jpg", { type: "image/jpeg" }));

    await removeOfflineScan(id1);
    const remaining = await listOfflineScans();
    expect(remaining).toHaveLength(1);
    expect(remaining[0].filename).toBe("second.jpg");
  });

  it("returns empty array cleanly when indexedDB is unavailable", async () => {
    Object.defineProperty(globalThis, "indexedDB", {
      value: undefined,
      configurable: true,
      writable: true,
    });
    const list = await listOfflineScans();
    expect(list).toEqual([]);
  });

  it("rejects enqueue promise cleanly if IndexedDB fails to open", async () => {
    installMockIndexedDb(true);
    await expect(
      enqueueOfflineScan(new File(["fail"], "fail.jpg", { type: "image/jpeg" }))
    ).rejects.toThrow("IndexedDB quota error");
  });
});
