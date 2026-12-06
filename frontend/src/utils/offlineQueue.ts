/** IndexedDB offline scan queue so farmers can capture leaf photos without connectivity. */

const DB_NAME = "agrovision_offline";
const STORE_NAME = "pending_scans";
const DB_VERSION = 1;

export interface QueuedScan {
  id?: number;
  filename: string;
  mimeType: string;
  blob: Blob;
  createdAt: string;
}

function openDb(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    const req = indexedDB.open(DB_NAME, DB_VERSION);
    req.onupgradeneeded = () => {
      const db = req.result;
      if (!db.objectStoreNames.contains(STORE_NAME)) {
        db.createObjectStore(STORE_NAME, { keyPath: "id", autoIncrement: true });
      }
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}

export async function enqueueOfflineScan(file: File): Promise<number> {
  if (typeof indexedDB === "undefined") {
    throw new Error("Offline queue storage is unavailable in this browser.");
  }
  const db = await openDb();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(STORE_NAME, "readwrite");
    const store = tx.objectStore(STORE_NAME);
    const req = store.add({
      filename: file.name,
      mimeType: file.type || "image/jpeg",
      blob: file,
      createdAt: new Date().toISOString(),
    });
    const toFriendlyError = (err: unknown) => {
      if (err instanceof DOMException && err.name === "QuotaExceededError") {
        return new Error(
          "Offline storage is full (QuotaExceededError). Sync queued scans or clear browser data to continue."
        );
      }
      return err instanceof Error ? err : new Error("Failed to queue scan offline.");
    };
    req.onsuccess = () => resolve(Number(req.result));
    req.onerror = () => reject(toFriendlyError(req.error));
    tx.onabort = () => reject(toFriendlyError(tx.error));
  });
}

export async function listOfflineScans(): Promise<QueuedScan[]> {
  if (typeof indexedDB === "undefined") return [];
  const db = await openDb();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(STORE_NAME, "readonly");
    const req = tx.objectStore(STORE_NAME).getAll();
    req.onsuccess = () => resolve(req.result as QueuedScan[]);
    req.onerror = () => reject(req.error);
  });
}

export async function removeOfflineScan(id: number): Promise<void> {
  const db = await openDb();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(STORE_NAME, "readwrite");
    const req = tx.objectStore(STORE_NAME).delete(id);
    req.onsuccess = () => resolve();
    req.onerror = () => reject(req.error);
  });
}
