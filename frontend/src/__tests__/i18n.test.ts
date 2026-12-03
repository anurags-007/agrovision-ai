import { describe, expect, it } from "vitest";
import i18n from "../i18n";

function flattenKeys(obj: Record<string, unknown>, prefix = ""): Record<string, string> {
  const out: Record<string, string> = {};
  for (const [k, v] of Object.entries(obj)) {
    const fullKey = prefix ? `${prefix}.${k}` : k;
    if (v && typeof v === "object" && !Array.isArray(v)) {
      Object.assign(out, flattenKeys(v as Record<string, unknown>, fullKey));
    } else {
      out[fullKey] = String(v ?? "");
    }
  }
  return out;
}

describe("EN / HI / MR i18n dictionary completeness", () => {
  const enFlat = flattenKeys(i18n.getResourceBundle("en", "translation") as Record<string, unknown>);
  const hiFlat = flattenKeys(i18n.getResourceBundle("hi", "translation") as Record<string, unknown>);
  const mrFlat = flattenKeys(i18n.getResourceBundle("mr", "translation") as Record<string, unknown>);
  const enKeys = Object.keys(enFlat).sort();

  it("maintains 100% key parity across en, hi, and mr locales", () => {
    expect(Object.keys(hiFlat).sort()).toEqual(enKeys);
    expect(Object.keys(mrFlat).sort()).toEqual(enKeys);
    expect(enKeys.length).toBeGreaterThanOrEqual(80);
  });

  it("has non-empty translations for every key across all three languages", () => {
    for (const key of enKeys) {
      expect(enFlat[key].trim().length, `empty en key: ${key}`).toBeGreaterThan(0);
      expect(hiFlat[key].trim().length, `empty hi key: ${key}`).toBeGreaterThan(0);
      expect(mrFlat[key].trim().length, `empty mr key: ${key}`).toBeGreaterThan(0);
    }
  });

  it("includes critical namespaces including forgot, admin, dashboard, detect, history, and reviews", () => {
    for (const ns of ["forgot.", "admin.", "dashboard.", "detect.", "history.", "reviews.", "result.", "crops."]) {
      expect(enKeys.some((k) => k.startsWith(ns)), `missing namespace ${ns}`).toBe(true);
    }
  });
});
