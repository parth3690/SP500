"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { evidenceRequest } from "@/lib/evidence";

type SyncState = {
  status: "current" | "running" | "cooldown" | "empty";
  detail: string;
  dataVersion: string | null;
  expectedSession: string;
  jobRevision: string;
  retryAfterSeconds: number;
};

export function useEvidenceSync(onUpdate: () => Promise<void>) {
  const [state, setState] = useState<SyncState | null>(null);
  const [error, setError] = useState("");
  const [pending, setPending] = useState(false);
  const wake = useRef<() => void>(() => {});

  useEffect(() => {
    let cancelled = false;
    let inFlight = false;
    let timer: ReturnType<typeof setTimeout> | undefined;
    let fingerprint = "";
    const check = async () => {
      if (cancelled || inFlight || document.visibilityState === "hidden") return;
      clearTimeout(timer);
      inFlight = true;
      let delay = 60;
      try {
        const result = await evidenceRequest<SyncState>("/sync", {});
        if (cancelled) return;
        setState(result);
        setError("");
        const next = `${result.dataVersion}:${result.expectedSession}:${result.status}:${result.jobRevision}`;
        if (next !== fingerprint) {
          fingerprint = next;
          await onUpdate();
        }
        delay = Math.max(2, result.retryAfterSeconds);
      } catch (e) {
        if (!cancelled) setError(e instanceof Error ? e.message : "Unable to check data freshness");
      } finally {
        inFlight = false;
        if (!cancelled) timer = setTimeout(() => void check(), delay * 1000);
      }
    };
    const resume = () => void check();
    wake.current = resume;
    document.addEventListener("visibilitychange", resume);
    window.addEventListener("focus", resume);
    void check();
    return () => {
      cancelled = true;
      clearTimeout(timer);
      wake.current = () => {};
      document.removeEventListener("visibilitychange", resume);
      window.removeEventListener("focus", resume);
    };
  }, [onUpdate]);

  const refresh = useCallback(async () => {
    setPending(true);
    setError("");
    try {
      await evidenceRequest("/commands", { command: "refresh", useActiveUniverse: true });
      await onUpdate();
      wake.current();
    } catch (e) {
      setError(e instanceof Error ? e.message : "Unable to refresh market data");
    } finally {
      setPending(false);
    }
  }, [onUpdate]);

  const check = useCallback(() => wake.current(), []);
  return { state, error, refresh, check, busy: pending || state?.status === "running" };
}
