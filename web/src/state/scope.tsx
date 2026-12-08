import { createContext, useContext, useEffect, useMemo, useState, type ReactNode } from "react";
import type { DataMode, Scope } from "../api/client";
import type { Dataset, Source } from "../api/types";

interface ScopeState extends Scope {
  setDataset: (d: Dataset) => void;
  setSource: (s: Source) => void;
  setMode: (m: DataMode) => void;
  component: string | null;
  setComponent: (c: string | null) => void;
}

const ScopeContext = createContext<ScopeState | null>(null);
const KEY = "logpulse.scope";
// First-visit mode: "demo" locally; deployments with a backend set VITE_DEFAULT_MODE=live at build time.
const DEFAULT_MODE: DataMode = import.meta.env.VITE_DEFAULT_MODE === "live" ? "live" : "demo";

function load(): Scope {
  const base: Scope = { dataset: "bgl", source: "sample", mode: DEFAULT_MODE };
  try {
    const raw = localStorage.getItem(KEY);
    if (raw) return { ...base, ...JSON.parse(raw) };
  } catch {
    /* storage unavailable */
  }
  return base;
}

export function ScopeProvider({ children }: { children: ReactNode }) {
  const [scope, setScope] = useState<Scope>(load);
  const [component, setComponent] = useState<string | null>(null);

  useEffect(() => {
    try {
      localStorage.setItem(KEY, JSON.stringify(scope));
    } catch {
      /* ignore */
    }
  }, [scope]);

  const value = useMemo<ScopeState>(
    () => ({
      ...scope,
      component,
      setComponent,
      setDataset: (dataset) => {
        setComponent(null);
        setScope((s) => ({ ...s, dataset }));
      },
      setSource: (source) => setScope((s) => ({ ...s, source })),
      setMode: (mode) => setScope((s) => ({ ...s, mode })),
    }),
    [scope, component],
  );
  return <ScopeContext.Provider value={value}>{children}</ScopeContext.Provider>;
}

export function useScope(): ScopeState {
  const ctx = useContext(ScopeContext);
  if (!ctx) throw new Error("useScope outside ScopeProvider");
  return ctx;
}
