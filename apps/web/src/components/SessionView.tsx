"use client";

import Link from "next/link";
import { useEffect, useRef, useState } from "react";

import CourtMap from "@/components/CourtMap";
import Player, { type Overlays, type PlayerHandle } from "@/components/Player";
import { fileUrl, getAnalysis, getSession, videoUrl, type Analysis, type Session } from "@/lib/api";
import {
  NO_SPEED_COLOR,
  PLAYER_COLOR,
  PLAYER_LABEL,
  SPEED_BANDS,
  formatTime,
  playerStats,
  type Player as P,
} from "@/lib/stats";

export default function SessionView({ id }: { id: string }) {
  const [session, setSession] = useState<Session | null>(null);
  const [analysis, setAnalysis] = useState<Analysis | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [overlays, setOverlays] = useState<Overlays>({ minimap: true, shotCard: true, rally: true });
  const player = useRef<PlayerHandle>(null);

  useEffect(() => {
    let cancelled = false;
    let timer: ReturnType<typeof setTimeout> | undefined;
    const poll = async () => {
      try {
        const s = await getSession(id);
        if (cancelled) return;
        setSession(s);
        if (s.status === "done") {
          const a = await getAnalysis(id);
          if (!cancelled) setAnalysis(a);
          return;
        }
        if (s.status !== "failed") timer = setTimeout(() => void poll(), 2000);
      } catch (e) {
        if (!cancelled) setError(e instanceof Error ? e.message : String(e));
      }
    };
    void poll();
    return () => {
      cancelled = true;
      if (timer) clearTimeout(timer);
    };
  }, [id]);

  if (error) return <p className="rounded-md bg-danger/10 p-3 text-sm text-danger">{error}</p>;
  if (!session) return <p className="text-sm text-muted">Loading…</p>;

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-baseline gap-x-3">
        <Link href="/" className="text-sm text-muted hover:underline">
          ← Sessions
        </Link>
        <h1 className="text-xl font-semibold">{session.title}</h1>
        <span className="text-sm text-muted">{session.filename}</span>
      </div>

      {session.status !== "done" && (
        <div className="rounded-xl border border-line bg-panel p-5">
          {session.status === "failed" ? (
            <p className="text-sm text-danger">Analysis failed: {session.error}</p>
          ) : (
            <>
              <p className="text-sm">
                {session.status === "queued" ? "Waiting to start…" : `${session.stage || "Analyzing"}…`}
              </p>
              <div className="mt-3 h-2 w-full overflow-hidden rounded bg-line">
                <div className="h-full bg-accent transition-all" style={{ width: `${session.progress * 100}%` }} />
              </div>
            </>
          )}
        </div>
      )}

      {analysis && (
        <div className="grid gap-4 lg:grid-cols-[minmax(0,1fr)_300px]">
          <div className="space-y-3">
            <Player ref={player} src={videoUrl(id)} analysis={analysis} overlays={overlays} />
            <div className="flex flex-wrap gap-2 text-sm">
              {(
                [
                  ["minimap", "Bounce map"],
                  ["shotCard", "Shot speed"],
                  ["rally", "Rally"],
                ] as [keyof Overlays, string][]
              ).map(([key, label]) => (
                <button
                  key={key}
                  onClick={() => setOverlays((o) => ({ ...o, [key]: !o[key] }))}
                  aria-pressed={overlays[key]}
                  className={`rounded-full border px-3 py-1 ${
                    overlays[key] ? "border-accent bg-accent/10 text-accent" : "border-line text-muted"
                  }`}
                >
                  {label}
                </button>
              ))}
              <span className="ml-auto flex gap-3">
                {analysis.files.includes("highlights.mp4") && (
                  <a className="text-accent hover:underline" href={fileUrl(id, "highlights.mp4")}>
                    Download highlights
                  </a>
                )}
                {analysis.files.includes("rallies.mp4") && (
                  <a className="text-accent hover:underline" href={fileUrl(id, "rallies.mp4")}>
                    Download rallies only
                  </a>
                )}
              </span>
            </div>
            <RallyList analysis={analysis} onSeek={(t) => player.current?.seek(t)} />
          </div>

          <aside className="space-y-4">
            {(["near", "far"] as P[]).map((p) => (
              <PlayerCard key={p} player={p} analysis={analysis} />
            ))}
            <div className="rounded-xl border border-line bg-panel p-4">
              <h3 className="mb-3 text-sm font-semibold">Where shots landed</h3>
              <CourtMap bounces={analysis.bounces} onSelect={(t) => player.current?.seek(t)} />
              <SpeedLegend />
              <p className="mt-2 text-xs text-muted">
                Filled = in, ring = out or net (net balls sit on the net line). Far half shows the near
                player&apos;s shots. Click a mark to watch it.
              </p>
            </div>
          </aside>
        </div>
      )}
    </div>
  );
}

function PlayerCard({ player, analysis }: { player: P; analysis: Analysis }) {
  const s = playerStats(analysis, player);
  return (
    <div className="rounded-xl border border-line bg-panel p-4">
      <h3 className="flex items-center gap-2 text-sm font-semibold">
        <span className="h-2.5 w-2.5 rounded-full" style={{ background: PLAYER_COLOR[player] }} />
        {PLAYER_LABEL[player]}
      </h3>
      <dl className="mt-3 grid grid-cols-3 gap-2 text-center">
        <Stat label="Avg km/h" value={s.avgKmh ?? "–"} />
        <Stat label="Max km/h" value={s.maxKmh ?? "–"} />
        <Stat label="In / out / net" value={`${s.bouncesIn}/${s.bouncesOut}/${s.nets}`} />
      </dl>
      <p className="mt-2 text-xs text-muted">Speed from {s.shotsWithSpeed} tracked shots.</p>
    </div>
  );
}

function SpeedLegend() {
  return (
    <ul className="mt-3 flex flex-wrap justify-center gap-x-3 gap-y-1 text-xs text-muted">
      {[...SPEED_BANDS.map((b) => [b.color, b.label] as const), [NO_SPEED_COLOR, "no speed"] as const].map(
        ([color, label]) => (
          <li key={label} className="flex items-center gap-1.5">
            <span className="h-2.5 w-2.5 rounded-full border border-line" style={{ background: color }} />
            {label}
          </li>
        ),
      )}
    </ul>
  );
}

function Stat({ label, value }: { label: string; value: string | number }) {
  return (
    <div className="rounded-lg bg-background px-2 py-2">
      <dd className="text-lg font-semibold tabular-nums">{value}</dd>
      <dt className="text-[11px] text-muted">{label}</dt>
    </div>
  );
}

function RallyList({ analysis, onSeek }: { analysis: Analysis; onSeek: (t: number) => void }) {
  if (!analysis.rallies.length) return null;
  const longest = Math.max(...analysis.rallies.map((r) => r.shots));
  return (
    <div className="rounded-xl border border-line bg-panel p-4">
      <h3 className="mb-3 text-sm font-semibold">Rallies</h3>
      <ul className="space-y-1.5">
        {analysis.rallies.map((r) => (
          <li key={r.index}>
            <button
              onClick={() => onSeek(r.start_t)}
              className="flex w-full items-center gap-3 rounded-md px-2 py-1 text-left text-sm hover:bg-background"
            >
              <span className="w-14 tabular-nums text-muted">{formatTime(r.start_t)}</span>
              <span className="w-16">Rally {r.index + 1}</span>
              <span className="h-2 flex-1 overflow-hidden rounded bg-line">
                <span className="block h-full bg-accent" style={{ width: `${(r.shots / longest) * 100}%` }} />
              </span>
              <span className="w-16 text-right tabular-nums">{r.shots} shots</span>
            </button>
          </li>
        ))}
      </ul>
    </div>
  );
}
