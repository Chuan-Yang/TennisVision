"use client";

import Link from "next/link";
import { useCallback, useEffect, useRef, useState } from "react";

import { deleteSession, listSessions, uploadSession, type Session, type UploadProgress } from "@/lib/api";

// An upload whose page was closed never finishes; after this long, say so.
const STALE_UPLOAD_S = 15 * 60;

function uploadStalled(s: Session, activeId: string | null): boolean {
  return s.status === "uploading" && s.id !== activeId && Date.now() / 1000 - s.created_at > STALE_UPLOAD_S;
}

function formatSeconds(sec: number): string {
  if (sec < 60) return `${Math.max(1, Math.round(sec))} s`;
  const m = Math.round(sec / 60);
  return m < 60 ? `${m} min` : `${Math.floor(m / 60)} h ${m % 60} min`;
}

async function keepScreenOn(): Promise<{
  release: () => Promise<void>;
} | null> {
  try {
    const wl = (
      navigator as Navigator & {
        wakeLock?: {
          request: (t: "screen") => Promise<{ release: () => Promise<void> }>;
        };
      }
    ).wakeLock;
    return wl ? await wl.request("screen") : null;
  } catch {
    return null; // Not supported, or denied (e.g. low battery mode).
  }
}

function StatusPill({ s, stalled }: { s: Session; stalled: boolean }) {
  if (stalled)
    return (
      <span className="rounded-full bg-danger/15 px-2 py-0.5 text-xs font-medium text-danger">
        upload didn&apos;t finish
      </span>
    );
  const styles: Record<Session["status"], string> = {
    uploading: "bg-line text-muted",
    queued: "bg-line text-muted",
    processing: "bg-ball/30 text-foreground",
    done: "bg-accent/15 text-accent",
    failed: "bg-danger/15 text-danger",
  };
  const label = s.status === "processing" ? `${s.stage || "processing"} · ${Math.round(s.progress * 100)}%` : s.status;
  return <span className={`rounded-full px-2 py-0.5 text-xs font-medium ${styles[s.status]}`}>{label}</span>;
}

export default function Home() {
  const [sessions, setSessions] = useState<Session[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [uploading, setUploading] = useState<UploadProgress | null>(null);
  const [activeUpload, setActiveUpload] = useState<string | null>(null);
  const [fileWarning, setFileWarning] = useState<string | null>(null);

  function checkFile(file: File | undefined) {
    setFileWarning(null);
    if (!file) return;
    const url = URL.createObjectURL(file);
    const probe = document.createElement("video");
    probe.preload = "metadata";
    probe.onloadedmetadata = () => {
      if (probe.videoHeight > probe.videoWidth) {
        setFileWarning(
          "This video is portrait. The court usually can't be found in portrait videos: record in landscape from behind the baseline.",
        );
      }
      URL.revokeObjectURL(url);
    };
    probe.onerror = () => URL.revokeObjectURL(url);
    probe.src = url;
  }
  const [title, setTitle] = useState("");
  const fileRef = useRef<HTMLInputElement>(null);

  const [tick, setTick] = useState(0);
  const refresh = useCallback(() => setTick((t) => t + 1), []);

  useEffect(() => {
    let alive = true;
    listSessions()
      .then((list) => {
        if (!alive) return;
        setSessions(list);
        setError(null);
      })
      .catch((e: unknown) => alive && setError(e instanceof Error ? e.message : String(e)));
    return () => {
      alive = false;
    };
  }, [tick]);

  const busy = sessions?.some((s) => s.status !== "done" && s.status !== "failed");
  useEffect(() => {
    if (!busy) return;
    const id = setInterval(refresh, 2000);
    return () => clearInterval(id);
  }, [busy, refresh]);

  async function onUpload(e: React.FormEvent) {
    e.preventDefault();
    const file = fileRef.current?.files?.[0];
    if (!file) return;
    setUploading({ fraction: 0, bytesPerSecond: null, secondsLeft: null });
    const lock = await keepScreenOn();
    const warn = (ev: BeforeUnloadEvent) => {
      ev.preventDefault();
    };
    window.addEventListener("beforeunload", warn);
    try {
      await uploadSession(file, title, setUploading, (id) => {
        setActiveUpload(id);
        refresh();
      });
      setTitle("");
      if (fileRef.current) fileRef.current.value = "";
      refresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setUploading(null);
      setActiveUpload(null);
      window.removeEventListener("beforeunload", warn);
      await lock?.release().catch(() => undefined);
    }
  }

  async function onDelete(s: Session) {
    if (!confirm(`Delete "${s.title}" and its analysis?`)) return;
    try {
      await deleteSession(s.id);
      refresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  }

  return (
    <div className="grid gap-6 md:grid-cols-[minmax(0,340px)_1fr]">
      <form onSubmit={onUpload} className="h-fit rounded-xl border border-line bg-panel p-5">
        <h2 className="text-lg font-semibold">New session</h2>
        <p className="mt-1 text-sm text-muted">
          Upload a video filmed from behind one baseline. It is analyzed in the background; you can close this page once
          the upload finishes.
        </p>
        <details className="mt-3 rounded-md bg-background px-3 py-2 text-xs text-muted">
          <summary className="cursor-pointer font-medium text-foreground">How to film for the best results</summary>
          <ul className="mt-2 list-disc space-y-1 pl-4">
            <li>Record at 60 fps, 1080p (iPhone: Settings → Camera → Record Video).</li>
            <li>Landscape, phone high on the back fence (2.5–3.5 m), centered behind the baseline.</li>
            <li>The whole court in view: both baselines and both sidelines.</li>
            <li>Keep the phone still for the whole session.</li>
          </ul>
        </details>
        <label className="mt-4 block text-sm font-medium" htmlFor="title">
          Title
        </label>
        <input
          id="title"
          value={title}
          onChange={(e) => setTitle(e.target.value)}
          placeholder="e.g. Sunday hit"
          className="mt-1 w-full rounded-md border border-line bg-background px-3 py-2 text-sm outline-none focus:border-accent"
        />
        <label className="mt-4 block text-sm font-medium" htmlFor="file">
          Video
        </label>
        <input
          id="file"
          ref={fileRef}
          type="file"
          accept="video/mp4,video/quicktime,.mp4,.mov,.m4v"
          required
          onChange={(e) => checkFile(e.target.files?.[0])}
          className="mt-1 block w-full text-sm file:mr-3 file:rounded-md file:border-0 file:bg-line file:px-3 file:py-2 file:text-sm"
        />
        {fileWarning && <p className="mt-2 text-xs text-danger">{fileWarning}</p>}
        <button
          type="submit"
          disabled={uploading !== null}
          className="mt-5 w-full rounded-md bg-accent px-4 py-2 text-sm font-semibold text-white disabled:opacity-60"
        >
          {uploading === null ? "Upload and analyze" : `Uploading… ${Math.round(uploading.fraction * 100)}%`}
        </button>
        {uploading && (
          <div className="mt-3">
            <div className="h-1.5 w-full overflow-hidden rounded bg-line">
              <div className="h-full bg-accent transition-all" style={{ width: `${uploading.fraction * 100}%` }} />
            </div>
            <p className="mt-2 text-xs text-muted">
              {uploading.bytesPerSecond
                ? `${(uploading.bytesPerSecond / 1e6).toFixed(1)} MB/s · about ${formatSeconds(uploading.secondsLeft ?? 0)} left. `
                : "Starting… "}
              Keep this page open (and the phone unlocked) until it finishes.
            </p>
          </div>
        )}
      </form>

      <section>
        <h2 className="text-lg font-semibold">Sessions</h2>
        {error && <p className="mt-3 rounded-md bg-danger/10 p-3 text-sm text-danger">{error}</p>}
        {sessions === null && !error && <p className="mt-3 text-sm text-muted">Loading…</p>}
        {sessions?.length === 0 && <p className="mt-3 text-sm text-muted">No sessions yet. Upload a video to start.</p>}
        <ul className="mt-3 divide-y divide-line rounded-xl border border-line bg-panel">
          {sessions?.map((s) => (
            <li key={s.id} className="flex items-center gap-3 px-4 py-3">
              <div className="min-w-0 flex-1">
                {s.status === "done" ? (
                  <Link href={`/sessions/${s.id}`} className="font-medium hover:underline">
                    {s.title}
                  </Link>
                ) : (
                  <span className="font-medium">{s.title}</span>
                )}
                <div className="truncate text-xs text-muted">
                  {s.filename} · {s.created_by_email ? `${s.created_by_email} · ` : ""}
                  {new Date(s.created_at * 1000).toLocaleString()}
                </div>
                {s.status === "processing" && (
                  <div className="mt-2 h-1.5 w-full overflow-hidden rounded bg-line">
                    <div className="h-full bg-accent transition-all" style={{ width: `${s.progress * 100}%` }} />
                  </div>
                )}
                {s.error && <div className="mt-1 text-xs text-danger">{s.error}</div>}
                {uploadStalled(s, activeUpload) && (
                  <div className="mt-1 text-xs text-danger">
                    The page was closed before the upload finished. Delete this and upload the video again.
                  </div>
                )}
              </div>
              <StatusPill s={s} stalled={uploadStalled(s, activeUpload)} />
              <button
                onClick={() => void onDelete(s)}
                disabled={s.status === "processing"}
                className="text-xs text-muted hover:text-danger disabled:opacity-40"
                aria-label={`Delete ${s.title}`}
              >
                Delete
              </button>
            </li>
          ))}
        </ul>
      </section>
    </div>
  );
}
