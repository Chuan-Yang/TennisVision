/**
 * Client data access. Session rows are read straight from Supabase (row-level security lets
 * any signed-in, invited user read the shared library); writes and storage URLs go through
 * this app's /api routes, which check permissions server-side.
 */

import { browserSupabase } from "@/lib/supabase/browser";

export class ApiError extends Error {
  constructor(
    message: string,
    readonly status: number,
  ) {
    super(message);
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(path, init);
  } catch {
    throw new ApiError("Network error. Check your connection and try again.", 0);
  }
  if (!res.ok) {
    let message = res.statusText;
    try {
      message = ((await res.json()) as { error?: string }).error ?? message;
    } catch {
      // Not JSON.
    }
    throw new ApiError(res.status === 401 ? "Your sign-in expired. Reload to sign in again." : message, res.status);
  }
  return (res.status === 204 ? undefined : await res.json()) as T;
}

export type SessionStatus = "uploading" | "queued" | "processing" | "done" | "failed";

export interface Session {
  id: string;
  title: string;
  filename: string;
  created_at: number;
  status: SessionStatus;
  stage: string;
  progress: number;
  error: string | null;
  created_by_email: string | null;
}

export interface Bounce {
  frame: number;
  t: number;
  court_x: number;
  court_y: number;
  half: "near" | "far";
  in_singles: boolean;
  result: "in" | "out" | "net";
  speed_kmh: number | null;
}

export interface Hit {
  frame: number;
  t: number;
  source: "audio" | "video";
}

export interface Rally {
  index: number;
  start_t: number;
  end_t: number;
  first_event_t: number;
  last_event_t: number;
  hits: number;
  bounces: number;
  shots: number;
}

export interface Shot {
  hit_t: number;
  bounce_t: number;
  hitter: "near" | "far";
  bounce_x: number;
  bounce_y: number;
  distance_m: number;
  flight_s: number;
  speed_kmh: number;
}

export interface Analysis {
  bounces: Bounce[];
  hits: Hit[];
  rallies: Rally[];
  shots: Shot[];
  ball_frames: number;
  frame_count: number;
  video?: { width: number; height: number; fps: number };
  files: string[];
}

const SESSION_COLUMNS = "id,title,filename,created_at,status,stage,progress,error,created_by_email";

type SessionRow = Omit<Session, "created_at"> & { created_at: string };
type Result<T> = { data: T | null; error: { message: string } | null };

const toSession = (r: SessionRow): Session => ({ ...r, created_at: Date.parse(r.created_at) / 1000 });

function check<T>(res: Result<T>): T {
  if (res.error) throw new ApiError(res.error.message, 500);
  if (res.data === null) throw new ApiError("Session not found.", 404);
  return res.data;
}

export async function listSessions(): Promise<Session[]> {
  const res = await browserSupabase()
    .from("sessions")
    .select(SESSION_COLUMNS)
    .order("created_at", { ascending: false });
  return check(res as Result<SessionRow[]>).map(toSession);
}

export async function getSession(id: string): Promise<Session> {
  const res = await browserSupabase().from("sessions").select(SESSION_COLUMNS).eq("id", id).maybeSingle();
  return toSession(check(res as Result<SessionRow>));
}

type AnalysisRow = {
  analysis: Omit<Analysis, "video" | "files"> | null;
  video_meta: Analysis["video"] | null;
  files: string[];
};

export async function getAnalysis(id: string): Promise<Analysis> {
  const res = await browserSupabase()
    .from("sessions")
    .select("analysis,video_meta,files")
    .eq("id", id)
    .maybeSingle();
  const row = check(res as Result<AnalysisRow>);
  if (!row.analysis) throw new ApiError("Analysis not ready.", 404);
  return { ...row.analysis, video: row.video_meta ?? undefined, files: row.files };
}

export const deleteSession = (id: string) => request<void>(`/api/sessions/${id}`, { method: "DELETE" });
export const reanalyzeSession = (id: string) => request<void>(`/api/sessions/${id}/reanalyze`, { method: "POST" });

/** Same-origin routes that redirect to short-lived storage URLs (the sign-in cookie authorizes them). */
export const videoUrl = (id: string) => `/api/sessions/${id}/files/video`;
export const fileUrl = (id: string, name: string) => `/api/sessions/${id}/files/${name}?download=1`;

const PARALLEL_PARTS = 4;

/** Uploads straight to storage in parts (presigned URLs), then queues the session for analysis. */
export async function uploadSession(
  file: File,
  title: string,
  onProgress: (fraction: number) => void,
): Promise<{ id: string }> {
  const start = await request<{ id: string; partSize: number; urls: string[] }>("/api/uploads", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ filename: file.name, size: file.size, title }),
  });
  const parts: { PartNumber: number; ETag: string }[] = [];
  let sent = 0;
  let next = 0;

  async function putPart(index: number): Promise<void> {
    const blob = file.slice(index * start.partSize, Math.min(file.size, (index + 1) * start.partSize));
    for (let attempt = 1; ; attempt++) {
      try {
        const res = await fetch(start.urls[index], { method: "PUT", body: blob });
        if (!res.ok) throw new ApiError(`Storage rejected part ${index + 1} (${res.status}).`, res.status);
        const etag = res.headers.get("ETag");
        if (!etag) throw new ApiError("Storage hid the ETag header (check the bucket's CORS ExposeHeaders).", 0);
        parts.push({ PartNumber: index + 1, ETag: etag });
        sent += blob.size;
        onProgress(sent / file.size);
        return;
      } catch (err) {
        if (attempt >= 3) throw err;
        await new Promise((r) => setTimeout(r, 1000 * attempt));
      }
    }
  }

  async function lane(): Promise<void> {
    while (next < start.urls.length) await putPart(next++);
  }

  try {
    await Promise.all(Array.from({ length: Math.min(PARALLEL_PARTS, start.urls.length) }, lane));
  } catch (err) {
    await request(`/api/uploads/${start.id}/abort`, { method: "POST" }).catch(() => undefined);
    throw err instanceof TypeError ? new ApiError("Upload to storage failed (network or CORS).", 0) : err;
  }
  await request(`/api/uploads/${start.id}/complete`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ parts }),
  });
  return { id: start.id };
}
