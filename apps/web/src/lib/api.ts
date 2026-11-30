export const API_URL = process.env.NEXT_PUBLIC_API_URL ?? "http://127.0.0.1:8000";

export type SessionStatus = "queued" | "processing" | "done" | "failed";

export interface Session {
  id: string;
  title: string;
  filename: string;
  created_at: number;
  status: SessionStatus;
  stage: string;
  progress: number;
  error: string | null;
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

async function json<T>(res: Response): Promise<T> {
  if (!res.ok) {
    const body = await res.text();
    throw new Error(`${res.status}: ${body || res.statusText}`);
  }
  return res.json() as Promise<T>;
}

export const listSessions = () => fetch(`${API_URL}/api/sessions`).then((r) => json<Session[]>(r));

export const getSession = (id: string) =>
  fetch(`${API_URL}/api/sessions/${id}`).then((r) => json<Session>(r));

export const getAnalysis = (id: string) =>
  fetch(`${API_URL}/api/sessions/${id}/analysis`).then((r) => json<Analysis>(r));

export const deleteSession = (id: string) =>
  fetch(`${API_URL}/api/sessions/${id}`, { method: "DELETE" }).then((r) => {
    if (!r.ok && r.status !== 204) throw new Error(`delete failed: ${r.status}`);
  });

export const videoUrl = (id: string) => `${API_URL}/api/sessions/${id}/video`;
export const fileUrl = (id: string, name: string) => `${API_URL}/api/sessions/${id}/files/${name}`;

/** Upload with progress (fetch has no upload progress events). */
export function uploadSession(
  file: File,
  title: string,
  onProgress: (fraction: number) => void,
): Promise<Session> {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", `${API_URL}/api/sessions`);
    xhr.upload.onprogress = (e) => {
      if (e.lengthComputable) onProgress(e.loaded / e.total);
    };
    xhr.onload = () => {
      if (xhr.status >= 200 && xhr.status < 300) resolve(JSON.parse(xhr.responseText) as Session);
      else reject(new Error(`${xhr.status}: ${xhr.responseText}`));
    };
    xhr.onerror = () => reject(new Error("upload failed: is the API running?"));
    const form = new FormData();
    form.append("file", file);
    form.append("title", title);
    xhr.send(form);
  });
}
