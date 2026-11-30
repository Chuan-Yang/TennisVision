import "server-only";

import type { User } from "@supabase/supabase-js";

import { HttpError } from "@/lib/http";
import { adminSupabase, isAdmin } from "@/lib/supabase/server";

export interface SessionRow {
  id: string;
  title: string;
  filename: string;
  size_bytes: number;
  video_key: string;
  upload_id: string | null;
  created_by: string | null;
  status: "uploading" | "queued" | "processing" | "done" | "failed";
  files: string[];
}

export async function loadSession(id: string): Promise<SessionRow> {
  if (!/^[0-9a-f-]{36}$/.test(id)) throw new HttpError(404, "Session not found.");
  const { data, error } = await adminSupabase()
    .from("sessions")
    .select("id,title,filename,size_bytes,video_key,upload_id,created_by,status,files")
    .eq("id", id)
    .maybeSingle();
  if (error) throw error;
  if (!data) throw new HttpError(404, "Session not found.");
  return data as SessionRow;
}

export function requireOwnerOrAdmin(row: SessionRow, user: User): void {
  if (row.created_by !== user.id && !isAdmin(user)) {
    throw new HttpError(403, "Only the person who uploaded this session (or an admin) can do that.");
  }
}
