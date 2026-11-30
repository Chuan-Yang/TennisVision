import "server-only";

import { adminSupabase } from "@/lib/supabase/server";

const GB = 1e9;
// R2: first 10 GB free, then $0.015/GB-month, so 600 GB costs at most ~$9/month.
export const STORAGE_CAP_BYTES = Number(process.env.STORAGE_CAP_GB ?? 600) * GB;

export async function storageUsed(): Promise<number> {
  const { data, error } = await adminSupabase().rpc("storage_used");
  if (error) throw error;
  return Number(data ?? 0);
}

export function formatGB(bytes: number): string {
  return `${(bytes / GB).toFixed(bytes < 10 * GB ? 1 : 0)} GB`;
}
