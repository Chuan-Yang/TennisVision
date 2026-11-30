import { HttpError, requireUser, route } from "@/lib/http";
import { loadSession } from "@/lib/sessions";
import { completeMultipart } from "@/lib/storage";
import { adminSupabase } from "@/lib/supabase/server";

/** All parts are in storage: assemble the video and queue it for the worker. */
export const POST = route(async (req: Request, ctx: RouteContext<"/api/uploads/[id]/complete">) => {
  const user = await requireUser();
  const row = await loadSession((await ctx.params).id);
  if (row.created_by !== user.id) throw new HttpError(403, "Not your upload.");
  if (row.status !== "uploading" || !row.upload_id) throw new HttpError(409, "Upload already finished.");

  const { parts } = (await req.json()) as { parts?: { PartNumber: number; ETag: string }[] };
  if (!Array.isArray(parts) || parts.length === 0) throw new HttpError(400, "No parts uploaded.");
  await completeMultipart(row.video_key, row.upload_id, parts);

  const { error } = await adminSupabase()
    .from("sessions")
    .update({ status: "queued", upload_id: null })
    .eq("id", row.id);
  if (error) throw error;
  return Response.json({ id: row.id, status: "queued" });
});
