import { HttpError, requireUser, route } from "@/lib/http";
import { loadSession } from "@/lib/sessions";
import { abortMultipart } from "@/lib/storage";
import { adminSupabase } from "@/lib/supabase/server";

export const POST = route(async (_req: Request, ctx: RouteContext<"/api/uploads/[id]/abort">) => {
  const user = await requireUser();
  const row = await loadSession((await ctx.params).id);
  if (row.created_by !== user.id) throw new HttpError(403, "Not your upload.");
  if (row.status !== "uploading") throw new HttpError(409, "Upload already finished.");
  if (row.upload_id) await abortMultipart(row.video_key, row.upload_id);
  await adminSupabase().from("sessions").delete().eq("id", row.id);
  return new Response(null, { status: 204 });
});
