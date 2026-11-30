import { HttpError, requireUser, route } from "@/lib/http";
import { loadSession, requireOwnerOrAdmin } from "@/lib/sessions";
import { abortMultipart, deletePrefix, sessionPrefix } from "@/lib/storage";
import { adminSupabase } from "@/lib/supabase/server";

export const DELETE = route(async (_req: Request, ctx: RouteContext<"/api/sessions/[id]">) => {
  const user = await requireUser();
  const row = await loadSession((await ctx.params).id);
  requireOwnerOrAdmin(row, user);
  if (row.status === "processing") throw new HttpError(409, "This session is being analyzed; try again when it finishes.");
  if (row.upload_id) await abortMultipart(row.video_key, row.upload_id).catch(() => undefined);
  await deletePrefix(sessionPrefix(row.id));
  const { error } = await adminSupabase().from("sessions").delete().eq("id", row.id);
  if (error) throw error;
  return new Response(null, { status: 204 });
});
