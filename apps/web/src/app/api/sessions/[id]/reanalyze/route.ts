import { HttpError, requireUser, route } from "@/lib/http";
import { loadSession, requireOwnerOrAdmin } from "@/lib/sessions";
import { adminSupabase } from "@/lib/supabase/server";

export const POST = route(async (_req: Request, ctx: RouteContext<"/api/sessions/[id]/reanalyze">) => {
  const user = await requireUser();
  const row = await loadSession((await ctx.params).id);
  requireOwnerOrAdmin(row, user);
  if (row.status !== "done" && row.status !== "failed") throw new HttpError(409, "Already queued or running.");
  const { error } = await adminSupabase()
    .from("sessions")
    .update({ status: "queued", stage: "", progress: 0, error: null })
    .eq("id", row.id);
  if (error) throw error;
  return Response.json({ id: row.id, status: "queued" }, { status: 202 });
});
