import { HttpError, requireUser, route } from "@/lib/http";
import { loadSession } from "@/lib/sessions";
import { presignDownload, sessionPrefix } from "@/lib/storage";

/** Redirects to a short-lived storage URL, so video bytes never pass through Vercel. */
export const GET = route(async (req: Request, ctx: RouteContext<"/api/sessions/[id]/files/[name]">) => {
  await requireUser();
  const { id, name } = await ctx.params;
  const row = await loadSession(id);
  const download = new URL(req.url).searchParams.has("download");
  let key: string;
  if (name === "video") {
    if (row.status === "uploading") throw new HttpError(404, "Video is still uploading.");
    key = row.video_key;
  } else if (row.files.includes(name)) {
    key = `${sessionPrefix(row.id)}/${name}`;
  } else {
    throw new HttpError(404, "File not found.");
  }
  const videoName = row.filename.replace(/\.[^.]+$/, "") + key.slice(key.lastIndexOf("."));
  const url = await presignDownload(key, download ? (name === "video" ? videoName : name) : undefined);
  return Response.redirect(url, 302);
});
