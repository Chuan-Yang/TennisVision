import { HttpError, requireUser, route } from "@/lib/http";
import { formatGB, STORAGE_CAP_BYTES, storageUsed } from "@/lib/quota";
import { partSizeFor, presignParts, sessionPrefix, startMultipart } from "@/lib/storage";
import { adminSupabase } from "@/lib/supabase/server";

const TYPES: Record<string, string> = { ".mp4": "video/mp4", ".m4v": "video/mp4", ".mov": "video/quicktime" };
const MAX_BYTES = 8 * 1024 ** 3;

/** Starts a direct-to-storage multipart upload and returns one presigned URL per part. */
export const POST = route(async (req: Request) => {
  const user = await requireUser();
  const body = (await req.json()) as { filename?: string; size?: number; title?: string };
  const filename = String(body.filename ?? "").split(/[\\/]/).pop() ?? "";
  const ext = filename.includes(".") ? filename.slice(filename.lastIndexOf(".")).toLowerCase() : "";
  const size = Number(body.size);
  if (!TYPES[ext]) throw new HttpError(415, "Use an .mp4, .mov or .m4v video.");
  if (!Number.isInteger(size) || size <= 0 || size > MAX_BYTES) throw new HttpError(413, "Videos can be up to 8 GB.");

  const used = await storageUsed();
  if (used + size > STORAGE_CAP_BYTES) {
    const left = Math.max(0, STORAGE_CAP_BYTES - used);
    throw new HttpError(
      507,
      `Not enough storage: this video is ${formatGB(size)} and ${formatGB(left)} is left ` +
        `(${formatGB(used)} of ${formatGB(STORAGE_CAP_BYTES)} used). Delete an old session to make room.`,
    );
  }

  const id = crypto.randomUUID();
  const key = `${sessionPrefix(id)}/video${ext}`;
  const uploadId = await startMultipart(key, TYPES[ext]);
  const title = String(body.title ?? "").trim().slice(0, 200) || filename.replace(/\.[^.]+$/, "");

  const { error } = await adminSupabase().from("sessions").insert({
    id,
    title,
    filename,
    size_bytes: size,
    stored_bytes: size,
    video_key: key,
    upload_id: uploadId,
    created_by: user.id,
    created_by_email: user.email,
    status: "uploading",
  });
  if (error) throw error;

  const partSize = partSizeFor(size);
  const urls = await presignParts(key, uploadId, Math.ceil(size / partSize));
  return Response.json({ id, partSize, urls }, { status: 201 });
});
