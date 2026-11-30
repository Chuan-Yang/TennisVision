import { HttpError, requireAdmin, route } from "@/lib/http";
import { adminSupabase } from "@/lib/supabase/server";

export const GET = route(async () => {
  await requireAdmin();
  const { data, error } = await adminSupabase().auth.admin.listUsers({ perPage: 1000 });
  if (error) throw error;
  const users = data.users
    .map((u) => ({
      id: u.id,
      email: u.email ?? "",
      invited_at: u.invited_at ?? u.created_at,
      last_sign_in_at: u.last_sign_in_at ?? null,
    }))
    .sort((a, b) => a.email.localeCompare(b.email));
  return Response.json(users);
});

/** Invite = create the account and email the person a link to the sign-in page. */
export const POST = route(async (req: Request) => {
  await requireAdmin();
  const { email } = (await req.json()) as { email?: string };
  const clean = String(email ?? "").trim().toLowerCase();
  if (!/^[^@\s]+@[^@\s]+\.[^@\s]+$/.test(clean)) throw new HttpError(400, "Enter a valid email address.");
  const origin = new URL(req.url).origin;
  const auth = adminSupabase().auth.admin;
  const { data, error } = await auth.inviteUserByEmail(clean, { redirectTo: `${origin}/login` });
  if (error) {
    if (/already/i.test(error.message)) throw new HttpError(409, "That email is already invited.");
    throw new HttpError(400, error.message);
  }
  // With sign-ups off, Supabase treats an unconfirmed invitee's first code request as a sign-up
  // and refuses it. Confirming now lets them sign in with an emailed code straight away.
  const confirmed = await auth.updateUserById(data.user.id, { email_confirm: true });
  if (confirmed.error) throw new HttpError(500, confirmed.error.message);
  return Response.json({ email: clean }, { status: 201 });
});

/** Removing someone deletes their account; their uploads stay in the shared library. */
export const DELETE = route(async (req: Request) => {
  const admin = await requireAdmin();
  const id = new URL(req.url).searchParams.get("id") ?? "";
  if (id === admin.id) throw new HttpError(400, "You can't remove yourself.");
  const { error } = await adminSupabase().auth.admin.deleteUser(id);
  if (error) throw new HttpError(400, error.message);
  return new Response(null, { status: 204 });
});
