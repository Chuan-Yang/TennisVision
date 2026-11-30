import "server-only";

import { createServerClient } from "@supabase/ssr";
import { createClient, type User } from "@supabase/supabase-js";
import { cookies } from "next/headers";

const URL = process.env.NEXT_PUBLIC_SUPABASE_URL!;

/** Acts as the signed-in user (row-level security applies). */
export async function serverSupabase() {
  const store = await cookies();
  return createServerClient(URL, process.env.NEXT_PUBLIC_SUPABASE_PUBLISHABLE_KEY!, {
    cookies: {
      getAll: () => store.getAll(),
      setAll: (list) => {
        try {
          list.forEach(({ name, value, options }) => store.set(name, value, options));
        } catch {
          // Server Components cannot set cookies; the proxy refreshes the session instead.
        }
      },
    },
  });
}

/** Bypasses row-level security. Only call after checking the user is allowed. */
export function adminSupabase() {
  return createClient(URL, process.env.SUPABASE_SECRET_KEY!, {
    auth: { persistSession: false, autoRefreshToken: false },
  });
}

/** Verified with the Auth server, so removed users are rejected straight away. */
export async function currentUser(): Promise<User | null> {
  const { data } = await (await serverSupabase()).auth.getUser();
  return data.user;
}

export function isAdmin(user: Pick<User, "email"> | null): boolean {
  const admins = (process.env.ADMIN_EMAILS ?? "")
    .split(",")
    .map((e) => e.trim().toLowerCase())
    .filter(Boolean);
  return !!user?.email && admins.includes(user.email.toLowerCase());
}
