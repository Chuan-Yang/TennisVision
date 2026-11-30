import "server-only";

import type { User } from "@supabase/supabase-js";

import { currentUser, isAdmin } from "@/lib/supabase/server";

export class HttpError extends Error {
  constructor(
    readonly status: number,
    message: string,
  ) {
    super(message);
  }
}

export async function requireUser(): Promise<User> {
  const user = await currentUser();
  if (!user) throw new HttpError(401, "Sign in first.");
  return user;
}

export async function requireAdmin(): Promise<User> {
  const user = await requireUser();
  if (!isAdmin(user)) throw new HttpError(403, "Admins only.");
  return user;
}

/** Wraps a route handler so HttpError becomes a JSON error response. */
export function route<A extends unknown[]>(handler: (...args: A) => Promise<Response>) {
  return async (...args: A): Promise<Response> => {
    try {
      return await handler(...args);
    } catch (err) {
      if (err instanceof HttpError) return Response.json({ error: err.message }, { status: err.status });
      console.error("route failed", { error: err instanceof Error ? err.message : String(err) });
      return Response.json({ error: "Something went wrong." }, { status: 500 });
    }
  };
}
