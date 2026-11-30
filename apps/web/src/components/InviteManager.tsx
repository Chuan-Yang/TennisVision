"use client";

import { useCallback, useEffect, useState } from "react";

interface Member {
  id: string;
  email: string;
  invited_at: string;
  last_sign_in_at: string | null;
}

async function call<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(path, init);
  if (!res.ok) throw new Error(((await res.json().catch(() => ({}))) as { error?: string }).error ?? res.statusText);
  return (res.status === 204 ? undefined : await res.json()) as T;
}

export default function InviteManager({ selfId }: { selfId: string }) {
  const [members, setMembers] = useState<Member[] | null>(null);
  const [email, setEmail] = useState("");
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState<{ kind: "ok" | "error"; text: string } | null>(null);

  const load = useCallback(() => {
    call<Member[]>("/api/admin/users")
      .then(setMembers)
      .catch((e: Error) => setMessage({ kind: "error", text: e.message }));
  }, []);
  useEffect(load, [load]);

  async function invite(e: React.FormEvent) {
    e.preventDefault();
    setBusy(true);
    setMessage(null);
    try {
      const { email: sent } = await call<{ email: string }>("/api/admin/users", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ email }),
      });
      setEmail("");
      setMessage({ kind: "ok", text: `Invite sent to ${sent}.` });
      load();
    } catch (err) {
      setMessage({ kind: "error", text: (err as Error).message });
    } finally {
      setBusy(false);
    }
  }

  async function remove(m: Member) {
    if (!confirm(`Remove ${m.email}? They will no longer be able to sign in. Their uploads stay in the library.`)) return;
    try {
      await call<void>(`/api/admin/users?id=${encodeURIComponent(m.id)}`, { method: "DELETE" });
      load();
    } catch (err) {
      setMessage({ kind: "error", text: (err as Error).message });
    }
  }

  return (
    <div className="grid gap-6 md:grid-cols-[minmax(0,340px)_1fr]">
      <form onSubmit={invite} className="h-fit rounded-xl border border-line bg-panel p-5">
        <h2 className="text-lg font-semibold">Invite someone</h2>
        <p className="mt-1 text-sm text-muted">Only invited emails can sign in. Everyone invited shares one library.</p>
        <label className="mt-4 block text-sm font-medium" htmlFor="invite-email">
          Email
        </label>
        <input
          id="invite-email"
          type="email"
          required
          value={email}
          onChange={(e) => setEmail(e.target.value)}
          className="mt-1 w-full rounded-md border border-line bg-background px-3 py-2 text-sm outline-none focus:border-accent"
        />
        {message && (
          <p className={`mt-3 text-sm ${message.kind === "ok" ? "text-accent" : "text-danger"}`}>{message.text}</p>
        )}
        <button
          type="submit"
          disabled={busy}
          className="mt-5 w-full rounded-md bg-accent px-4 py-2 text-sm font-semibold text-white disabled:opacity-60"
        >
          {busy ? "Sending…" : "Send invite"}
        </button>
      </form>

      <section>
        <h2 className="text-lg font-semibold">People with access</h2>
        {members === null && <p className="mt-3 text-sm text-muted">Loading…</p>}
        <ul className="mt-3 divide-y divide-line rounded-xl border border-line bg-panel">
          {members?.map((m) => (
            <li key={m.id} className="flex items-center gap-3 px-4 py-3">
              <div className="min-w-0 flex-1">
                <div className="truncate font-medium">{m.email}</div>
                <div className="text-xs text-muted">
                  {m.last_sign_in_at
                    ? `Last signed in ${new Date(m.last_sign_in_at).toLocaleString()}`
                    : `Invited ${new Date(m.invited_at).toLocaleDateString()} · hasn't signed in yet`}
                </div>
              </div>
              {m.id === selfId ? (
                <span className="text-xs text-muted">You</span>
              ) : (
                <button onClick={() => void remove(m)} className="text-xs text-muted hover:text-danger">
                  Remove
                </button>
              )}
            </li>
          ))}
        </ul>
      </section>
    </div>
  );
}
