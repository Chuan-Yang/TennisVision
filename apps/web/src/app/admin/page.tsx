import { notFound } from "next/navigation";

import InviteManager from "@/components/InviteManager";
import { formatGB, STORAGE_CAP_BYTES, storageUsed } from "@/lib/quota";
import { currentUser, isAdmin } from "@/lib/supabase/server";

export default async function AdminPage() {
  const user = await currentUser();
  if (!user || !isAdmin(user)) notFound();
  const used = await storageUsed();
  const pct = Math.min(100, (used / STORAGE_CAP_BYTES) * 100);
  return (
    <div className="space-y-6">
      <section className="rounded-xl border border-line bg-panel p-5">
        <div className="flex items-baseline justify-between">
          <h2 className="text-lg font-semibold">Video storage</h2>
          <span className="text-sm text-muted">
            {formatGB(used)} of {formatGB(STORAGE_CAP_BYTES)}
          </span>
        </div>
        <div className="mt-3 h-2 w-full overflow-hidden rounded bg-line">
          <div className="h-full bg-accent" style={{ width: `${pct}%` }} />
        </div>
        <p className="mt-2 text-xs text-muted">
          First 10 GB free, then about $0.015 per GB per month (at most about $9/month at the cap). Uploads stop at the
          cap. Videos are compressed to 720p after analysis.
        </p>
      </section>
      <InviteManager selfId={user.id} />
    </div>
  );
}
