import { notFound } from "next/navigation";

import InviteManager from "@/components/InviteManager";
import { currentUser, isAdmin } from "@/lib/supabase/server";

export default async function AdminPage() {
  const user = await currentUser();
  if (!user || !isAdmin(user)) notFound();
  return <InviteManager selfId={user.id} />;
}
