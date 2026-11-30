"use client";

import { useRouter } from "next/navigation";

import { browserSupabase } from "@/lib/supabase/browser";

export default function SignOut() {
  const router = useRouter();
  return (
    <button
      onClick={async () => {
        await browserSupabase().auth.signOut();
        router.replace("/login");
        router.refresh();
      }}
      className="text-sm text-muted hover:text-foreground"
    >
      Sign out
    </button>
  );
}
