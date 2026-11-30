import type { Metadata } from "next";
import { Geist, Geist_Mono } from "next/font/google";
import Link from "next/link";

import SignOut from "@/components/SignOut";
import { currentUser, isAdmin } from "@/lib/supabase/server";

import "./globals.css";

const geistSans = Geist({ variable: "--font-geist-sans", subsets: ["latin"] });
const geistMono = Geist_Mono({ variable: "--font-geist-mono", subsets: ["latin"] });

export const metadata: Metadata = {
  title: "TennisVision",
  description: "Shot speed, bounce map, rallies and highlights from one camera.",
};

export default async function RootLayout({ children }: LayoutProps<"/">) {
  const user = await currentUser();
  return (
    <html lang="en" className={`${geistSans.variable} ${geistMono.variable} h-full antialiased`}>
      <body className="min-h-full flex flex-col">
        <header className="border-b border-line">
          <div className="mx-auto flex max-w-6xl items-center gap-3 px-4 py-3">
            <Link href="/" className="flex items-center gap-2 font-semibold tracking-tight">
              <span className="inline-block h-3 w-3 rounded-full bg-ball" aria-hidden />
              TennisVision
            </Link>
            {user && (
              <nav className="ml-auto flex items-center gap-4">
                {isAdmin(user) && (
                  <Link href="/admin" className="text-sm text-muted hover:text-foreground">
                    Invites
                  </Link>
                )}
                <span className="hidden text-sm text-muted sm:inline">{user.email}</span>
                <SignOut />
              </nav>
            )}
          </div>
        </header>
        <main className="mx-auto w-full max-w-6xl flex-1 px-4 py-6">{children}</main>
      </body>
    </html>
  );
}
