import type { Analysis } from "./api";

export type Player = "near" | "far";

export const PLAYER_LABEL: Record<Player, string> = {
  near: "Near player",
  far: "Far player",
};

/** Bounce colors by who hit the shot: near player's shots land on the far half. */
export const PLAYER_COLOR: Record<Player, string> = {
  near: "#a3e635",
  far: "#fb923c",
};

/** Ball-mark colors by shot speed. */
export const SPEED_BANDS = [
  { label: "< 30 km/h", color: "#ffffff", max: 30 },
  { label: "30–70 km/h", color: "#4ade80", max: 70 },
  { label: "> 70 km/h", color: "#fb923c", max: Infinity },
] as const;
export const NO_SPEED_COLOR = "#9ca3af";

export function speedColor(kmh: number | null | undefined): string {
  if (kmh == null) return NO_SPEED_COLOR;
  return (SPEED_BANDS.find((b) => kmh < b.max) ?? SPEED_BANDS[SPEED_BANDS.length - 1]).color;
}

export interface PlayerStats {
  shotsWithSpeed: number;
  avgKmh: number | null;
  maxKmh: number | null;
  bouncesIn: number;
  bouncesOut: number;
  nets: number;
}

export function hitterOfBounce(half: "near" | "far"): Player {
  return half === "far" ? "near" : "far";
}

export function playerStats(a: Analysis, player: Player): PlayerStats {
  const speeds = a.shots.filter((s) => s.hitter === player).map((s) => s.speed_kmh);
  const bounces = a.bounces.filter((b) => hitterOfBounce(b.half) === player);
  return {
    shotsWithSpeed: speeds.length,
    avgKmh: speeds.length ? Math.round(speeds.reduce((x, y) => x + y, 0) / speeds.length) : null,
    maxKmh: speeds.length ? Math.round(Math.max(...speeds)) : null,
    bouncesIn: bounces.filter((b) => b.result === "in").length,
    bouncesOut: bounces.filter((b) => b.result === "out").length,
    nets: bounces.filter((b) => b.result === "net").length,
  };
}

export function formatTime(t: number): string {
  const m = Math.floor(t / 60);
  const s = Math.floor(t % 60);
  return `${m}:${s.toString().padStart(2, "0")}`;
}
