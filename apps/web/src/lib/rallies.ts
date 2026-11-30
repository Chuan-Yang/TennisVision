import type { Analysis, Bounce, Rally } from "@/lib/api";

/**
 * The session split into rally segments: each runs from a rally's start to the next
 * rally's start, so a rally's last landing (or net ball) after its end time still counts.
 * Returns the position in `rallies` (sorted by start), or -1 before the first rally.
 */
export function rallyAt(rallies: Rally[], t: number): number {
  let found = -1;
  for (let i = 0; i < rallies.length; i++) {
    if (rallies[i].start_t <= t) found = i;
    else break;
  }
  return found;
}

export function sortedRallies(a: Analysis): Rally[] {
  return [...a.rallies].sort((x, y) => x.start_t - y.start_t);
}

export function bouncesInRally(a: Analysis, rallies: Rally[], position: number): Bounce[] {
  return a.bounces.filter((b) => rallyAt(rallies, b.t) === position);
}
