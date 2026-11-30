import type { Bounce } from "@/lib/api";
import { COURT_LINES, courtToBox } from "@/lib/court";
import { speedColor } from "@/lib/stats";

/** Static top-down bounce map for the whole session. */
export default function CourtMap({ bounces, onSelect }: { bounces: Bounce[]; onSelect?: (t: number) => void }) {
  const box = { x: 0, y: 0, w: 160, h: 300 };
  return (
    <svg viewBox="0 0 160 300" className="mx-auto h-auto w-full max-w-[220px]" role="img" aria-label="Bounce map">
      <rect x="0" y="0" width="160" height="300" rx="10" className="fill-[#1d3b2f]" />
      {COURT_LINES.map(([x1, y1, x2, y2], i) => {
        const [ax, ay] = courtToBox(x1, y1, box);
        const [bx, by] = courtToBox(x2, y2, box);
        return <line key={i} x1={ax} y1={ay} x2={bx} y2={by} stroke="#e8ece9" strokeWidth={1} />;
      })}
      {(() => {
        const [ax, ay] = courtToBox(-6.4, 0, box);
        const [bx] = courtToBox(6.4, 0, box);
        return <line x1={ax} y1={ay} x2={bx} y2={ay} stroke="#e8ece9" strokeWidth={2} />;
      })()}
      {bounces.map((b) => {
        const [x, y] = courtToBox(b.court_x, b.court_y, box);
        const color = speedColor(b.speed_kmh);
        return (
          <circle
            key={`${b.frame}-${b.court_x}`}
            cx={x}
            cy={y}
            r={4}
            fill={b.result === "in" ? color : "none"}
            fillOpacity={b.predicted ? 0.45 : 1}
            stroke={color}
            strokeWidth={1.5}
            strokeDasharray={b.predicted ? "2 1.5" : undefined}
            className={onSelect ? "cursor-pointer" : undefined}
            onClick={onSelect ? () => onSelect(Math.max(0, b.t - 2)) : undefined}
          >
            <title>
              {`${b.result === "net" ? "Net" : b.result === "in" ? "In" : "Out"} at ${b.t.toFixed(1)}s` +
                (b.speed_kmh != null ? ` · ${Math.round(b.speed_kmh)} km/h` : "") +
                (b.predicted ? " · predicted (bounce hidden)" : "")}
            </title>
          </circle>
        );
      })}
    </svg>
  );
}
