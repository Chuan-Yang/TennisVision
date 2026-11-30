import type { SetupReport } from "@/lib/api";

/** How the recording compares with the setup the analysis is built for. */
export default function SetupCard({ setup }: { setup: SetupReport }) {
  if (!setup.issues.length) return null;
  const facts = [
    `${Math.round(setup.fps)} fps`,
    `${setup.width}x${setup.height}`,
    setup.camera_height_m != null ? `camera ~${setup.camera_height_m.toFixed(1)} m high` : null,
    setup.camera_behind_baseline_m != null
      ? `${setup.camera_behind_baseline_m.toFixed(1)} m behind the baseline`
      : null,
  ].filter(Boolean);
  return (
    <div className="rounded-xl border border-line bg-panel p-4">
      <h3 className="text-sm font-semibold">Recording setup</h3>
      <p className="mt-1 text-xs text-muted">{facts.join(" · ")}</p>
      <ul className="mt-3 space-y-2 text-sm">
        {setup.issues.map((i) => (
          <li key={i.code} className="flex gap-2">
            <span
              className={`mt-1.5 h-2 w-2 shrink-0 rounded-full ${i.severity === "warning" ? "bg-danger" : "bg-ball"}`}
              aria-label={i.severity}
            />
            <span>{i.message}</span>
          </li>
        ))}
      </ul>
      <p className="mt-3 text-xs text-muted">
        Fixing these improves landing spots, speeds and rally counts on your next upload.
      </p>
    </div>
  );
}
