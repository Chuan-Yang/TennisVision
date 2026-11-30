/** ITF court geometry in meters; origin at the net center, far half = +y. */
export const COURT = {
  length: 23.77,
  doublesWidth: 10.97,
  singlesWidth: 8.23,
  serviceFromNet: 6.4,
};

const BX = COURT.doublesWidth / 2;
const SX = COURT.singlesWidth / 2;
const BY = COURT.length / 2;
const SY = COURT.serviceFromNet;

export const COURT_LINES: [number, number, number, number][] = [
  [-BX, BY, BX, BY],
  [-BX, -BY, BX, -BY],
  [-BX, -BY, -BX, BY],
  [BX, -BY, BX, BY],
  [-SX, -BY, -SX, BY],
  [SX, -BY, SX, BY],
  [-SX, SY, SX, SY],
  [-SX, -SY, SX, -SY],
  [0, -SY, 0, SY],
];

/** Map court meters to a top-down drawing box (far baseline at the top). */
export function courtToBox(
  x: number,
  y: number,
  box: { x: number; y: number; w: number; h: number },
  marginM = 2,
): [number, number] {
  const spanX = COURT.doublesWidth + 2 * marginM;
  const spanY = COURT.length + 2 * marginM;
  const scale = Math.min(box.w / spanX, box.h / spanY);
  const cx = box.x + box.w / 2;
  const cy = box.y + box.h / 2;
  return [cx + x * scale, cy - y * scale];
}
