"use client";

import { forwardRef, useEffect, useImperativeHandle, useRef } from "react";

import type { Analysis } from "@/lib/api";
import { COURT_LINES, courtToBox } from "@/lib/court";
import { rallyAt, sortedRallies } from "@/lib/rallies";
import { PLAYER_COLOR, PLAYER_LABEL, speedColor } from "@/lib/stats";

export interface Overlays {
  marks: boolean;
  minimap: boolean;
  shotCard: boolean;
  rally: boolean;
}

export interface PlayerHandle {
  seek: (t: number) => void;
}

interface Props {
  src: string;
  analysis: Analysis;
  overlays: Overlays;
}

const SHOT_CARD_S = 2.5;
const FRESH_BOUNCE_S = 1.2;
const MARK_S = 1.5;
const MARK_FADE_S = 0.5;
const IN_COLOR = "#e4ff3a";
const OUT_COLOR = "#ff5a4f";
const MIN_CAMERA_M = 0.5;
const MAX_CAMERA_M = 15;

/** Video with overlays drawn on a canvas each frame from the analysis JSON. */
const Player = forwardRef<PlayerHandle, Props>(function Player({ src, analysis, overlays }, ref) {
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const overlaysRef = useRef(overlays);
  overlaysRef.current = overlays;

  useImperativeHandle(ref, () => ({
    seek: (t: number) => {
      const v = videoRef.current;
      if (!v) return;
      v.currentTime = Math.max(0, t);
      void v.play();
    },
  }));

  useEffect(() => {
    const video = videoRef.current;
    const canvas = canvasRef.current;
    if (!video || !canvas) return;
    let raf = 0;
    let stopped = false;

    const draw = () => {
      if (stopped) return;
      const rect = video.getBoundingClientRect();
      const dpr = window.devicePixelRatio || 1;
      if (canvas.width !== Math.round(rect.width * dpr) || canvas.height !== Math.round(rect.height * dpr)) {
        canvas.width = Math.round(rect.width * dpr);
        canvas.height = Math.round(rect.height * dpr);
      }
      const ctx = canvas.getContext("2d");
      if (ctx) {
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        ctx.clearRect(0, 0, rect.width, rect.height);
        const box = videoBox(video, rect.width, rect.height);
        drawOverlays(ctx, box, video.currentTime, analysis, overlaysRef.current);
      }
      raf = requestAnimationFrame(draw);
    };
    raf = requestAnimationFrame(draw);
    return () => {
      stopped = true;
      cancelAnimationFrame(raf);
    };
  }, [analysis]);

  return (
    <div className="relative overflow-hidden rounded-xl bg-black">
      <video ref={videoRef} src={src} controls playsInline className="block aspect-video w-full" />
      <canvas ref={canvasRef} className="pointer-events-none absolute inset-0 h-full w-full" />
    </div>
  );
});

export default Player;

interface Box {
  x: number;
  y: number;
  w: number;
  h: number;
}

/** Where the picture sits inside the <video> element (object-fit: contain). */
function videoBox(video: HTMLVideoElement, w: number, h: number): Box {
  const vw = video.videoWidth || 16;
  const vh = video.videoHeight || 9;
  const scale = Math.min(w / vw, h / vh);
  const bw = vw * scale;
  const bh = vh * scale;
  return { x: (w - bw) / 2, y: (h - bh) / 2, w: bw, h: bh };
}

function roundRect(ctx: CanvasRenderingContext2D, x: number, y: number, w: number, h: number, r: number) {
  ctx.beginPath();
  ctx.roundRect(x, y, w, h, r);
}

/** Size of the frames the pipeline analyzed, whose pixels the bounces are in. */
function analyzedSize(a: Analysis): { width: number; height: number } | null {
  const s = a.setup ?? a.video;
  return s && s.width > 0 && s.height > 0 ? { width: s.width, height: s.height } : null;
}

/** A court fit that puts the camera where no tripod is: the bounce pixels can't be trusted. */
function courtFitLooksWrong(a: Analysis): boolean {
  const h = a.setup?.camera_height_m;
  return h == null || h < MIN_CAMERA_M || h > MAX_CAMERA_M;
}

/**
 * A ring on the court where the ball was seen touching it, for a moment after each bounce.
 * Extra to the bounce map, which stays the record: bounces the camera did not see
 * (predicted) or that we cannot place in the picture simply get no ring.
 */
function drawBounceMarks(ctx: CanvasRenderingContext2D, box: Box, t: number, a: Analysis) {
  const size = analyzedSize(a);
  if (!size || courtFitLooksWrong(a) || Math.abs(size.width / size.height - box.w / box.h) > 0.02) return;
  const sx = box.w / size.width;
  const sy = box.h / size.height;
  for (const b of a.bounces) {
    if (b.t > t) break;
    const age = t - b.t;
    if (age > MARK_S || b.result === "net" || b.predicted) continue;
    if (b.img_x == null || b.img_y == null || b.img_x < 0 || b.img_y < 0) continue;
    if (b.img_x > size.width || b.img_y > size.height) continue;
    const x = box.x + b.img_x * sx;
    const y = box.y + b.img_y * sy;
    // Perspective: rings shrink and flatten toward the far baseline.
    const depth = Math.min(1, Math.max(0, b.img_y / size.height));
    const rx = box.w * (0.008 + 0.014 * depth) * (1 + 0.6 * Math.max(0, 1 - age / 0.25));
    const ry = rx * (0.3 + 0.2 * depth);
    const out = b.result === "out";
    const color = out ? OUT_COLOR : IN_COLOR;
    const alpha = age > MARK_S - MARK_FADE_S ? (MARK_S - age) / MARK_FADE_S : 1;
    ctx.save();
    ctx.globalAlpha = alpha;
    ctx.beginPath();
    ctx.ellipse(x, y, rx, ry, 0, 0, Math.PI * 2);
    const width = Math.max(2, box.w * 0.0025);
    ctx.strokeStyle = "rgba(0,0,0,0.55)";
    ctx.lineWidth = width + 2;
    ctx.stroke();
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    ctx.stroke();
    if (!out) {
      ctx.globalAlpha = alpha * 0.3;
      ctx.fillStyle = color;
      ctx.fill();
    } else {
      ctx.globalAlpha = alpha;
      ctx.font = `700 ${Math.max(11, Math.round(box.w * 0.013))}px system-ui, sans-serif`;
      ctx.textAlign = "center";
      ctx.lineWidth = 3;
      ctx.strokeStyle = "rgba(0,0,0,0.6)";
      ctx.strokeText("OUT", x, y - ry - 4);
      ctx.fillStyle = OUT_COLOR;
      ctx.fillText("OUT", x, y - ry - 4);
    }
    ctx.restore();
  }
}

function drawOverlays(ctx: CanvasRenderingContext2D, box: Box, t: number, a: Analysis, show: Overlays) {
  if (show.marks) drawBounceMarks(ctx, box, t, a);
  const pad = Math.max(8, box.w * 0.012);
  const mapW = Math.max(90, box.w * 0.11);
  const mapH = mapW * 1.75;
  const mapX = box.x + box.w - mapW - pad;
  const mapY = box.y + pad;

  if (show.minimap) {
    ctx.fillStyle = "rgba(20,22,26,0.78)";
    roundRect(ctx, mapX, mapY, mapW, mapH, 8);
    ctx.fill();
    const court = { x: mapX + 6, y: mapY + 6, w: mapW - 12, h: mapH - 12 };
    ctx.strokeStyle = "rgba(235,235,235,0.85)";
    ctx.lineWidth = 1;
    for (const [x1, y1, x2, y2] of COURT_LINES) {
      const [ax, ay] = courtToBox(x1, y1, court);
      const [bx, by] = courtToBox(x2, y2, court);
      ctx.beginPath();
      ctx.moveTo(ax, ay);
      ctx.lineTo(bx, by);
      ctx.stroke();
    }
    const [nx1, ny] = courtToBox(-6.4, 0, court);
    const [nx2] = courtToBox(6.4, 0, court);
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(nx1, ny);
    ctx.lineTo(nx2, ny);
    ctx.stroke();

    const r = Math.max(2.5, mapW * 0.035);
    // Only the current rally's landings: the map clears when the next rally starts.
    const rallies = sortedRallies(a);
    const current = rallyAt(rallies, t);
    for (const b of a.bounces) {
      if (b.t > t) break;
      if (rallies.length && rallyAt(rallies, b.t) !== current) continue;
      const [x, y] = courtToBox(b.court_x, b.court_y, court);
      const color = speedColor(b.speed_kmh);
      const fresh = t - b.t < FRESH_BOUNCE_S;
      ctx.beginPath();
      ctx.arc(x, y, fresh ? r * 1.8 : r, 0, Math.PI * 2);
      if (b.predicted) {
        // Bounce hidden from the camera: lighter, with a dashed outline.
        ctx.save();
        ctx.setLineDash([2, 2]);
        ctx.strokeStyle = color;
        ctx.lineWidth = 1.5;
        if (b.result === "in") {
          ctx.globalAlpha = 0.45;
          ctx.fillStyle = color;
          ctx.fill();
          ctx.globalAlpha = 1;
        }
        ctx.stroke();
        ctx.restore();
      } else if (b.result === "in") {
        ctx.fillStyle = color;
        ctx.fill();
      } else {
        ctx.strokeStyle = color;
        ctx.lineWidth = 1.5;
        ctx.stroke();
      }
    }
  }

  let cardY = show.minimap ? mapY + mapH + 6 : mapY;
  if (show.shotCard) {
    const shot = [...a.shots].reverse().find((s) => s.hit_t <= t && t - s.hit_t < SHOT_CARD_S);
    if (shot) {
      const h = Math.max(38, mapW * 0.42);
      ctx.fillStyle = "rgba(20,22,26,0.78)";
      roundRect(ctx, mapX, cardY, mapW, h, 8);
      ctx.fill();
      ctx.fillStyle = PLAYER_COLOR[shot.hitter];
      ctx.font = `600 ${Math.round(h * 0.26)}px system-ui, sans-serif`;
      ctx.fillText(PLAYER_LABEL[shot.hitter], mapX + 8, cardY + h * 0.38);
      ctx.fillStyle = "#fff";
      ctx.font = `700 ${Math.round(h * 0.36)}px system-ui, sans-serif`;
      ctx.fillText(`${Math.round(shot.speed_kmh)} km/h`, mapX + 8, cardY + h * 0.82);
      cardY += h + 6;
    }
  }

  if (show.rally) {
    const rally = a.rallies.find((r) => r.start_t <= t && t <= r.end_t);
    if (rally) {
      const label = `Rally ${rally.index + 1}/${a.rallies.length} · ${rally.shots} shots`;
      ctx.font = `600 ${Math.max(12, Math.round(box.w * 0.014))}px system-ui, sans-serif`;
      const w = ctx.measureText(label).width + 16;
      const h = Math.max(24, box.w * 0.024);
      ctx.fillStyle = "rgba(20,22,26,0.78)";
      roundRect(ctx, box.x + pad, box.y + pad, w, h, h / 2);
      ctx.fill();
      ctx.fillStyle = "#fff";
      ctx.fillText(label, box.x + pad + 8, box.y + pad + h * 0.68);
    }
  }
}
