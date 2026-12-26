"use client";

import clsx from "clsx";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { emptyTiles, type TileValues } from "@/lib/dashboard/stats";
import { useIntroDone } from "@/lib/intro";
import { usePrefersReducedMotion } from "@/lib/reduced-motion";
import { modelShape } from "@/lib/data";
import { type Trace, useLayerTimes, useTrace } from "@/lib/trace";
import { emptyModel, Feed } from "./feed";
import { ReplayPlayer } from "./replay-player";
import { Tiles } from "./tiles";
import { Toggle } from "@/components/kernels/toggle";
import { ConnectBar, ConnectHelp, DEFAULT_URL, LiveBar, useLive } from "./connect";
import { Controls, fullSpeeds } from "./controls";
import { Playground } from "./playground";
import { KvPool, poolWindow } from "./kv-pool";
import { Requests } from "./requests";
import { Timeline } from "./timeline";
import { Xray } from "./xray/xray";

const replayWindows = { rate: "last 1 s of the run", latency: "finished so far" };

const liveWindows = { rate: "engine, last 10 s", latency: "engine, last 60 s" };

const modes = ["replay", "live"];
const views = ["x-ray", "charts"];
const speeds: Record<string, Record<string, number>> = {
  "x-ray": { "1x": 1, "1/10": 0.1, "1/50": 0.02, "1/200": 0.005 },
  charts: fullSpeeds,
};
const startSpeed: Record<string, number> = { "x-ray": 0.02, charts: 1 };

function useReplay(trace: Trace | null, feed: Feed, active: boolean, setTiles: (t: TileValues) => void, rootRef: React.RefObject<HTMLElement | null>) {
  const player = useMemo(() => (trace ? new ReplayPlayer(trace) : null), [trace]);
  const [, setTick] = useState(0);
  const introDone = useIntroDone();
  const reduced = usePrefersReducedMotion();
  const autoplayed = useRef(false);

  useEffect(() => (active ? player?.attach(feed, setTiles, () => setTick((n) => n + 1)) : undefined), [player, feed, active, setTiles]);

  useEffect(() => {
    const root = rootRef.current;
    if (!player || !root) return;
    let inView = true;
    const update = () => player.setVisible(inView && !document.hidden);
    const seen = new IntersectionObserver(([entry]) => {
      inView = entry.isIntersecting;
      update();
    });
    seen.observe(root);
    document.addEventListener("visibilitychange", update);
    return () => {
      seen.disconnect();
      document.removeEventListener("visibilitychange", update);
    };
  }, [player, rootRef]);

  useEffect(() => {
    if (!player || !active || !introDone || autoplayed.current) return;
    autoplayed.current = true;
    if (reduced) player.seekStep(Math.round(player.total / 2));
    else player.play();
  }, [player, active, introDone, reduced]);

  return player;
}

export function Panel({ title, legend, children, className }: { title: string; legend?: React.ReactNode; children: React.ReactNode; className?: string }) {
  return (
    <section aria-label={title} className={clsx("flex min-w-0 flex-col rounded border border-border bg-surface p-3", className)}>
      <div className="mb-2 flex flex-wrap items-baseline justify-between gap-x-3 gap-y-1">
        <h2 className="text-text">{title}</h2>
        {legend}
      </div>
      {children}
    </section>
  );
}

export function Key({ color, label }: { color: string; label: string }) {
  return (
    <span className="flex items-center gap-1.5 text-muted">
      <span aria-hidden className="h-1 w-3 rounded-sm" style={{ background: color }} />
      {label}
    </span>
  );
}

function ReplayCaption({ source }: { source: ReturnType<typeof useLayerTimes> }) {
  if (!source) return <>The batch, its tokens and the KV blocks come from the recording. This build has no kernel profile, so the bars stay flat.</>;
  const { date, commit, gpu, num_requests, request_rate } = source.meta;
  return (
    <>
      The batch, its tokens and the KV blocks come from the recording. The bars are a different run: the median GPU time of each kernel in each layer under nsys on {date.slice(0, 10)}, commit {commit}, {gpu.replace(/^NVIDIA (GeForce )?/, "")}, {num_requests} chat requests at {request_rate}/s without CUDA Graphs. Where the sheet stands inside a step is calculated from both.
    </>
  );
}

function Untimed({ on }: { on: boolean }) {
  return on ? (
    <>Waiting for a timed step. The engine sends one while it serves a request.</>
  ) : (
    <>
      This engine does not time its kernels. Restart it with <code className="rounded bg-bg px-1 py-0.5 font-mono text-text">--layer-times 50</code> to time every kernel in one step out of 50.
    </>
  );
}

export function Dashboard({ label }: { label: string }) {
  const rootRef = useRef<HTMLDivElement>(null);
  const [feed] = useState(() => new Feed(emptyModel()));
  const [mode, setMode] = useState("replay");
  const [tiles, setTiles] = useState<TileValues>(emptyTiles);
  const trace = useTrace();
  const times = useLayerTimes();
  const [view, setView] = useState("x-ray");
  const [failed, setFailed] = useState(false);
  const replaying = mode === "replay";
  const player = useReplay(trace, feed, replaying, setTiles, rootRef);
  const { live, status } = useLive(feed, !replaying, setTiles);
  const maxBatch = replaying ? Number(trace?.meta.max_batch ?? 16) : Number(status.kind === "connected" ? (status.meta?.max_batch ?? 16) : 16);
  const url = status.kind === "idle" ? DEFAULT_URL : status.url;
  const meta = status.kind === "connected" ? status.meta : undefined;
  const layers = Number((!replaying && meta?.layers) || modelShape().layers);

  useEffect(() => player?.setSpeed(startSpeed[view]), [player, view]);

  const flat = useCallback(() => {
    setFailed(true);
    setView("charts");
  }, []);

  const switchMode = (next: string) => {
    if (next === mode) return;
    feed.switchTo(next === "live", emptyModel());
    setTiles(emptyTiles);
    setMode(next);
  };

  return (
    <div ref={rootRef} className="space-y-3 tabular-nums text-xs">
      <div className="flex flex-wrap items-center gap-x-4 gap-y-2">
        <Toggle label="mode" choices={modes} value={mode} onChange={switchMode} />
        <Toggle label="view" choices={views} value={view} onChange={setView} />
        {replaying ? (
          <div className="flex min-w-0 flex-wrap items-center gap-x-2 gap-y-1">
            <span className="rounded border border-warn/40 px-1.5 py-0.5 text-warn">recording</span>
            <span className="text-muted">{label}</span>
          </div>
        ) : (
          <ConnectBar live={live} status={status} />
        )}
      </div>
      {!replaying && <ConnectHelp status={status} />}
      {failed && view === "charts" && <p className="text-muted">This browser could not start the 3D view, so the same run is shown as charts.</p>}
      <Tiles tiles={tiles} windows={replaying ? replayWindows : liveWindows} />
      <div className="grid gap-2 md:grid-cols-2 lg:grid-cols-3">
        {view === "x-ray" ? (
          <Xray
            key={`${mode} ${layers}`}
            feed={feed}
            times={replaying ? times : null}
            layers={layers}
            highWater={replaying ? (player?.highWater ?? 0) : 0}
            speed={replaying ? (player?.speed ?? 1) : 1}
            caption={replaying ? <ReplayCaption source={times} /> : <>Every part follows the engine&apos;s own step stream. The bars show the last step it timed.</>}
            untimed={replaying ? <>No kernel profile in this build.</> : <Untimed on={Number(meta?.layer_times ?? 0) > 0} />}
            onFail={flat}
          />
        ) : (
          <>
        <Panel
          title="batch timeline"
          legend={
            <span className="flex gap-3">
              <Key color="var(--series-2)" label="prefill" />
              <Key color="var(--series-1)" label="decode" />
            </span>
          }
        >
          <div className="h-72 lg:h-[20rem]">
            <Timeline feed={feed} maxBatch={maxBatch} />
          </div>
        </Panel>
        <Panel title="KV block pool" legend={<span className="text-muted">a color per request</span>}>
          <div className="h-72 lg:h-[20rem]">
            <KvPool key={mode} feed={feed} minWindow={replaying ? poolWindow(player?.highWater ?? 0) : poolWindow(0)} />
          </div>
        </Panel>
          </>
        )}
        {replaying ? view === "charts" && (
          <Panel title="requests" legend={<span className="text-muted">one lane per color</span>} className="md:col-span-2 lg:col-span-1">
            <div className="lg:h-[20rem]">
              <Requests feed={feed} total={trace?.requests.length ?? 0} />
            </div>
          </Panel>
        ) : (
          <Panel key="chat" title="chat" legend={<span className="text-muted">streams from the engine</span>} className={clsx("md:col-span-2", view === "x-ray" ? "lg:col-span-3" : "lg:col-span-1")}>
            <div className="h-[22rem] lg:h-[20rem]">
              <Playground feed={feed} url={url} connected={status.kind === "connected"} />
            </div>
          </Panel>
        )}
      </div>
      {replaying ? <Controls player={player} feed={feed} speeds={speeds[view]} /> : <LiveBar feed={feed} status={status} />}
    </div>
  );
}
