import compareJson from "@/data/compare.json";
import { repoUrl } from "@/content/build-log";
import { format } from "@/lib/data";

type Cell = { median: number; min: number; max: number; runs: number } | null;
type BySystem<T> = Record<string, T>;
type Summary = {
  environment: { date: string; commit: string; gpu: string; vllm: string; sglang: string; power_scheme: string; runs: number };
  systems: string[];
  t1: BySystem<Record<string, { output_throughput: Cell; tpot_s_p50: Cell }>>;
  t2: BySystem<Record<string, Record<"output_throughput" | "ttft_s_p50" | "ttft_s_p99" | "tpot_s_p50" | "tpot_s_p99" | "goodput", Cell>>>;
  t3: BySystem<Cell>;
  t4: BySystem<Record<"default" | "nocache", { ttft_s_p50: Cell }>>;
  t5: BySystem<Record<"long_ttft_s" | "gap_s_p99" | "gap_s_max", Cell>>;
  t6: BySystem<Record<"kv_tokens" | "peak_running" | "preemptions" | "footprint_mib", Cell>>;
  t7: BySystem<Record<"ready_s" | "load_s" | "graphs_s", Cell>>;
};

const summary = (Object.keys(compareJson).length ? compareJson : null) as unknown as Summary | null;
const label: Record<string, string> = { engine: "engine", vllm: "vLLM", sglang: "SGLang" };

function v(cell: Cell | undefined, scale = 1, digits = 1): string {
  return cell ? format(cell.median * scale, digits) : "n/a";
}

function Table({ head, rows }: { head: string[]; rows: (string | number)[][] }) {
  return (
    <div className="overflow-x-auto rounded border border-border">
      <table className="w-full min-w-[36rem] tabular-nums text-sm">
        <thead className="bg-surface text-left text-muted">
          <tr>
            {head.map((h, i) => (
              <th key={h} className={i === 0 ? "px-3 py-2 font-normal" : "whitespace-nowrap px-3 py-2 text-right font-normal"}>
                {h}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((row) => (
            <tr key={row.join("|")} className="border-t border-border">
              {row.map((cell, i) => (
                <td key={i} className={i === 0 ? (cell === "engine" ? "px-3 py-2 text-accent" : "px-3 py-2") : "px-3 py-2 text-right"}>
                  {cell}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function Test({ n, title, note, children }: { n: number; title: string; note: string; children: React.ReactNode }) {
  return (
    <div className="space-y-3">
      <h3 className="text-lg text-text">
        {n}. {title}
      </h3>
      <p className="max-w-2xl text-sm text-muted">{note}</p>
      {children}
    </div>
  );
}

export function Comparison() {
  const s = summary;
  return (
    <section aria-labelledby="compare" className="space-y-8">
      <div className="space-y-4">
        <h2 id="compare" className="font-serif text-3xl text-text">
          against vLLM and SGLang
        </h2>
        <p className="max-w-2xl text-muted">
          Seven tests, one Python client streaming token ids to all three servers over HTTP, TinyLlama in BF16, 0.7 of the GPU&apos;s memory each.
          {s
            ? ` Measured ${s.environment.date.slice(0, 10)} at commit ${s.environment.commit}, vLLM ${s.environment.vllm.split(" ")[0]}, SGLang ${s.environment.sglang.split(" ")[0]}, ${s.environment.power_scheme} power plan, median of ${s.environment.runs} runs.`
            : " Not measured yet."}{" "}
          Method and caveats in{" "}
          <a href={`${repoUrl}/blob/main/docs/comparison.md`} className="link-underline text-accent">
            docs/comparison.md
          </a>
          .
        </p>
      </div>
      {s && (
        <>
          <Test n={1} title="throughput at concurrency 1, 4, 16 and 64" note="64 prompt and 64 output tokens per request, output tokens per second with C requests in flight.">
            <Table
              head={["system", "1", "4", "16", "64"]}
              rows={s.systems.map((sy) => [label[sy], ...["1", "4", "16", "64"].map((c) => v(s.t1[sy][c]?.output_throughput))])}
            />
          </Test>
          <Test n={2} title="serving under load" note="Poisson arrivals, 16 to 512 prompt and 16 to 256 output tokens. Goodput: requests per second with TTFT at most 500 ms and TPOT at most 50 ms.">
            <Table
              head={["system", "req/s", "TTFT p50 ms", "TTFT p99 ms", "TPOT p50 ms", "TPOT p99 ms", "goodput req/s"]}
              rows={Object.keys(s.t2[s.systems[0]]).flatMap((q) =>
                s.systems.map((sy) => {
                  const c = s.t2[sy][q];
                  return [label[sy], q, v(c.ttft_s_p50, 1e3, 0), v(c.ttft_s_p99, 1e3, 0), v(c.tpot_s_p50, 1e3), v(c.tpot_s_p99, 1e3), v(c.goodput, 1, 2)];
                }),
              )}
            />
          </Test>
          <Test n={3} title="a long prompt" note="Time to the first token of a 2,040-token prompt, one request at a time.">
            <Table head={["system", "TTFT ms"]} rows={s.systems.map((sy) => [label[sy], v(s.t3[sy], 1e3)])} />
          </Test>
          <Test n={4} title="a shared system prompt" note="32 requests at 2 per second sharing a 1,024-token prefix, each with 64 tokens of its own.">
            <Table
              head={["system", "cache off TTFT p50 ms", "cache on TTFT p50 ms"]}
              rows={s.systems.map((sy) => [label[sy], v(s.t4[sy].nocache.ttft_s_p50, 1e3), v(s.t4[sy].default.ttft_s_p50, 1e3)])}
            />
          </Test>
          <Test n={5} title="a long prompt arriving mid-answer" note="A 1,917-token prompt arrives while 15 short requests decode; token budget 512 in all three. Gaps between the short requests' tokens.">
            <Table
              head={["system", "long prompt TTFT ms", "gap p99 ms", "largest gap ms"]}
              rows={s.systems.map((sy) => [label[sy], v(s.t5[sy].long_ttft_s, 1e3, 0), v(s.t5[sy].gap_s_p99, 1e3), v(s.t5[sy].gap_s_max, 1e3, 0)])}
            />
          </Test>
          <Test n={6} title="requests running at once" note="192 requests of 1,536 prompt and 256 output tokens at once, room for 256 sequences, 0.7 of the memory.">
            <Table
              head={["system", "KV tokens", "VRAM GiB", "peak running", "preemptions"]}
              rows={s.systems.map((sy) => [label[sy], v(s.t6[sy].kv_tokens, 1, 0), v(s.t6[sy].footprint_mib, 1 / 1024, 2), v(s.t6[sy].peak_running, 1, 0), v(s.t6[sy].preemptions, 1, 0)])}
            />
          </Test>
          <Test n={7} title="startup" note="Launch to the first answered request, warm compile caches; weights and graph times from each server's log.">
            <Table
              head={["system", "ready s", "weights s", "graphs and compile s"]}
              rows={s.systems.map((sy) => [label[sy], v(s.t7[sy].ready_s), v(s.t7[sy].load_s), v(s.t7[sy].graphs_s)])}
            />
          </Test>
        </>
      )}
    </section>
  );
}
