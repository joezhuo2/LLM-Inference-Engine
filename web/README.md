# Web site

The project site: an overview, the measured results, the kernel stories, the same stories as a book (`/every-byte`), the exercises and a dashboard that replays a recorded serving run or connects to your own `engine serve`. It is a static Next.js export, so it needs no server of its own; the plan and design decisions are in `docs/claude/web_plan.md` and the data formats in `docs/api.md`.

## Run it

```bash
cd web
npm ci
npm run dev
```

`npm run dev`, `npm run build` and `npm run typecheck` first run `scripts/sync-data.mjs`, which reads `../results/` (summary CSVs, `environment.txt`, `traces/*.json`) and the root `results.md`, `profiling.md` and `hardware.md` into `src/data/*.json` and `public/traces/`. Those files are generated and not committed; to show new numbers, rerun `scripts/reproduce.sh` or `engine bench --trace` and rebuild.

`npm run build` writes the site to `out/`. Before a commit: `npm run lint -- --max-warnings=0`, `npm run typecheck` and `npm run build`, the same steps as the `web` CI job.

## The pages

**`/results`** walks through every measurement as a scroll story, with exact values on hover or by keyboard and, on each chart, the GPU, commit, date and command that produced it.

![The results page: tokens per second against max batch, beside the text explaining it](../assets/results.png)

**`/kernels`** has a story page for each kernel and engine technique, including the dead ends, each drawn from recorded data with before and after numbers and links to the source. **`/every-byte`** is the same material as a book you page through, with a review at the end of each chapter, and **`/exercises`** lists the stubs to write yourself against the tests in this repo.

![The paged KV story: a request's block table pointing into the shared pool](../assets/kernel-story.png)

**`/dashboard`** shows the engine serving requests one scheduler step at a time. The X-ray draws it in 3D: the batch moving through the layers, a bar per kernel and layer as tall as its measured GPU time, and the KV blocks filling; click a part for its numbers. The charts view has a batch timeline, the KV block pool and each request's text. By default it replays a recorded run of 24 chat requests; its live mode connects to `engine serve` on your own machine and adds a chat playground.

![The dashboard replaying the recorded run](../assets/dashboard-replay.png)

The numbers cannot drift from the engine's results: the build fails if the CSV medians disagree with `results.md`.

## Add a timeline entry

The timeline on the overview page is one calculating engine, and every entry in `src/content/build-log.ts` changes it. Work that adds something new to the inference engine gets a new part; work that improves something changes the part that already stands for it. An entry touches these files:

| File | What the entry needs there |
|---|---|
| `src/content/build-log.ts` | The entry: branch, date, pull requests, text and bars |
| `src/content/engine-parts.ts` | The part's name, words and notes, its line in `jobs`, and a pick in `tour` if it belongs in the explorer |
| `src/components/engine/steps.ts` | A key in `S` for the branch |
| `src/components/engine/machine.ts` | What the part looks like and how it arrives or changes at `S.<key>`, with an `anchor` for each note |
| `src/components/engine/shots.ts` | Where the camera stands |

The build fails without the words or the job, and `npm test` fails without the key, the change or the camera.

Parts in `machine.ts` are joined into one shape unless told otherwise, so wrap anything that moves on its own in `live()`. Sets drawn with `kit.many` are written again only when something changed: guard the writes with `watch()`, and end with `settle()` if they rest or `flush()` if they move in every frame. Look at the new step in both themes, at 390 px and with reduced motion, and scroll through it in both directions.

## Deploy on Vercel

1. On [vercel.com](https://vercel.com), choose Add New, then Project, and import this GitHub repository (allow the Vercel GitHub app access to it if asked).
2. Under Root Directory choose `web`. Leave the framework preset on Next.js and the build and output settings on their defaults; they come from `package.json` and `next.config.ts`.
3. After the project exists, open Settings, then Build and Deployment. Keep "Include files outside of the Root Directory in the Build Step" on, because the build reads `../results/`, the root `results.md`, `profiling.md` and `hardware.md`, and engine sources, and set Node.js to 22, the version CI uses.
4. Add no environment variables. Vercel sets `VERCEL_PROJECT_PRODUCTION_URL` itself, and `src/app/layout.tsx` uses it for the absolute URLs of the social cards.
5. Deploy. Every push to `main` then redeploys, and pull requests get preview URLs.
6. Open `/`, `/results`, `/kernels`, `/every-byte`, `/exercises` and `/dashboard` on the production URL. The replay needs nothing else.

If Vercel builds from a shallow clone, the dashboard's recording label leaves out the trace's commit; the rest of the label and the commit in the footer come from the data files.

### Live mode from the deployed site

The site is live at https://llm-inference-engine-jz.vercel.app. It is public but the engine stays on your machine, so each visitor's browser connects to their own `localhost`. `engine serve` allows that origin by default (`kDefaultCorsOrigins` in `include/engine/server/cors.h`; a different domain needs `--cors-origin https://<domain>`, which replaces the list):

```bash
build/release/bin/engine serve --model models/tinyllama --graphs
```

Then open `/dashboard`, choose live and connect to `http://localhost:8000`.

An HTTPS page reaching `localhost` needs the browser's local network permission. In Chrome 156 the deployed dashboard connected and streamed a chat answer from a local engine once that permission was granted, and without it Chrome blocked every request; the dashboard then shows a how-to. Other browsers may refuse outright, in which case run the site yourself with `npm run dev`. Never expose or tunnel the server to get around it.
