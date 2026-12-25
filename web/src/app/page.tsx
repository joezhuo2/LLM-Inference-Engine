import { BuildTimeline } from "@/components/build-timeline";
import { Hero } from "@/components/hero";
import { Scramble } from "@/components/scramble";
import { Glossed } from "@/components/glossed";
import { buildWeeks } from "@/content/build-log";

export default function Overview() {
  return (
    <>
      <Hero next={{ href: "#built", label: "how it was built" }} />
      <section id="built" aria-labelledby="built-heading" className="scroll-mt-16 pt-20">
        <div className="mx-auto w-full max-w-5xl px-4 sm:px-6">
          <div className="space-y-3">
            <h2 id="built-heading" className="font-serif text-4xl leading-tight sm:text-5xl">
              <Scramble text="built from scratch" trigger="view" durationMs={1000} />
            </h2>
            <Glossed><p className="max-w-2xl text-muted">
              {buildWeeks[0].toUpperCase() + buildWeeks.slice(1)}, one pull request at a time: from summing a vector on the GPU to beating llama.cpp. Every
              step was checked against a slower version that was already known to be right.
            </p></Glossed>
          </div>
        </div>
        <BuildTimeline />
      </section>
    </>
  );
}
