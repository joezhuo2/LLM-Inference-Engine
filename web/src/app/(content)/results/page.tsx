import type { Metadata } from "next";
import { PageTitle } from "@/components/page-title";
import { PageTransition } from "@/components/page-transition";
import { ResultsStory } from "@/components/results/story";
import { repoUrl } from "@/content/build-log";
import { benchRun } from "@/content/results";
import { ogImage } from "@/lib/og";
import { Glossed } from "@/components/glossed";

const description = "Throughput, time per token, the decode step profile and the roofline of the engine against HuggingFace and llama.cpp, serving under load against vLLM, and seven tests against vLLM and SGLang, all measured on one laptop GPU.";

export const metadata: Metadata = {
  title: "results",
  description,
  openGraph: { siteName: "llm-inference-engine", type: "article", title: "results · llm-inference-engine", description, images: [ogImage("results", "results: the engine against HuggingFace and llama.cpp")] },
};

export default function Results() {
  return (
    <PageTransition>
      <div className="space-y-20">
        <header className="space-y-4">
          <PageTitle text="results" />
          <Glossed><p className="max-w-2xl text-muted">
            What the engine measures on {benchRun.gpu}, against HuggingFace transformers and llama.cpp, under load against
            vLLM, and in seven tests against vLLM and SGLang. Scroll through the
            steps; hover or focus a chart for its exact values. Every number is read from <code className="font-mono text-text">results/</code> and{" "}
            <a href={`${repoUrl}/blob/main/results.md`} className="link-underline text-accent">
              results.md
            </a>{" "}
            when the site is built.
          </p></Glossed>
        </header>
        <ResultsStory />
      </div>
    </PageTransition>
  );
}
