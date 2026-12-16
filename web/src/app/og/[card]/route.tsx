import { deadEnds } from "@/content/dead-ends";
import { cpuCount, exercises, numpyCount } from "@/content/exercises";
import { kernelStories, kernelStory } from "@/content/kernels";
import { glossaryEntries } from "@/lib/glossary";
import { headlineStats } from "@/lib/data";
import { ogCard } from "@/lib/og";

export const dynamic = "force-static";
export const dynamicParams = false;

export function generateStaticParams() {
  return ["overview", "results", "dead-ends", "glossary", "exercises", ...kernelStories.map((k) => k.slug)].map((name) => ({ card: `${name}.png` }));
}

export async function GET(_request: Request, { params }: { params: Promise<{ card: string }> }) {
  const name = (await params).card.replace(/\.png$/, "");
  const story = kernelStory(name);
  if (name === "dead-ends") {
    return ogCard({
      eyebrow: "kernels / dead ends",
      title: "what didn't work",
      text: "The changes that did not do what they were meant to, with the measurement that showed it and what was kept.",
      stats: [{ label: "dead ends, each with its source", value: String(deadEnds.length) }],
    });
  }
  if (name === "glossary") {
    return ogCard({
      eyebrow: "kernels / glossary",
      title: "glossary",
      text: "Every term the chapters explain on hover, with what it stands for, why it matters here and the chapter that first uses it.",
      stats: [{ label: "terms", value: String(glossaryEntries.length) }],
    });
  }
  if (name === "exercises") {
    return ogCard({
      eyebrow: "exercises",
      title: "rebuild it yourself",
      text: "Check out the commit where each stub landed, make its tests pass, then compare with the code that shipped.",
      stats: [
        { label: "exercises", value: String(exercises.length) },
        { label: "run on a CPU", value: String(cpuCount()) },
        { label: "with a NumPy version", value: String(numpyCount()) },
      ],
    });
  }
  if (name === "results") {
    return ogCard({
      eyebrow: "results",
      title: "results",
      text: "Throughput, time per token, the decode step profile and the roofline, against HuggingFace and llama.cpp.",
      stats: headlineStats().slice(0, 3),
    });
  }
  if (!story) {
    return ogCard({
      eyebrow: "overview",
      title: "llm-inference-engine",
      text: "An inference engine for TinyLlama and Qwen2.5, written from scratch in C++ and CUDA: paged KV cache, continuous batching, CUDA Graphs.",
      stats: headlineStats().slice(0, 3),
    });
  }
  return ogCard({
    eyebrow: `kernels / ${String(story.index).padStart(2, "0")}`,
    title: story.title,
    text: story.short,
    stats: [{ label: story.headline.label, value: story.headline.value }],
  });
}
