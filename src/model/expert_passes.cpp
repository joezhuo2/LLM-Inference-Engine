#include "engine/model/expert_passes.h"

#include <stdexcept>

namespace engine {

/*
TODO(JOE): read every expert once per chunk of a prompt (plan_expert_passes)

Purpose. Issue #252. A layer of DeepSeek V4.1 Flash has 384 experts and every token runs 6 of them. Only a few fit in VRAM; the others are read from RAM or disk, and that read is the time. Token by token, a prompt of 512 tokens asks for 3,072 experts per layer, most of them again and again, and a small cache keeps throwing out what the next token needs. Taken as one chunk, all the rows of an expert run together, so each of the 384 is read at most once. The chunk already comes sorted by expert (plan_experts, include/engine/model/expert_plan.h). This function decides in which order the experts are read, into which slot of the cache, and when each one runs.

Interface. Declared in include/engine/model/expert_passes.h. plan is what plan_experts returned for the chunk; expert e has plan.begin[e + 1] - plan.begin[e] rows, and an expert with rows is called needed. slot_expert describes the cache of this layer: one entry per slot, the expert it holds or -1 when it is empty. The result is a list of passes. A pass first loads, then runs: loads says which expert is read into which slot, runs says which expert runs from which slot. The rows of an expert are not repeated here, plan has them.

What must hold. Every needed expert runs in exactly one pass, from the slot that holds it at that moment. An expert that is in the cache at the start is never loaded. Any other needed expert is loaded exactly once, in the pass that runs it. An expert that is not needed is never loaded. A slot is loaded at most once per pass, and never in the pass that runs its old content or before it: loading waits until the needed expert in it has run.

The order. The first pass runs every needed expert that is in the cache, in ascending order, and loads nothing. If there is none, there is no such pass. The remaining needed experts are loaded in ascending order, as many per pass as there are slots, the last pass taking what is left. Within a pass, loads and runs list the same experts in the same ascending order.

The slots. When the first loading pass begins, everything in the cache has run or is not needed. The experts of a pass take the slots in this order: first the empty ones, then the ones whose expert this chunk did not need, then the others, each group from the lowest slot number up. Which content a slot has is judged at the start of the pass, so in later passes no slot is empty and all of them hold an expert that this chunk needed. Keeping what the chunk used is a guess that the next chunk wants it again.

Errors. Throw std::invalid_argument with a message starting with plan_expert_passes when plan.begin is empty, an entry of slot_expert is below -1 or not an expert of the plan, an expert is in two slots, or there are no slots while an expert is needed.

Edge cases. No needed experts: no passes. One slot: every pass loads one expert. More slots than needed experts. All needed experts in the cache. A cache full of experts nobody needs. The caller reads the cache's new content from the loads.

What to compare against. The tests replay the passes on a fake cache and check the rules one by one, and count the loads: never more than one per needed expert, while a least recently used cache of the same size fed token by token loads far more.

What is not here. Reading the bytes (#245), running the experts, reading the next pass while this one runs (#251), and choosing what to keep by how often an expert is used across chunks (#250). How long a chunk should be is a measurement: longer chunks share more reads and make running requests wait longer. The scheduler already cuts prompts into chunks (schedule_chunked), and compressed rows that straddle a chunk border belong to #247. The interface may still change with the runner (#253).

Tests that prove it. tests/todo/unit/test_expert_passes.cpp (target todo_unit_tests, label todo_joe), ExpertPasses.*, checked against a throwaway implementation and mutants of it. Run them with ctest --preset debug -L todo_joe -R ExpertPasses. When all pass, move the file to tests/unit/ and add it to unit_tests.
*/
std::vector<ExpertPass> plan_expert_passes(const ExpertPlan&, std::span<const int32_t>) {
    throw std::logic_error("unimplemented: plan_expert_passes");
}

}  // namespace engine
