#include <stdexcept>

#include "engine/kernels/patch_token_ids.h"

namespace engine {

/*
TODO(JOE): feed sampled tokens into the next step without the host (patch_token_ids)

Purpose. Issue #122. Scheduler::schedule_ahead plans a decode step before the host knows the tokens it feeds. The batch is uploaded with placeholders in those rows, and this kernel, queued after the sampler and before the embedding, writes the real tokens over them.

Interface. Declared in include/engine/kernels/patch_token_ids.h. ids is I32 [T], the token ids of the next step, already uploaded. sampled is I32 [S], what the sampler wrote for the previous step. source_rows is I32 [T], AheadStep::source_rows on the device. It runs on stream and does not wait for it.

Semantics. For every t with source_rows[t] >= 0, ids[t] = sampled[source_rows[t]]. Where source_rows[t] is negative ids[t] keeps its value: the host knew that token. sampled and source_rows are not modified, and nothing outside ids is written. ids and sampled do not overlap.

Errors and preconditions. Before launching anything, throw std::invalid_argument with a message starting with patch_token_ids: when a tensor is not I32 or not 1-dimensional, or ids and source_rows differ in length. The values in source_rows are not checked; they are below S.

Edge cases. T = 0 is valid and launches nothing (data may be null). S = 0 with only negative rows. S smaller or larger than T: rows that ended leave gaps, and a row can appear in any order. T that does not fill a block of threads.

What to compare against. A host loop.

What is not here. The sampler writes its ids into a buffer that the next step would overwrite, so two steps in flight need two of them; that is wiring.

Tests that prove it. tests/todo/gpu/test_patch_token_ids.cpp (target todo_gpu_tests, labels todo_joe and gpu), PatchTokenIds.*. Run them with ctest --preset debug -L todo_joe -R PatchTokenIds. When all pass, move the file to tests/gpu/ and add it to gpu_tests.
*/
void patch_token_ids(const Tensor&, const Tensor&, const Tensor&, Stream) {
    throw std::logic_error("unimplemented: patch_token_ids");
}

}  // namespace engine
