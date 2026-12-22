#include <stdexcept>

#include "engine/kernels/experts.h"

namespace engine {

/*
TODO(JOE): pick the experts of every token (route_topk)

Purpose. Issue #233. In a mixture-of-experts layer the MLP is replaced by many small MLPs, the experts, and a router decides which few of them each token runs through. The router is one matrix product (gemm, already there) that gives every token one logit per expert. route_topk turns those logits into the ids of the chosen experts and the weight each expert's output gets. OLMoE has 64 experts and picks 8; the tests also use other sizes.

Interface. Declared in include/engine/kernels/experts.h. logits is BF16 [T, E], ids is I32 [T, K], weights is BF16 [T, K]. It runs on stream and does not wait for it. ExpertMlp copies ids to the host right after it.

Semantics. For each row: p = softmax(logits) over all E experts, computed in FP32; ids[t] holds the experts with the K largest p, largest first; weights[t][j] = bf16(p[ids[t][j]]), rounded once, to nearest even. The softmax runs over all E logits, not over the K chosen ones, so the weights of a row do not add up to 1. That matches Hugging Face's OlmoeTopKRouter with norm_topk_prob false, the only setting the config parser accepts.

Ties. BF16 logits have 8 bits of precision, so two experts with exactly the same logit are common. Among equal logits the lower expert id comes first, also when the tie is at the cut between K and K + 1. PyTorch does not promise an order there; this rule makes the result the same on every run.

Numerics. Subtract the largest logit of the row before the exponential, so logits near the top of the BF16 range do not overflow. The tests compute the softmax in double precision and allow 2 BF16 steps on each weight. ids must match exactly. -inf logits are valid and give weight 0; NaN logits are not tested.

Errors and preconditions. Before launching anything, throw std::invalid_argument with a message starting with route_topk: when a tensor is not 2-dimensional; logits or weights is not BF16 or ids is not I32; ids and weights do not both have shape [T, K] with the T of logits; K is less than 1 or more than E.

Edge cases. T = 0 is valid and launches nothing (data may be null). K = E, K = 1 and E = 1. E that is not a power of two or a multiple of 4. All logits of a row equal (ids are then 0 to K - 1). Nothing outside ids and weights is written and logits is not modified.

What to compare against. A host sort with the tie rule above, and a double precision softmax.

What is not here. DeepSeek V4.1's router is different (square root of softplus instead of softmax, and a per-expert bias used for picking but not for weighting); it comes with #253 and is a separate function or a parameter then.

Tests that prove it. tests/todo/gpu/test_experts.cpp (target todo_gpu_tests, labels todo_joe and gpu), RouteTopk.*, then the whole model in tests/todo/gpu/test_olmoe.cpp, which needs all three kernels of this file. Run them with ctest --preset debug -L todo_joe -R RouteTopk.
*/
void route_topk(const Tensor&, const Tensor&, const Tensor&, Stream) {
    throw std::logic_error("unimplemented: route_topk");
}

/*
TODO(JOE): collect the input rows of every expert (gather_rows)

Purpose. Issue #233. An expert can only be run with a normal matrix product if the tokens it serves are consecutive rows of one matrix, and the tokens of one expert are scattered over the batch. The host sorts the choices of route_topk by expert (plan_experts in include/engine/model/expert_plan.h) and gather_rows copies the rows into that order. A token that chose K experts appears K times.

Interface. Declared in include/engine/kernels/experts.h. x is BF16 [T, H], rows is I32 [N], out is BF16 [N, H]. It runs on stream and does not wait for it. In the engine N = T * K and rows comes from the host, already checked there.

Semantics. out[n] = x[rows[n]] for every n, bit for bit: no conversion and no rounding, so NaN payloads and negative zeros survive. The same row may be asked for any number of times and rows does not have to be sorted. x and out do not overlap.

Errors and preconditions. Before launching anything, throw std::invalid_argument with a message starting with gather_rows: when x or out is not 2-dimensional or rows is not 1-dimensional; x or out is not BF16 or rows is not I32; out is not [N, H]; N > 0 while T = 0. The values in rows are not checked.

Edge cases. N = 0 is valid and launches nothing. N smaller or larger than T. H = 1, odd H and H that is not a multiple of 8 (a wide load must not run past the end of a row into memory that is not x's, and must not write past a row of out). Nothing outside out is written.

What to compare against. A host loop copying rows. The fast embedding kernel does nearly the same job and is worth rereading for its load width.

Tests that prove it. tests/todo/gpu/test_experts.cpp, GatherRows.*. Run them with ctest --preset debug -L todo_joe -R GatherRows.
*/
void gather_rows(const Tensor&, const Tensor&, const Tensor&, Stream) {
    throw std::logic_error("unimplemented: gather_rows");
}

/*
TODO(JOE): add the weighted expert outputs back per token (combine_experts)

Purpose. Issue #233. After the experts ran, their outputs lie in expert order, K rows for every token at K different places. combine_experts reads those K rows for each token, scales each by its routing weight and adds them, which gives the output of the whole layer, in token order, ready for the residual add.

Interface. Declared in include/engine/kernels/experts.h. expert_out is BF16 [N, H], slots is I32 [T, K], weights is BF16 [T, K] (the weights of route_topk, unchanged), out is BF16 [T, H]. slots[t][j] is the row of expert_out that holds the output of token t's j-th expert. It runs on stream and does not wait for it.

Semantics. out[t][h] = bf16(sum over j of float(weights[t][j]) * float(expert_out[slots[t][j]][h])). The products and the sum are FP32 and the result is rounded once, to nearest even. Two rows never write the same output, so no atomics are needed and the result must be the same bits on every run.

Numerics. Hugging Face rounds more often: each product to BF16 and the running sum after every expert. The engine keeps FP32 until the end, so single values differ from Hugging Face by rounding, which the tolerance of the model test covers. The tests here compare with a double precision sum and allow 2^-7 of the result plus 1e-5 of the sum of the absolute products.

Errors and preconditions. Before launching anything, throw std::invalid_argument with a message starting with combine_experts: when a tensor is not 2-dimensional; out, expert_out or weights is not BF16 or slots is not I32; slots and weights do not have the same shape [T, K]; out is not [T, H]; K is less than 1. The values in slots are not checked.

Edge cases. T = 0 is valid and launches nothing. K = 1 with weight 1 is a plain row copy. A weight of 0. N larger than T * K (rows nobody asks for) and the same slot used twice. H = 1, odd H and H that is not a multiple of 8. Nothing outside out is written, and the inputs are not modified.

What to compare against. A double precision loop on the host.

Tests that prove it. tests/todo/gpu/test_experts.cpp, CombineExperts.*, then tests/todo/gpu/test_olmoe.cpp. Run them with ctest --preset debug -L todo_joe -R CombineExperts. When all tests of both files pass, move them to tests/gpu/ and add them to gpu_tests.
*/
void combine_experts(const Tensor&, const Tensor&, const Tensor&, const Tensor&, Stream) {
    throw std::logic_error("unimplemented: combine_experts");
}

}  // namespace engine
