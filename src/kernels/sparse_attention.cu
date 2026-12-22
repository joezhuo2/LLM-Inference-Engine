#include <stdexcept>

#include "engine/kernels/sparse_attention.h"

namespace engine {

/*
TODO(JOE): shrink the KV cache by merging neighbouring tokens (compress_kv)

The whole of issue #247. DeepSeek V4.1 Flash keeps two caches. The window holds one 512-wide row per token for the last 128 tokens, and that row serves as key and as value for all 64 query heads. Everything older is only reachable through the compressed cache, where one row stands for 2 tokens (layers 2 to 19) or 1 token (layers 20 to 39), and a query does not read all of it: a small index picks at most 512 rows. Only layers 2, 8, 14 and 20 write compressed rows, and only layers 2, 8, 14, 20, 24, 28, 32 and 36 pick; the layers after them reuse the latest rows and the latest pick. Layers 0 and 1 have the window alone. The five kernels of this file are the steps in order: compress_kv, index_scores, top_blocks, top_rows, sparse_attention. They serve one sequence, whose rows are T consecutive tokens (T = 1 while decoding). They were specified from llama.cpp's src/models/deepseek41.cpp (commit 7ccfbb8c0), which follows DeepSeek's inference/model.py.

Purpose of compress_kv. A layer that writes the compressed cache projects each token twice, to a value and to a score, both 512 wide. Every R consecutive tokens become one row: per channel, a softmax over the R scores weighs the R values.

Interface. Declared in include/engine/kernels/sparse_attention.h. values and scores are BF16 [G, R, D], out is BF16 [G, D]: G finished groups of R tokens. It runs on stream and does not wait for it.

Semantics. out[g][d] = bf16(sum_r p_r * float(values[g][r][d])) with p = softmax over r of float(scores[g][r][d]), in FP32, rounded once. The softmax runs over the R tokens separately for every channel d, not over the channels.

Numerics. Subtract the largest score before the exponential, so scores near the top of the BF16 range do not overflow. The tests allow 2^-7 of the result plus 1e-5 of the sum of |p_r * value| plus 1e-30. Equal scores give the plain mean. R = 1 returns values bit for bit.

Errors and preconditions. Before launching anything, throw std::invalid_argument with a message starting with compress_kv: when a tensor is not BF16; values or scores is not 3-dimensional or their shapes differ; R is less than 1; out is not [G, D].

Edge cases. G = 0 launches nothing (data may be null). R = 1, 2 and 4. D that is not a multiple of 8. Nothing outside out is written.

What is not here. The norm and the rotary embedding of the finished row, the projection to its 128-wide index key, and the bookkeeping: a group is finished by the token whose position p has (p + 1) % R = 0, its row number is p / R and its rotary position that of its first token, and a chunk that ends inside a group must keep the values and scores of the open group for the next chunk. That is the cache's job and comes with the runner (#253). Chunk borders must not change any row.

Tests that prove it. tests/todo/gpu/test_sparse_attention.cpp (target todo_gpu_tests, labels todo_joe and gpu), CompressKv.*. The other suites of the file are IndexScores, TopBlocks, TopRows and SparseAttention, one per kernel, and SparsePipeline, which chains the last four. All were checked against a throwaway implementation and mutants of it. Run one with ctest --preset debug -L todo_joe -R CompressKv. When all pass, move the file to tests/gpu/ and add it to gpu_tests.
*/
void compress_kv(const Tensor&, const Tensor&, const Tensor&, Stream) {
    throw std::logic_error("unimplemented: compress_kv");
}

/*
TODO(JOE): score every compressed row for every query (index_scores)

Purpose. Before attention reads anything, a cheap index estimates which compressed rows matter to a token. It has its own 32 query heads of width 128 and one 128-wide key per compressed row, so scoring a row reads 256 bytes instead of 1,024.

Interface. q is BF16 [T, H, D], the index queries. head_weights is BF16 [T, H], how much each head counts for this token. keys is BF16 [C, D], one per compressed row. visible is I32 [T], how many compressed rows existed when the token was written. scores is F32 [T, C].

Semantics. For c < visible[t], scores[t][c] = sum_h max(dot(q[t][h], keys[c]), 0) * head_weights[t][h]. For c >= visible[t] it is -infinity. The dot product is not scaled, each head is cut at zero before its weight is applied, and weights can be negative, so a score can be too.

Numerics. FP32 throughout, in any order. The tests allow 1e-4 of the sum over heads and channels of |q * key * weight| plus 1e-6.

Errors and preconditions. Before launching anything, throw std::invalid_argument with a message starting with index_scores: when a tensor has the wrong type or number of dimensions, or the sizes T, H, D and C do not agree. The values in visible are not checked; they are between 0 and C.

Edge cases. T = 0 or C = 0 launches nothing. visible[t] = 0 gives a row of -infinity. A NaN in the key of a row that is not visible must not reach a score.

What to compare against. A double precision loop. In the engine head_weights already contains the factor 1 / sqrt(H * D).

What is not here. Skipping the rows that top_blocks has ruled out: layers 24 to 36 only look inside the blocks layer 20 chose, so scoring the rest is wasted work. Get the plain version right first; llama.cpp computes all of them as well.

Tests that prove it. IndexScores.* in the same file.
*/
void index_scores(const Tensor&, const Tensor&, const Tensor&, const Tensor&, const Tensor&,
                  Stream) {
    throw std::logic_error("unimplemented: index_scores");
}

/*
TODO(JOE): choose the blocks of rows later layers may look at (top_blocks)

Purpose. With a long context the compressed cache has tens of thousands of rows. Layer 20 groups them in blocks of 8 consecutive rows and keeps the 2,048 best blocks per token; the index of layers 24, 28, 32 and 36 then only picks rows inside those.

Interface. scores is F32 [T, C] from index_scores, visible is I32 [T], block_size is S, blocks is I32 [T, K]. The number of blocks is C / S rounded up; the last one may be short.

Semantics. The score of a block is the largest score of its rows. A block is a candidate for token t when it has at least one row c < visible[t]. The block that holds the newest visible row, (visible[t] - 1) / S, is always chosen. The others are taken by score, highest first, until K blocks are chosen or no candidate is left. blocks[t] lists the chosen block numbers in ascending order, and the entries that are left over are -1, at the end.

Ties. Between blocks with equal scores the lower number is chosen. Scores are compared as they are, without a tolerance, so the result is exact and the same on every run.

Errors and preconditions. Before launching anything, throw std::invalid_argument with a message starting with top_blocks: when a tensor has the wrong type or number of dimensions, T differs, S is less than 1, or K is less than 1. K may be larger than the number of blocks.

Edge cases. T = 0 launches nothing. C = 0 or visible[t] = 0 gives a row of -1. A newest block whose own score is the worst. K = 1: only the newest block. A visible row whose score is negative still makes its block a candidate.

What to compare against. A host sort with the tie rule.

Tests that prove it. TopBlocks.* in the same file.
*/
void top_blocks(const Tensor&, const Tensor&, const Tensor&, int64_t, Stream) {
    throw std::logic_error("unimplemented: top_blocks");
}

/*
TODO(JOE): choose the compressed rows a query reads (top_rows)

Purpose. The final pick: at most 512 compressed rows per token, shared by all 64 attention heads and by the layers up to the next index layer.

Interface. scores is F32 [T, C], rows is I32 [T, K]. blocks is I32 [T, B] from top_blocks, or a default constructed Tensor (ndim 0) for no restriction, in which case block_size is ignored.

Semantics. A row c is a candidate for token t when scores[t][c] is not -infinity and, with blocks given, c / block_size is one of the entries of blocks[t]. The K candidates with the largest scores are chosen, or all of them when there are fewer. rows[t] lists them in ascending order of c, and the entries left over are -1, at the end. The order matters: attention then adds up the same terms in the same order on every run, and neighbouring rows are read together.

Ties. Between rows with equal scores the lower row number is chosen, compared exactly.

Errors and preconditions. Before launching anything, throw std::invalid_argument with a message starting with top_rows: when a tensor has the wrong type or number of dimensions, T differs, K is less than 1, or blocks is given with block_size less than 1.

Edge cases. T = 0 launches nothing. C = 0, or no candidate at all, gives a row of -1. K larger than C. A block that reaches past C. Entries of -1 in blocks. K = 512 of 65,536 rows for one token is the size to make fast, and a full sort is not needed for it.

What to compare against. A host sort with the tie rule.

Tests that prove it. TopRows.* in the same file.
*/
void top_rows(const Tensor&, const Tensor&, const Tensor&, int64_t, Stream) {
    throw std::logic_error("unimplemented: top_rows");
}

/*
TODO(JOE): attention over the window and the chosen rows (sparse_attention)

Purpose. The attention itself. A token at position 100,000 reads 128 window rows and at most 512 compressed ones instead of 100,000, so the cost per token stops growing with the context.

Interface. q is BF16 [T, H, D], out is BF16 [T, H, D]. window_kv is BF16 [N, D], a ring: the row of position p is at p % N. positions is I32 [T]. window is W, the number of positions a token sees, itself included. compressed_kv is BF16 [C, D] and rows is I32 [T, K] from top_rows, with -1 in unused entries. sinks is F32 [H].

Semantics. For token t at position p, the keys are the window rows of the positions max(0, p - W + 1) to p, and the compressed rows rows[t][k] that are not -1. A recent token can be in both sets and then counts in both. Key and value are the same row. For head h, s_j = dot(q[t][h], key_j) / sqrt(D); on top of these there is one more score, sinks[h], taken as it is and not scaled. The weights are the softmax over all the s_j and the sink together. out[t][h] = bf16(sum_j weight_j * key_j), rounded once: the sink takes weight and adds nothing, so the weights of the keys sum to less than 1.

Numerics. FP32 scores, not rounded to BF16. Subtract the largest score, the sink included, before the exponential, or keep a running maximum. The tests allow 1/64 of (sum_j weight_j * |key_j[d]| + |reference|), as for the other attention kernels.

Determinism. A token's output does not depend on the other tokens of the call. Cells of the ring outside a token's window, compressed rows that are not in its list, and entries after the first -1 are never read into the result, whatever they hold, NaN included.

Errors and preconditions. Before launching anything, throw std::invalid_argument with a message starting with sparse_attention: when a tensor has the wrong type or number of dimensions; T, H or D do not agree; W is less than 1; or N is less than W + T - 1, because the oldest row the first token needs would already be overwritten by the last one's. The values in positions and rows are not checked.

Edge cases. T = 0 launches nothing. Position 0. A window that wraps around the end of the ring. No compressed rows at all: K = 0 or C = 0, as in layers 0 and 1, where compressed_kv and rows may have null data. A sink far above every score (the output goes to zero) and far below (plain attention). H and D of 64 and 512 are the real sizes; D = 512 does not fit the online softmax of paged_attention_v2 in registers the way 64 does.

What to compare against. A double precision softmax on the host.

What is not here. The query projection, the rotary embedding (applied to the last 64 of the 512 channels, and undone on the output), the grouped output projection, several sequences at once, and a comparison with llama.cpp on prompts longer than 128 tokens, which needs the runner (#253).

Tests that prove it. SparseAttention.* and SparsePipeline.* in the same file.
*/
void sparse_attention(const Tensor&, const Tensor&, const Tensor&, const Tensor&, int64_t,
                      const Tensor&, const Tensor&, const Tensor&, Stream) {
    throw std::logic_error("unimplemented: sparse_attention");
}

}  // namespace engine
