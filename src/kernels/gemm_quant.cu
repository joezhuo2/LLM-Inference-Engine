#include <stdexcept>

#include "engine/kernels/gemm_quant.h"

namespace engine {

/*
TODO(JOE): a matrix product that reads GGUF's quantized blocks (gemm_quant)

Purpose. Issue #244. OLMoE is 13.8 GB in BF16 and DeepSeek V4.1 Flash is 304 GB on disk even quantized, so neither runs on 8 GB of VRAM unless the matrix product reads the quantized bytes themselves. gemm_quant is gemm with such a matrix on the right. In the V4.1 file most experts are Q2_K, some are Q3_K and the down projections of one layer are Q4_K; the dense matrices are Q5_K and Q8_0. Those five types are the ones to read.

Interface. Declared in include/engine/kernels/gemm_quant.h. y is BF16 [B, rows], x is BF16 [B, cols], w is a QuantMatrix: a device pointer, a type, and the shape of the matrix it stands for. It runs on stream and does not wait for it.

Semantics. y[b][r] = bf16(sum_c float(x[b][c]) * w[r][c]), with w[r][c] the FP32 value the block stands for. The sum is accumulated in FP32 in any order, and rounded to BF16 once, to nearest even. x and w are not modified and nothing outside y is written.

Blocks. A row is cut into blocks of 256 weights (32 for Q8_0), so cols is a multiple of that. The blocks of a row follow each other, and the rows follow each other without padding: row r starts at r * (cols / 256) * (bytes per block), which ggml_block(type) in include/engine/loader/gguf.h gives. data is aligned to 16 bytes, but blocks are 34, 84, 110, 144 and 176 bytes long, so most blocks are only aligned to 2. In every type d and m are IEEE half precision numbers (FP16, not BF16), they can be negative or subnormal, and i is the index of the weight in its block. Bit 0 is the lowest bit of a byte.

Q8_0, 34 bytes. Bytes 0-1: d. Bytes 2-33: q[i], a signed byte. Weight: d * q[i].

Q2_K, 84 bytes. Bytes 0-15: one byte per group of 16 weights, group g = i / 16, with the scale s in the low 4 bits and the minimum n in the high 4. Bytes 16-79: q in 2 bits. Weights 0-127 use the first 32 of those bytes and weights 128-255 the last 32; inside a half, the weights j = i % 128 with the same j % 32 share byte j % 32, and weight j sits in bits 2 * (j / 32) and up. Bytes 80-81: d. Bytes 82-83: m. Weight: d * s * q - m * n.

Q3_K, 110 bytes. Bytes 0-31: the high bit of q, weight i in byte i % 32, bit i / 32. Bytes 32-95: the low 2 bits of q, laid out like the q of Q2_K. Bytes 96-107: one 6-bit scale per group of 16 weights: the low 4 bits of group g are in byte 96 + g % 8, in its low half for g < 8 and its high half otherwise; the high 2 bits are in byte 104 + g % 4, bits 2 * (g / 4) and up. Bytes 108-109: d. Weight: d * (s - 32) * (q - 4), with s the 6-bit scale and q the 3-bit number.

Q4_K, 144 bytes. Bytes 0-1: d. Bytes 2-3: m. Bytes 4-15: a 6-bit scale s and a 6-bit minimum n per group of 32 weights, g = i / 32. Call these twelve bytes a. For g < 4, s is the low 6 bits of a[g] and n the low 6 bits of a[g + 4]. For g >= 4, s is the low 4 bits of a[g + 4] with the top 2 bits of a[g - 4] above them, and n is the high 4 bits of a[g + 4] with the top 2 bits of a[g] above them. Bytes 16-143: q in 4 bits; each run of 64 weights has 32 bytes, weight j = i % 64 in byte j % 32, in the low half for j < 32 and the high half otherwise. Weight: d * s * q - m * n.

Q5_K, 176 bytes. Bytes 0-15 as in Q4_K. Bytes 16-47: the fifth bit of q, weight i in byte i % 32, bit i / 32. Bytes 48-175: the low 4 bits of q, laid out as in Q4_K. Weight: d * s * q - m * n.

Numerics. The tests compare against a double precision sum and allow 2^-7 of the result (one BF16 rounding) plus 1e-4 of the sum of |x| * (|d * s * q| + |m * n|) plus 1e-6. The minimum term is in there so that summing the two halves of a weight separately stays allowed. A product of small integers with power of two scales must come out exactly.

Speed. Correctness is what the tests check. The reason to exist is again the byte count: Q2_K stores a weight in 2.6 bits, so at B = 1 the floor is a sixth of BF16's, and the decoding has to keep up with the loads. When it is correct, measure bytes read per second against the peak the way profiling.md does for gemm, at the shapes of the V4.1 file, [2304, 5120] and [5120, 2304] for one expert at B = 1 to 8, and [5120, 1280] and [129280, 5120] at B = 1.

Errors and preconditions. Before launching anything, throw std::invalid_argument with a message starting with gemm_quant: when x or y is not BF16 or not 2-dimensional; w.type is not one of the five types above; w.rows or w.cols is less than 1, or w.cols is not a multiple of the block; x.shape[1] differs from w.cols; y is not [x.shape[0], w.rows]; w.data is null while B > 0.

Edge cases. B = 0 is valid and launches nothing (x and y may have null data). One row, one block. A number of rows that does not fill a warp or a block of threads. A 2-byte aligned block at the end of the matrix: a wide load must not read past its last byte. Scales of 0. Subnormal d and m, which a hand-written FP16 conversion gets wrong first.

What to compare against. tests/support/ggml_quants.h decodes one weight at a time on the host; it was checked bit for bit against dequantize in llama.cpp's gguf-py on random blocks of all five types. How far quantized weights move the logits is a property of the file, not of this kernel.

What is not here. Reading quantized tensors in the loader and picking this function by the type of a weight, OLMoE's accuracy and speed, and llama.cpp's numbers on the same file: Part A and B, once the tests pass. IQ4_NL is only used by V4.1's Engram table, which is read row by row on the host (#248). The token embedding is Q5_K too, but reading one row per token is a different access pattern.

Tests that prove it. tests/todo/gpu/test_gemm_quant.cpp (target todo_gpu_tests, labels todo_joe and gpu), GemmQuant.* and the types and shapes in Types and Shapes, checked against a throwaway implementation and mutants of it. A type can be finished on its own: ctest --preset debug -L todo_joe -R "GemmQuant.*Q8_0" runs one. When all pass, move the file to tests/gpu/ and add it to gpu_tests.
*/
void gemm_quant(const Tensor&, const Tensor&, const QuantMatrix&, Stream) {
    throw std::logic_error("unimplemented: gemm_quant");
}

}  // namespace engine
