#include "engine/model/engram.h"

#include <stdexcept>

namespace engine {

/*
TODO(JOE): find the table rows of a token's n-grams (engram_rows)

Purpose. Issue #248. DeepSeek V4.1 Flash remembers phrases in a table instead of in its layers: before layers 1 and 14, every token looks up the last 2, 3 and 4 tokens, each n-gram in 8 hash tables, and gets 24 vectors of 256 numbers. The two modules together have 768 million rows, 110 GB on disk, so the table is never loaded: each token reads 48 rows of 144 bytes. engram_rows says which ones.

Interface. Declared in include/engine/model/engram.h. module is the index into config.engram_layers (0 for layer 1, 1 for layer 14). tokens is the whole sequence from position 0, first is the first position to compute. The result has (tokens.size() - first) * columns entries, position by position, with columns = (N - 1) * heads, N = config.engram_max_ngram and heads = config.engram_heads.

Compressed ids. Each token id t is first replaced by config.engram_token_map[t], which merges tokens that mean the same. A t that is negative or not in the map (an image position, for example) is blocked.

The window. For position i, let c[0] be the compressed id of tokens[i], c[1] that of tokens[i - 1], and so on up to c[N - 1]. From the first s where tokens[i - s] is blocked or lies before the start of the sequence, c[s] and every longer c take the compressed id of config.engram_pad_id, even if an older token would be fine again. If tokens[i] itself is blocked, all of them do.

The hash. With m the N multipliers of this module (config.engram_multipliers holds N per module, one module after the other), h starts as c[0] * m[0]. For o = 1 to N - 1, h becomes h xor (c[o] * m[o]), and the n-gram of o + 1 tokens then has one row per head k: column (o - 1) * heads + k is h % size + offset, with size and offset from config.engram_head_sizes and config.engram_head_offsets, which hold the columns of module 0 and then those of module 1. All arithmetic is on unsigned 64-bit numbers and wraps around; the remainder is unsigned too.

Errors. Throw std::invalid_argument with a message starting with engram_rows when module is not an index into config.engram_layers, or first is negative or larger than tokens.size().

Edge cases. first equal to tokens.size() returns nothing. Position 0 has no history. The result for a position must not depend on first, nor on tokens after it. Products above 2^63 and above 2^64.

What to compare against. The expected rows in the tests were produced by llama_model_deepseek41::engram_hash of llama.cpp (commit 7ccfbb8c0), compiled as it is, for a small config and for the metadata of the real file.

What is not here. The matrix products and the gate that turn the 24 vectors into a contribution to the layer (llama.cpp's build_engram): wiring, with the runner (#253).

Tests that prove it. tests/todo/unit/test_engram.cpp (target todo_unit_tests, label todo_joe), EngramRows.*. The other two suites are DecodeIq4Nl and ReadEngramRows. The tests on the real file skip without the model. Run them with ctest --preset debug -L todo_joe -R Engram. When all pass, move the file to tests/unit/ and add it to unit_tests.
*/
std::vector<int64_t> engram_rows(const DeepseekConfig&, int, std::span<const int32_t>, int64_t) {
    throw std::logic_error("unimplemented: engram_rows");
}

/*
TODO(JOE): decode the 4-bit rows of the table (decode_iq4_nl)

Purpose. The table is stored as IQ4_NL, a 4-bit format whose 16 levels are not evenly spaced, and no other tensor of the file uses it.

Interface. blocks holds whole blocks of 18 bytes, out has 32 floats per block, in order.

The block. Bytes 0-1: the scale d, an IEEE half precision number (FP16, little endian, possibly subnormal or negative). Bytes 2-17: 4-bit indices. Byte 2 + j holds weight j in its low 4 bits and weight j + 16 in its high 4. The value of a weight is d * level[index], with level = -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113.

Numerics. d is converted to FP32 exactly and multiplied once, so the result is exact to the bit.

Errors. Throw std::invalid_argument with a message starting with decode_iq4_nl when blocks.size() is not a multiple of 18 or out.size() is not 32 per block. No blocks is valid.

What to compare against. dequantize of llama.cpp's gguf-py, which the expected values come from. blocks may start at any address, so read d without assuming alignment.

Tests that prove it. DecodeIq4Nl.* in the same file.
*/
void decode_iq4_nl(std::span<const std::byte>, std::span<float>) {
    throw std::logic_error("unimplemented: decode_iq4_nl");
}

/*
TODO(JOE): read the chosen rows from disk (read_engram_rows)

Purpose. table is the memory-mapped tensor, 110 GB of it, almost none of it in memory. Touching a row that is not there stops the thread for one disk read, so 48 rows one after the other cost 48 waits, although the disk serves many reads at once.

Interface. table is the whole tensor as bytes, row after row without padding. row_elements is the length of a row in weights, 256 here, which makes a row 144 bytes. rows is what engram_rows returned, for one module or for several one after the other. out receives rows.size() * row_elements floats, row by row in the order of rows.

Semantics. The result is decode_iq4_nl of each row. Before the first row is touched, the operating system must have been told about all of them, so the reads overlap. Only the pages that hold the rows may be read: no scan, no copy of the table, no reading ahead of neighbours that nobody asked for.

Errors. Throw std::invalid_argument with a message starting with read_engram_rows, before reading anything, when row_elements is not a positive multiple of 32, table.size() is not a whole number of rows, a row is negative or past the end of the table, or out has the wrong size. A failing hint to the operating system is not an error: the rows are still read, only slower.

Edge cases. No rows. The same row several times. Neighbouring rows on one page, and a row that spans two pages. The last row of the table. A table that does not start on a page border, as in the real file, where the tensor starts somewhere inside the mapping; system calls that want page borders must not get an address before the mapping.

Speed. The tests check the values, not the waits. When they pass, measure one token's 48 rows and a 512-token chunk (24,576 rows) on the real file with a cold page cache, with and without the hint, and put the numbers in results.md. A cold page costs about one read of 4 KB, so the floor is the disk's random read rate at a high queue depth.

What is not here. Sending the rows to the GPU, reading the next token's rows while a layer runs, and a cache of common n-grams.

Tests that prove it. ReadEngramRows.* in the same file.
*/
void read_engram_rows(std::span<const std::byte>, int64_t, std::span<const int64_t>,
                      std::span<float>) {
    throw std::logic_error("unimplemented: read_engram_rows");
}

}  // namespace engine
