`embedding` - finds a given token inside an embedding table
- embedding_fast
`rmsnorm` - prevents tokens from being too small or too large
`add_rmsnorm` - combines `rmsnorm` and `residual add` into one kernel
`gemm` - general matrix multiply
rope
- rope_fast
`write_kv` - record `K` and `V` for current token after they are calculated (stores context of token)
`swiglu` - decides which features in a token should be used
- swiglu_fast
`add` - adds elements from two tensors

`attention` - allows each token to look at itself and previous tokens for context
paged_attention
paged_attention_v2
paged_attention_split
flash_prefill

argmax
greedy
sample
all_reduce
