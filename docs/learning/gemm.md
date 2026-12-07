`GEMM` (General Matrix Multiplication)
- uses NVIDIA's cuBLAS (CUDA Basic Linear Algebra Subroutines) library
- executes GPU accelerated matrix multiplication
  - in particular, calculates the `linear projection`
  - uses `bf16` inputs and `fp32` `internal accumulation`
    - `internal accumulation` - stores the running total of the dot products from doing matrix multiplication
      - uses more precise storage than the final sum since adding many dot products will result in error compounding
      - it sits inside the same ultra fast registers used by the tensors
      - is rounded when fully computed
  - `Blas` - automatically manages the life cycle of a `cuBLAS library context`
    - `cuBLAS library context` - tells cuBLAS where and how to execute math (keeps track of the following:)
      - cuda stream to launch onto
      - `scratchpad memory` - where different thread blocks can group partial sums (from dot products) together
      - the target gpu architecture 
      - how `scalar parameters` are passed - whether `alpha` and `beta` live on CPU (host pointer mode, default) or GPU VRAM (device pointer mode)
    - `constructor`: sets up the above variables
    - `destructor`: cleans up and frees the `cuBLAS handle` (pointer to the `cuBLAS library context`)
  - `b` - batch/token count
    - how many batches or tokens are being processed at a time
  - `in` - size of the input feature vector width (how many input features per token)
  - `out` - size of the output feature vector width (how many features each tokens get projected into)
  - `alpha` - scales the result from the matrix multiplication
  - `beta` - scales the old data 

`row-major` -> `column major` trick 
- tensors are `row major`
- `cuBLAS` expects `column major`
- essentially transposes the matrix so no copying or making extra transpose kernels

`row and column major` - how matricies are stored in a vector
- eg. for the matrix:
- [ 1 2 3
    4 5 6 ]
- `row major` - read from left to right then top to bottom => [1, 2, 3,  4, 5, 6]
- `colum major` - read from top to bottom then left to right => [1, 4,  2, 5,  3, 6]