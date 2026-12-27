# Foundational
### Core Ideas
- **SIMT** => single instruction, multiple threads
- **kernel** => function that can be run by multiple GPU threads at the same time with different sets of data
- **memory overflow** => program tries to write more memory than physically available, can lead to crasahes, out of bounds errors, or launch fails
- **thread** => thing that performs its assigned set of instructions with its own data
- **block** => array of threads, have shared memory, live on the same SM
    - **Streaming Multiprocessor (SM)** => 
- **grid** => array of blocks
- **warp** => physical instruction executor with size of 32 threads that share the same instruction set with different data. 
    - **warp divergence** => conditional logic, warp starts by executing the instruction set for one group while disabling other groups, then the next, and so on

### Core C++
- **`&` (lvalue reference)** => reference to memory location of variable
- **`&&` (rvalue reference)** => reference to a temporary object (to take the object's resources)
- **lvalue** => object with an identity (stays in memory)
- **rvalue** => temporary value with no identity (temporary)
- **`std::move`** => casts an lvalue to an rvalue
- **`*` (in expression)** => dereference - access to value inside a memory location
- **`T*` (in constructor)** => pointer to memory address
- **move semantics (eg. move constructor/assignment)** => setting the pointers of one object of anothers and then setting that object's pointers to `nullptr`
- **move constructor (eg. `Buffer(Buffer&&)`)** => constructs a new object by stealing the pointers of another
- **move assignment (eg. `operator=(Buffer&&)`)** => must first delete existing pointers to prevent memory leaks, and check if the move target is itself 
- **destructor (eg. `~Buffer()`)** => called when object is no longer in scope or destroyed, used for cleanup
- **copy constructor (eg. `Buffer(const Buffer&)`)** => prevents copy constructors from being called (eg. `Myclass a; Myclass b = a;` => b (brand new) is initialized as a copy of a) since enabling it would allow 2 objects to have the same memory pointer => leads to `double free` error when they are released 
- **copy assignment (eg. `operator=(const Buffer&)`)** => same as copy constructor, but can also cause memory leaks (assigning value of one to original without releasing the original pointer) (eg. `Myclass a; b = a;` => b's values are updated to a's values)
- **`= delete`** => declared/exists, compiler is banned from calling this method
- **`= default`** => use default implementation 
- **`size_t`** => unsigned int that can match the system architecture (can be 32 bit or 64 bit), no overflow or negative numbers
- **`nullptr`** => pointer type, null pointer, used to clear confusion by setting pointers to `0` or `NULL`, which are `int`s
- **const** => for variables: immutability, for methods: object state is immutable 
- **`sizeof`** => returns (as a `std::size_t`) the size of the parameter in bytes
- **`sizeof(float)`** => memory size occupied by a singular precision number (usually 4 bytes)
- **`#pragma once` / header files** => 
- **`class` access specifiers (`private` / `public`)** => 
- **default member initializer (`void* p{nullptr}`)** => 
- **fixed-width integers (`uint8_t`, `uint64_t`)** => 
- **`template <typename T>`** => 
- **lambda and capture `[&]`** => 
- **macro (`#define`) and the `do { } while (0)` idiom** => 
- **scope resolution `::` (eg. `::open`, `std::`)** => 
- **pointer arithmetic** => arithemetic using pointers (+, -, comparison), changes/compares where the pointer is pointing, not the data at the pointer locationo
- **stack** => uses LIFO, CPU auto manage, ultra fast, small, can get stack overflow, things disappear after function finishes
- **heap** => ask for specific amount of memory, computer finds location with that much free memory and returns the pointe, slower, massive size, long-duration, stays until you explicitly delete it

# Part 0 - Foundations
## Buffer (Task 1)
### Core Ideas
- **RAII** => coding practice where resources are allocated in the constructor and set free in the destructor
- **ownership** => which entity is responsible for managing a resource's lifecycle (creation, access, cleanup)
- **leak** => allocating resource to a location, but then losing access to that pointer without freeing it, causing it to never be usable until the program exits
- **double free** => releases the same resource allocation twice, or 2 objects both think they own the pointer and both remove it 
- **use after free** => trying to access ptr after it has been released (through free, delete, delete[], etc.)

### special member functions
- **constructor (and why `explicit`)** => 
- **member initializer list** => 
- **rule of five (layer 1: just what the five are and why they come together)** => 
- **default constructor (`Buffer() = default`)** => 
- **implicit conversion** => 
- **temporary object (eg. `a = Buffer(128)`)** => 

### Values and references
- **moved-from state** => 
- **self-move-assignment (`b = std::move(b)`)** => 
- **std::exchange** => `a = std::exchange(b, newVal)` updates `b` to `newVal` and sets `a` to the old value of `b`, can take the the buffer of another object and then update its pointer to null, all in one call
- **`this` pointer** => 
- **`this != &other` self-assignment check** => 
- **const reference parameters (`const Buffer&`)** => 
- **returning `*this` from `operator=`** => 
- **const overloading (`data()` vs `data() const`)** => 
- **why noexcept moves matter for `std::vector` reallocation** => 

### Memory
- **`void*`** => 
- **`malloc`** => finds free space for requested memory size and returns the pointer to the memory location
- **`std::free`** => 
- **`std::memset`** => 
- **`std::bad_alloc`** => 
- **`noexcept`** => 
- **`std::vector<T>`** => basically a dynamic array
- **`malloc(0)` and zero-size allocation** => 
- **dangling pointer** => 

### Testing
- **ASSERT vs EXPECT (GoogleTest)** => both mark tests as failed, assert quits the current test, expect continues the test, assert is used for when continuing the test would be pointless/crash
- **`static_assert` + `std::is_copy_constructible_v` / `is_move_constructible_v`** => 
- **`std::declval`** => 
- **AddressSanitizer** => 
- **`TEST` macro and test suites** => 
- **`EXPECT_EQ` / `EXPECT_NE` / `EXPECT_TRUE`** => expect equals (2 vals), expect not equals (2 vals), expect true (bool)
- **`decltype` + `std::is_same_v`** => 
- **`std::is_nothrow_move_constructible_v`** => 
- **`gtest_discover_tests` / CTest** => 
- **`-fsanitize=address` flags** => 
- **compile-time vs runtime checks** => 

## Safe Tensor Reader (Task 2)
### Core Ideas
- **file descriptor** => 
- **POSIX** => 
- **RAII applied to OS resources (FDCloser / MemoryUnmapper)** => 
- **untrusted input validation (corrupt or malicious headers)** => 
- **integer overflow in bounds checks (`a + b > n` vs `b > n - a`)** => 
- **zero-copy** => 
- **unsigned underflow (`file_size - 8`)** => 
- **local struct as RAII guard** => 

### Opening and inspecting files
- **`open`** => opens a file and gives a file descriptor
- **`O_RDONLY`** => flag that lets open files be read from only, write fails
- **`close`** => closes the file descriptor (file is left untouched)
- **`struct stat` (sys/stat.h)** => 
- **`fstat(fd, &sb)`** => 
- **`st_size`, `off_t` -> `size_t` conversion** => 
- **`errno`** => 
- **`std::strerror(errnum)`** => 
- **`-1` as the syscall failure convention** => 
- **`c_str()`** => 

### Memory mapping
- **`mmap`** => 
- **`PROT_READ` / prot flags** => 
- **`MAP_SHARED` vs MAP_PRIVATE** => 
- **`MAP_FAILED`** => 
- **`munmap`** => 
- **virtual memory and lazy page faults (why mapping 2 GB is instant)** => 
- **page cache** => 
- **page size and alignment (`sysconf(_SC_PAGESIZE)`)** => 

### Bytes and types
- **little endian unsigned int** => 
- **std::endian + static_assert** => 
- **why `sizeof(uint64_t)` instead of 8** => 
- **`std::memcpy`** => 
- **strict aliasing (why memcpy instead of `*(uint64_t*)ptr`)** => 
- **`static_cast`** => 
- **`reinterpret_cast`** => 
- **byte buffer (`const uint8_t*`)** => 
- **unaligned access** => 

### Safetensors format
- **layout (8-byte length, JSON header, tensor data)** => 
- **header space padding (8-byte alignment)** => 
- **data_offsets are relative to the data section** => 
- **`__metadata__`** => 
- **BF16 vs FP16 vs FP32** => 
- **shape -> byte size (numel * dtype size)** => 
- **keys sorted as strings (`layers.10` before `layers.2`)** => 
- **grouped-query attention (why k_proj/v_proj are 256 wide)** => 

### Errors and program entry
- **`throw` / `try` / `catch`** => 
- **`std::runtime_error`** => 
- **uncaught exception -> std::terminate (the "Aborted (core dumped)")** => 
- **argc / argv** => 
- **`std::cerr` vs `std::cout`** => 
- **stack unwinding (why guards run on `throw`)** => 
- **`what()`** => 
- **exit codes (`return 1`)** => 

### Build
- **`cmake_minimum_required`, `project`** => 
- **`CMAKE_CXX_STANDARD` / `CMAKE_CXX_STANDARD_REQUIRED`** => 
- **`add_executable`** => 
- **`target_compile_options`** => 
- **`-Wall` `-Wextra` `-Wpedantic`** => 
- **out-of-source builds (`cmake -B build`, `cmake --build build`)** => 
- **header-only code and `inline` (why `static inline` in a class is redundant)** => 
- **`add_subdirectory`** => 
- **`target_link_libraries`** => 
- **`FetchContent`** => 
- **`CMakePresets.json` (configure/build presets)** => 
- **`CMAKE_BUILD_TYPE` (Debug vs Release)** => 

## Bandwith Test (Task 3/CUDA Task 1)
### Execution model
- **`__global__`** => 
- **`<<<...>>>` (execution configuration operator)** => 
- **`blockIdx` / `blockIdx.x`** => 
- **`blockDim.x`** => 
- **`threadIdx`** => 
- **thread global index calculation** =>
- **global thread index (`blockIdx.x * blockDim.x + threadIdx.x`)** => 
- **bounds check (`if (i < n)`)** => 
- **ceiling division for grid size** => 
- **asynchronous kernel launch** => 
- **`cudaDeviceSynchronize()`** => 
- **threads per block / blocks per grid (launch config)** => 
- **default stream (in-order execution)** => 

### Memory
- **memory hierarchy** => 
- **memory coalescing** => 
- **host vs device memory** => 
- **`cudaMalloc()`** => allocates free high speed memory from the GPU
- **`cudaMalloc()`** => allocates free high speed GPU memory
- **`cudaMallocManaged()`** => 
- **managed memory page migration** => 
- **PCIe bottleneck** => 
- **`cudaMemcpy()`** => 
- **`cudaMemcpyHostToDevice` / `cudaMemcpyDeviceToHost`** => 
- **`cudaMemset()`** => 
- **`cudaFree()`** => frees high speed GPU memory
- **treating `*a`, `*b`, `*c` as arrays but they are defined as float pointers** => 
- **`std::fill`** => 
- **`delete[]`** => 
- **`cudaMalloc(&d, bytes)` taking `void**`** => 
- **host pointer vs device pointer** => 
- **`1 << 26`** => 
- **GB vs GiB** => 
- **memory bus width and memory clock (theoretical peak)** => 

### Timing and measurement
- **`cudaEvent_t`** => 
- **`cudaEventCreate()`** => 
- **`cudaEventRecord()`** => 
- **`cudaEventElapsedTime()`** => 
- **`cudaEventDestroy()`** => 
- **warmup launch** => 
- **`3.0 * bytes`** => 2 bytes used for reading b[i] and a[i] and one for writing to c[i]
- **`/1000.0`, `/1e9`** => turn ms to s, byte to gigabytes
- **memory-bound** => kernel speed limited by how fast data moves from/to memory
- **compute-bound** => lernel speed limited by how fast each core can do calculations
- **effective bandwidth** => measured rate that a real run achieved 
- **theoretical peak** => hardware limit calculated based on specs
- **power limit / clock throttling** => 
- **`a << b`** => 
- **`cudaEventSynchronize()`** => 
- **`cudaGetLastError()`** => 
- **`cudaError_t` / `cudaSuccess` / `cudaGetErrorString()`** => 
- **`CUDA_CHECK` macro** => 

### Verification and tooling
- **correctness verification (`h[i] != 3.0f`)** => 
- **`nvcc`** => 
- **`-arch=native` / `sm_120`** => 
- **`compute-sanitizer`** => 
- **`ncu` (Nsight Compute)** => 
- **Speed of Light (ncu section)** => 
- **DRAM Throughput % vs Compute (SM) Throughput %** => 
- **ncu clock control (locked base clocks)** => 
- **`-lineinfo`** => 
- **`.ncu-rep` reports** => 

## Three way Summation (Task 4/CUDA Task 2)
### Core Ideas
- **`reductions`** => turning large collections of values into single value
- **`naive atomics`** => unoptimized code that has many threads call the same function concurrently
- **`shared memory`** => user managed on-chip SRAM that is shared across threads in the same block
- **`warp shuffle`** => allows threads within the same warp to exchange register values with each other using shared memory
- **`warp reduction`** => computing result using all threads of a warp using warp shuffle
- **warp / block / grid reduction hierarchy** => 
- **atomic contention (serialization on one address)** => 
- **floating point non-associativity (summation order)** => 
- **one element per thread vs grid-stride loop** => 
- **vectorized loads (`float4`)** => 

### Atomics and shared memory
- **`atomicAdd(address, val)`** => uses one uninterupted action instead of 3 (RMW) and guarantees thread safety and correct answer by queuing concurrent calls
- **`__shared__`** => 
- **dynamic shared memory** => 
- **`__syncthreads()`** => 
- **binary tree reduction loop** => 
- **`>>=` (bitwise right shift), same as `a = >> a`** => shifts all bits to the right and removes the LSB, same as division for unsigned integers, but NOT for signed integers
- **`__device__`** => 
- **static vs dynamic shared memory (`static __shared__`)** => 
- **`__syncthreads()` barrier** => 
- **race condition** => 

### Warp shuffle
- **`__shfl_down_sync(mask, val, offset)`** => 
- **`0xffffffff` mask** => 
- **lane (`threadIdx.x % 32`) and warp ID** => 
- **`warpReduceSum` helper pattern** => 

### Host code and measurement
- **`cudaMemcpyHostToDevice`** => 
- **`free()`** => 
- **`constexpr`** => 
- **median of 5 launches** =>
- **`template <typename Launch>` + lambda for `bench()`** => 
- **`std::sort` for the median** => 
- **`#include` of `.cu` files** =>

## PyTorch TinyLlama Forward Pass (Task 5/Transformer Task 1)
### Core Ideas
- **reference oracle** => 
- **decoder-only transformer** => 
- **decoder layer (pre-norm residual block)** => 
- **residual connection** => 
- **hidden state** => 
- **logits** => 
- **greedy decoding (`argmax`)** => 
- **next-token prediction (why only `logits[0, -1, :]` is used)** => 
- **autoregressive** => 
- **tokenizer (BOS token)** => 
- **no KV cache yet (full sequence recomputed per forward)** => 

### Model shapes
- **`hidden_size` (2048)** => 
- **`num_attention_heads` (32) and `head_dim` (64)** => 
- **`num_key_value_heads` (4)** => 
- **grouped-query attention (GQA)** => 
- **GQA group size (32 / 4 = 8, query head `h` uses KV head `h // 8`)** => 
- **`intermediate_size` (5632)** => 
- **`vocab_size` (32000)** => 
- **`num_hidden_layers` (22)** => 
- **tied vs untied embeddings (`lm_head` is separate)** => 
- **tensor shape `[batch, seq, heads, head_dim]` vs `[batch, heads, seq, head_dim]`** => 

### Normalization
- **RMSNorm** => 
- **RMSNorm vs LayerNorm (no mean subtraction, no bias)** => 
- **`eps` (1e-5)** => 
- **learned scale weight (`input_layernorm`, `post_attention_layernorm`, `model.norm`)** => 
- **`torch.rsqrt`** => 
- **why the norm statistics are computed in FP32** => 
- **cast to BF16 before multiplying by the weight** => 
- **pre-norm vs post-norm** => 

### Attention
- **query / key / value projections (`q_proj`, `k_proj`, `v_proj`)** => 
- **`nn.Linear` weight layout `[out, in]` and `x @ W.T`** => 
- **`.view()` to split heads** => 
- **`.transpose(1, 2)`** => 
- **`.contiguous()`** => 
- **`repeat_interleave` (expanding KV heads for GQA)** => 
- **scaled dot-product attention** => 
- **scaling by `sqrt(head_dim)` (divide by 8.0)** => 
- **`q @ k.transpose(-2, -1)`** => 
- **causal mask** => 
- **`torch.triu(diagonal=1)`** => 
- **`-inf` mask and softmax** => 
- **softmax in FP32 then cast back to BF16** => 
- **attention output projection (`o_proj`)** => 
- **merging heads back to `hidden_size`** => 

### RoPE
- **rotary position embedding (RoPE)** => 
- **`inv_freq` (`1 / theta^(2i/d)`)** => 
- **`rope_theta` (10000)** => 
- **`torch.outer(t, inv_freq)`** => 
- **cos/sin cache (precomputed per position)** => 
- **`rotate_half` pairing (element `i` with `i + 32`)** => 
- **`torch.cat((freqs, freqs), dim=-1)`** => 
- **why RoPE is applied to Q and K but not V** => 
- **cos/sin broadcast with `unsqueeze(0).unsqueeze(0)`** => 
- **relative position encoding through rotation** => 

### MLP
- **SwiGLU** => 
- **gate / up / down projections** => 
- **SiLU (`F.silu`)** => 
- **elementwise gating (`silu(gate) * up`)** => 
- **MLP expansion and contraction (2048 -> 5632 -> 2048)** => 

### Numerics
- **BF16 (8 exponent bits, 7 mantissa bits)** => 
- **BF16 vs FP16 vs FP32 range and precision** => 
- **FP32 accumulation inside matmul** => 
- **rounding order effects (why results match only within tolerance)** => 
- **`.float()` and `.to(dtype)` casts** => 
- **`torch.bfloat16`** => 

### Weights and PyTorch
- **safetensors `load_file`** => 
- **state dict key names (`model.layers.{i}.self_attn.q_proj.weight`)** => 
- **moving tensors to the GPU (`.to(device=...)`)** => 
- **`torch.no_grad()`** => 
- **embedding lookup by indexing (`weights[...][tokens]`)** => 
- **`AutoTokenizer`** => 
- **`tokenizer.decode`** => 
- **`torch.argmax`** => 
- **`.item()`** => 
- **`dtype` and `device` of masks and caches** =>

### KV cache
- **KV (Key-Value) cache** => AI makes notes about every word it has already generated to prevent recomputing all tokens from scratch by storing it (usually in GPU VRAM)
- **why K and V are cached but Q is not** => K (read from) and V (meaning) need to be used in the future, and Q (questions about past tokens) are not needed by future tokens
- **prefill** => initial calculation of all KV tensors for all prompt tokens and storing into KV cache
- **decode** => phase when AI generates one token at a time and adding new KV to the cache
- **prefill vs decode (matrix x matrix vs matrix x vector)** => 
- **static preallocated cache vs `torch.cat` growing cache** => 
- **cache shape `[layers, batch, kv_heads, max_len, head_dim]`** => 
- **cache size per token (2 x layers x kv_heads x head_dim x 2 bytes)** => 
- **in-place slice assignment (`kc[i, :, :, start:end] = k`)** => 
- **`start` offset (absolute position of the first new token)** => 
- **slicing the valid cache region (`[:end]`)** => 
- **RoPE applied before caching (keys are stored already rotated)** => 
- **RoPE cos/sin sliced by absolute position (`cos[:, :, start:end]`)** => 
- **why the cache removes the O(n^2) recompute per token** => 
- **rectangular score matrix `[T, end]` (new queries vs all cached keys)** => 
- **causal mask offset (`triu(start + 1)`)** => 
- **decode mask is empty (`T = 1` sees every cached key)** => 
- **GQA shrinks the cache 8x (4 KV heads instead of 32)** => 
- **`last_only` (lm_head on the last token only)** => 
- **why `lm_head` is skipped for prompt positions during generation** => 
- **why zeros in the unused cache region never get read** => 

### Generation loop
- **generation loop** => 
- **greedy decoding with a cache (prefill once, then one token per step)** => 
- **`pos` counter (position of the next token)** => 
- **feeding the sampled token back as the next input** => 
- **`torch.tensor([[tok]])` (batch 1, seq 1 input)** => 
- **EOS token (`tokenizer.eos_token_id`)** => 
- **stop conditions (EOS or max new tokens)** => 
- **max context length (`MAX_LEN` = 2048)** => 
- **`.item()` GPU sync per token** => 

### Verification against HF
- **oracle comparison** => 
- **golden test** => 
- **`output_hidden_states=True`** => 
- **`hidden_states` alignment (embedding + 22 layers, last entry is post-norm)** => 
- **relative error (`||a - b|| / ||b||`)** => 
- **mean absolute logit error** => 
- **why tolerances instead of bit-exact equality** => 
- **error growth across layers** => 
- **teacher forcing** => 
- **teacher-forced argmax match rate** => 
- **free-running greedy match** => 
- **first divergence index** => 
- **near-tie logits (why argmax can flip on tiny error)** => 
- **`hf.generate(do_sample=False)`** => 
- **`attention_mask`** => 
- **`.eval()`** => 
- **`from_pretrained` with `torch_dtype`** => 
- **PASS/FAIL thresholds from the plan (1e-2, 5e-2, 0.05, 99%, 90%)** => 
- **debugging method (first layer that diverges, then first op)** =>

# Part 1 - Engine (M1 Foundations)
## Build Scaffolding (Branch 1)
### CMake and dependencies
- **`FetchContent` with `FIND_PACKAGE_ARGS`** => 
- **FetchContent name vs package name** => 
- **CLI11 subcommands** => 
- **`target_link_libraries` `PUBLIC` vs `PRIVATE`** => 

### CI and tooling
- **ctest labels and `-L` / `-LE`** => 
- **`todo_joe` label** => 
- **GitHub Actions job / matrix** => 
- **`python -m py_compile`** => 
- **clangd `CompilationDatabase`** => 
- **`ReflowComments: false`** => 

### Python
- **pinned requirements (`==`)** => 
- **`--extra-index-url` and local versions (`2.11.0+cu128`)** => 

## Tensor and Buffers (Branch 2)
### C++
- **`enum class X : uint8_t`** => 
- **`constexpr` function** => 
- **switch case fallthrough labels** => 
- **owning vs non-owning (view) types** => 
- **`std::initializer_list` constructor** => 
- **`static constexpr` member** => 
- **forward declaration / incomplete type** => 
- **type alias (`using Stream = CUstream_st*`)** => 
- **`std::is_same_v` in a `static_assert`** => 
- **`std::bit_cast<float>(uint32_t)`** => 
- **destruction order of statics** => 

### CUDA error handling
- **`cublasStatus_t` / `cublasGetStatusName`** => 
- **`NDEBUG` (Debug vs Release)** => 
- **asynchronous errors** => 
- **`cudaGetLastError`** => 
- **stream capture (`cudaStreamIsCapturing`)** => 
- **capture modes (`cudaStreamCaptureModeThreadLocal`)** => 

### Memory
- **NaN bit patterns** => 
- **`cudaMemset`** => 
- **`cudaFree(nullptr)`** => 
- **pageable vs pinned (page-locked) memory** => 
- **`cudaMallocHost` / `cudaFreeHost`** => 
- **`cudaMemcpyAsync` from pageable memory** => 
- **`cudaPointerGetAttributes`** => 

### Testing
- **death tests (`EXPECT_DEATH(stmt, regex)`)** => 
- **`GTEST_SKIP()`** => 
- **`compute-sanitizer --leak-check full`** => 

## cuBLAS GEMM (Branch 3)
### Numerics
- **round-to-nearest-even (float to BF16)** => 
- **the `+ 0x7FFF + lsb` rounding trick** => 
- **`0x1p-8f` hex float literals** => 

### cuBLAS setup
- **`cublasHandle_t` (`cublasContext*`)** => 
- **`cublasSetStream`** => 
- **`cublasSetWorkspace` and why a fixed workspace matters for CUDA Graphs** => 
- **`cublasSetStream` resets the workspace (call order)** => 
- **`cublasGetStream`** => 

### Row-major GEMM through cuBLAS
- **column-major vs row-major storage** => 
- **a row-major matrix read as column-major is its transpose** => 
- **the row-major trick (`Y^T = W X^T`)** => 
- **`CUBLAS_OP_T` / `CUBLAS_OP_N`** => 
- **`m`, `n`, `k` in `cublasGemmEx` (out, B, in)** => 
- **leading dimension (`lda`, `ldb`, `ldc`)** => 
- **`cublasGemmEx` (mixed-precision GEMM)** => 
- **`CUDA_R_16BF`** => 
- **`CUBLAS_COMPUTE_32F` (FP32 accumulation)** => 
- **`alpha` / `beta` and why they are `float` here** => 
- **`CUBLAS_GEMM_DEFAULT` (algorithm selection)** => 
- **Tensor Cores** => 
- **GEMM vs GEMV (B = 1)** => 

### Testing
- **test fixtures (`TEST_F`, `SetUp`, `TearDown`)** => 
- **parameterized tests (`TEST_P`, `INSTANTIATE_TEST_SUITE_P`)** => 
- **CPU reference on BF16-rounded inputs** => 
- **mixed absolute and relative tolerance** => 
- **`ASSERT_NEAR`** => 

## CI Hardening (build/ci-timeouts)
- **`timeout-minutes` (and GitHub's 6-hour default)** => 
- **workflow-level `env:` in GitHub Actions** => 
- **`apt-get -o Acquire::Retries` / `Acquire::http::Timeout`** => 
- **package mirrors (why the CUDA container's apt worked while the runner's hung)** => 
- **pinning the clang-format major version (why 17 and 18 can disagree)** => 
- **`cmd || (fallback)` in a shell step** => 
## Model Config (Branch 4)
### Parsing
- **`nlohmann::json::parse`** => 
- **`json::at` vs `json::value` (required vs optional fields)** => 
- **`json::get<T>()`** => 
- **`json::parse_error` / `json::type_error`** => 
- **rethrowing with context (wrapping a library exception)** => 
- **`[[noreturn]]`** => 
- **function templates (`template <typename T> T field(...)`)** => 
- **`std::string_view` parameters** => 
- **`std::filesystem::path`** => 
- **reading a whole file (`std::ifstream` + `rdbuf()`)** => 

### Config semantics
- **`rope_scaling` (and why the engine rejects it)** => 
- **`hidden_act` (`silu`)** => 
- **`attention_bias` / `mlp_bias`** => 
- **`pretraining_tp`** => 
- **derived widths (`kv_dim`, `qkv_dim`, `group_size`)** => 
- **fail fast on unsupported configs** => 

### Testing
- **raw string literals (`R"(...)"`)** => 
- **asserting on the exception message, not just the type** => 
- **`target_compile_definitions` (passing a path into C++ as a macro)** => 
- **`std::getenv` overrides** => 
- **skipping tests that need local data (`GTEST_SKIP` when the model is missing)** => 

## Safetensors Loader Stub (Branch 5)
### Mapping files
- **`MAP_PRIVATE` vs `MAP_SHARED` for a read-only mapping** => 
- **closing the file descriptor right after `mmap`** => 
- **`O_CLOEXEC`** => 
- **why `mmap` of a zero-length file fails** => 
- **`std::span<const std::byte>`** => 
- **`std::byte` vs `uint8_t`** => 
- **`std::system_error` and `std::generic_category()`** => 
- **`const_cast` (and why `munmap` needs it here)** => 
- **`static std::atomic<int>` counter for unique temp names** => 
- **`std::filesystem::temp_directory_path`** => 

### Safetensors parsing (your Part C)
- **little-endian `uint64` length prefix** => 
- **the 100,000,000-byte header limit** => 
- **byte ranges that tile the data section (no gaps, no overlaps, full coverage)** => 
- **overflow-safe size math (shape product times dtype size)** => 
- **JSON integers vs `1.0`** => 
- **UTF-8 validation of the header** => 
- **duplicate JSON keys (last one wins)** => 
- **`__metadata__` (null or string map)** => 
- **`std::map` ordering of string keys (`layers.10` before `layers.2`)** => 
- **`std::logic_error` vs `std::runtime_error` (why the stub cannot pass the rejection tests)** => 

### Testing
- **`todo_joe` workflow (`ctest -L todo_joe`, then move the file to `tests/unit/`)** => 
- **`std::as_bytes`** => 
- **building malformed inputs byte by byte** => 
- **`-Wdangling-reference` (a reference into a temporary's member)** => 
- **most vexing parse (`T(f())` read as a declaration; `T{f()}` fixes it)** => 
- **GCC vs Clang strictness (why macOS CI caught what Ubuntu did not)** => 

## Weight Upload (Branch 6)
### Streams and ordering
- **`cudaMemset` is asynchronous with respect to the host** => 
- **legacy default stream vs `cudaStreamNonBlocking` streams (implicit synchronization)** => 
- **`cudaDeviceSynchronize`** => 

### Weight layout
- **one allocation for all weights vs one per tensor** => 
- **256-byte alignment and rounding up (`(x + a - 1) / a * a`)** => 
- **fusing QKV and gate/up by stacking rows (why row-major makes it a byte concatenation)** => 
- **why fusion turns 5 GEMMs per layer into 2** => 
- **copy list sorted by source offset (sequential reads of an mmap)** => 
- **rejecting unexpected tensors (fail fast)** => 
- **`std::set::contains` / `std::sort` with a lambda comparator** => 

### Testing
- **fake checkpoints (testing the planner without the real file)** => 
- **invariant tests (aligned, ordered, disjoint, fully covered)** => 
- **`-Wdangling-else` with gtest macros (always brace)** => 
- **pointer arithmetic on `std::byte*` (byte offsets into one allocation)** => 
- **`SCOPED_TRACE` in loops** => 

### Double-buffered upload
- **double buffering (overlapping host copies with PCIe transfers)** => 
- **staging through pinned memory instead of copying from the mmap directly** => 
- **`cudaEvent_t` as a "this buffer is free again" signal** => 
- **`cudaEventCreateWithFlags(..., cudaEventDisableTiming)`** => 
- **`cudaEventRecord` / `cudaEventSynchronize`** => 
- **synchronizing on an event that was never recorded (returns immediately)** => 
- **`cudaEventSynchronize` vs `cudaStreamSynchronize`** => 
- **chunking a copy (`std::min` of the chunk and the remaining bytes)** => 
- **`std::chrono::steady_clock` and `duration<double>`** => 
- **effective GB/s (bytes / seconds / 1e9)** => 
- **page faults on first touch of an mmap (disk reads hidden inside `memcpy`)** => 

### Loading end to end
- **composing small pieces (config, map, parse, plan, upload, bind)** => 
- **why the mmap can be released once the upload is synchronized** => 
- **moving a struct that owns a `DeviceBuffer` (views stay valid because the pointer does not change)** => 
- **CMake list escaping (why `LABELS "todo_joe;gpu"` lost a label through `gtest_discover_tests`)** => 

## Local Notes (docs/ignore-claude-notes)
- **`.gitignore` directory patterns (`docs/claude/`)** => 
- **ignored files are per working tree (not shared between `git worktree` checkouts)** => 

## Safetensors Parser (loader/safetensors-parser)
- **nlohmann `is_number_integer()` vs `is_number_unsigned()` (non-negative integers parse as unsigned)** => 
- **`get<int64_t>()` on a value above INT64_MAX** => 
- **signed-to-unsigned conversion wraparound (`static_cast<uint64_t>(-1)`)** => 
- **validating in one pass instead of re-walking the input** => 
- **`git mv` (keeping file history across a move)** => 
- **CTest labels and `ctest -LE` (excluding tests by label)** => 

## Checksums (Branch 7)
### Checksum math
- **why a checksum sums in FP64 (and also sums absolute values)** => 
- **comparing sums relative to the abs-sum, not to the sum (cancellation near zero)** => 
- **decoding little-endian byte pairs instead of casting to `uint16_t*` (alignment)** => 
- **BF16 to float by shifting 16 bits left** => 
- **`std::span::subspan`** => 
- **`nlohmann/json_fwd.hpp` (forward declarations to keep headers light)** => 
- **JSON round-trip of doubles (17 significant digits)** => 
- **verifying an upload by reading it back (round-trip testing)** => 
- **why identical values summed in the same order give bit-identical results** => 

### CLI
- **CLI11 options, flags, `->required()` and `->check(CLI::ExistingDirectory)`** => 
- **sharing parsed options with a callback (`std::make_shared<Options>` captured by the lambda)** => 
- **catching exceptions at the top of `main` (`app.parse` vs `CLI11_PARSE`)** => 
- **`$<BOOL:...>` generator expression and `#if ENGINE_HAS_CUDA`** => 
- **the legacy default stream (`nullptr` as a `cudaStream_t`)** => 

### Python reference
- **`safe_open(..., framework="pt")` and `get_slice(name).get_dtype()`** => 
- **`tensor.to(torch.float64)` before summing** => 
- **`argparse` with `type=Path`** => 
- **why PyTorch's pairwise summation and a sequential C++ loop still agree to about 1e-16 here** => 

### Golden tests
- **golden files (generated reference data, gitignored, regenerated by a script)** => 
- **tolerance as a fraction of the abs-sum (6+ significant digits)** => 
- **skipping when local data is missing vs failing** => 
- **proving a test can fail (tampering with the golden on purpose)** => 

## Docs (Branch 8)
### Ownership
- **authorship vs review (writing code yourself vs reviewing code someone else wrote)** => 
- **git author identity (why `git log` cannot show who wrote a commit here)** => 
### README
- **reproducing results from a clean clone** => 
- **dangling symlink (a tracked link to an absolute path on one machine)** => 
### Project overview
- **arithmetic intensity (FLOPs per byte read)** => 
- **bandwidth floor on decode latency (bytes read per token / bandwidth)** => 

## Repo Housekeeping (Branch 9)
### Git
- **`git rm --cached` (untracking a file without deleting it locally)** => 
- **why pulling a commit that untracks a file deletes it from other checkouts** => 
- **why compiled binaries stay out of git (build outputs vs sources)** => 

## Tokenizer (Branch 10)
### Dependencies
- **pkg-config and `.pc` files (how C/C++ libraries advertise include and link flags)** => 
- **`pkg_check_modules(... IMPORTED_TARGET)`** => 
- **`URL_HASH SHA256=...` (pinning a download)** => 
- **`EXCLUDE_FROM_ALL` (only build what you link)** => 
- **directory-scoped `add_compile_options` and why third-party code should not get your warning flags** => 
### Tokenization
- **SentencePiece BPE (pieces, merges, scores)** => 
- **the `▁` word-boundary marker and the dummy prefix** => 
- **byte fallback (`<0x0A>` and other byte pieces)** => 
- **special tokens (`<s>` BOS, `</s>` EOS, `<unk>`) and why their text maps to one id** => 
- **HF `legacy: false` (no prefix after a special token)** => 
- **pimpl-style forward declaration with `std::unique_ptr` (keeping a dependency's header private)** => 
- **why the destructor must be defined in the .cpp when a member is `unique_ptr` to an incomplete type** => 
### Chat template
- **chat templates (Jinja in `tokenizer_config.json`) and the Zephyr format** => 
- **generation prompt (`add_generation_prompt`)** => 
- **why `apply_chat_template` adds no BOS here** => 
### Golden tests for the tokenizer
- **fuzzing against a reference implementation (seeded random inputs)** => 
### Reference dumps
- **teacher forcing (feeding the reference tokens instead of your own)** => 
- **PyTorch forward hooks (`register_forward_hook`, capturing a module's input or output)** => 
- **eager vs SDPA attention in HF** => 
- **greedy decoding** => 
- **BF16 near-ties (why two correct implementations can pick different argmax tokens)** => 
- **self-consistency checks on golden data (checking the reference before trusting it)** => 

## Naive Oracle Kernels (Branch 11)
### Embedding
- **`__nv_bfloat16` (`cuda_bf16.h`)** => 
- **one block per row with a block-stride loop (`for (i = threadIdx.x; i < n; i += blockDim.x)`)** => 
- **why a zero-size grid is an invalid launch configuration** => 
- **oracle kernel (a simple, obviously correct kernel used to check fast ones)** => 
### Testing kernels
- **distance in ulps between two BF16 values (ordering sign-magnitude bit patterns)** => 
### RMSNorm
- **block-level sum with a shared-memory tree reduction (`stride = blockDim / 2; stride > 0; stride /= 2`)** => 
- **why the reduction loop needs `__syncthreads()` after every step, outside the `if`** => 
- **`rsqrtf` (CUDA's reciprocal square root)** => 
- **matching HF's intermediate rounding (normalize in FP32, round to BF16, then multiply by the weight)** => 
- **aliasing `out` and `x` safely (each thread reads element i before writing element i)** => 
- **why FP32 summation order changes the result (non-associative floating-point addition)** => 
- **a tolerance derived from the algorithm (one flipped rounding, then a multiply, is at most 2 ulps)** => 
- **mutation testing (breaking the kernel on purpose to check the tolerance still fails)** => 
### Residual add
- **64-bit element index (`int64_t(blockIdx.x) * blockDim.x`) and when 32 bits overflow** => 
- **BF16 + BF16 in PyTorch (computed in FP32, rounded once)** => 
### RoPE kernel
- **in-place update of a fused QKV row (Q heads and K heads are one contiguous range)** => 
- **passing a small array to a kernel by value (a struct parameter instead of a device buffer)** => 
- **why `powf` on the GPU and on the CPU can differ in the last bit** => 
- **catastrophic cancellation (a 1-ulp input change becoming many ulps of a small difference)** => 
- **why angle errors grow with position (`pos * inv_freq`)** => 
### SwiGLU kernel
- **fused gate and up output (`[T, 2 * ff]`, gate in the first half of each row)** => 
- **`expf` vs the fast `__expf` intrinsic (and why the oracle uses the accurate one)** => 
- **mapping a flat index to row and column (`t = idx / ff`, `j = idx % ff`)** => 

## Naive Attention (Branch 12)
### Contiguous KV cache
- **`cudaMemcpy2DAsync` (copying a strided column block: pitch vs width vs height)** => 
- **contiguous KV cache layout (`[max_seq, kv_heads * head_dim]` per layer, row = position)** => 
### Naive attention kernel
- **one block per (token, head) with a 2D grid (`blockIdx.x`, `blockIdx.y`)** => 
- **sizing dynamic shared memory at launch (the third `<<<>>>` parameter and the 48 KB default limit)** => 
- **the order of roundings in HF's eager attention (scores to BF16, scale, FP32 softmax back to BF16, then P @ V)** => 
- **subtracting the max before `exp` (numerically stable softmax)** => 
- **`fmaf` and FMA contraction (why the GPU's `a * b + c` and the CPU's can round differently)** => 
- **one attention call for prefill and decode (query `t` at position `start + t` sees cache rows `0..start + t`)** => 
### Attention against HF
- **why a different dot-product order flips BF16 scores, and why `exp` amplifies a flip in a large score** => 
- **ulps vs absolute error near zero (why a huge ulp count can be a tiny difference)** => 
- **scaling a tolerance by the inputs (`|error| <= c * max |v|` for a weighted average of V)** => 
### CI container images
- **container registries (Docker Hub vs NVIDIA's nvcr.io) and the image reference `registry/namespace/repo:tag`** => 
- **anonymous pull rate limits on shared CI runners (why a job can fail before building anything)** => 

## Forward Pass (Branch 13)
### Greedy decoding
- **argmax reduction carrying (value, index) pairs, and why ties must go to the lowest index to match `torch.argmax`** => 
### Model runner
- **preallocating every activation buffer for `max_tokens` rows (no allocation inside the forward pass)** => 
- **the residual stream updated in place (`x = x + attn_out`, `x = x + mlp_out`)** => 
- **`cudaMemcpyAsync` from pageable host memory (staged through a pinned buffer; when the host copy may be freed)** => 
- **inspecting intermediate tensors with a callback (`std::function` hook per layer)** => 
- **cuBLAS algorithm selection by shape (why a fused QKV GEMM and separate K and V GEMMs round differently)** => 
- **why a one-row decode GEMM and a T-row prefill GEMM give slightly different results** => 
- **relative L2 error per layer as a hidden-state tolerance** => 
### Golden harness
- **averaging an error over every position vs averaging per-prompt averages (why short prompts weigh less)** => 
### Free-running generation
- **free-running vs teacher-forced evaluation (why one early flip changes every later token)** => 
- **comparing at the first divergence only (after it the two sequences condition on different tokens)** => 
- **a near-tie measured in BF16 ulps of the reference's own logits** => 
### Streaming text
- **incremental detokenization (decode everything, emit the new suffix)** => 
- **byte-fallback tokens and why a partial UTF-8 character decodes as U+FFFD** => 
- **range-for over a member of a temporary (`for (x : f().member())` dangles before C++23)** => 
### engine generate
- **time to first token vs decode tokens per second** => 
- **stdout vs stderr buffering (why output order can interleave, and `fflush`)** => 

## Sampling (Branch 14)
### Shared argmax
- **`__shared__` arrays declared inside a `__device__` function (one copy per block, shared by every call in that block)** => 
- **passing a lambda to a templated `__device__` function (inlined at compile time, no function pointer)** => 
### Temperature sampling
- **temperature scaling (`softmax(logits / T)`: T < 1 sharpens, T > 1 flattens, T -> 0 is greedy)** => 
- **the Gumbel distribution and `g = -log(-log(u))`** => 
- **the Gumbel-max trick (`argmax(logits / T + g)` is a sample from `softmax(logits / T)`)** => 
- **counter-based RNG (Philox4x32-10): random numbers as a function of (key, counter), no state to carry between steps** => 
- **`curand_init(seed, subsequence, offset, &state)` and the cuRAND device API** => 
- **an open interval (0, 1) for `u` (why `curand_uniform`'s (0, 1] would give `-log(0)`)** => 
- **float vs double precision of `-log(u)` near u = 1 (the Gumbel tail that decides a 32,000-way argmax)** => 
- **seeded determinism (the same seed and step give the same token)** => 
- **chi-square goodness-of-fit test, degrees of freedom and the critical value** => 
- **pooling rare outcomes into one bucket (expected count too small for chi-square)** => 
### Sampled generation
- **the token's position in the answer as the RNG step (why a sampled answer is reproducible from its seed)** => 
- **`!(x >= 0)` to reject NaN along with negatives (every comparison with NaN is false)** => 
### Sampling flags
- **`std::random_device` as a source of a fresh seed (and printing it so the run can be repeated)** => 
- **`std::optional` for an option that may be absent (`value_or`)** => 
### M2 criterion
- **a success criterion that the reference itself cannot meet (why to check self-consistency of the reference first)** => 

## Paged KV Cache (Branch 16)
### Cache sizing
- **bytes per KV block (`2 x layers x kv_heads x head_dim x block_size x 2 bytes`: K and V, every layer, BF16)** => 
- **sizing the KV cache from the memory left after the weights (instead of a fixed number of tokens)** => 
- **headroom (why only 90% of the free memory goes to the cache)** => 
- **narrowing `int64_t` to `int` and clamping with `std::min` before the cast** => 
### KV cache memory
- **`cudaMemGetInfo` (free and total device memory, and why free memory is only a snapshot)** => 
- **per-layer cache layout `[num_blocks, kv_heads, block_size, head_dim]` (why one (block, head) tile is contiguous)** => 
- **one big allocation carved into views vs many small `cudaMalloc` calls** => 
- **poisoning fresh memory with NaN (`0xFF` bytes) to catch reads of slots nothing wrote** => 
### write_kv
- **slot mapping (the block manager decides on the CPU, the kernel only scatters)** => 
- **scatter vs gather memory access** => 
- **padding rows in a batch and the `-1` slot** => 
- **why a kernel cannot validate device-side indices cheaply (a check would need a copy back to the host)** => 
- **launching with an empty grid (`cudaErrorInvalidConfiguration`)** => 
### Testing kernels
- **guard bytes around a buffer to catch out-of-bounds writes** => 
- **comparing the whole buffer, not just the expected cells (a write to a wrong place)** => 
- **mutation testing (checking that a deliberately broken implementation fails the tests)** => 
- **`std::abort` vs throwing in a stub (each ctest test runs in its own process)** => 
## KV Block Manager (Branch 15)
### Paged KV cache
- **paged KV cache (fixed-size blocks instead of one contiguous buffer per sequence)** => 
- **internal vs external fragmentation (why reserving the maximum context per sequence wastes memory)** => 
- **block table (logical block index to physical block id, like a page table)** => 
- **physical slot of a token (`table[pos / block_size] * block_size + pos % block_size`)** => 
- **reserved null block (a safe target for padded batch entries)** => 
- **free list as a stack of block ids** => 
### Interface and errors
- **`using` type alias (`using SeqId = int64_t`)** => 
- **precondition and `std::invalid_argument` vs `std::logic_error` (why a stub's exception must not satisfy a rejection test)** => 
- **strong exception guarantee (a failed call leaves the object unchanged)** => 
- **reference invalidation (why `table()`'s reference is only valid until the next non-const call)** => 
### Tests
- **class invariants checked after every operation** => 
- **shadow model (a simple model of the expected state the test keeps alongside the real object)** => 
- **randomized testing with a fixed seed (`std::mt19937`, reproducible failures)** => 
- **unspecified evaluation order of function arguments (why `EXPECT_EQ(f(), g())` must not depend on f running first)** => 
- **defaulted `operator==` (C++20) for comparing whole snapshots** => 
## Paged Decode Attention (Branch 17)
### Paged attention
- **gathering K and V through a block table at read time (the scatter in `write_kv` is the other half)** => 
- **context length (`context_lens[b]`, the tokens in the cache including the current one)** => 
- **one query row per sequence in decode vs many in prefill** => 
- **prefill as one decode row per prompt token (rows sharing one block table, context `pos + 1`)** => 
- **two-pass softmax (scores stored, then max, sum and weights) vs one pass** => 
- **online softmax (running max, running sum and a rescaled accumulator)** => 
- **masking past the context and why `p = 0` does not cancel a NaN (`0 * NaN = NaN`)** => 
- **`exp` overflow in FP32 (above about 88.7)** => 
### Testing attention
- **error bound relative to `sum p_j |v_j|` (why an absolute tolerance is wrong for long contexts)** => 
- **floating-point non-associativity (why summation order changes the bits)** => 
- **batch invariance (a row's output must not depend on the other rows in the batch)** => 
- **exact scores from small integers (testing overflow without rounding noise)** => 
## Batched Sampling (Branch 18)
### Sampling parameters
- **aggregate initialization (`{1.0f, 7}` fills fields in declaration order, so new fields go at the end)** => 
- **validating once at the boundary instead of in every kernel call** => 
### Per-row sampling
- **per-row parameters as a device array of structs (one small upload per step)** => 
- **a trivially copyable struct shared by host and device code (same layout on both sides)** => 
- **stream ordering (why one device buffer can be overwritten every step by `cudaMemcpyAsync` on the same stream)** => 
- **block-uniform branch vs warp divergence (every thread of a block takes the same side of `temperature == 0`)** => 
- **noise keyed by (seed, step, token) instead of the batch row (the same request draws the same tokens in any batch)** => 
- **`std::span<const T>` parameters and `size_bytes()`** => 
### Top-k by threshold search
- **top-k sampling (keep the k most likely tokens, renormalize, draw)** => 
- **order of HF's logits warpers (temperature, then top-k, then top-p)** => 
- **selecting by a threshold instead of sorting (the k-th largest value as a binary search over counts)** => 
- **order-preserving integer key of a float (flip the sign bit of positives, every bit of negatives)** => 
- **`-0.0f` vs `+0.0f` (equal as floats, different bits; `x + 0.0f` folds them)** => 
- **`__float_as_uint` (reinterpreting bits without conversion)** => 
- **`__shfl_xor_sync` butterfly reduction (every lane ends with the same total)** => 
- **block-wide sum reused in a loop (why a `__syncthreads()` before writing the shared array)** => 
- **block-uniform loop control (why every thread must see the same total before deciding)** => 
- **upper midpoint `hi - (hi - lo) / 2` (avoids overflow and an endless loop when `lo = mid`)** => 
- **equivalent mutant (a change that cannot alter any observable result)** => 
### Top-p by threshold search
- **top-p (nucleus) sampling (the smallest set of top tokens whose probability reaches p)** => 
- **HF's top-p rule (`cumsum(sorted ascending) <= 1 - p` removed) as "mass strictly above < p"** => 
- **why the threshold search needs a monotone function (float sums of non-negative terms never decrease as terms are added)** => 
- **max subtraction before `expf` (softmax without overflow)** => 
- **ties at the cut: a threshold on values cannot split a group of equal logits** => 
- **stable vs unstable sort (why HF keeps different tied tokens on CPU and CUDA)** => 
- **BF16 logit ties (one ulp is 0.0625 between 8 and 16)** => 
- **a generic block reduction with an operator (`block_reduce(v, op)` for sum and max)** => 
- **`fmaxf` (and why max is commutative, so the butterfly agrees in every lane)** => 
- **chi-square test at a setting near a cut (why the tests assert a margin first)** => 
### Command line
- **CLI11 validators (`CLI::Range`, `CLI::NonNegativeNumber`) vs the library's own validation** => 
- **failing fast before expensive work (checking parameters before loading 2.2 GB of weights)** => 
- **FP64 throughput on GeForce GPUs (why 64,000 double logs per token show up in nsys)** => 
## Scheduler (Branch 19)
### Requests
- **request lifecycle (waiting, running, finished)** => 
- **`enum class` (scoped enumeration)** => 
- **designated initializers (C++20, `Request{.id = 1, .prompt = {...}}`, fields in declaration order)** => 
- **default member initializers (`std::vector<int32_t> prompt{};`) and GCC's `-Wmissing-field-initializers`** => 
- **`std::chrono::steady_clock::time_point` (a monotonic timestamp, never adjusted like the wall clock)** => 
- **TTFT, TPOT and end-to-end latency from per-request timestamps** => 
- **why the last sampled token never needs a KV slot (`prompt + max_new_tokens - 1` fits the context)** => 
### Continuous batching
- **continuous (iteration-level) batching vs static batching** => 
- **prefill step vs decode step (why the MVP never mixes them in one forward pass)** => 
- **admission control by free KV blocks and a prefill token budget** => 
- **first come, first served and head-of-line blocking (why admission never skips ahead to a smaller request)** => 
- **starvation (a request that could wait forever) and how a FIFO queue prevents it** => 
- **recompute-style preemption (free the blocks, prefill prompt plus output again later) vs swapping to host memory** => 
- **why preempt the most recently admitted sequence (it has the least work to redo)** => 
- **liveness: why a cache that holds one `max_context` sequence guarantees the scheduler never stalls** => 
- **a scheduler that owns its block manager and exposes it read-only (`const BlockManager&`)** => 
### Testing the scheduler
- **testing a policy with a fake model (a deterministic next-token hash instead of the real network)** => 
- **FNV-1a hashing (xor then multiply by a prime per input)** => 
- **a fake KV cache that catches a scheduler feeding the wrong slots or skipping a recompute** => 
- **concurrent vs solo equivalence as the batching correctness criterion** => 
- **`std::ranges::find` and `std::erase` (C++20 container helpers)** => 
- **`-Wdangling-else` and why a gtest `ASSERT_*` after a bare `if` needs braces** => 

## Block Manager Implementation (kv/block-manager-impl)
### Allocation
- **variable shadowing (an inner `i` hiding an outer `i`) and GCC's `-Wshadow`** => 
- **moving into a container (`map[key] = std::move(value)`) vs copying** => 
- **include what you use (why relying on transitive includes breaks on another compiler or standard library)** => 
### Slots
- **block id vs slot (physical block times block size plus the offset in the block)** => 
- **logical position to physical slot through a block table (the same translation as a page table)** => 
### Errors
- **`std::logic_error` family (`invalid_argument`, `out_of_range`) vs `std::runtime_error` family** => 
- **precondition violation (caller's bug) vs internal invariant violation (the class's bug)** => 
- **strong exception guarantee (a failed call leaves the object exactly as it was)** => 
### Construction
- **member initialization order (declaration order, before the constructor body runs)** => 
- **validating constructor arguments in the member initializer list with a helper function** => 
- **signed to unsigned conversion (`int` -3 becoming a huge `size_t`)** => 
- **anonymous namespace (internal linkage for file-local helpers)** => 

## write_kv Implementation (kernel/write-kv-impl)

### Kernel indexing
- **flat thread index to (token, head, dimension) with `/` and `%`** => 
- **launch grid size by ceiling division (and why `T = 0` makes it 0, an invalid launch)** => 
- **`int64_t` index arithmetic vs `int` overflow on large caches** => 
- **`__restrict__` (what the promise of no aliasing lets the compiler assume)** => 
### Paged cache writes
- **padding slot `-1` (why the kernel skips instead of writing to a null block)** => 
- **writes to distinct slots never race (why `write_kv` needs no atomics)** => 
- **coalesced global memory access (consecutive threads on consecutive `head_dim` elements)** => 
### Testing
- **guard bytes around a buffer to catch out-of-bounds writes** => 
- **compute-sanitizer memcheck (what it detects and what it cannot)** => 
## Bench Harness (Branch 21)
### Synthetic workloads
- **synthetic workload (random token prompts with chosen lengths) vs a real prompt dataset** => 
- **offline batch (every request arrives at once) vs online load (requests arrive over time)** => 
- **Poisson arrival process and exponential inter-arrival gaps (`-ln(1 - u) / rate`)** => 
- **SplitMix64 (a tiny 64-bit pseudo-random generator)** => 
- **why `std::uniform_int_distribution` is not reproducible across standard libraries** => 
- **modulo bias and rejection sampling** => 
- **`std::from_chars` (locale-free number parsing that reports where it stopped)** => 
### Metrics and CSV
- **TTFT, TPOT and end-to-end latency (what each one measures and which phase dominates it)** => 
- **why TPOT divides by output tokens minus one** => 
- **mean vs median vs tail percentiles (p90, p99) for latency** => 
- **linear interpolation between ranks (numpy's default percentile)** => 
- **request throughput vs output token throughput** => 
- **CSV quoting rules (RFC 4180: quote fields with commas, quotes or line breaks, double the quotes)** => 
- **pointer to data member (`double RequestMetrics::*`)** => 
### Running a workload
- **queueing delay (time a request waits before it starts) and why it belongs in TTFT** => 
- **`std::this_thread::sleep_until` with a `steady_clock` deadline** => 
- **why the clock is read after `cudaStreamSynchronize` (host timing of asynchronous GPU work)** => 
- **ignoring EOS to force a fixed output length in benchmarks** => 
- **`std::chrono::duration_cast` from `duration<double>` seconds to the clock's ticks** => 
### The bench command
- **warmup runs (cuBLAS handles, lazy CUDA initialization and cold caches in the first request)** => 
- **achieved bandwidth at batch 1 (weight bytes read per decode step divided by TPOT)** => 
- **why a decode step reads one embedding row but every other weight** => 
- **recording run metadata (date, GPU, build type, settings) next to every benchmark result** => 
- **CMake compile definitions passing build information into the code (`ENGINE_BUILD_TYPE`)** => 
- **why benchmarks must use a Release build** => 

## paged_attention_decode Implementation (kernel/paged-attention-impl)

### Kernel structure
- **one thread block per (head, batch row) with a 2-D grid (`blockIdx.x`, `blockIdx.y`)** => 
- **grouped-query attention mapping from a query head to its kv head (`h / (heads / kv_heads)`)** => 
- **following a block table (logical position to physical block and offset)** => 
- **strided loop over tokens (`for (i = threadIdx.x; i < n; i += blockDim.x)`)** => 
- **padding row with context length 0 (why the kernel returns before writing)** => 
### Shared memory
- **carving several arrays out of one `extern __shared__` allocation (order and alignment)** => 
- **two arrays aliased at the same offset (the scores overwriting the query)** => 
- **sizing dynamic shared memory from values the host knows (why `context_lens` cannot be read there)** => 
- **the 48 KB default limit on dynamic shared memory per block** => 
### Softmax and reductions
- **numerically stable softmax (subtracting the row maximum before `exp`)** => 
- **tree reduction in shared memory with a halving stride** => 
- **barrier between reading a reduction result and reusing the buffer (the read-after-write race)** => 
- **`__expf` vs `expf` (fast hardware exponential and its accuracy)** => 
- **fixed reduction order and why a row's output does not depend on the batch** => 
### Numerics
- **rounding the score to BF16 twice (the dot product, then the scaled value) to match Hugging Face eager attention** => 
- **accumulating in FP32 and rounding to BF16 once at the end** => 
### Host side
- **device pointer vs host pointer (why dereferencing a device pointer on the CPU segfaults)** => 
- **validating every argument before the early return for an empty batch** => 
- **deriving `heads` from the output width and `head_dim` instead of storing it in the tensor shape** => 
### Testing
- **filling unused cache blocks with NaN (a correct kernel never reads them)** => 
- **a shuffled block table (why an identity mapping hides indexing bugs)** => 
- **segfault before any kernel error (what compute-sanitizer can and cannot see in host code)** => 

## Scheduler Implementation (sched/scheduler-impl)

### Structure
- **`std::deque` as a FIFO queue with `push_front` for preempted requests** => 
- **`std::unordered_map` keyed by sequence id as the owner of every held request** => 
- **why `requests_[id] = request` silently overwrites and `emplace` or a `count` check does not** => 
- **the two-phase step protocol (`schedule()` then `update()`) and the pending-step flag** => 
- **initializing a member from a constructor argument before the constructor body checks it** => 
### Admission and preemption
- **the admission loop conditions in order (batch size, free blocks, prefill token budget)** => 
- **`break` at the first request that does not fit (head-of-line blocking by design)** => 
- **preempting until `can_append` holds, then appending the slot** => 
- **a sequence preempting itself when it is the last running one** => 
- **why preempted sequences keep their output and `preemptions` count across the recompute** => 
### Retiring
- **retiring on EOS or `max_new_tokens` and freeing blocks in the same `update`** => 
- **why `first_token` is stamped once and survives a preemption** => 
- **`std::move` of a member vector followed by `clear()` (moved-from state)** => 
- **erasing from the running list with `std::find` and `erase`** => 
### Errors
- **strong exception guarantee (a rejected call changes nothing)** => 
- **validating the whole input before mutating any member** => 

## Paged Batch (Branch 20)
- **slot mapping (token to physical slot)** => 
- **block table padded with the null block** => 
- **context length per query row (causal mask as a length)** => 
- **prefill as one decode row per prompt token** => 
- **logit rows (which row of the batch is each sequence's last token)** => 
- **flat row-major layout of a 2-D table in one vector** => 
- **recomputing a preempted sequence from prompt plus output** => 

## Paged Runner (Branch 20)
- **one host-to-device copy of a packed int buffer for all batch inputs** => 
- **gathering the last hidden row of each sequence before the LM head** => 
- **why a batched GEMM can round differently from a single-row GEMM** => 
- **teacher forcing against a reference with several sequences in one batch** => 
- **bit-identical vs close (what is expected when only attention differs)** => 

## Serving Loop (Branch 20)
- **continuous batching (a new request joins the running batch at any step)** => 
- **schedule, forward, sample, update as one step** => 
- **forced preemption by shrinking the cache** => 
- **why batch size can change BF16 results (GEMM algorithm and accumulation order)** => 
- **batch invariance** => 
- **common prefix as a divergence measure** => 

## Fused Add and RMSNorm (Branch 22)
- **kernel fusion (one launch and one trip through global memory instead of two)** => 
- **memory-bound vs launch-bound at batch 1** => 
- **residual stream** => 
- **in-place operation and aliasing (same pointer for input and output)** => 
- **128-bit vectorized loads and the 16-byte alignment they need** => 
- **scalar tail and head for rows that are not a multiple of the vector width** => 
- **batch invariance of a reduction (same row, same bits, any batch size)** => 
- **why the sum is rounded to BF16 before the norm to match the unfused pair** => 

## Fast RoPE (Branch 22)
- **vectorized access to the two halves of a head (rotate_half layout)** => 
- **bit-identical vs close as a contract for an optimized kernel** => 
- **fast-math intrinsics (__sinf, __cosf) vs accurate sinf and cosf** => 
- **fused multiply-add and why it changes rounding** => 
- **sincosf (one call for both)** => 
- **angle table (precomputing cos and sin per position) vs computing them in the kernel** => 
- **handling a width that is not a multiple of the vector width** => 

## Fast SwiGLU (Branch 22)
- **SiLU (x * sigmoid(x)) and gating with a second projection** => 
- **fused gate/up layout (two halves of one row) and why the up half may be misaligned** => 
- **expf overflow and what it does to g / (1 + exp(-g))** => 
- **signed zero and infinity in BF16** => 
- **comparing NaN results (payload vs NaN-ness)** => 
- **rounding an intermediate to BF16 to match a framework's op boundaries** => 

## Graph-Ready Runner (Branch 22)
- **pinned (page-locked) host memory and why async copies need it** => 
- **what can and cannot be recorded in a CUDA Graph (host reads, allocations, synchronization)** => 
- **padding a batch to a fixed size (bucket) and why padded rows must be harmless** => 
- **cudaEvent as a fence for a reused staging buffer** => 
- **static input buffers (same device addresses on every replay)** => 

## Decode CUDA Graphs (Branch 22)
- **kernel launch overhead and why a decode step at batch 1 is launch-bound** => 
- **CUDA Graph (capture, instantiate, launch)** => 
- **stream capture modes (global, thread-local, relaxed)** => 
- **why a warmup run is needed before capture** => 
- **graph executable vs graph template** => 
- **per-bucket graphs for varying batch sizes** => 
- **what a replay bakes in (shapes and pointers) and what it re-reads (device memory contents)** => 
- **nsys timeline and launch gaps** => 

## Batched Benchmarking (Branch 23)
- **open-loop vs closed-loop load generation (Poisson arrivals)** => 
- **offline batch vs online serving metrics** => 
- **TTFT including queueing delay** => 
- **throughput vs latency trade-off as max batch grows** => 
- **KV cache high-water mark (peak blocks in use)** => 
- **why batch-1 weight bandwidth stops being the right metric with several sequences per step** => 

## NVTX Ranges (Branch 28)
- **NVTX range (push and pop on the host thread, drawn over the GPU work it launched)** => 
- **RAII guard object (constructor pushes, destructor pops)** => 
- **a callable passed as a template parameter and forwarded with `std::forward`** => 
- **why a profiler range on the host does not time the GPU work inside it** => 

## Profiler Capture Range (Branch 28)
- **cudaProfilerStart and cudaProfilerStop (limiting what the profiler records)** => 
- **why the first iterations of a GPU program are excluded from a profile (lazy module load, cuBLAS heuristics, clocks)** => 

## Reading an nsys Capture (Branch 28)
- **launch gap (GPU idle time between two kernels because the host has not enqueued the next one yet)** => 
- **busy time as the union of kernel intervals (kernels that overlap count once)** => 
- **attributing a kernel to a host range through its launch correlation id** => 
- **achieved bandwidth = bytes read per token / time per token** => 
- **kernel busy time versus wall time per token** => 
- **why batch 1 decode is limited by DRAM bandwidth and not by arithmetic** => 

## Profiling Workflow (Branch 28)
- **Nsight Systems (timeline) versus Nsight Compute (one kernel in depth)** => 
- **counter replay (why a kernel is run several times and the program is slow under ncu)** => 
- **achieved occupancy** => 
- **stall reasons** => 
- **DRAM throughput as a percentage of peak** => 
- **sampling clocks and thermal throttling as a source of run-to-run variance** => 

## Baselines (Branch 29)
- **why a baseline must serve the identical prompts (same tokens, same lengths)** => 
- **SplitMix64 and rejection sampling to avoid modulo bias** => 
- **linear-interpolation percentiles** => 
- **TTFT versus TPOT definitions and why every system must use the same ones** => 
- **static batching (the batch runs until its longest request finishes) versus continuous batching** => 
- **left padding with an attention mask and explicit position ids** => 
- **Python and launch overhead as the limit of an eager framework at batch 1** => 
- **sdpa versus eager attention in transformers** => 
- **prompt processing (prefill) throughput versus token generation (decode) throughput** => 
- **GGUF and quantization types (why the baseline model must be BF16 to be comparable)** => 
- **offloading layers to the GPU (-ngl)** => 
- **categorical color slots assigned in a fixed order (color follows the entity)** => 
- **direct labels plus a legend (identity not by color alone)** => 
- **median over repeated runs (why not the mean for noisy timings)** => 
- **log2 axis for batch sizes** => 

## Fused Add RMSNorm (Branch 30)
- **kernel fusion (what it saves: one launch and one round trip through global memory)** => 
- **rounding an intermediate to BF16 on purpose (why the fused kernel must round the sum before squaring it)** => 
- **latency bound versus bandwidth bound (how to tell from time that does not scale with bytes)** => 
- **L2 reuse (why the sum read back in the second pass costs no DRAM traffic)** => 
- **`dram__bytes.sum` and `gpu__time_duration.sum` in Nsight Compute** => 
- **why a fused kernel's gain shows in launch gaps and not in its own duration** => 

## Fast RoPE (Branch 31)
- **`__powf` versus `powf` versus host `std::pow` (why the same formula gives different last bits)** => 
- **passing a lookup table to a kernel by value (kernel parameter space limit)** => 
- **why a one-ulp change in a rounded sine changes many BF16 outputs after a subtraction** => 
- **`if constexpr` (a discarded branch is not instantiated in a template)** => 
- **nvcc warning #177-D (declared but never referenced)** => 
- **computing a value once per thread and reusing it across a loop (amortizing sincosf over heads)** => 
- **latency bound serial loop versus parallel threads (why 36 dependent loads cost about 20 us)** => 
- **block shape from the problem shape (threads = pairs times head groups)** => 
- **compute-sanitizer memcheck and leak check (what 0 errors, 0 bytes leaked rules out)** => 
- **launch-bound versus latency-bound at 1 token (why 6 us is the floor for a tiny kernel)** => 

## Fast SwiGLU (Branch 32)
- **vectorized global loads (`uint4`, 16 bytes per thread) versus 2-byte loads** => 
- **alignment requirement for a vector load (why `ff % 8 == 0` and a 16-byte aligned base pointer)** => 
- **`reinterpret_cast` between `uint4` and `__nv_bfloat16[8]` (type punning in registers)** => 
- **scalar fallback path (why the odd-ff and shifted-pointer tests exist)** => 
- **`gridDim.y` and `gridDim.z` limit of 65535 versus `gridDim.x` limit of 2^31 - 1** => 
- **flattening a 2D (row, column) launch into a 1D index with `/` and `%`** => 
- **compute-sanitizer memcheck and leak check on a kernel with vector loads (what 0 errors rules out for 16-byte accesses)** => 
- **memory bound versus latency bound (why 4096 tokens reaches the bandwidth peak and 1 token does not)** => 
- **achieved DRAM bandwidth (bytes moved divided by kernel time, compared with the measured peak)** => 
- **occupancy and block count at small sizes (3 blocks on 26 SMs)** => 
## Results Page (Branch 30)
- **near tie (two tokens whose logits differ by a BF16 ulp or two, so either may win)** => 
- **why exact match on 64 free-running tokens is a stricter test than teacher-forced argmax** => 
- **generated documentation blocks between markers (keeping numbers from going stale)** => 
- **reproducibility record (commit, driver, CUDA version, GPU, date next to every number)** => 

## Fast SwiGLU small batch (Branch 33)
- **choosing a kernel by launch size (why the best kernel at 1 token is not the best at 512)** => 
- **`cudaDeviceGetAttribute` and `cudaDevAttrMultiProcessorCount` (querying the SM count at run time)** => 
- **work per thread versus number of blocks (8 dependent `expf` chains in few threads versus 1 in many)** => 
- **comparing ncu timings across sessions (why laptop clocks make absolute times drift and ratios within a run stay valid)** => 

## Serving with Decode CUDA Graphs (Branch 34)
- **mixing eager prefill steps with graph replays on one stream (shared buffers, ordering)** => 
- **choosing buckets (powers of two up to max batch) and the cost of padded rows** => 
- **why the executable graph is enough for replay (destroying the `cudaGraph_t` after instantiate)** => 
- **opaque CUDA handle types in plain C++ headers (`CUgraphExec_st` forward declaration)** => 
- **compute-sanitizer memcheck on captured graphs** => 
- **nsys `--cuda-graph-trace=node` (seeing kernels inside a graph launch)** => 

## Wiring Fast Kernels (Branch 36)
- **exact ties in BF16 logits and why greedy decoding is not batch-invariant across cuBLAS batch sizes** => 
## Paged Attention v2 (Branch 35)
- **rescaling a partial result when the running maximum changes (`exp(m_old - m_new)`)** => 
- **combining partial softmax results (max, sum, weighted sum) from several threads in a fixed order for determinism** => 
- **why per-row shared memory that grows with the context caps the context length** => 
- **attention cost grows linearly with the context while the weight GEMVs do not (where attention overtakes them)** => 
- **sharing one test suite between two implementations of the same function (a function-pointer test harness)** => 

## Paged Attention v2 Optimization (Branch 37)
- **coalesced global memory loads (consecutive lanes reading consecutive addresses)** => 
- **warp shuffle reductions (`__shfl_xor_sync`) and why the lanes of a group must all reach the call** => 
- **splitting a reduction over idle threads into slices and combining the partials in a fixed order** => 
- **splitting the context of one query across several blocks and merging the partial softmax results (flash-decoding)** => 
- **latency-bound versus bandwidth-bound kernels (low DRAM throughput and low warps active)** => 

## Wiring Paged Attention v2 (Branch 38)
- **why a sampled output can flip when only the batch composition changes (rounding of a different GEMM shape)** => 

## Add RMSNorm Tuning (Branch 39)
- **128-bit vector loads and stores (`uint4`) and the alignment they need** => 
- **keeping a row in registers between two passes instead of re-reading it from memory** => 
- **butterfly reduction with `__shfl_xor_sync` so every lane ends with the total** => 
- **why changing the summation order changes the last bits of a float sum** => 

## Split-Context Attention (Branch 40)
- **a test harness that takes any callable (`std::function`) instead of a function pointer** => 
- **flash decoding: splitting one row's context across thread blocks and merging the partial softmax results** => 
- **why one block per (row, head) leaves the GPU idle at batch 1 (grid size against the SM count)** => 
- **merging two partial softmax results (m, l, acc) with the exp(m_a - M) rescale** => 
- **a caller-owned scratch buffer for a multi-kernel operation and why its contents must not matter** => 
- **why empty partitions need a neutral element in a merge (-inf maximum, 0 sum)** => 
- **parameterized tests over two axes (`testing::Combine`)** => 

## Wiring Split Attention (Branch 42)
- **choosing a kernel variant at launch time from the problem shape (a launch heuristic)** => 
- **why a CUDA Graph replays the launch parameters it captured (grid size, kernel choice) even when the inputs change** => 
- **why a kernel timed in a warm loop can be faster than the same kernel inside a forward pass (cache state between launches)** => 

## llama.cpp Baseline (Branch 44)
- **pinning a dependency to a release tag so a baseline number can be reproduced** => 
- **CMAKE_CUDA_ARCHITECTURES and why a binary built for one GPU architecture does not run on another** => 
- **unsigned integer wraparound when a later timestamp reads smaller than an earlier one** => 
- **JSON Lines output and parsing a tool's machine-readable stream apart from its logs** => 
- **cold-start cost in the first measured configuration and a discarded warm-up run** => 
- **argparse subcommands (`add_subparsers`)** => 
- **why TTFT in an offline benchmark includes queueing, and why two systems must serve the same number of requests to compare it** => 
- **placing text in data coordinates with a fixed offset in points (`offset_copy`)** => 

## Graphs for Split Attention (Branch 43)
- **capturing one graph per launch configuration and choosing among them at replay time** => 
- **`std::map` with a `std::pair` key and `contains` (C++20)** => 

## Roofline (Branch 45)
- **peak FLOP/s of tensor cores and why a large square GEMM is the way to measure it** => 
- **`cublasGemmEx` with BF16 inputs and `CUBLAS_COMPUTE_32F`** => 
- **ridge point of a roofline (peak FLOP/s / peak bandwidth)** => 
- **arithmetic intensity of a GEMV against a GEMM with B rows (why batching moves a point right on the roofline)** => 
- **why attention's arithmetic intensity does not grow with the batch size (each row reads its own KV cache)** => 
- **log-log axes and why the bandwidth roof is a straight line on them** => 
- **shell arithmetic expansion `$(( ))`** => 

## Engine API Contract (Branch 48)
- **Server-Sent Events (`text/event-stream`, `data:` lines) and how they differ from WebSockets** => 
- **CORS preflight requests (`OPTIONS`, `Access-Control-Allow-Origin`)** => 
- **versioning a JSON format so old clients keep working (additive fields, a version number)** => 
- **`nlohmann::ordered_json` versus `nlohmann::json` (key order in the output)** => 
- **passing a `std::function` callback so a pure library function can use state that lives in the caller** => 
- **an optional out-parameter (`std::vector<T>* = nullptr`) to record data without changing the normal call path** => 
- **incremental detokenization (why one token's text depends on the tokens before it)** => 

## Web Site Scaffold (Branch 50)
- **static export (`output: "export"`): pre-rendering every page to HTML at build time** => 
- **CSS custom properties as design tokens and switching them with a `data-theme` attribute** => 
- **why a theme script must run before the first paint (flash of the wrong theme)** => 
- **`min-width: 0` on a flex child so it can shrink and scroll instead of widening the page** => 
- **importing JSON generated at build time into a page (data as a build input instead of a fetch)** => 

## Web Prototypes (Branch 51)
- **`useSyncExternalStore` for state that lives outside React (here the `?v=` URL parameter)** => 
- **re-mounting a component with a changed `key` to restart its animations** => 
- **binary search over sorted step end times** => 
- **drawing on a `<canvas>` with `requestAnimationFrame` and pausing it with `IntersectionObserver` and `visibilitychange`** => 
- **device pixel ratio: why a canvas needs a backing store larger than its CSS size** => 
- **sampling a replay on a timer (`setInterval`) instead of every animation frame for React state** => 
- **`IntersectionObserver` with a narrow `rootMargin` band to find the section in the middle of the screen** => 
- **why a CSS `translateX` in px misplaces an element inside a scaled SVG `viewBox`** => 
- **emphasis encoding: one series in the accent, the rest in gray, identified by stroke pattern and labels** => 

## Web Overview (Branch 52)
- **route groups in the Next.js App Router (a `(folder)` that adds a layout without adding a URL segment)** => 
- **`svh`, `lvh` and `dvh` viewport units on phones (why `100vh` jumps when the address bar hides)** => 
- **overlapping replay cycles on one continuous clock to hide a loop seam** => 
- **`matchMedia` and its `change` event for reading a media query from JavaScript** => 
- **scroll-linked animation: mapping a section's scroll progress (0 to 1) to `scaleY`** => 
- **`position: sticky` inside a grid column (`align-self: start` so the sticky element is shorter than its row)** => 
- **`whileInView` with `once` and a negative bottom root margin** => 
- **hydration mismatch and what `suppressHydrationWarning` does (one element deep)** => 
- **a module-level store read with `useSyncExternalStore` to share one flag between components without a context provider** => 
- **why an element hidden with `aria-hidden` needs a visually hidden (`sr-only`) copy of its text** => 
- **writing to the DOM through refs inside a `requestAnimationFrame` loop instead of setting React state every frame** => 

## Kernel Pages Data (Branch 53)
- **`node --test`, Node's built-in test runner** => 
- **why `cmd && echo ok` under `set -e` does not stop a script when `cmd` fails** => 
- **syntax highlighting at build time (shiki) with two themes as CSS variables** => 

## Kernel Pages (Branch 54)
- **the `popstate` event, and why back and forward navigation should keep the browser's restored scroll position** => 
- **`position: sticky` only sticks inside its parent: why the figure must be a direct child of the story container** => 
- **hydration mismatch from floating point: `Math.exp` can differ in the last digit between Node and the browser** => 
- **`IntersectionObserver` root margins as a band across the middle of the screen** => 
- **`generateStaticParams` and `dynamicParams = false` for a static export** => 
- **SVG `transform-box: fill-box` and why motion wants `originX`/`originY` instead of `transform-origin`** => 
- **what `initial={false}` on `AnimatePresence` does to every motion element inside it** => 
## Chat Prompt Workloads (Branch 49)
- **raw string literals (`R"(...)"`) for embedding JSON in C++ tests** => 
- **why a benchmark workload with random token ids and one with real prompts can behave differently (EOS, output lengths)** => 

## Fused Add + RMSNorm Page (Branch 55)
- **SVG `transform` animations (`x`, `y` in motion) versus animating `cx`/`cy` or `x` attributes** => 
- **keyframe `times` with a per-segment `ease` array** => 
- **why a variable reassigned inside a `.map` during render breaks React's rules (the `react-hooks/immutability` lint)** => 
- **`Page.captureScreenshot` clip coordinates are page coordinates, not viewport coordinates** => 
- **xor butterfly (`__shfl_xor_sync`) versus a tree reduction (`__shfl_down_sync`): which lanes end up holding the total** => 
- **animating `clip-path: inset(... round r)` to reveal a bar without distorting its rounded ends (and why `scaleX` squashes `border-radius`)** => 
- **`PointerEvent.pointerType` and why hover effects should ignore touch (a tap fires `pointerenter` and no `pointerleave` until the next tap)** => 

## RoPE Page (Branch 56)
- **React `key`s: unique among siblings, and what React does when two children share one** => 
- **rotary position embedding: why rotating q and k by position makes their dot product depend only on the distance between tokens** => 
- **`rotate_half` pairing (i with i + d/2) versus interleaved pairing (2i with 2i + 1), and why the weights fix the choice** => 
- **catastrophic cancellation: why one ulp of an input can be many ulps of `a·c − b·s`** => 
- **`__powf` versus `powf` versus the host's `std::pow`: which are correctly rounded and which are not** => 
- **coalesced global loads: when a warp's 2-byte accesses already use full memory transactions without 128-bit loads** => 
- **SVG rotation in motion around a group's own origin (an invisible circle to center the fill-box)** => 

## SwiGLU Page (Branch 57)
- **SwiGLU: why an MLP multiplies a gated branch by a second linear branch instead of applying one activation** => 
- **silu (swish), g · sigmoid(g): its shape for negative and large inputs** => 
- **why rounding an intermediate to BF16 (silu before the product) changes the final BF16 result** => 
- **`gridDim.x` versus `gridDim.y` and `gridDim.z` limits, and a flat 1D grid with the row and column derived from the index** => 
- **`uint4` loads and stores: 16-byte vector memory instructions and their alignment requirement** => 
- **memory bound versus latency bound: why a kernel with too few blocks cannot reach the bandwidth roof** => 
- **choosing a kernel at launch time from the SM count (`cudaDevAttrMultiProcessorCount`)** => 

## GEMM Page (Branch 58)
- **failing the build when a number cannot be read out of a document, instead of falling back to a hand-copied value** => 
- **row-major versus column-major storage, and the leading dimension (`lda`) of a matrix** => 
- **why asking cuBLAS for Yᵀ = W · Xᵀ gives a row-major Y = X · Wᵀ with no copy** => 
- **GEMV versus GEMM: why a matrix-vector product reads every weight once for one multiply-add** => 
- **arithmetic intensity (FLOP per byte) and the ridge point of a roofline** => 
- **why batching moves a memory-bound GEMM right on the roofline without changing its time** => 
- **tensor cores: which of the profiled cuBLAS kernels (gemvx, cutlass tensorop, nvjet) use them** => 
- **log-log axes: why a bandwidth ceiling is a straight line of slope 1 on a roofline** => 

## CUDA Graphs Page (Branch 59)
- **the gap between two kernels on one stream, and why it stays when the CPU is far ahead** => 
- **an Nsight Systems sqlite export: the CUPTI kernel and runtime tables, joined by `correlationId`** => 
- **stream capture (`cudaStreamBeginCapture`, `cudaStreamEndCapture`) and what may not happen while a stream is capturing** => 
- **`cudaGraph_t` versus `cudaGraphExec_t`, and what `cudaGraphInstantiate` does once so a launch is cheap** => 
- **why a replayed graph needs its inputs at the same device addresses on every step** => 

## Reading the Graph Gaps (Branch 60)
- **why the throughput gain of CUDA Graphs shrinks with the batch while the time saved per decode step does not** => 

## Paged KV Page (Branch 61)
- **first-fit allocation: why the block manager's lowest free block keeps the pool's used ids small** => 
- **checking a model of a system against its own recorded log (replaying a trace and comparing every step)** => 
- **internal fragmentation: why a paged cache wastes at most one partly filled block per request** => 
- **the null block: why block 0 is never handed out and what a table entry of 0 means** => 
- **recompute-style preemption: freeing a request's blocks and rebuilding its cache from its tokens later** => 

## Kernels Polish (Branch 62)
- **scrollytelling: choosing the active step from scroll position, and why an IntersectionObserver band can sit behind a sticky element** => 
- **throttling a scroll handler to one run per frame with `requestAnimationFrame`** => 
- **Tailwind `max-sm:` variants: styling only below a breakpoint** => 
- **`aspect-ratio` as a minimum: why an in-flow child can make the box taller and an absolutely placed one cannot** => 
- **stacking elements in one grid cell (`col-start-1 row-start-1`) instead of `position: absolute`** => 

## Polish (Branch 63)
- **Open Graph and Twitter card meta tags: what a link preview reads from a page** => 
- **Satori: rendering JSX to SVG with flexbox only, and why it needs the font file itself** => 
- **`metadataBase`: why social image URLs must be absolute** => 
- **a route handler pre-rendered by a static export (`force-static` + `generateStaticParams`)** => 
- **WCAG contrast ratio: relative luminance, and the 4.5:1 and 3:1 thresholds for small and large text** => 
- **roving tabindex: one Tab stop per widget, arrow keys inside it** => 
- **`:focus-visible` versus `:focus`: why a mouse click does not draw the focus ring** => 
- **skip links and `tabIndex={-1}`: moving focus to an element that is not normally focusable** => 

## Sampling Bench (Branch 65)
- **FP64 throughput on consumer GPUs: why a double-precision `log` can dominate a kernel** => 
- **segmented radix sort (`cub::DeviceSegmentedRadixSort`): sorting many rows in one call** => 
- **a lower-bound baseline: timing only the first stage of the alternative** => 
- **pipe utilization in Nsight Compute (`sm__pipe_fp64_cycles_active`)** => 

## Split Attention Page (Branch 66)
- **waves per SM: grid blocks divided by the blocks all SMs can hold at once** => 
- **occupancy limiters: registers, warps, shared memory and the block cap, and which one binds** => 
- **tail effect: why a grid of 1.64 waves runs about as long as one of 2** => 

## Attention v2 Page (Branch 67)
- **dynamic shared memory: the third launch argument, and the 48 KB default per block** => 
- **why a per-token shared-memory buffer caps the context a kernel can take** => 
- **uncoalesced loads: threads reading addresses 128 bytes apart** => 

## Layer Map Ends (Branch 68)
- **embedding lookup as a gather: why it is a copy, not a matrix multiply** => 
- **why only the last token of a prompt goes through the LM head** => 
- **`aria-expanded` and `aria-controls` on a disclosure button** => 

## Sampling Page (Branch 69)
- **the Gumbel-max trick: why argmax(logits / T + Gumbel noise) is a sample from the softmax** => 
- **counter-based random numbers (Philox): noise as a pure function of (seed, offset)** => 
- **order-preserving float to integer keys: flipping the bits of negative floats** => 
- **top-k and top-p by binary search over a threshold instead of a sort** => 
- **chi-square goodness of fit: testing a sampler against the distribution it should follow** => 

## Dead Ends Page (Branch 70)
- **latency bound versus bandwidth bound: why fewer bytes did not make the fused kernel faster** => 
- **a dependent chain of global loads: why serial work per thread hides nothing** => 
- **reading a profile before explaining it: the CPU-bound story the timeline disproved** => 

## Story Navigation (Branch 71)
- **rel="prev" and rel="next" on links: telling browsers and crawlers the reading order** => 

## KV Visualizer (Branch 72)
- **SentencePiece pieces: the ▁ that marks a leading space, and byte tokens like <0x0A>** => 
- **why decoding text and encoding it again can give different token ids** => 
- **internal fragmentation versus external fragmentation: empty slots inside a block, free blocks that are not next to each other** => 
- **first-fit allocation of a contiguous range** => 
- **isometric projection: drawing a 3D grid with 2D canvas paths** => 

## HTTP Server (Branch 73)
- **one serializer for two consumers: why the trace file and the live stream share step_json** => 
- **OpenAI chat completions: messages, roles, finish_reason and usage** => 
- **Server-Sent Events: the data: and event: lines and the blank line that ends an event** => 
- **HTTP 400 versus 500: whose fault an error is** => 
- **CORS: the Origin header, Access-Control-Allow-Origin and why the browser, not the server, enforces it** => 
- **preflight requests: OPTIONS, Access-Control-Request-Method and Access-Control-Request-Headers** => 
- **Private Network Access: why Chrome asks before a public page calls localhost** => 
- **Vary: Origin and caches** => 
- **condition variables: wait_for with a predicate and spurious wakeups** => 
- **bounded queues: drop-oldest versus blocking the producer (backpressure)** => 
- **weak_ptr: observing an object without keeping it alive** => 
- **sliding windows over a deque: trimming old entries on read and write** => 
- **percentiles over a time window versus over a whole run** => 
- **stop strings: matching across token boundaries by holding back a partial match** => 
- **Add 11 todo_joe tests in `tests/todo/unit/test_scheduler_cancel.cpp` (target `todo_unit_tests`). They were validated against a throwaway implementation (all pass) and deliberate mutants of it (blocks not freed, request kept, waiting queue not updated, returned as finished, running list reordered), each caught by at least one test; the reorder mutant needed a new test. (Part C stub)** => 
- **cancelling a request: what must be undone in the scheduler and the block manager** => 
- **one thread owns the scheduler: handing work to it through an inbox instead of locking it** => 
- **std::jthread and std::stop_token** => 
- **dependency injection: a Backend interface so the GPU can be faked in tests** => 
- **chunked transfer encoding and why a stream has no Content-Length** => 
- **detecting a client that went away: failed writes and peeking at the socket** => 
- **thread pool per connection: why a long-lived SSE stream holds a worker** => 
- **simple requests: why a text/plain POST skips the preflight and still reaches the server** => 
- **DNS rebinding: what an Origin check stops and what it does not** => 
- **Add `make_gpu_backend` (`src/server/gpu_backend.cpp`), which sizes the KV cache as `bench` does and runs `serve_step`, and a GPU test that serves four concurrent streamed greedy completions on an ephemeral port and compares each with `generate` (the short `capital` prompt, since the paged and contiguous paths may differ at near-ties on longer answers). (Part B)** => 

## Dashboard (Branch 75)
- **`git log -1 --format=%h -- <path>`: the last commit that touched a file** => 
- **nearest-rank percentile: p99 of 24 values is the largest one** => 
- **reconciling a client-side model with a server total it can observe** => 
- **Node type stripping: running a .ts file without compiling it** => 
- **driving a canvas from a requestAnimationFrame loop outside React state** => 
- **IntersectionObserver and visibilitychange: stopping work nobody can see** => 
- **devicePixelRatio: sizing a canvas backing store for sharp lines** => 
- **exponential smoothing toward a target: 1 - exp(-dt / tau) per frame** => 
- **focus plus context: a zoomed view next to an overview bar** => 
- **`direction: rtl` with `<bdi>`: an ellipsis at the start so the newest text stays visible** => 
- **controlled versus uncontrolled inputs: setting a range input imperatively while it plays** => 
- **CORS preflight: OPTIONS, Access-Control-Allow-Origin and why a POST with a JSON body needs one** => 
- **Private Network Access (Local Network Access in newer Chrome): a public HTTPS page reaching localhost** => 
- **mixed content: an HTTPS page loading plain http** => 
- **`mode: "no-cors"` and opaque responses: telling a blocked server from a missing one** => 
- **Server-Sent Events: the event, data and blank-line framing, read from a fetch body stream** => 
- **AbortController: cancelling a streaming fetch, and the server freeing the request when the connection closes** => 
- **sprite caching: rasterizing a label once and blitting it with drawImage** => 

## Results Page (Branch 74)
- **median span versus median busy time: what the idle share of a step measures** => 
- **revealing an SVG line with an animated `clip-path: inset()` instead of `stroke-dashoffset`** => 
- **mapping pointer coordinates into an SVG's viewBox with `getScreenCTM()`** => 
- **`ResizeObserver`: redrawing a chart at its real pixel width so text keeps its size** => 
- **`aria-live` regions: announcing a changing chart readout to screen readers** => 
- **static batching against continuous batching: why the baselines' curves differ in more than kernel speed** => 

## Cancel and Host Check (Branch 76)
- **why a cancel must wait for the step in flight: update's tokens line up with the sequences by batch row** => 
- **DNS rebinding: why a same-origin request from an attacker's page reaches localhost with no Origin header** => 
- **the Host header: what it carries and why the browser will not let a page forge it** => 
- **shallow clones: why `git log` on a file names the boundary commit** => 

## QPS Sweep (Branch 81)
- **offered load against achieved throughput: what saturation looks like on a latency curve** => 
- **goodput at an SLO: why it differs from throughput** => 
- **Poisson arrivals: why requests bunch up even at a low average rate** => 

## Attention v2 README (Branch 78)
- **one block per query head against one block per KV head: what grouped-query attention could share** => 

## Prefill TTFT (Branch 79)
- **llama.cpp's logical batch (`-b`) against its physical micro-batch (`-ub`)** => 
- **bash arrays: why `"${args[@]}"` expands to nothing when the array is empty** => 
- **why one row per prompt token makes prefill KV reads grow with the square of the length** => 

## vLLM Baseline (Branch 80)
- **Python virtual environments: why a tool with a pinned torch gets its own** => 
- **Server-Sent Events: how a streaming completion arrives line by line** => 
- **open-loop load: why a client must send on schedule whether or not the server keeps up** => 
- **continuous usage stats: counting streamed tokens without trusting chunks** => 
- **chunked prefill: mixing prefill and decode in one step** => 
- **FlashAttention 2 against FlashInfer: two decode attention backends** => 
- **goodput at an SLO: why throughput alone hides missed deadlines** => 

## Chunked Prefill (Branch 82)
- **a per-step token budget: what it bounds and why it bounds decode latency** => 
- **why a long prefill raises every other sequence's TPOT** => 
- **why allocating blocks for the whole prompt at admission avoids running out halfway** => 
- **why a preempted sequence has to rewrite its KV from position 0** => 

## Prefill vs. Decode Prologue (Branch 87)
- **prefill: why all prompt positions can run through the model in one parallel pass** => 
- **decode: why generation is sequential, one token per step** => 
- **the KV cache: which tensors it stores and why attention can reuse them** => 
- **memory-bound against compute-bound: what limits a decode step** => 
- **decoding without a KV cache: why every token would redo the work of all earlier tokens** => 
- **reserving the worst-case length per request: why it strands memory** => 
- **fixed-size blocks drawn from one shared pool** => 

## Continuous Batching Prologue (Branch 88)
- **static batching: why a batch waits for its longest sequence** => 
- **continuous batching (iteration-level scheduling): revisiting the batch every step** => 
- **wasted slot-steps: idle batch slots as a cost of static batching** => 
- **first come first served admission up to max_batch** => 
- **preemption from the back of the running list when blocks run out** => 

## Toggle Transitions (Branch 89)
- **animating a highlight with clip-path inset instead of left and width** => 
- **ResizeObserver: re-measuring an element when its size changes** => 

## Foundations (Branch 86)
- **streaming multiprocessor (SM) and how many a GPU has** => 
- **shared memory per SM** => 
- **L2 cache** => 
- **grid, block, warp and thread, and which runs on which hardware** => 
- **warp divergence** => 
- **global memory, L2, shared memory and registers: size and speed order** => 
- **GDDR against HBM** => 
- **compute bound against memory bound** => 
- **FLOPs per byte (arithmetic intensity)** => 
- **the roofline model, slope, flat top and ridge** => 
- **matrix-vector product (GEMV) against matrix product (GEMM)** => 
- **prefill against decode** => 
- **kernel fusion and why it removes a round trip to global memory** => 
- **kernel launch and the intermediate tensor written between two kernels** => 

## RoPE sandbox (Branch 96)
- **rotation by an angle in a 2D plane** => 
- **rotate_half layout against interleaved pairs** => 
- **relative position from absolute rotations (why q·k depends on the distance)** => 
- **wavelength of a rotary frequency in tokens** => 

## GEMM Tiling Sandbox (Branch 95)

- **output tile and thread block tile** => 
- **shared memory tiling and data reuse** => 
- **arithmetic intensity of a tile (FLOP per byte)** => 
- **K loop and K step** => 
- **padding when the tile is larger than the matrix** => 
- **shared memory limit per SM and double buffering** => 
- **naive matrix multiply memory traffic** => 

## Paged attention stepper (Branch 92)
- **online softmax (running max, running sum, rescaled accumulator)** => 
- **why a new maximum rescales the old sum and accumulator by exp(old max - new max)** => 
- **numerically stable softmax (subtracting the maximum)** => 
- **block table (logical block to physical block)** => 
- **float32 rounding and why two summation orders differ in the last bits** => 
- **grouped reads: why a kernel reads a block at a time instead of one key** => 

## Sampling sandbox (Branch 93)
- **logits** => 
- **softmax** => 
- **temperature** => 
- **entropy** => 
- **top-k** => 
- **top-p (nucleus)** => 
- **Gumbel-max trick** => 
- **greedy decoding** => 
- **counter-based random numbers (Philox)** => 
- **cumulative probability (nucleus cutoff)** => 
- **argmax** => 
- **seeded reproducibility of sampling** => 
- **bits of entropy and perplexity** => 

## Smooth Sliders (Branch 97)
- **telling a click from a drag on a range input with pointer timing** => 
- **tweening a value with motion animate and onUpdate** => 

## Chunked Prefill Story (Branch 85)
- **interleaving prefill chunks with decode rows: how a step is shared between the two** => 
- **time to first token against time per token: what a smaller chunk trades** => 
- **preempting from the back of the running list: why the prompt in prefill is the first victim** => 
- **a sampled list: which rows of a step need logits** => 

## Chunked Prefill Sandbox (Branch 94)
- **time between tokens: what a decoding sequence feels when a step gets longer** => 
- **a stall measured in steps against a stall measured in tokens** => 
- **head-of-line blocking in a FCFS waiting queue** => 
- **preemption thrash: a restarted prefill that is preempted again** => 
- **a token budget against max_prefill_tokens: two different caps on a step** => 

## Roofline sandbox (Branch 91)
- **ridge point of the roofline as peak FLOP/s over peak bytes/s** => 
- **FLOPs and DRAM bytes of a matmul with weights read once and activations per row** => 
- **why batching raises arithmetic intensity of a matmul but not of attention** => 
- **grouped-query attention and the ratio of query heads to KV heads** => 
- **time at the ceiling as the larger of bytes over bandwidth and FLOPs over peak** => 
- **log-log axes and why a power law is a straight line on them** => 
- **reading a roofline plot: the slope, the flat top and the distance of a measured dot below the roof** => 
- **why measured attention sits far under its roofline** => 
- **cancelling a running tween when the user takes over the control** => 

## Chunked Prefill Wiring (Branch 83)
- **the row order of a mixed batch: decode rows first, then prefill chunks** => 
- **why a chunk that stops before the end of its prompt needs no logits** => 
- **a forward pass that samples nothing: why the layers still have to run** => 
- **why the same prompt can give different greedy tokens at different chunk sizes (GEMM kernels picked by row count)** => 
- **why mixed steps run eager while pure decode steps keep their CUDA Graph** => 
- **why the token budget must be at least the max batch** => 
- **why a smaller token budget delays the first token of a long prompt but steadies everyone else's TPOT** => 

## On-chip Memory Speeds (Branch 90)

### The microbenchmark
- **pointer chasing: measuring latency with a chain of dependent loads** => 
- **Sattolo's algorithm: a random permutation that is a single cycle** => 
- **`__ldcg` and `ld.global.cg`: loads cached in L2 but not L1** => 
- **`clock64()` against `%globaltimer`: SM cycles and nanoseconds from inside a kernel** => 
- **shared memory banks and bank-conflict-free access** => 
- **dependent FMA latency against FMA throughput** => 
- **register file size per SM (`regsPerMultiprocessor`)** => 
- **keeping a benchmark loop from being optimized away (live results, runtime operands, checking SASS)** => 
- **`cuobjdump -sass`: reading the machine code a kernel compiled to** => 
- **sizing a grid to one wave with `cudaOccupancyMaxActiveBlocksPerMultiprocessor`** => 

### The numbers
- **a working-set sweep: the L2 plateau and the drop to DRAM past the cache size** => 
- **copy bandwidth against read bandwidth** => 
- **load/store unit throughput: why 32-bit shared loads reach half the bank bandwidth** => 
- **address translation (TLB) misses in a pointer chase over a large buffer** => 
- **clock domains: SM clock against the L2 and memory clocks** => 

### On the site
- **a latency ladder: cycles per dependent load at each tier** => 

## Navigation Speed (Branch 99)
- **time-sliced rendering: why a busy main thread stretches a React transition render** => 
- **main-thread animations on SVG elements against compositor-only animations** => 
- **pausing offscreen animations with IntersectionObserver** => 
- **font subsets and unicode-range: when the browser downloads a face** => 
- **why a view transition waits for fonts that start loading during the commit** => 
- **browser scroll restoration on back and forward, and how scroll-behavior applies to it** => 
- **popstate on fragment navigation** => 

## Sandbox performance (Branch 98)
- **one shared tween helper instead of copied duration and easing literals** => 
- **forced synchronous layout: reading getBoundingClientRect after a DOM write** => 
- **FLIP animation and why it measures layout on every update** => 
- **useSyncExternalStore for a module-level store shared by many components** => 
- **retargeting a CSS transition every frame and why an ease-in-out curve then lags** => 
- **interpolating geometrically between two values on a log axis** => 
- **getSnapshot of useSyncExternalStore runs on every render, so it must be cheap** => 
- **pausing off-screen animation with IntersectionObserver** => 
- **layout shift: reserving space so changing content does not move its neighbours** => 
- **ease-out for user-initiated motion: why the first frames decide how responsive it feels** => 
- **lazy initial state in useState instead of work at module import** => 

## Chunked Prefill Under Load (Branch 84)
- **inter-token latency (the gap between two tokens of one request) against TPOT (the mean of those gaps)** => 
- **why a request's mean TPOT hides one long stall** => 
- **interleaving repeats across configurations so drift on the machine hits each one alike** => 
- **what splitting one prompt into chunks costs when nothing else is running** => 
- **why the cost of a prefill chunk grows with its position in the prompt, not only with its size** => 
- **a probe workload: one long request among short ones to isolate a stall** => 
- **an A/B rerun of an old binary to tell a code change from a machine change** => 
- **why chunked prefill shortens stalls but does not reduce prefill work** => 
- **reading a chart's provenance (commit, date, GPU) from a generated line of a doc at build time** => 
- **a log axis for tail latency against a linear axis for goodput** => 
- **a headline metric as a before and after pair from one controlled experiment** => 

## Color palette (Branch 85)
- **deepening a muted moodboard color until it passes WCAG contrast and CVD checks** => 
- **choosing label ink from the mark behind it instead of the page theme** => 
- **canvas colors read from CSS custom properties at draw time** => 
- **why Open Graph cards hard-code colors instead of reading CSS variables** => 
- **copy that names a color as a hidden dependency on the theme** => 
- **keeping a design record in step with a theme change** => 
- **undertone against highlight in a color system** => 
- **tinting a shadow with the background hue instead of black** => 
- **deepening a pastel for text while keeping it pale for fills** => 
- **tinting neutrals toward one undertone color** => 
- **keeping hard-coded colors outside the CSS in step with theme tokens** => 
- **next/font self-hosting a Google font at build time** => 
- **why a character scramble shifts layout in a proportional font** => 
- **tabular-nums keeping live numbers from jittering in a proportional font** => 
- **all-pairs versus adjacent-pairs checks for a categorical palette** => 
- **lightness difference as the separator that survives color blindness** => 
- **embedding a font file for a server-side image renderer** => 
- **reserving layout with an invisible copy of the final text** => 
- **keeping a text effect within its reserved width by matching glyph width classes** => 

## 3D book (Branch 100)
- **hatching a surface by its light level in a fragment shader** => 
- **patching a built-in three.js material with onBeforeCompile** => 
- **screen-space line width with LineMaterial and LineSegments2** => 
- **an inverted hull outline** => 
- **a canvas texture as a page of typeset text** => 
- **anisotropic filtering for text seen at an angle** => 
- **a page turn as a bent plane updated on the CPU** => 
- **framing a camera on a box for any aspect ratio** => 
- **projecting 3D corners to place a DOM overlay** => 
- **scaling DOM content to fit a box without scrolling** => 
- **why a ref callback written inline runs on every render** => 
- **lazy-loading a large library with a dynamic import** => 
- **a shadow-only object (colorWrite off) in three.js** => 
- **a pop-up fold as a scale on one axis** => 
- **a page curve that dips at the spine and what it hides at a viewing angle** => 
- **sizing a texture to the pixels it covers on screen** => 
- **texture memory: width x height x 4 bytes plus a third for mipmaps** => 
- **rendering into a DOM node outside the component tree with a React portal** => 
- **keeping component state while its portal target changes** => 
- **telling a click from a drag by pointer travel** => 
- **passing events from an imperative scene to React with a DOM CustomEvent** => 
- **a glass panel with backdrop-filter blur and a translucent fill** => 
- **animating to an auto width by measuring the content and transitioning a fixed width** => 
- **replaying an effect by changing a component key** => 
- **route groups to give some pages a different layout under the same URL prefix** => 
- **a lazy registry of dynamic imports keyed by slug** => 

## 3D book: cover and contents (Branch 101)
- **raycasting a whole group to hit-test a closed object** => 
- **serialising async animations so a new request waits for the current one** => 
- **mapping a raycast hit's UV coordinates back to a canvas region** => 
- **painting text pages onto a canvas with a scaled transform and manual line wrapping** => 
- **static route segments taking precedence over a dynamic segment** => 
- **staggering several tweens from one eased clock** => 
- **copying a mutated BufferGeometry's attributes into other meshes** => 
- **remapping indices when a list grows in the middle** => 
- **history.pushState inside the Next.js App Router** => 
- **a composite object that routes calls to the part that owns them** => 
- **loading a module on demand and caching its promise** => 

## 3D book: text size (Branch 114)

- **fit-to-box text sizing with a maximum size** => 

## 3D book: engine fixes (Branch 113)

- **blending a bent mesh into a resting shape by how flat each segment lies** => 

## 3D book: polish (Branch 115)

- **one type size across pages instead of fitting each page alone** => 
- **adjusting state while rendering to remember the last prop value** => 

## 3D book: add and RMSNorm (Branch 108)
- **scale invariance of RMSNorm** => 
- **a signed bar chart hung above and below a floating rail** => 
- **animating a bar height by scaling a unit box on one axis** => 
- **getBoundingClientRect returns transformed sizes, offsetWidth does not** => 

## 3D book: sampling (Branch 110)
- **sharing story data between a scroll page and a 3D view through module exports** => 
- **rendering the same JSX element into two portals bound to one state** => 
- **a horizontal cut plane as a threshold in a binary search** => 
- **routing a drag to one of several handles by the picked mesh** => 
- **framing a close-up camera so foreground cards do not cover the model** => 

## 3D book: split attention (Branch 107)
- **exporting a story's data so another view can reuse it** => 
- **instanced meshes for many identical blocks** => 
- **mapping a drag position to the nearest of a few stops** => 

## 3D book: paged KV cache (Branch 104)
- **reusing one story's steps in two views by exporting the step array** => 
- **a callback ref stored in state so an effect reruns when the element changes** => 
- **reading CSS custom properties from the element instead of the document root** => 
- **mapping pointer coordinates on a CSS-scaled element back to layout pixels** => 
- **shrinking text to fit a width with measureText** => 
- **instanced meshes with per-instance color for many small boxes** => 
- **an extruded Shape as a 3D area chart** => 
- **a transparent canvas texture on a horizontal plane as printed floor text** => 
- **hiding an instance by scaling it to almost zero** => 
- **one drag callback routed to whichever handle was picked** => 

## 3D book: CUDA Graphs (Branch 111)
- **sharing data between a 2D figure and a 3D model through named exports** => 
- **a timeline drawn to scale as a row of boxes on a time axis** => 
- **a lid that closes over a group as a pop-up scale** => 
- **a draggable knob that maps page x to a value range** => 
- **requestAnimationFrame throttling in a background tab** => 

## 3D book: paged attention (Branch 105)
- **splitting one component's JSX into named fragments shared by two layouts** => 
- **joining a prologue story and a main story into one run of spreads** => 
- **laying a label card flat on top of a model** => 
- **growing a bar from one end by scaling and shifting it together** => 
- **animating two durations side by side to scale** => 
- **getBoundingClientRect measures after CSS transforms, while clip-path insets use layout pixels** => 

## 3D book: chunked prefill (Branch 112)
- **a ref callback into state so an effect reruns when the element changes** => 
- **scaling a group on one axis to grow a bar from its left edge** => 
- **easing between two layouts when a dragged input changes the target** => 
- **snapping a dragged value to the nearest marked stop on release** => 
- **why a low camera elevation magnifies the near side of a scene in perspective** => 

## 3D book: attention v2 (Branch 106)

- **interpolating a running softmax state between chunk boundaries for animation** => 
- **a logarithmic slider mapping position to a power of two** => 
- **extrapolating a measured linear cost past the last data point** => 
- **shrinking canvas text to fit by measuring its width** => 
- **why a standing label is hidden by taller objects in front at low camera elevations** => 

## 3D book: GEMM (Branch 103)
- **sharing one set of controls between two portal targets** => 
- **the same bytes read row-major and column-major as a matrix and its transpose** => 
- **a 3D bar chart where two quantities share one shape** => 
- **easing a value toward a goal each frame with a capped rate** => 

## 3D book: foundations (Branch 102)

- **splitting one component's JSX into named parts that render either inline or into portals** => 
- **extruding a 2D shape into a solid with ExtrudeGeometry** => 
- **mapping a log scale onto a length** => 
- **inverting a log scale to turn a drag position back into a value** => 
- **throttling canvas texture redraws by quantizing the value drawn** => 

## 3D book: SwiGLU (Branch 109)
- **sharing one module's helpers between a figure and a 3D model** => 
- **dragging between several handles in one scene by remembering the grabbed one** => 
- **instanced meshes with per-instance colour for stacked blocks** => 
- **round-robin placement of blocks onto SMs** => 
- **a zero-height box still draws its top face** => 

## 3D book: chapter intros (Branch 117)

- **numbering pages from lazily loaded chapter lengths** => 
- **painting clickable rows on a canvas page with hit boxes in page coordinates** => 
- **a 2D canvas context keeps its transform between draws** => 
- **a deferred flag that must be cleared when the state it waits for is abandoned** => 
- **one source of truth for a number shown in several places** => 

## 3D book behind a tab (Branch 113)
- **one constant for a URL prefix so a section can move** => 
- **an active nav tab from the path prefix** => 

## 3D book: what each chapter is about (Branch 118)
- **wrapping an object to shift the indices its callers use** => 
- **routing a drag to the model that owns the grabbed handle** => 
- **BLAS routine naming (GE, MM, MV)** => 
- **an output element as a dot product of a row and a column** => 
- **M × N × K multiply-adds for a matrix multiply** => 
- **sharing one array by reference so later additions are seen** => 
- **prefill** => 
- **decode step** => 
- **TTFT (time to first token)** => 
- **token budget** => 
- **gated linear unit (GLU)** => 
- **Swish / SiLU, x × sigmoid(x)** => 
- **gate, up and down projections in a gated MLP** => 
- **why a gated MLP's width is 2/3 of 4 × hidden** => 
- **decode step (one forward pass per generated token)** => 
- **embedding table lookup by token id** => 
- **LM head and logits** => 
- **autoregressive generation (feeding the picked token back)** => 
- **softmax** => 
- **online softmax** => 
- **running maximum** => 
- **numerically stable exponent (subtracting the max)** => 
- **residual stream** => 
- **root mean square (RMS)** => 
- **RMSNorm against LayerNorm** => 
- **pre-norm transformer block** => 
- **kernel launch** => 
- **CUDA stream** => 
- **graph node and edge** => 
- **launch overhead vs kernel duration** => 
- **rotary position embedding** => 
- **query and key vectors** => 
- **relative position** => 
- **dot product as a similarity score** => 
- **KV cache** => 
- **block table** => 
- **paging (virtual memory)** => 
- **bfloat16** => 
- **query, key and value** => 
- **virtual memory paging** => 
- **streaming multiprocessor (SM) as the unit that runs thread blocks** => 
- **thread block: a group of threads resident on one SM until it finishes** => 
- **splitting the context so more blocks run side by side (split-K for attention)** => 
- **logit** => 
- **softmax temperature** => 
- **greedy decoding** => 
- **hit box centred on the visual centre of text** => 
- **animating width to a measured intrinsic size** => 

## Glossary tooltips (Branch 119)

- **tooltip vs. popover (role="tooltip", aria-describedby)** => 
- **Node.compareDocumentPosition for document order** => 
- **React.Children.map and cloneElement to transform a tree** => 
- **regex lookbehind for word boundaries** => 
- **portal (createPortal) for overlays that escape overflow** => 
- **hit-testing text drawn on a canvas texture through raycast UVs** => 

## CUDA Graph buckets (Branch 120)

- **padding a batch up to a captured graph's bucket: what the extra rows cost** => 
- **a geometric bucket grid (steps per octave) and its worst-case padding** => 
- **why graph count multiplies capture time and graph memory** => 

## Exercises from stub commits (Branch 121)

- **detached HEAD (git switch --detach) and getting back to a branch** => 
- **a PR's base commit vs. its merge commit** => 
- **git diff between two commits, limited to one path** => 
- **ctest -L (labels) and -R (name regex) to run a subset of tests** => 
- **CMAKE_CUDA_ARCHITECTURES=native and nvcc -arch=native** => 

## Start-here pages (Branch 122)

- **front matter: the pages of a book before its contents** => 
- **one decode step end to end: embedding, 22 layers, final norm, LM head, sampling** => 

## Book without build history (Branch 123)

- **React context to render the same component differently by where it is mounted** => 

## Five big ideas (Branch 124)

- **minimum time per decode token = weight bytes ÷ memory bandwidth** => 
- **KV cache size per token (layers × 2 × KV heads × head dim × bytes)** => 
- **throughput vs. latency (tokens per second vs. time per output token)** => 
- **internal fragmentation from reserving the maximum length** => 

## Chapter reviews (Branch 125)

- **retrieval practice: answering before reading the answer** => 

## Teaching pass (Branch 126)

- **a chapter's one-sentence lesson as the anchor for its details** => 
- **memory coalescing and 32-byte sectors** => 
- **warp shuffle (__shfl_xor_sync) reduction** => 
- **wave quantization (a grid slightly over one wave)** => 
- **scaled dot-product attention (why divide by √d)** => 
- **causal mask** => 
- **grouped-query attention vs. multi-head attention** => 
- **prediction before observation (the generation effect)** => 
- **weight reuse per byte (FLOP per byte grows with rows M)** => 

## Graph bucket grid (Branch 127)

- **geometric (octave) bucket grid: a fixed number of buckets per power of two** => 
- **padding waste vs. number of captured CUDA graphs** => 
- **power-of-two test with x & (x - 1)** => 

## FlashAttention prefill (Branch 128)
- **FlashAttention: tiling Q, K and V so the L x L score matrix never leaves the SM** => 
- **online softmax across key tiles (rescaling the running sum and output by exp(m_old - m_new))** => 
- **causal masking inside a tile and skipping tiles that are fully masked** => 
- **mma.sync m16n8k16 with BF16 inputs and FP32 accumulators** => 
- **why prefill attention is compute bound and decode attention is memory bound** => 
- **varlen batching with cumulative row offsets (cu_seqlens)** => 
- **chunked prefill: the cached prefix from the paged cache, the chunk's own K and V from the qkv buffer** => 
- **sizing a grid without reading device-side lengths on the host (graph capture)** => 

## Exercise paths (Branch 129)

- **CPU reference implementations of GPU kernels** => 
- **gathering K and V through a block table** => 
- **merging split partials with (max, sum, output)** => 
- **testing with NaN in unused cache slots** => 
- **float32 tolerance vs. BF16 rounding** => 

## Graph bucket wiring (Branch 130)

- **choosing the graph for a batch: the smallest captured bucket that holds it** => 
- **padded rows in a replayed graph: compute spent on rows nobody reads** => 
- **why a GEMM with M rows does about M FLOPs per weight byte, and where that meets the ridge** => 
- **cuBLAS picking a different kernel (tile shape) per problem size** => 

## Embedding lookup (Branch 131)

- **gather: copying rows of a table chosen by an index array** => 
- **one thread per 16-byte vector (uint4) and the alignment it needs** => 
- **flattening (row, column) work into one grid instead of one block per row** => 

## Prefill on the roofline (Branch 132)

- **prefill as many rows per weight read: FLOP per byte grows with the prompt** => 
- **compute-bound prefill vs. memory-bound decode** => 
- **effective TFLOP/s from a measured latency** => 
- **per-token prefill cost and why it grows with prompt length** => 

## Fusion and serving (Branch 133)

- **kernel fusion as removing a DRAM round trip and a launch** => 
- **why fusion saves bytes and launches, not arithmetic, at decode** => 
- **GEMM epilogue fusion** => 
- **TTFT as queue plus prefill, TPOT as one decode step** => 
- **goodput against a TTFT and TPOT target** => 

## Practice pass (Branch 134)

- **decode floor: weight bytes divided by bandwidth, on any GPU** => 
- **KV cache bytes per token and concurrent requests per GB** => 
- **bytes per weight against VRAM (why quantization matters)** => 
- **recall questions across chapters (retrieval practice)** => 

## Responsive page turns (Branch 135)

- **interruptible animations: compressing a running tween instead of waiting for it** => 
- **input latency vs. animation length** => 

## FlashAttention prefill wiring (Branch 136)

- **prefill chunk (rows of one sequence in a step) vs. decode row** => 
- **one block table row per chunk instead of one per token** => 
- **measuring a kernel behind a switch before making it the default** => 
- **mma.sync (the tensor core instruction) and its fragment layout: which lane holds which element of A, B and C** => 
- **m16n8k16: a 16 x 8 output from a 16 x 16 and a 16 x 8 input, 16 terms per dot product** => 
- **why the score fragment of Q K^T can feed P V without moving anything between lanes** => 
- **tiling queries and keys (FlashAttention) vs. one thread block per row** => 
- **template on head_dim so loops unroll and arrays stay in registers** => 
- **inline PTX (asm volatile) in a CUDA kernel** => 
## Graph buckets and the batch sweep on the site (Branch 137)

- **graph bucket (batch sizes that have a captured graph) and padding cost** => 
- **why throughput stops rising with batch size once a step turns compute bound** => 

## Embedding lookup and timeline scenes on the site (Branch 138)

- **a faster kernel that moves no end-to-end number (Amdahl's law)** => 

## Link hover underline in Every Byte (Branch 139)

- **overlay mesh with a shader instead of repainting a canvas texture** => 

## FlashAttention prefill on the site (Branch 140)

- **FlashAttention: tiling the score table instead of materializing it** => 
- **reading a fragment layout (which lane holds which element)** => 
- **log-log chart: a flat cost per token is a straight line** => 

## Profiling chunked prefill (Branch 141)

- **registers per thread decide how many thread blocks fit on an SM** => 
- **a grid a little larger than one wave: the leftover blocks run on a nearly empty GPU** => 
- **a launch cannot be shorter than its longest block** => 

## Flash prefill registers and Nsight Compute (Branch 142)

- **64-bit integer division on a GPU and the registers it costs** => 
- **theoretical against achieved occupancy** => 
- **tensor pipe utilization** => 
- **bytes requested from L1 in 32-byte sectors against the bytes a thread uses** => 

## Prefix caching (Branch 143)

- **prefix caching: why the keys and values of a token depend only on the tokens before it** => 
- **hashing a block by (hash of the previous block, its token ids)** => 
- **hash collisions and why a hit still compares the tokens** => 
- **reference counting shared blocks** => 
- **LRU eviction over blocks nobody holds** => 
- **why the last prompt token is always computed (logits for the first new token)** => 
- **copy on write and why sharing only full blocks avoids it** => 

## Speculative decoding (Branch 144)

- **speculative decoding: guess k tokens, verify them in one forward pass** => 
- **prompt lookup decoding (n-gram match against the context, no draft model)** => 
- **why the accepted tokens are exactly what plain decoding would sample** => 
- **acceptance rate and tokens per step** => 
- **why k + 1 rows of one sequence cost little more than one row at batch 1** => 
- **rolling back the KV cache after a rejected guess** => 

## Tensor parallelism (Branch 145)

- **tensor parallelism: splitting each layer's weights across GPUs (ranks)** => 
- **why attention heads can be split: heads only meet at o_proj, and o_proj is linear** => 
- **why MLP units can be split: rows of gate and up, columns of down** => 
- **all-reduce: summing the partial outputs of the ranks, twice per layer** => 
- **row slices against column slices of a row-major matrix** => 
- **tensor parallelism against pipeline parallelism and data parallelism** => 
- **why one GPU can check tensor parallelism but not speed it up** => 

## Load sweep with flash prefill (Branch 146)

- **goodput at an SLO** => 
- **measuring two systems in the same boot** => 
- **median of repeats against a single run** => 
- **longest gap between two tokens against TPOT p99** => 
- **where the time of a loaded run goes, by step kind** => 
- **the 99th percentile when the slow events are under 1% of the samples** => 
- **prose that a script parses** => 

## Idea first, history after (Branch 147)

- **the idea of a chapter against the history of how it was built** => 
- **block table** => 
- **contiguous reads within a block** => 
- **online softmax as one pass** => 
- **shared memory per block** => 
- **wave of thread blocks** => 
- **partial softmax merge** => 
- **kernel fusion saves bytes and launches, not arithmetic** => 
- **xor shuffle all-reduce** => 
- **128-bit vector loads** => 
- **gridDim.y limit of 65,535** => 
- **threshold search instead of a sort for top-k** => 
- **padding a batch to a graph bucket** => 
- **the ridge point as the line between memory bound and compute bound** => 
- **row-major W read column-major as its transpose** => 
- **a last-bit frequency error multiplied by the position** => 
- **launch-bound kernel at small token counts** => 
- **mma.sync fragment** => 
- **online softmax per row** => 
- **arithmetic intensity per byte loaded** => 
- **register-limited occupancy** => 
- **a profile per commit read from git history** => 
- **span and busy time of a step** => 
- **weight-read floor of a token** => 
- **quantization as fewer weight bytes per token** => 
- **prefix caching by sharing KV blocks** => 
- **speculative decoding acceptance rate** => 
- **reading-time estimate from a word count** => 
- **fragment identifier** => 
- **admission of a waiting request** => 
- **preemption of the last admitted sequence** => 
- **a block table per request over one shared pool** => 
- **a token budget per step** => 
- **waiting for the remaining time of a tween against a whole new one** => 
- **text that branches on the date of its data** => 
- **a number and the kernel it was measured with** => 

## One token end to end, and the memory budget (Branch 148)

- **a warm-up loop before a timed loop** => 
- **the median and percentiles of many short calls** => 
- **a sink value that keeps the optimizer from deleting a timed call** => 
- **a cost paid once per request against a cost paid once per token** => 
- **a decode step as one token in and one token out** => 
- **the chat template as text around the user's text** => 
- **a share of a whole against an absolute time** => 
- **one exhibit function shared by several chapters** => 
- **a fixed cost against a cost that grows with load** => 
- **bytes per cached token from the model's shape** => 
- **batch size and context length as one budget** => 
- **a pool sized once at start from the free memory** => 
- **bits per weight and what fits** => 
- **a package mirror near the CI runner** => 
- **a container on the host's network against a bridge network** => 

## Fewer pages, more terms (Branch 149)

- **a glossary alias matched by exact spelling** => 
- **the first use of a term on a page gets the card** => 
- **a controlled component against one that owns its state** => 
- **an accordion: opening one item closes the other** => 
- **animating height to auto** => 

## Speculative decoding wired into the step (Branch 150)

- **a test that moves out of the todo target once the implementation passes** => 
- **several rows of one sequence in a single decode step** => 
- **a draft row attends to the draft rows before it** => 
- **the first disagreement ends the accepted run** => 
- **spare batch rows as the budget for guesses** => 
- **a sampler keyed by seed and token position keeps speculation exact** => 
- **giving cache slots back after a rejected draft** => 
- **a host model that reads its context through the slot mapping** => 
- **a counter of proposed and accepted draft tokens as the acceptance rate** => 
- **a stream event per token when one step writes several** => 
- **a near tie in BF16 logits and why the row count can flip it** => 
- **break-even acceptance: the cost of extra rows against the tokens they yield** => 
- **an independent reimplementation as a check on recorded counts** => 
- **a figure rebuilt from recorded steps and checked against the recorder's counts** => 
- **a build that throws when the text no longer matches the measured data** => 
- **a list key by position when an id can repeat** => 
- **a per-sequence draft limit that halves on a rejection and doubles on a full accept** => 
- **a replay of a recorded answer under other settings, and what it cannot tell (the time)** => 
- **a number derived from list position instead of kept by hand** => 
- **a draft model: a small model proposes, the large one checks in one step** => 
- **rolling a KV cache back to the longest prefix two token lists share** => 
- **a function hook as the seam between a scheduler and a second model** => 
- **why a draft model must be many times faster than the model it drafts for** => 
- **why guessing pays less as more requests share the rows of a step** => 
- **accepted share against rows spent: what an adaptive draft limit trades** => 
- **Poisson arrivals and reading TPOT p50 against p99 under load** => 
- **a build that fails when a sentence stops matching its table** => 

## Tensor parallelism: the layout of one rank (Branch 151)

- **tensor parallelism: one model cut across N GPUs along the width of each layer** => 
- **why a slice of rows is one copy and a slice of columns is one copy per row** => 
- **an offset counted from the start of the file against one counted from the start of the data** => 
- **an error message as part of an interface that a test pins down** => 
- **reading a device buffer back to the host to check an upload** => 
- **a fixed cost per copy: why 90,000 small copies take longer than 200 large ones** => 
- **what tensor parallelism does not divide: the embedding and the LM head** => 
- **gathering scattered source pieces into one staging buffer when their destinations are contiguous** => 
- **an A/B in one session: why two numbers from different hours cannot be compared on this GPU** => 
- **one process per measurement when the tenth call behaves unlike the first** => 

## Tensor parallelism: a forward pass on the shards (Branch 152)

- **the config of a shard: a smaller model with the same hidden size** => 
- **the width of the query heads against the hidden size** => 
- **a reference to the result of a function that took a temporary, and why GCC warns about it** => 
- **an all-reduce: every rank ends with the sum of the partial results of every rank** => 
- **summing in float and rounding to BF16 once, against rounding after every add** => 
- **passing a small fixed array of pointers to a kernel by value** => 
- **a row-parallel and a column-parallel matrix: which side of a GEMM a split cuts** => 
- **two all-reduces per layer: after the attention output and after the MLP down projection** => 
- **a K/V cache per rank: each rank caches only its own KV heads** => 
- **running the ranks one after another on one GPU as a check of the split** => 
- **the largest logit difference as the measure of a reordered BF16 sum** => 
- **a test that runs the built program and reads its output** => 
- **extra memory of a split on one GPU: the tables every rank copies** => 
- **why N ranks on one GPU are slower than the whole model: more launches on narrower matrices** => 
- **reviewing code written by someone else before building on it** => 
## Late upload calls (Branch 154)

- **GPU performance states (P0, P2, P5) and the clocks each one allows** => 
- **dynamic clock lowering when the GPU is busy only a small part of the time** => 
- **why a host-to-device copy slows down with the memory clock** => 
- **the cost of cudaMallocHost and cudaFreeHost against the copy they serve** => 
- **changing one variable at a time: keeping the buffers against adding the same idle time as a sleep** => 
- **sampling nvidia-smi next to per-call timestamps to line up a slowdown with a state change** => 
- **minor and major page faults read with getrusage** => 
## Tensor parallelism chapter (Branch 153)

- **a glossary alias that is also an English verb** => 
- **why cutting the first matrix by rows and the second by columns makes the partial results add** => 
- **an elementwise activation between two cut matrices: why SwiGLU needs no sum** => 
- **what tensor parallelism costs in memory: tables copied into every rank** => 
- **a chapter that calculates bytes from the shape and checks them against measured MiB** => 
- **text left out until a measurement exists, behind one accessor** => 
- **checking a claim about shares by adding up the parts yourself** => 
## Timeline diagrams and page fit (Branch 155)

- **a moving copy that hands over to its final copy, and hides when motion is reduced** => 
- **clipping a CDP screenshot to one element: page coordinates add the scroll offset** => 
- **a time lane: drawing work that takes turns on one device** => 
- **fitting a list to a fixed page by scaling row pitch and type together** => 
- **deriving type size from row pitch so a list fills the page at any length** => 

## Every Byte fixes (Branch 156)

- **a page curl where the free edge leads the spine** => 
- **a gentle-start ease: sine in-out against cubic in-out** => 
- **patching a three.js material shader with onBeforeCompile** => 
- **why uploading a large canvas texture stalls a frame** => 
- **prefetching into the spare half of a double buffer** => 
- **renderer.initTexture: uploading a texture before it is drawn** => 
- **a hinge strip: a curve between two moving points** => 
- **picking the nearest of two meshes with one raycast** => 
- **hit slop: a hit area larger than what it marks** => 
- **recto and verso: why right-hand pages are odd** => 
- **drawing a shared detail in one place instead of in every painter** => 
- **aria-pressed on a toggle button** => 
- **usePathname after history.pushState in the Next.js app router** => 

## Site chrome (Branch 157)

- **a CSS-only tooltip with group-hover and has-[:focus-visible]** => 
- **rel=noopener noreferrer on links that open a new tab** => 
- **the hidden attribute: keeping markup in the page without showing it** => 
- **inertial scrolling: easing the scroll position toward a target each frame** => 
- **a non-passive wheel listener and preventDefault** => 
- **the View Transitions API: document.startViewTransition** => 
- **animating a view transition pseudo-element with element.animate** => 

## Root documents (Branch 159)

- **git mv: a rename git can follow in the history** => 
- **a relative link in Markdown resolves from the file that holds it** => 
- **where GitHub looks for a pull request template and issue templates** => 
- **private vulnerability reporting on GitHub** => 
- **the MIT license: what it permits and the one condition it sets** => 

## Motion pass (Branch 158)

- **a tooltip outside an overflow-hidden parent, placed from getBoundingClientRect** => 
- **a Tailwind arbitrary shadow color: shadow-[color:var(--x)]** => 
- **animating pathLength to draw an SVG line** => 
- **transform-box: fill-box for scaling an SVG shape about its own edge** => 
- **a quadratic Bezier curve in an SVG path (Q)** => 

## FP8 and batch-16 stubs (Branch 161)

- **FP8 E4M3: 1 sign bit, 4 exponent bits, 3 mantissa bits** => 
- **round to nearest, ties to even** => 
- **saturating a conversion in place of overflowing to NaN** => 
- **a quantization scale: stored = round(x / scale), read = stored * scale** => 
- **cuda_fp8.h: __nv_cvt_float_to_fp8 and __nv_fp8_e4m3** => 
- **a scale per output row (per-channel quantization)** => 
- **weights in 8 bits with activations in 16** => 
- **mma.sync with .e4m3 operands** => 
- **one block per (row, KV head): sharing K and V loads across a group of query heads** => 
- **P V as a second matrix product** => 

## Glossary terms (Branch 160)

- **service level objective (SLO)** => 
- **server-sent events (SSE)** => 
- **pinned (page-locked) host memory** => 
- **a causal mask** => 
- **a test oracle** => 

## Every Byte audit round (Branch 162)

- **NotImplementedError** => 
- **vectorisation** => 
- **a reference implementation** => 
- **a pre-norm residual** => 
- **grouped-query attention** => 
- **the LM head** => 
- **argmax** => 
- **memory bandwidth** => 
- **cache size** => 
- **bytes divided by bandwidth** => 
- **the Gumbel-max trick** => 
- **temperature** => 
- **a top-k threshold** => 
- **a discriminated union** => 
- **the temporal dead zone** => 
- **a static site search index** => 
- **HTML text extraction** => 
- **node:test** => 
- **the CSS :target selector** => 
- **useDeferredValue** => 
- **sticky positioning** => 
- **the combobox pattern** => 
- **aria-activedescendant** => 
- **dynamic import code splitting** => 
- **@starting-style** => 
- **CUDA graph replay** => 
- **profiler overhead** => 
- **time per output token** => 
- **a kernel span** => 
- **host overhead** => 
- **a scheduler** => 
- **continuous batching** => 
- **the bandwidth roof** => 
- **theoretical and effective bandwidth** => 
- **the null block** => 
- **a block pool** => 
- **token slots** => 
- **prefill** => 
- **decode** => 
- **query, key and value** => 
- **a causal mask** => 
- **dot-product attention** => 
- **softmax** => 
- **a reading path** => 
- **a reading-time estimate** => 
- **a pinned release tag** => 
- **a ggml backend** => 
- **a responsive table** => 
- **a permalink to a tag** => 
- **a sampler chain** => 
- **document.title** => 
- **a metadata title template** => 
- **aria-pressed** => 
- **a canvas texture repaint** => 
- **a route filter** => 
- **history.replaceState** => 
- **URLSearchParams** => 
- **localStorage** => 
- **index remapping** => 
- **a race condition** => 
- **a responsive breakpoint** => 
- **text pagination** => 
- **canvas measureText** => 
- **a running head** => 
- **back matter** => 
- **canvas text fitting** => 
- **significant figures** => 
- **rounding error** => 
- **a published spec** => 
- **HBM bandwidth** => 
- **the ridge point** => 
- **context length** => 
- **KV pool sizing** => 
- **a bound control** => 
- **progressive disclosure** => 
- **page fit** => 
- **quantization** => 
- **FP8 E4M3** => 
- **a scale factor** => 
- **a mantissa** => 
- **an exponent** => 
- **a stub exercise** => 
- **a forward reference** => 
- **title fitting** => 
- **label clearance** => 
- **scale overhead** => 
- **a quantized block** => 
- **aria-current** => 
- **a cross-fade** => 
- **focus-visible** => 
- **clip-path** => 
- **the Web Animations API** => 
- **client-side navigation** => 
- **progressive enhancement** => 
- **an entry point** => 
- **display rounding** => 
- **DRAM bytes per launch** => 
- **hidden size** => 
- **a latency-bound kernel** => 
- **a scalar path** => 
- **vector loads** => 
- **the FP64 pipe** => 
- **a top-k threshold search** => 
- **a launch gap** => 
- **idle share** => 
- **acceptance rate** => 
- **tokens per step** => 
- **a read floor** => 
- **kernel boundaries** => 
- **a mirrored control** => 
- **shared React state** => 
- **negative zero** => 
- **floating-point subtraction error** => 
- **an all-reduce** => 
- **a single source of truth** => 
- **4-bit weights** => 
- **a token budget** => 
- **a span** => 
- **the H100 SXM** => 
- **Llama 3 8B** => 
- **an SVG label** => 
- **schedule_chunked** => 
- **a caption** => 
- **HBM bandwidth** => 
- **a rounding rule** => 
- **a published peak** => 
- **the memory wall** => 
- **shared sandbox state** => 
- **a GEMV floor** => 
- **arithmetic intensity** => 
- **rows per weight read** => 
- **the compute-bound crossover** => 
- **a launch-bound kernel** => 
- **an overflow check** => 
- **measured bandwidth** => 
- **a label fit** => 
- **a canvas 2D isometric projection** => 
- **a piecewise-linear scroll remap** => 
- **a content layer** => 
- **HTML dialog showModal** => 
- **the inert attribute** => 
- **a Suspense fallback in a static export** => 
- **an import graph** => 
- **bytes per cached token** => 
- **a block table read** => 
- **cache reads per step** => 
- **an online softmax** => 
- **a split merge** => 
- **a key tile** => 
- **a sandbox readout** => 
- **title size** => 
- **a chunk width** => 
- **a page number** => 
- **a generated file** => 
- **an unreachable case** => 
- **a caption fit** => 
- **a row pitch** => 
- **a package mirror** => 
- **a retry loop** => 

## Book performance (Branch 163)

- **a shader precompile** => 
- **KHR_parallel_shader_compile** => 
- **a GPU readback** => 
- **willReadFrequently** => 
- **a long task** => 
- **an imperative handle** => 
- **a text bounding box** => 
- **a fit guard** => 
- **a custom event** => 

## Prefix caching implemented (Branch 164)

- **a reference count per block: when a shared block may be reused** => 
- **an LRU list with a stored iterator per entry, for removal in constant time** => 
- **why a hash hit still compares the tokens** => 
- **checking for room before changing anything, so a failed call leaves no trace** => 
- **why a rollback must not cut into a published block** => 
- **refusing a call that would write into a block another sequence holds** => 
- **a prefill that starts at the cached count** => 
- **publishing only the keys and values a finished step wrote** => 
- **a hit rate counted in tokens** => 
- **a fake model that checks every key a row reads** => 
- **why a different chunk boundary can flip a near tie (batch invariance)** => 
- **a switch that is on in the commands but off in the library** => 
- **a running total against a ratio in a metrics endpoint** => 
- **a second random stream, so an option leaves the old draws unchanged** => 
- **a cold request against warm ones** => 
- **why a cache hit lowers the time to the first token but not the time per token** => 
- **a before and after run to show that a new default changes nothing** => 
- **a build that fails when the line an excerpt ends on changes** => 
- **a file name that records the settings of a run** => 
- **a median over runs of a median over requests** => 
- **a block key that covers every token before the block** => 
- **a hit rate that is block arithmetic** => 
- **a build that fails when a hand-written table and its data files disagree** => 
- **a claim guarded by a check that throws when the data stops supporting it** => 
- **an SVG label that fades in with the bar it names** => 
- **a lane of bars whose widths ease to the choice on the rail** => 
- **a block whose material shows its state** => 
- **a timeline entry whose numbers come from the same chapter data** => 
- **a radix tree of token sequences** => 
- **copy on write** => 
- **cache-aware scheduling** => 
- **a replay that models the rules of a chapter, not the engine of today** => 
- **a stub exercise whose implementation has no pull request yet** => 
- **a generated file rebuilt from the static pages** => 
- **the order of a least recently used list after a reversed free** => 
- **a sandbox with several rails in one 3D exhibit** => 
- **a port of a block manager checked against hand-traced block ids** => 
- **a list split across facing pages at a part boundary** => 
- **one row pitch shared by every page of a list** => 
- **a waiting queue drained as blocks free up** => 
- **a title fitted to its line by shrinking the type** => 
- **a toolbar that drops its least needed parts on a narrow screen** => 
- **a status snapshot that says what was measured and what was left** => 

## A second model, Qwen2.5 (Branch 165)

### Scores that must not be rounded

- **why rounding a large score to BF16 changes the softmax** => 
- **a noise floor: the same model in BF16 against FP32** => 
- **eager attention against scaled_dot_product_attention** => 
- **a test whose scores are large and close together** => 
- **why an oracle can be wrong** => 

### The sdpa reference

- **a bit-exact test against a value-scale bound** => 

### A bias on a fused projection

- **beta in a GEMM** => 
- **adding a bias inside the GEMM instead of after it** => 
- **addmm** => 

### What Qwen2.5 changes in the checkpoint

- **a fused bias in q, k, v order** => 
- **an output head that shares the embedding's memory** => 
- **sliding window attention** => 

### Byte-level BPE and ChatML

- **a merge rank** => 
- **merging with a heap of candidate pairs and stale entries** => 
- **the byte to printable character table of GPT-2** => 
- **NFC normalization** => 
- **splitting text before BPE by Unicode category** => 
- **an added token matched before the split** => 
- **ChatML** => 

### Serving a long-context model

- **a context cap below what the model allows** => 
- **a second end-of-sequence token** => 

### Golden tests over two models

- **a tolerance per model, from its own noise floor** => 
- **a static object that must be destroyed before the CUDA runtime** => 

### Weight bytes in the bench summary

- **a constant that was true for one model** => 

### Benchmarking a second model

- **an A/B run in one session, alternating the two builds** => 
- **comparing two models by the bytes a step reads** => 

### The second model on the site

- **a figure whose numbers are computed from its own inputs** => 

## Business metrics (Branch 166)

### What a token costs

- **cost per million tokens** => 
- **throughput at a latency target** => 
- **SLO attainment against goodput** => 
- **energy per token** => 

### Real traffic

- **ShareGPT as a serving workload** => 
- **a long-tailed output length distribution** => 

## Production hardening (Branch 167)

### A client that leaves

- **polling a socket for a closed connection** => 

### Refusing work

- **admission limit: a full queue answers at once instead of late** => 
- **HTTP 429 and Retry-After** => 
- **a thread pool that a full queue can starve** => 

### Watching a server

- **Prometheus text format** => 
- **a counter against a gauge** => 
- **a cumulative histogram with le buckets** => 
- **content negotiation with the Accept header** => 
- **a soak test** => 

## Grouped decode attention (Branch 168)

### One block per KV head

- **one block per (row, KV head) with one warp per query head of the group** =>
- **a tile of keys and values staged in shared memory so one cache read serves the whole group** =>
- **block size from the model shape (group size times 32 threads)** =>

### Picking a kernel per step

- **choosing a kernel from the shape of the batch (the sum of the contexts against the longest one)** =>
- **a skewed batch: one long row sets the time of a grid with few blocks** =>
- **one CUDA graph per bucket and kernel choice** =>

### Measuring the grouped kernel

- **L2 sector hit rate as a count of re-reads** => 
- **warps active against the grid size (waves per SM)** => 
- **an instruction-bound kernel: far below the memory roof** => 

### Which clock a benchmark reads

- **CLOCK_MONOTONIC (slewed by time sync) against CLOCK_MONOTONIC_RAW** => 
- **a custom std::chrono clock (the Clock requirements)** => 

## GGUF and DeepSeek V4.1 Flash (Branch 169)

### Measuring llama.cpp on a model larger than memory

- **page cache and memory-mapped weights (RssFile against RssAnon)** => 
- **expert cache in VRAM (`--moe-cache-mib`)** => 

### The GGUF format

- **GGUF metadata and tensor table (typed keys, relative offsets, alignment)** => 
- **split GGUF files (`split.no`, `split.count`)** => 
- **quantized block (elements per block, bytes per block, super-blocks of 256)** => 

### The V4.1 config

- **mixture of experts (experts per token, shared expert, gating function)** => 
- **low-rank query and output projections** => 
- **sliding window and compressed KV layers** => 
- **YaRN rope scaling** => 

### Its tokenizer and prompts

- **pre-tokenizer as a sequence of splits** => 
- **control tokens against user-defined tokens** => 
- **reasoning effort in the prompt** => 

## OLMoE and mixture of experts (Branch 170)

### Its tokenizer

- **byte values that never occur in UTF-8** => 
- **the GPT-2 pre-tokenizer split** => 

### Loading it

- **llama.cpp's rotary permutation of Q and K** => 
- **merged expert tensors (`ffn_*_exps`)** => 
- **QK-norm** => 

### The three kernels

- **router (softmax over all experts, top-k)** => 
- **gather by row index** => 
- **gather-reduce against scatter-add with atomics** => 

### Running the experts

- **counting sort of token rows by expert** => 
- **host synchronization inside a layer, and why CUDA Graphs cannot capture it** => 

## llama.cpp on DeepSeek V4.1 Flash (Branch 171)

- **expert cache hit rate and disk bandwidth as the limit on decode speed** => 
- **why the batch size changes greedy tokens** => 
- **cgroup memory limit and the page cache** => 

## Admission under memory pressure (Branch 172)

### The two rules

- **free-block watermark at admission** => 
- **output reservation (worst-case KV demand of a request)** => 
- **preemption thrashing** => 

### The cost

- **recomputed tokens** => 
- **goodput against throughput** => 

## Quantized matrix products (Branch 173)

### Block formats

- **block quantization (scale and minimum per group)** => 
- **super-block and quantized scales (K-quants)** => 
- **bit planes in Q3_K and Q5_K** => 
- **subnormal FP16** => 

### The kernel

- **decode cost against bytes saved** => 
- **unaligned block loads** => 

## Host and GPU overlap (Branch 174)

### Scheduling

- **steps in flight** => 
- **one-step-late stop detection** => 
- **placeholder token** => 

### The kernel

- **gather with a skip mask** => 

## Compressed cache and sparse attention (Branch 175)

### The cache

- **compressed KV rows (mean of a group)** => 
- **open group at the end of the cache** => 

### Choosing rows

- **index head and index scores** => 
- **two-stage selection (blocks, then rows)** => 
- **deterministic top-k with ties** => 

### The kernel

- **attention over a gathered row list** => 

## Engram table lookup (Branch 176)

### The lookup

- **n-gram hashing** => 
- **hash heads and collisions** => 
- **conditional memory (Engram)** => 

### The table

- **IQ4_NL blocks** => 
- **page cache and O_DIRECT** => 

## Expert passes over a chunk (Branch 177)

- **expert reuse across a chunk** => 
- **expert cache slots and eviction order** => 
- **chunk length against waiting time** => 

## Reference tests against llama.cpp (Branch 178)

### Layer by layer

- **evaluation callback of a compute graph** => 
- **finding the first layer that differs** => 
- **weight repacking on the CPU** => 

### A model for CI

- **random-weight models as test data** => 
- **checking that a reference reacts to every setting** => 

## FP8 KV cache in the engine (Branch 179)

### Choosing a scale

- **clipping error against rounding error** => 
- **outlier dimensions in keys (massive activations)** => 
- **one scale per tensor, per layer or per head** => 

### What it costs

- **capacity bound against compute bound attention** => 
- **the cost of converting FP8 to FP32 on the general cores** => 
- **rounding boundaries that amplify small differences** => 

## A timeline that builds one machine (Branch 180)

### Dependencies

- **transitive dependencies** => 
- **lockfiles and pinned versions** => 

### Drawing less

- **ring buffers** => 
- **copying pixels against drawing text again** => 

### A story told by scrolling

- **scroll positions mapped to steps** => 

### Drawing one machine

- **draw calls and merged geometry** => 
- **instanced meshes and partial buffer updates** => 
- **frustum culling** => 
- **shadow maps** => 

### An engine as a drawing

- **Babbage's store and mill** => 

## A quick load check (Branch 182)

- **A/A test** => 
- **saturation point of a server** => 
- **noise floor of a benchmark** => 

## The X-ray (Branch 183)

- **CUDA event** => 
- **cudaEventElapsedTime** => 
- **observer effect of a measurement** => 
- **correlation ID in a profiler capture** => 
- **ray casting for picking** => 

## FP8 weights in the engine (Branch 184)

### The product

- **matrix-vector product with one warp per output row** => 
- **warp reduction of partial dot products** => 
- **reusing one weight load for every row of a batch** => 

### The quantizer

- **per-row (per-channel) scale** => 
- **round half to even** => 
- **subnormal numbers in E4M3** => 

### The measurements

- **perplexity** => 
- **threads per instruction (warp execution efficiency)** => 
- **local memory (the stack of a thread)** => 
- **why a prompt loses what a decode step gains** => 
