`__global__` - makes a function into a gpu kernel
- kernel - function that runs on the gpu, launched on the cpu, simt
  - simt - single instruction multiple threads - allows one instruction to be ran by different threads at the same time
    - thread - smallest set of instructions that a processor (either CPU or GPU) can execute

- `const` - readonly
- `const T*` - cannot modify the data being pointed to
- `T* var = &adr` - pointer with value of the object's memory address
  -  `adr` - the object to get the address of
  - `*var` - to modify or read the object at the address
  
block - 3D matrix of threads
- has dimensions of `blockDim.x`, `blockDim.y`, and `blockDim.z`
- `blockIdx.<x|y|z>` - 
grid - 3D matrix of blocks
- has dimensions of `gridDim.x`, `gridDim.y`, and `gridDim.z`
`threadIdx.<x|y|z>` - 

`T atomicAdd(T* address, T val)` - reads value at `address`, adds `val` to the value at `address`, and then writes the new value back into `address`
- `address` - pointer to a location in memory (can be global or shared)
- `val` - the value to add
- returns the old value that was at the address before `val` was added
 
`idx = blockIdx.x * blockDim.x + threadIdx.x` - for 1d kernels, skips block dimensions that are on the layers under it, and adds the thread offset to find the exact thread
- `idx` - global idx of the thread
- `blockIdx.x` - current layer of the block the thread is on
- `blockDim.x` - number of threads in each block layer
- `threadIdx.x` - thread offset from the first one in the layer

`__shared__` - allocates something on the shared memory instead of the global memory (vram), sits next to SMs
- Streaming Multiprocessor (SM) - essentially a CPU core but for GPUs and optimized for parallel computing

`unsigned` - makes the minimum value 0, and doubles the maximum positive value it can hold

`__syncthreads()` - pauses the block it is called in, forces all threads in the block to be at the same code, essentially a checkpoint

`>>=` - shifts all bits to the right by one
