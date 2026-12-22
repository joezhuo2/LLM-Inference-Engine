`__global__` - makes a function into a gpu kernel
- kernel - function that runs on the gpu, launched on the cpu, simt
  - simt - single instruction multiple threads - allows one instruction to be ran by different threads at the same time
    - thread - smallest set of instructions that a processor (either CPU or GPU) can execute
    - warp - collection of 32 threads
    - block - collection of threads, up to 1024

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

`>>=` - shifts all bits to the right by one and updates value
`<<=` - shifts all bits to the left by one and updates value

`__device__` - forces function to be compiled for GPU, so that only other GPU code (eg. other` __device__` or `__global__`) can call it 

`T __shfl_down_sync(unsigned mask, T val, unsigned delta, int width = 32)` - every thread grabs data from `delta` spots down in the group of threads, occurs simutaneous
- `mask` controls which threads participate
- `val` is the value from the current thread for other threads (specifically `lane - delta`) to read from (pass by value)
- `delta` is how many lanes forward to reach to get a value (specifically thread at `lane` reads from thread `lane + delta`)
- `retrun value` - the value grabbed from the thread (either the one read from or itself if `lane + delta >= 32`)

`Buffer` - class that eseentialy replaces `cudaMalloc` and `cudaFree` that automatically manages memory
- uses `RAII` (Resource Acquisition Is Initialization) - get memory when object is created and automatically clean it up when it is destroyed

`explicit` - keyword that can be applied to constructors or conversion operators 
- prevents the class itself from being auto converted into another type
- does not prevent auto conversion for parameters

`void* std::malloc(size_t size)` - allocates `size` amount of memory at an address
- returns the address where the memory is allocated as a `void*`
- `void*` - memory address (64 bit int address), no type, cannot be dereferenced

`void free(void* ptr)` - frees the memory at address `ptr`
- can pass `nullptr` as `ptr` - will guarantee to do nothing

`~Class()` - destructor; called automatically when the obejct goes out of scope

`T std::exchange(T& obj, U&& new_val)` - replaces a target variable with a new value and returns its old value
- `obj` - lvalue reference to the object to have its value replaced
- `new_val` - the new value to put into `obj`
- returns the previous value of `obj` before the overwrite

`lvalue` - has a name and memory location
`rvalue` - no persistent identity, removed at the end of the statement

`noexcept` - added after parameter list that tells the compiler the function will never throw an exception
- can throw exceptions via `try` & `catch` but uncaught exceptions will cause the program to instantly terminate

`#pragma once` - prevents the header file with this line from being included multiple times

`X_kernel vs X` - functions have a `_kernel` suffix so that they can be ran on the GPU but launched on the CPU

`KERNEL_CHECK` - checks if the kernel was launched correctly
- kernel launch calls do not report errors (are asynchronous)
- goes back to ask CUDA whether the launch was successful (for release builds only)
  - in debug builds, it also waits for the kernel to finish to catch any runtime errors (eg. out of bounds access)

neural network - essentially a giant math equation (built from model weights) 
- processes a token (already converted into numbers)
- produces an output/prediction (on what comes next)

forward pass - essentially one full path from token input to token output production

`feature` - essentially a tag of an item (eg. feature of a token `apple` would be `fruit`)
- instead of being described by words, it is described as a number that represents how relevant the tag is to the word (eg. how relevant `fruit` is to `apple`)

`register` - fastest on chip memory inside an `SM` private to a single CUDA `thread`

`__restrict__` - promises the compiler that no other pointer will be used to access the same memory location
- loads the pointer into CPU register adn then reuses it as needed
- without it, compiler assumes that different pointers of the same type can overlay => slower, re loads from memory