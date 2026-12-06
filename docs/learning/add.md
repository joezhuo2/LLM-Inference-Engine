`add_kernel` - each thread runs one iteration of the addition 
- add elements at index `idx` in tensors a and b (pointers are given) => total n additions
- bf16 used in memory, fp32 used in registers => cheaper storage, higher precision math

`same_shape` - compares if 2 tensors have the same `ndim` and `shape`

`add`
- takes 2 tensors that will be added
- checks dtype and shape of tensors
- calls `add_kernel`
- runs a kernel check