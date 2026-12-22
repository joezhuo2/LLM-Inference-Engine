`DType` - type of numbers inside the tensor

`Tensor` - multi dimensional array (holds access to pointers to the data)
- `static constexpr int kMaxDims` - belongs to the `Tensor` class, no per object memory cost, can be accessed without a tensor object
- `void* data` - pointer to data
- `DType dtype` - the data type of the elements at location `data`
- `std::array<int64_t, kMaxDims> shape` - array holding the length of each dimension (has fixed size 4)
- `int ndim` - count of active dimensions excluding the padding (since `shape` is always size 4) (0 <= `ndim` <= 4)
- `int64_t numel() const` - total number of elements in the tensor
  - const guarantees calling `numel()` will not modify the `Tensor` object

`std::initializer_list<T>` - used instead of `std::vector` since it has no heap allocations and also knows the number of elements inside it