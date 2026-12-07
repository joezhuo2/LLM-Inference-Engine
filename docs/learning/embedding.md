`embedding` - finds a given token inside a giant dictionary (the `embedding table`)
- there is one `block` (256 `threads`) per `token`
- `row` - starts by finding the row number using the block index of the token
  - is the position in the input sequence
  - tells both what input token ID to read from and where to write the result to
- calculates memory address of the token inside the `embedding table`
- copies found values into the `out` tensor

`embedding table` - essentially a giant dictionary that stores tokens
- 2D matrix of 1D vectors