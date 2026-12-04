# GDB Triton kernels

The Triton backend accelerates GDB singles contractions, doubles factor
construction, excitation enumeration and exact connectivity analysis. Real CUDA
block-mode solves use these kernels automatically through `matvec_impl="auto"`.
CPU and unsupported combinations use the portable paths.

Enumeration and factor construction use bounded scratch workspaces. These bounds
do not include surviving move tables, sorting scratch or Davidson vectors.
Connectivity retains exact component labels and disconnected-block solves.

`matvec_impl="torch"` uses PyTorch throughout, including enumeration and
connectivity. `"batched"` is identical to `"torch"` but deprecated.
See the [solver guide](torch_sci.md) for backend selection and memory controls.
