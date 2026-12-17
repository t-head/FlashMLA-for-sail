// KV range and offset expressions lowered with upstream TIRx.
__forceinline__ __device__ bool tvm_wipc_kv_valid(uint32_t index, uint32_t rows) {
    return (index < rows);
}

__forceinline__ __device__ uint32_t tvm_wipc_kv_offset_bytes(uint32_t index, uint32_t stride, uint32_t lane) {
    return ((index * stride) + (lane * 16u));
}

__forceinline__ __device__ uint32_t tvm_wipc_kv_offset_units(uint32_t index, uint32_t stride, uint32_t lane) {
    return ((index * (stride / 16u)) + lane);
}
