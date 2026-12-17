// Bank acquisition and copy order lowered from upstream TIRx.
template <class Acquire, class Issue>
__forceinline__ __device__ void tvm_wipc_kv_prologue(
    int num_blocks, const Acquire& acquire_bank, const Issue& issue_tile) {
    if ((1 < num_blocks)) {
        issue_tile(Int<1>{});
    }
    if ((2 < num_blocks)) {
        acquire_bank(Int<2>{});
        issue_tile(Int<2>{});
    }
}

template <class Acquire, class Issue>
__forceinline__ __device__ void tvm_wipc_kv_before_softmax(
    int num_blocks, int tile, const Acquire& acquire_bank, const Issue& issue_tile) {
    if (((tile == 0) && (2 < num_blocks))) {
        acquire_bank(Int<2>{});
        issue_tile(Int<2>{});
    }
}
