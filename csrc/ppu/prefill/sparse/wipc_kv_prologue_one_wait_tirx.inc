// Initial async-copy wait and fence lowered from upstream TIRx.
template <class Drain, class Join>
__forceinline__ __device__ void tvm_wipc_kv_prologue_one_wait(
    int tile, const Drain& drain_async, const Join& join_producers) {
    if ((tile == 1)) {
        drain_async(Int<0>{});
        join_producers(Int<6>{});
    }
}
