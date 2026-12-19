#include "decode/sparse/sparse_decode_wg_hs64.cuh"

template void flashmla::dsa::hs64::run_flash_sparse_prefill_fwd_hs64<512, 80>(SparsePrefillParams &params);
template void flashmla::dsa::hs64::run_flash_sparse_prefill_fwd_hs64<576, 80>(SparsePrefillParams &params);
template void flashmla::dsa::hs64::run_flash_sparse_prefill_fwd_hs64<512, 89>(SparsePrefillParams &params);
template void flashmla::dsa::hs64::run_flash_sparse_prefill_fwd_hs64<576, 89>(SparsePrefillParams &params);

namespace flashmla::dsa::hs64 {
template<Hs64Worklist W>
static void run_v40_complete_decode(Flash_fwd_params &params, hggcStream_t stream) {
    using T = Hs64V40CompleteDecode<W>;
    static_assert(kPackedMain<T> == 0);
    if (params.extra_topk >= 0) {
        launch_flash_sparse_decode_wg_hs64<T, true>(params, stream);
    } else {
        launch_flash_sparse_decode_wg_hs64<T, false>(params, stream);
    }
}

void run_flash_sparse_decode_wg_kernel_hs64_v40_fp8(
    Flash_fwd_params &params, hggcStream_t stream) {
    const int sq = params.q_orig;
    const int64_t queries = int64_t(params.b) * sq;
    FLASH_ASSERT(params.b > 0 && sq > 0 && params.h == 1 && params.ngroups == 64 &&
                 params.seqlen_q == int64_t(sq) * 64 && queries >= 2 * 39 &&
                 queries <= std::numeric_limits<int>::max() / 64);
    const auto affine = [](int64_t batch_pitch, int64_t row_pitch, int rows) {
        return batch_pitch > 0 && row_pitch > 0 &&
               batch_pitch % rows == 0 && batch_pitch / rows == row_pitch;
    };
    if (affine(params.q_batch_stride, params.q_row_stride, sq * 64) &&
        affine(params.o_batch_stride, params.o_row_stride, sq * 64) &&
        affine(params.indices_batch_stride, params.indices_row_stride, sq) &&
        (params.extra_topk < 0 ||
         affine(params.extra_indices_batch_stride, params.extra_indices_row_stride, sq))) {
        Flash_fwd_params view = params;
        view.b *= sq;
        view.seqlen_q = 64;
        view.q_batch_stride /= sq;
        view.o_batch_stride /= sq;
        view.indices_batch_stride = view.indices_row_stride;
        if (view.extra_topk >= 0)
            view.extra_indices_batch_stride = view.extra_indices_row_stride;
        run_v40_complete_decode<Hs64Worklist::Flat>(view, stream);
    } else {
        run_v40_complete_decode<Hs64Worklist::Batch>(params, stream);
    }
}


template<int HeadDim>
struct Hs64LegacyInt8Decode : Hs64Traits<HeadDim, true, 80> {
    static constexpr bool kLegacyInt8 = true;
    static constexpr int kLegacyInt8PageSize = 64;
    static constexpr int kBytesPerToken = HeadDim == 576 ? 656 : 576;
};

void run_legacy_int8_decode(Flash_fwd_params &params, hggcStream_t stream) {
    if (params.d == 576) {
        launch_flash_sparse_decode_wg_hs64<Hs64LegacyInt8Decode<576>, false>(params, stream);
    } else {
        launch_flash_sparse_decode_wg_hs64<Hs64LegacyInt8Decode<512>, false>(params, stream);
    }
}

void run_flash_sparse_decode_wg_kernel_hs64(
    Flash_fwd_params &params, hggcStream_t stream,
    bool is_v41_fp8, bool is_extra_fp4) {
    if (is_v41_fp8) {
        FLASH_ASSERT(params.d == 512 && params.ngroups == 64 && params.q_orig > 0);
        if (is_extra_fp4) {
            run_flash_sparse_decode_wg_kernel_hs64_hdim<512, true, 89, true, true>(
                params, stream);
        } else {
            run_flash_sparse_decode_wg_kernel_hs64_hdim<512, true, 89, true, false>(
                params, stream);
        }
        return;
    }
    const auto [major, minor] = get_compute_capability(get_current_device());
    if (major > 8 || (major == 8 && minor >= 9)) {
        run_flash_sparse_decode_wg_kernel_hs64_arch<89>(params, stream);
    } else {
        run_flash_sparse_decode_wg_kernel_hs64_arch<80>(params, stream);
    }
}

struct Hs64V32DirectDecode : Hs64Traits<576, true, 89> {
    using kv_offset_t = uint32_t;
    static constexpr bool kV32NativeSwa = true;
    static constexpr int kBytesPerToken = 656;
    static constexpr bool kV32PackedEven = true;
    static constexpr bool kUseRowUnits = false;
    static constexpr bool kFusedDirectQueries = true;
    static constexpr auto kV32OddPolicy = Hs64V32OddPolicy::CacheAll;
};

void run_flash_sparse_decode_wg_kernel_hs64_v32_direct(
        Flash_fwd_params &params, hggcStream_t stream) {
    launch_flash_sparse_decode_wg_hs64<Hs64V32DirectDecode, false>(params, stream);
}

bool supports_v41_packed_flat_mtp(const Flash_fwd_params &params, int extra_bytes) {
    const int sq = params.q_orig;
    const bool supported_sq = sq == 3 || sq == 4 || sq == 5 || (sq == 2 && extra_bytes == 288);
    if (!supported_sq || params.b <= 0 || params.b > 65535 / sq ||
        params.d != 512 || params.d_v != 512 || params.h != 1 || params.ngroups != 64 ||
        params.seqlen_q != 64 * sq || params.topk != 128 || params.extra_topk != 512 ||
        params.page_block_size != 128 || params.k_batch_stride != 128 * 528 ||
        params.extra_page_block_size != 64 || params.extra_k_batch_stride != 64 * extra_bytes)
        return false;
    const auto affine = [](int64_t batch_pitch, int64_t row_pitch, int rows) {
        return batch_pitch > 0 && row_pitch > 0 &&
               batch_pitch % rows == 0 && batch_pitch / rows == row_pitch;
    };
    return affine(params.q_batch_stride, params.q_row_stride, sq * 64) &&
           affine(params.o_batch_stride, params.o_row_stride, sq * 64) &&
           affine(params.indices_batch_stride, params.indices_row_stride, sq) &&
           affine(params.extra_indices_batch_stride, params.extra_indices_row_stride, sq);
}

template<int MainCapacity, Hs64Worklist W, bool ExtraFP4>
using PackedCodec = std::conditional_t<ExtraFP4, Hs64PackedDecode<MainCapacity, W>,
    std::conditional_t<MainCapacity == 128 && W == Hs64Worklist::Flat,
        Hs64PackedFp8ExtraDecode, Hs64PackedFp8ExtraWorklist<MainCapacity, W>>>;

template<bool ExtraFP4>
static void run_v41_packed_page_decode_typed(Flash_fwd_params &params, hggcStream_t stream) {
    if (params.topk == 256) {
        launch_flash_sparse_decode_wg_hs64<PackedCodec<256, Hs64Worklist::Batch, ExtraFP4>, true>(params, stream);
        return;
    }
    // Sq1 enters this wrapper only on the validated 39-CU target. Reserve
    // the resident worklist for at least sixteen full waves of independent rows.
    if (params.q_orig == 1 &&
        params.b >= 16 * 39) {
        launch_flash_sparse_decode_wg_hs64<PackedCodec<128, Hs64Worklist::Batch, ExtraFP4>, true>(params, stream);
        return;
    }
    const int sq = params.q_orig;
    if (supports_v41_packed_flat_mtp(params, ExtraFP4 ? 288 : 528)) {
        // Public Q, O, index and LSE buffers are affine in t = b * Sq + q.
        // Both optional length arrays still have B elements. q_orig retains Sq.
        Flash_fwd_params view = params;
        view.b *= sq;
        view.seqlen_q = 64;
        view.q_batch_stride /= sq;
        view.o_batch_stride /= sq;
        view.indices_batch_stride = view.indices_row_stride;
        view.extra_indices_batch_stride = view.extra_indices_row_stride;
        launch_flash_sparse_decode_wg_hs64<PackedCodec<128, Hs64Worklist::Flat, ExtraFP4>, true>(view, stream);
        return;
    }
    launch_flash_sparse_decode_wg_hs64<PackedCodec<128, Hs64Worklist::Single, ExtraFP4>, true>(params, stream);
}

void run_v41_packed_page_decode(Flash_fwd_params &params, hggcStream_t stream, bool sm80) {
    if (sm80) {
        using FloatKV = Hs64PackedDecode<128, Hs64Worklist::Single, 80, true>;
        using IntKV = Hs64PackedDecode<128, Hs64Worklist::Single, 80, false>;
        if (params.v41_float_kv)
            launch_flash_sparse_decode_wg_hs64<FloatKV, true>(params, stream);
        else
            launch_flash_sparse_decode_wg_hs64<IntKV, true>(params, stream);
        return;
    }
    if (params.extra_topk < 0 && params.topk == 128) {
        launch_flash_sparse_decode_wg_hs64<PackedCodec<128, Hs64Worklist::Single, false>, false>(params, stream);
    } else if (params.extra_topk < 0 || params.extra_k_row_stride == 528)
        run_v41_packed_page_decode_typed<false>(params, stream);
    else
        run_v41_packed_page_decode_typed<true>(params, stream);
}

} // namespace flashmla::dsa::hs64
