#pragma once

// PPU SDK 2.2 / 2.3 interface selection. When the compiler version macros are
// absent or incomplete, fall back to the 2.2 (old) names, matching this repo's
// historical behavior under non-HGCC preprocessing.
#if defined(__HGGCCC_VER_MAJOR__) && defined(__HGGCCC_VER_MINOR__) && \
    (__HGGCCC_VER_MAJOR__ > 2 || \
     (__HGGCCC_VER_MAJOR__ == 2 && __HGGCCC_VER_MINOR__ >= 3))
#define FLASH_MLA_PPU_HAS_SDK_23_API 1
#else
#define FLASH_MLA_PPU_HAS_SDK_23_API 0
#endif

#if FLASH_MLA_PPU_HAS_SDK_23_API
#define FLASH_MLA_PIPE_COMMIT()         __hggc_pipeline_commit()
#define FLASH_MLA_PIPE_WAIT_PRIOR(n)    __hggc_pipeline_wait_prior(n)
#define FLASH_MLA_MBARRIER_INIT(b, c)   __hggc_mbarrier_init(b, c)
// Variadic so braced initializers like {x, y} survive macro argument splitting.
#define FLASH_MLA_FLOAT2BF162_RN(...)   __hg_float2bfloat162_rn(__VA_ARGS__)
#define FLASH_MLA_FLOAT22BF162_RN(...)  __hg_float22bfloat162_rn(__VA_ARGS__)
#define FLASH_MLA_BF162FLOAT(...)       __hg_bfloat162float(__VA_ARGS__)
#define FLASH_MLA_BF1622FLOAT2(...)     __hg_bfloat1622float2(__VA_ARGS__)
#define FLASH_MLA_FLOATS2BF162_RN(...)  __hg_floats2bfloat162_rn(__VA_ARGS__)
#define FLASH_MLA_BF162BF162(...)       __hg_bfloat162bfloat162(__VA_ARGS__)
#define FLASH_MLA_LOW2BF16(...)         __hg_low2bfloat16(__VA_ARGS__)
#else
#define FLASH_MLA_PIPE_COMMIT()         __pipeline_commit()
#define FLASH_MLA_PIPE_WAIT_PRIOR(n)    __pipeline_wait_prior(n)
#define FLASH_MLA_MBARRIER_INIT(b, c)   __mbarrier_init(b, c)
#define FLASH_MLA_FLOAT2BF162_RN(...)   __float2bfloat162_rn(__VA_ARGS__)
#define FLASH_MLA_FLOAT22BF162_RN(...)  __float22bfloat162_rn(__VA_ARGS__)
#define FLASH_MLA_BF162FLOAT(...)       __bfloat162float(__VA_ARGS__)
#define FLASH_MLA_BF1622FLOAT2(...)     __bfloat1622float2(__VA_ARGS__)
#define FLASH_MLA_FLOATS2BF162_RN(...)  __floats2bfloat162_rn(__VA_ARGS__)
#define FLASH_MLA_BF162BF162(...)       __bfloat162bfloat162(__VA_ARGS__)
#define FLASH_MLA_LOW2BF16(...)         __low2bfloat16(__VA_ARGS__)
#endif
