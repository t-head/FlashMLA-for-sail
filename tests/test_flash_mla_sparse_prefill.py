import time
import sys

import torch
import kernelkit as kk

from flash_mla import flash_mla_sparse_fwd
from lib import TestParam
import lib
import ref

_counter = kk.Counter()

@torch.inference_mode()
def run_test(p: TestParam) -> bool:
    if p.seed == -1:
        global _counter
        p.seed = _counter.next()

    print("================")
    print(f"Running on {p}")
    torch.cuda.empty_cache()

    t = lib.generate_testcase(p)
    if p.h_q == 8 and t.topk_length is not None:
        # Cover both an empty row and a nonempty row with no valid KV indices.
        t.topk_length[0] = 0
        if p.is_all_indices_invalid:
            t.indices[-1].fill_(-1)
            t.topk_length[-1] = p.topk
    torch.cuda.synchronize()

    def run_prefill():
        return lib.run_flash_mla_sparse_fwd(p, t, False)

    prefill_ans_out, prefill_ans_max_logits, prefill_ans_lse = run_prefill()
    torch.cuda.synchronize()

    if p.num_runs > 0:
        flops_and_mem_vol = lib.count_flop_and_mem_vol(p, t)
        prefill_ans_time = kk.bench_kineto(run_prefill, num_tests=p.num_runs).get_kernel_time("flash_sparse_prefill_fwd")
        prefill_flops = flops_and_mem_vol.fwd_flop/prefill_ans_time/1e12
        prefill_mem_bw = flops_and_mem_vol.fwd_mem_vol/prefill_ans_time/1e12
        print(f"Prefill:  {prefill_ans_time*1e6:4.0f} us, {prefill_flops:6.1f} TFlops, {prefill_mem_bw:4.2f} TBps")

    if p.check_correctness:
        torch.cuda.synchronize()
        ref_out, ref_out_fp32, ref_max_logits, ref_lse = ref.ref_sparse_attn_fwd(p, t)
        ref_lse[ref_lse == float("-inf")] = float("+inf")
        torch.cuda.synchronize()

        # torch.set_printoptions(profile="full")
        # print(f'prefill_ans_out:{prefill_ans_out.size()}\n')
        # print(f'prefill_ans_out.float():\n{prefill_ans_out.float()[0, :, :]}\n')
        # print(f'ref_out_fp32:\n{ref_out_fp32[0, :, :]}\n')

        is_correct = True
        is_correct &= kk.check_is_allclose("out", prefill_ans_out.float(), ref_out_fp32, abs_tol=8e-4, rel_tol=3.01/128, cos_diff_tol=7e-6)
        is_correct &= kk.check_is_allclose("max_logits", prefill_ans_max_logits, ref_max_logits, abs_tol=1e-6, rel_tol=2.01/65536)
        is_correct &= kk.check_is_allclose("lse", prefill_ans_lse, ref_lse, abs_tol=1e-6, rel_tol=2.01/65536)

        return is_correct
    else:
        return True


@torch.inference_mode()
def run_large_kv_test(width):
    torch.cuda.empty_cache()
    if torch.cuda.get_device_capability() != (8, 9):
        print(f"Skipping large KV D{width}: requires SM89")
        return
    if torch.cuda.mem_get_info()[0] < (65 << 30):
        print(f"Skipping large KV D{width}: requires 65 GiB of free device memory")
        return

    row_bytes = 2 * width
    first_high = ((1 << 36) + row_bytes - 1) // row_bytes
    rows = [first_high - 1, first_high, first_high + 1]
    kv = torch.empty((first_high + 2, 1, width), device="cuda", dtype=torch.bfloat16)
    kv[:3].fill_(5)
    values = [16, 32, 64]
    for row, value in zip(rows, values):
        kv[row].fill_(value)
    q = kv.new_zeros((len(rows) + 1, 64, width))
    indices = torch.tensor(rows, device=q.device, dtype=torch.int32)
    indices = indices[:, None, None].expand(-1, 1, 2048)
    mixed = torch.tensor(rows[:2], device=q.device, dtype=torch.int32)
    mixed = mixed.repeat_interleave(32).repeat(32)
    mixed[-64:] = -1
    indices = torch.cat((indices, mixed.view(1, 1, -1)))
    out, _, _ = flash_mla_sparse_fwd(q, kv, indices, width**-0.5)
    expected = out.new_tensor([*values, 24])[:, None, None].expand_as(out)
    torch.testing.assert_close(out, expected, rtol=0, atol=0)
    print(f"Large KV D{width}: passed")


def main(loops=1):
    device = torch.device("cuda:0")
    torch.set_default_dtype(torch.bfloat16)
    torch.set_default_device(device)
    torch.cuda.set_device(device)
    torch.set_float32_matmul_precision('high')

    first_case = [TestParam(256, 1024, 512, h_q=128, num_runs=0, d_qk=512, have_topk_length=False)]

    correctness_cases = [
        # Regular shapes
        TestParam(s_q, s_kv, topk, h_q=h_q, num_runs=0, d_qk=d_qk, have_topk_length=attn_sink)
        for d_qk in [512, 576]
        for h_q in [
            128, 64, 192
        ]
        for s_kv, topk in [
            # Regular

            (128, 128),
            (256, 256),
            (512, 512),

            # Irregular shapes
            (592, 128),
            (1840, 256),
            (1592, 384),
            (1521, 512),

            # Irregular shapes with OOB TopK
            (95, 128),
            (153, 256),
            (114, 384),
        ]
        for s_q in [
            1, 62, 274
        ]
        for attn_sink in [False, True]
    ]

    correctness_cases_with_features = [
        TestParam(s_q, s_kv, topk, h_q=h_q, num_runs=0, have_attn_sink=have_attn_sink, have_topk_length=have_topk_length, d_qk=d_qk)
        for d_qk in [512, 576]
        for h_q in [
            128, 64, 192
        ]
        for s_kv, topk in [
            (592, 128),
            (1840, 256),
            (1592, 384),
            (1521, 512),

            (95, 128),
            (153, 256),
            (114, 384),
        ]
        for s_q in [62, 213]
        for have_sink_lse in [False, True]
        for have_attn_sink in [False, True]
        for have_topk_length in [False, True]
    ]

    corner_cases = [
        TestParam(s_q, s_kv, topk, h_q=h_q, is_all_indices_invalid=False, num_runs=0, have_attn_sink=True, have_topk_length=True, d_qk=d_qk)
        for d_qk in [512, 576]
        for h_q in [
            128, 64, 192
        ]
        for s_q, s_kv, topk in [
            (1, 128, 128),
            (1, 256, 256),
            (1234, 4321, 4096),
            (4096, 2048, 2048)
        ]
    ] + [
        # In these cases, some blocks may not have any valid topk indices
        TestParam(s_q, s_kv, topk, h_q=h_q, is_all_indices_invalid=True, num_runs=0, have_attn_sink=True, have_topk_length=True, d_qk=d_qk)
        for d_qk in [512, 576]
        for h_q in [
            128, 64, 192
        ]
        for s_kv, topk in [
            (32, 2048),
            (64, 8192)
        ]
        for s_q in [1, 1024]
    ] + [
        # In this testcase, s_q is really large, so we cannot put it on the second dimension of grid shape
        TestParam(70000, 256, 256, h_q=h_q, check_correctness=False, num_runs=0, have_attn_sink=True, have_topk_length=True, d_qk=d_qk)
        for d_qk in [512, 576]
        for h_q in [
            128, 64
        ]
    ]

    performance_case_templates = [
        # V3.2
        (576, 128, 2048, [8192, 32768, 65536, 98304, 131072]),
        # MODEL1 CONFIG1
        (512, 64, 512, [8192, 32768, 49152, 65536]),
        # MODEL1 CONFIG2
        (512, 128, 1024, [8192, 32768, 49152, 65536]),
    ]

    performance_cases = [
        TestParam(s_q, s_kv, topk, h_q=h_q, d_qk=d_qk, have_attn_sink=True)
        for (d_qk, h_q, topk, s_kv_list) in performance_case_templates
        for s_q in [4096]
        for s_kv in s_kv_list
    ]

    testcases = correctness_cases + correctness_cases_with_features + corner_cases + performance_cases
    if torch.cuda.get_device_capability(device) == (8, 9):
        testcases.extend([
            TestParam(1, 128, 128, h_q=8, seed=8100, num_runs=0, is_fp8=False),
            TestParam(62, 95, 128, h_q=8, seed=8101, num_runs=0, is_fp8=False,
                      have_attn_sink=True),
            TestParam(274, 128, 128, h_q=8, seed=8102, num_runs=0, is_fp8=False,
                      have_attn_sink=True, have_topk_length=True),
            TestParam(274, 95, 128, h_q=8, seed=8103, num_runs=0, is_fp8=False,
                      have_attn_sink=True, have_topk_length=True, is_all_indices_invalid=True),
        ])
        # Exercise SM89 WIPC sparse prefill with contiguous inputs across D512/D576 and H64/H128/H192.
        wipc_seed = 8200
        for d_qk in (512, 576):
            for h_q in (64, 128, 192):
                for s_q, s_kv, topk, have_len, have_sink, all_inv in (
                    (1,  256, 128, False, True,  False),
                    (78, 512, 384, True,  True,  True),
                    (80, 512, 640, False, False, False),
                ):
                    testcases.append(TestParam(
                        s_q, s_kv, topk, h_q=h_q, d_qk=d_qk, seed=wipc_seed,
                        num_runs=0, have_attn_sink=have_sink, have_topk_length=have_len,
                        is_all_indices_invalid=all_inv, contiguous_inputs=True,
                    ))
                    wipc_seed += 1
    # testcases = first_case

    is_no_cooldown = lib.is_no_cooldown()

    for i in range(loops):
        print(f'LOOP ROUND {i} START:')

        failed_cases = []
        for test in testcases:
            if test != testcases[0] and test.num_runs > 0 and not is_no_cooldown:
                time.sleep(0.3)
            is_correct = run_test(test)
            if not is_correct:
                failed_cases.append(test)

        if len(failed_cases) > 0:
            print(f"\033[31m\033[1m{len(failed_cases)} / {len(testcases)} cases failed:\033[0m")
            for case in failed_cases:
                print(f"    {case}")
            sys.exit(1)
        else:
            print(f"\033[32m\033[1mAll {len(testcases)} cases passed!\033[0m")

        for width in (512, 576):
            run_large_kv_test(width)

        print(f'LOOP ROUND {i} FINISH')


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--loops",
        type=int,
        default=1,
        help="loop round num for precision test",
    )

    args = parser.parse_args()
    main(int(args.loops))

