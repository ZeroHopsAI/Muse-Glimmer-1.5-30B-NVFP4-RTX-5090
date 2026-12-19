"""Fix FlashInfer SM120 XQA speculative-decoding over-partitioning.

In flashinfer/data/csrc/xqa/mha.cu, launchMHAFlashInfer sizes sequence splits as:
  nbSubSeqPerSeq = min(max(1, multiProcessorCount / (batchSize * nbKHeads)),
                       ceil(maxSeqLen / 256))
ignoring nbTokenBlocksPerGrp = ceil(q_seq_len * head_group_ratio / 32) and
sliding_win_size. On a 170-SM RTX 5090 with Muse Glimmer 1.5 (GQA=16,
q_seq_len=16 -> nbTokenBlocksPerGrp=8) and a 1M page table, this launches
85 splits x 16 query CTAs = 1,360 CTAs per layer (8 waves of semaphore and
multiblock reduction overhead).

Because multiProcessorCount is only used on that line in launchMHAFlashInfer,
scaling the sm_count passed to xqa_module.xqa() targets ~2 waves per SM
(21 splits at C=1, 5 splits at C=4, further capped for sliding windows) while
preserving the exact compiled kernel and page-table indexing.
"""
from pathlib import Path

import flashinfer

p = Path(flashinfer.__file__).resolve().parent / "xqa.py"
txt = p.read_text()

old = """    xqa_module.xqa(
        run_sm90_fp8_mha,
        sm_count,"""

new = """    effective_sm_count = sm_count
    if q_seq_len > 1 and not run_sm90_fp8_mha:
        nb_token_blocks_per_grp = (q_seq_len * head_group_ratio + 31) // 32
        target_splits = max(
            1, (sm_count * 2) // (batch_size * num_kv_heads * nb_token_blocks_per_grp)
        )
        if use_sliding_window:
            max_swa_splits = (sliding_win_size + q_seq_len + 255) // 256
            target_splits = min(target_splits, max_swa_splits)
        effective_sm_count = target_splits * batch_size * num_kv_heads

    xqa_module.xqa(
        run_sm90_fp8_mha,
        effective_sm_count,"""

assert txt.count(old) == 1, f"Expected 1 anchor in {p}, found {txt.count(old)}"
p.write_text(txt.replace(old, new, 1))
print(f"Patched {p}")
