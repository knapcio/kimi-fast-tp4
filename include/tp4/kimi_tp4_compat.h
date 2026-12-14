// kimi_tp4_compat.h — Drop-in TP4 geometry & buffer sizing constants for porting kimi-fast to 4x DGX Spark.
// All TP6 ragged shards (608/576, 1216/1184, 150/148, 27312/27296, 18/12, 3/2, 2432/2304) collapse
// into exact uniform powers-of-128/256 splits on TP4!
#pragma once

#include <stdint.h>

#ifdef KIMI_TP4

#define KIMI_TP_RANKS_ACTIVE       4u
#define KIMI_HEADS_LOCAL           24u    // 96 / 4 (note: non-pow2 -> MLA uses 16+8 bring-up pass or 384-thr CTA)
#define KIMI_KDA_OUT_LOCAL         3072u  // 24 * 128 (exact 12 x 256)
#define KIMI_QKVG_LOCAL            12288u // 4 * 3072
#define KIMI_MLA_QB_LOCAL          4608u  // 24 * 192
#define KIMI_MLA_KVB_LOCAL         6144u  // 24 * 256
#define KIMI_FFN_LOCAL             768u   // 3072 / 4 = 6 x 128 superblocks
#define KIMI_FFN_SUPERBLOCKS_LOCAL 6u
#define KIMI_SHARED_FFN_LOCAL      1536u  // 6144 / 4 = 12 x 128 superblocks
#define KIMI_DENSE_FFN_LOCAL       8448u  // 33792 / 4 = 66 x 128 superblocks
#define KIMI_HIDDEN_LOCAL          1792u  // 7168 / 4 (uniform up_proj & dspark w_fc!)
#define KIMI_ROUTED_HIDDEN_LOCAL   896u   // 3584 / 4 (uniform down_proj!)
#define KIMI_ROUTER_LOCAL          224u   // 896 / 4 (fits existing 224-stride split-K router!)
#define KIMI_VOCAB_LOCAL           40960u // 163840 / 4 (replaces MAX_LOCAL_VOCAB=27312!)

// DSpark TP4 uniform shards (preserves 6:1 GQA!)
#define KIMI_DSPARK_Q_HEADS_LOCAL  24u    // 96 / 4
#define KIMI_DSPARK_KV_HEADS_LOCAL 4u     // 16 / 4
#define KIMI_DSPARK_INTER_LOCAL    3584u  // 14336 / 4

// Exact TP4 MoE expert sizes (4 KiB O_DIRECT aligned)
#define KIMI_EXPERT_CODES_TP4      516096u   // 6 * 28 * 3072 B
#define KIMI_EXPERT_SCALES_CS_TP4  4864u     // 256 B header + 3 * 768 * 2 B
#define KIMI_EXPERT_SCALES_DISK_TP4 8192u    // 4 KiB O_DIRECT padded scale record
#define KIMI_EXPERT_STRIDE_DISK_TP4 1556480u // 3 * 516,096 + 8,192 (380 x 4 KiB)

// Exact TP4 Shared K2 replica size (padded +5,120 B to stay 8 KiB aligned for prefill replica static_assert!)
#define KIMI_SHARED_CODES_TP4      2752512u  // 12 * 56 * 4096 B
#define KIMI_SHARED_SCALES_TP4     52224u    // 26,112 x F16
#define KIMI_SHARED_BLOB_8K_TP4    8314880u  // 3 * 2,752,512 + 52,224 + 5,120

// Buffer / scratch minimum overrides (prevent instant OOB/overflow on TP4!)
#define KIMI_Z2B_DECODE_SCRATCH_TP4  (128ull << 20)  // >= 86.6 MiB for TP4 KDA qkvg (was 64 MiB!)
#define KIMI_Z2B_LM_HEAD_RES_TP4     (272ull << 20)  // >= 255 MiB for TP4 40960 lm_head (was 184 MiB!)
#define KIMI_TURBO_RESERVE_TP4       (160ull << 20)  // >= 124.8 MiB for TP4 L0 dense gate+up (was 96 MiB!)
#define KIMI_COMM_V5_SLOT_BYTES_TP4  (800u * 1024u)  // Covers M=16 MLA partial-LSE (789,504 B > 704 KiB!)
#define KIMI_KDA_COMMIT_CONV_V4_TP4  3456u           // 9 * 3072 / 8 (fixes silent truncation at 2304u!)
#define KIMI_DEFAULT_RESIDENT_CAP_TP4 630u           // Safe first bring-up cap (Astra 6.3 audited)

// Initial bring-up safety gates (re-enable one by one in Stage 7 after parity passes!)
#define KIMI_TP4_ENABLE_JET_BRINGUP   1
#define KIMI_TP4_ENABLE_ALTO2_BRINGUP 0
#define KIMI_TP4_ENABLE_SLAB_BRINGUP  0
#define KIMI_TP4_ENABLE_TIDE_BRINGUP  1

#endif  // KIMI_TP4
