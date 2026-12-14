#pragma once
// kimi_policy_switch.h — defaults of the run-time policy build switches (macros only; host and device headers include
// it). All three are host-side: with them 0 (the default) the library is the stack/v160 build.
//
//   KIMI_POLICY_FILE   one run-time parameter file (KIMI_FAST_POLICY=<path>, or kimi-serve --policy-file) for the
//                      decision policies (src/kimi_policy.h): C=1 verify horizon and --turbo adaptive dynamic K today,
//                      with a reserved section for the wide-copy bet. Without a file every value is the compiled
//                      constant. Agreed at startup (decision-policy bit 31 + the "policy" record after the digest).
//   KIMI_STEP_TRACE    rank-0 binary per-step trace for offline replay (KIMI_FAST_TRACE=<path>, or kimi-serve
//                      --step-trace; src/kimi_trace.h, scripts/step_trace_dump.py). Off unless the path is given;
//                      decisions never read it, so it needs no startup agreement.
//   KIMI_HORIZON_CTX_BANDS  C=1 verify horizon priced by context band, with an optional J-only mode that may verify up
//                      to 16 rows (survey AD-3 + AD-4; spec_boost_v7/spec_horizon.hpp, the horizon.band* keys of
//                      src/kimi_policy.h). Needs KIMI_POLICY_FILE: the band table is part of the policy record.
#ifndef KIMI_POLICY_FILE
#define KIMI_POLICY_FILE 0
#endif
#ifndef KIMI_STEP_TRACE
#define KIMI_STEP_TRACE 0
#endif
#ifndef KIMI_HORIZON_CTX_BANDS
#define KIMI_HORIZON_CTX_BANDS 0
#endif
#if (KIMI_POLICY_FILE != 0 && KIMI_POLICY_FILE != 1) || (KIMI_STEP_TRACE != 0 && KIMI_STEP_TRACE != 1) || \
    (KIMI_HORIZON_CTX_BANDS != 0 && KIMI_HORIZON_CTX_BANDS != 1)
#error "KIMI_POLICY_FILE, KIMI_STEP_TRACE and KIMI_HORIZON_CTX_BANDS are 0 or 1"
#endif
#if KIMI_HORIZON_CTX_BANDS && !KIMI_POLICY_FILE
#error "KIMI_HORIZON_CTX_BANDS needs KIMI_POLICY_FILE=1 (the band table is a policy-file section)"
#endif
