# Limitations & Honest Reporting

This document records the known limitations of the v3.0 detector and the
reporting decisions made to keep claims defensible. These should be reflected
verbatim in the paper's Limitations / Threats to Validity section.

---

## 1. T2 Bridge — structural confound (IMPORTANT)

**Observation:** T2 reaches F1 = 1.000 on the held-out test set.

**Why this is not as strong as it looks.** The T2 dataset is built from two
structurally different sources:
- **Positives (exploit, n≈51):** DeFiHackLabs proof-of-concept *attack scripts*
  — Foundry/Solidity test contracts that import interfaces and call into a
  victim bridge to demonstrate the exploit.
- **Negatives (clean, n≈335):** *production* bridge protocol contracts from
  Wormhole, Axelar, LayerZero, Celer, Stargate, Synapse.

A classifier can separate these on **style alone** (PoC/test harness vs.
production protocol code) without learning anything about bridge
vulnerability. The perfect F1 therefore partly measures a structural artifact,
not genuine vulnerable-vs-safe discrimination.

**What we claim instead.** We report T2 honestly as **bridge-exploit-PoC
detection** (identifying attack contracts that target bridges), not as
"vulnerable bridge contract detection." The confusion matrix and this caveat
are printed by `scripts/comprehensive_eval.py`.

**Proper fix (future work).** Replace PoC-script positives with the *deployed
pre-exploit bridge contract source* (the actual vulnerable code that was
exploited), keeping production bridges as negatives. We did not do this because
reliably identifying the victim contract among the ~8 addresses referenced per
PoC (tokens, routers, attacker contracts) is error-prone, many victims are
unverified proxies, and several (Ronin, Harmony, Qubit) are not on Ethereum
mainnet. Automated extraction would inject label noise worse than the current
confound. We prefer honest disclosure over a noisy redesign.

---

## 2. Validation vs. test gap — report TEST

Headline validation macro-F1 (0.804) is optimistic relative to held-out test
(0.711 overall). This gap is expected (the val set is used for early stopping
and T1 threshold tuning). **All headline numbers in the paper must be the
held-out TEST numbers.** `final_eval.py` and `comprehensive_eval.py` freeze
T1 thresholds on val and apply them to test — the correct protocol.

| Metric | Val | Test |
|---|---|---|
| Overall | 0.804 | 0.711 |
| T1 macro-F1 | 0.70 | 0.662 |
| T1 micro-F1 | — | 0.775 |
| T3 binary | — | 0.986 |

---

## 3. T3 Honeypot — report BINARY detection, not 8-way typing

The 8-way honeypot-type macro-F1 (0.472 test) is **unreliable** and should not
be the headline: rare types have tiny test support
(type_deduction_overflow n=4, inheritance_disorder n=6, straw_man n=9), so
macro-averaging over near-empty classes is dominated by noise.

The security-relevant task — **is this contract a honeypot?** — is reported as
binary detection: **F1 = 0.986, recall = 1.000 (zero false negatives),
precision = 0.971, ROC-AUC reported**. This is the number to feature; it
exceeds the HoneyBadger (Torres 2019) precision baseline of 0.87. The 8-way
typing is reported as a secondary, exploratory result with the support caveat.

---

## 4. T1 rare-class performance

T1 per-class F1 is strong for well-represented vulnerabilities
(access_control 0.87, reentrancy 0.81) but weak for rare ones
(front_running 0.42, bad_randomness 0.53) that have few positive examples in
DIVE. We mitigate with `pos_weight` (inverse-frequency, up to ×20) and
per-class threshold tuning, and report **micro-F1 (0.775)** alongside macro-F1
since micro is robust to rare-class noise. More data for rare classes is the
honest remedy.

---

## 5. Source truncation

DIVE contracts have a median of ~3,700 tokens; the encoder window is 512.
Naive head-truncation sees only ~8.6% of tokens — and mostly boilerplate
(pragma/imports). We address this with **vulnerability-guided source
prioritization** (`source_prioritizer.py`): strip comments (−38.5% tokens) and
reorder suspicious functions (external calls, transfers, delegatecall,
assembly) to the front, putting 4.1× more security-relevant code in the visible
window. This is a structural prior, not a semantic change — labels are
preserved. Full-context encoding is bounded by GPU memory (seq 2048 OOMs at
batch>1 on a 24 GB card).

---

## 6. DIVE label provenance + baseline circularity

DIVE labels are produced by aggregating six static tools (MAIAN, Mythril,
Semgrep, Slither, Solhint, VeriSmart). They are tool-derived, not
human-audited, so they carry the union of those tools' false positives. This is
a property of the benchmark, not our method, but it bounds achievable accuracy
and should be stated.

**Baseline circularity (important):** because Slither is one of the six tools
that *generated* the DIVE labels, evaluating Slither as a T1 baseline against
DIVE is circular — it would score artificially high by agreeing with labels it
helped create. The same applies to HoneyBadger for T3 (it is our T3 data
source). We therefore use **learned baselines on the same split** as the fair
comparison (GraphCodeBERT — the Peculiar-style encoder — and CodeBERT,
fine-tuned identically), and cite HoneyBadger's *published* 0.87 precision as a
reference point rather than re-running it on its own data. Rule tools that
authored the ground truth are not valid baselines against that ground truth.
