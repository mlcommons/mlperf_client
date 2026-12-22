# The same-answer checker on real rows — run record — 2026-12-21

Braid strand B5's finish check, carried through at desk in the
2026-12-21 engagement wishlist pass. $0, no window, nothing outward.
The checker is the MLCommons gift packet's working part (packet
assembled 2026-12-18 in the 2026-12-18 engagement folder; its
HASHES.txt re-verified whole in this pass, all six files OK).

## What ran

- The packet's checker source (sha256 f0ec4b9b…, as pinned in the
  packet) compiled with rustc 1.100.0, edition 2021, warnings
  denied — the same toolchain the packet's own proof records. Its
  embedded tests re-ran green: 10 passed, 0 failed. Its sample
  reproduced: 2 runs read, 1 comparable pair.
- build_real_rows.py built real-rows.tsv (929 rows, sha256
  2411a416…) from the lane's closed run records only, asserting
  every source file's whole-file hash before use:
  - the 307 bank (a4efe27e…), whose own per-item prompt_hash is
    each row's prompt-set hash;
  - the Hermes corrected pair of 2026-12-15 (treatment and stock
    arms, 307 items each; the four arm files at the hashes their
    CLOSE.md pins), per-item output text, prompt and predicted
    token counts, and elapsed seconds from the arms' own logs,
    with both arms' recorded generation settings asserted to be
    the single tuple (temperature 0.0, seed 0, top_k 0, top_p 1.0);
  - the Ministral packaged run of 2026-12-20 (307 items; results
    file copied read-only from the homebox this pass and hashing
    to a2fe6e71…, exactly the run's own recorded readback);
  - the Ministral supervised pilot of 2026-12-18 (8 items; its
    summary's own readback hash b13782ea… pins the results file).
- The checker read the 929 rows and reported exactly 1 comparable
  pair (checker-output.txt, sha256 9e7e050d…):
  ministral-packaged-48 against ministral-supervised-pilot-48 —
  the same bank item answered byte-identically by two separate
  real runs of the same candidate under the same conditions, at
  15,770 ms against 15,320 ms, the pilot lower. No other pair in
  929 real rows qualifies, and the checker compared nothing else.
- oracle.py, a separate code path that never reads the table or
  the checker's output, recomputed the pairs from the source
  records directly and agreed exactly (oracle-output.txt, sha256
  acac9a76…): one pair, the same pair, the same figures.

## What this proves, and what it does not

- The packet now stands proven on real ground: on 929 real rows
  the guard let through the one comparison that is honest and
  refused the 400,000-plus pairings that are not — including
  every treatment-against-stock pairing, because the two Hermes
  builds did not produce one byte-identical answer under matched
  counts. That refusal is the guard working, recorded as a
  finding about the runs, not a fault in the tool.
- The one pair is a like-for-like elapsed read across two runs,
  nothing more: no score, no ranking, and no quality claim stands
  on it, exactly as the packet's README bounds it.
- Sensitivity, carried from the packet: hashes are trusted as
  recorded. This pass narrowed that bound as far as desk work
  can — every hash in the table was taken firsthand in this pass
  from files whose whole-file hashes match their own run records,
  and the prompt hashes are the bank's own recorded values.

## State after this pass

Braid B5's finish check is met: the checker run on real rows is
recorded with its output read back, the oracle agrees on its
pair, and the packet stands proven on real ground. What stands
behind it, unchanged and in order: the organisation-level
contributor agreement (a step only the owner can settle), then
the sibling watch coordination (OPP-192) and the in-service
duplicate history at staging. No MLPerf result of any kind is
claimed; the house's 4 GB graphics card sits outside the
benchmark's published minimums, read firsthand 2026-12-18.

Owner: LOCAL MODELS. Files: same_answer_check.rs (packet copy),
build_real_rows.py, oracle.py, real-rows.tsv, checker-output.txt,
oracle-output.txt, this record — all in this folder.
