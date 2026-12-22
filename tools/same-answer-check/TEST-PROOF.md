# Test proof — packet build, 2026-12-18

Built and tested inside this packet folder on the Muse VM with
rustc 1.100.0 (0ef1bc386 2026-11-09), edition 2021, warnings denied.

- Embedded tests: 10 passed, 0 failed (full output in test-output.txt).
  The tests cover, among the planted cases: differing answers never
  compare, differing machines never compare, each comparability field
  differing alone gives no pair, and a tie stays a tie.
- Sample run: the checker read sample.tsv and reported 2 runs and
  1 comparable pair (full output in sample-run.txt).
- The packet copies are byte-identical to the lane's proven slice of
  2026-12-17: same_answer_check.rs sha256
  f0ec4b9ba3af3c44bc41b8123b92dced96deb2e10b438ce7cb7739392576c88f and
  sample.tsv sha256
  438ad6fa4d9c1bc325d84550c7c2a7427fccea82adb271d4cbb67d6b0c97a393,
  matching the hashes recorded when the slice was first built and again
  when its independent second-language oracle passed 14 of 14 planted
  cases on 2026-12-17.
- Sensitivity, named once and carried from the slice record: hashes are
  trusted as recorded — the checker proves rows match, not that a hash
  was taken over the right bytes.

Hashes of the remaining packet files stand in HASHES.txt beside this
file, computed after every file was final.
