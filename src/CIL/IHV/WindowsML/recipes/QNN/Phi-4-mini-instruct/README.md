# Phi-4 Mini Instruct - Windows ML QNN NPU

**Status: incomplete - prepared input, requirements and build dependencies
are not included.**

The supplied `htp_sc8380xp.json` uses a QAIRT-prepared model in `phi4`.
It builds HTP context binaries for SC8380XP and encapsulates them for QNN.
It does not describe how the prepared input is produced from raw model weights.

Build environment: Python 3.10.12, QAIRT 2.45.40, Olive 0.11.0.dev0 and
qairt-dev 0.8.0.dev0. A dependency lock and public acquisition instructions for
these development packages and the prepared model are required.

Once those inputs are available, run from this directory:

```text
olive run --config htp_sc8380xp.json
```

The configuration selects 8 HVX threads, 8 MB VTCM, sequence lengths `[1, 128]`,
multi-graph generation, weight sharing and EOS `[199999, 200020]`.
Upstream reference: GitHub repository `microsoft/olive-recipes`, recipe
`microsoft-Phi-4-mini-instruct/QAIRT/htp_sc8380xp.json`; no commit pin is supplied.
The supplied configuration is not established as the build for the current
replacement model.

See reference Q1 in the primary `recipes/README.md`.
