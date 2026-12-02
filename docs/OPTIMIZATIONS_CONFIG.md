# Optimizations Configuration Reference

Some acceleration paths use inference optimizations that change how results
compare across submissions (for example speculative decoding, see
[MLPerf Client Rules §3.7](../rules/MLPerf_Client_Rules_v2.5.md)). A config
declares them with the scenario-level `Optimizations` field, next to
`IsAgentic`:

```json
"Scenarios": [
  {
    "Name": "qwen3.8-27b",
    "Optimizations": ["speculative-decoding"],
    "ExecutionProviders": [ ... ]
  }
]
```

| Value | Meaning |
| --- | --- |
| `speculative-decoding` | A draft/assistant model proposes tokens that the target model verifies. |

A missing or empty `Optimizations` field means **no optimizations**. New values
are added to the enum in `data/ConfigSchema.json` when an IHV needs them.

## Optimization keys in EP configs

EP `Config` keys that turn an optimization on are tagged in
`data/ConfigSchema.json`:

```json
"spec_type": {
  "type": "string", "enum": ["none", "draft-dflash"],
  "x-optimization": "speculative-decoding",
  "x-optimization-off": ["none"]
}
```

- `x-optimization` names the optimization the key enables.
- `x-optimization-off` lists values that leave it disabled. A key that is
  absent, or set to one of these values, does not enable anything.

The harness **rejects** a config if a tagged key enables an optimization
that the scenario does not list in `Optimizations`. This happens when the
config is loaded, and again when a benchmark starts, so EP parameters changed
afterwards through the CLI or the GUI are checked too. When an IHV adds an
EP key that enables an optimization, it should tag the key in the schema.

The reverse case is valid: a scenario can declare an optimization with no
tagged keys. This covers IHVs that have no parameters of their own and rely
on the global flag (see below).

## Reporting

- CLI log: `Optimizations (<scenario>): speculative-decoding` (or `none`) is
  printed next to the "Configuration tested by MLCommons" line.
- Console results summary: an `Optimizations:` line under each EP.
- Results JSON: an `Optimizations` array on every result, and an
  `Optimizations` row in the CSV export.
- GUI: a chip on the start-page config card and on the results-history entry.

## IHV side

The harness injects the declared list into the EP settings JSON passed to
`API_IHV_Setup` (`ep_settings`), the same way it injects `IsAgentic`:

```json
{ "backend": "CUDA", "...": "...", "IsAgentic": false,
  "Optimizations": ["speculative-decoding"] }
```

The key is always present (`[]` when none). IHVs that have their own
parameters can ignore it. IHVs without them can use it to enable their
optimized path.
