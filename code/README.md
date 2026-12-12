# HRO solution

## HRO 1.1 scaffold

This is the initial Python 3.11+ scaffold for the HackerRank Orchestrate
December 2026 solution. It has no runtime dependencies and makes no network
calls. The default provider is explicitly `disabled`; no API key is read or
required.

From the repository root, use Python 3.11 or newer:

```bash
python3 code/main.py --help
python3 code/main.py --show-config
python3 -m unittest discover -s code/tests -v
```

`--show-config` reports repository-rooted `dataset/` and `output.csv` paths
without reading the dataset or creating output. Request loading, SQLite access,
metrics, allocations, and AI providers are intentionally deferred to later
HRO stories.
