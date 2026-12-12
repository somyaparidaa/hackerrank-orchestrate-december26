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

## HRO 1.2 loaders

The request and brief loaders are read-only and have no network dependencies.
They validate the published request CSV schema, preserve question/Markdown text,
and resolve each request to its campaign brief:

```python
from hro.briefs import load_campaign_briefs, resolve_briefs_for_requests
from hro.config import create_config
from hro.io import load_marketing_requests

config = create_config()
requests = load_marketing_requests(config.paths.dataset_dir / "marketing_requests.csv")
briefs = load_campaign_briefs(config.paths.dataset_dir / "campaign_briefs")
resolved_briefs = resolve_briefs_for_requests(requests, briefs)
```

This story does not query SQLite databases or calculate marketing decisions.
