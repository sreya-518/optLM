# optLM

Serving experiments for Llama 3.1 8B Instruct under bursty chat and agent traffic.

| Directory | Contents |
| --- | --- |
| [docs](docs/) | Project abstract and GCP setup instructions |
| [traffic](traffic/) | Shared datasets, preparation, bundle verification and bursty replay |
| [prefixcaching](prefixcaching/) | Prefix-caching benchmark and [pilot results](prefixcaching/RESULTS.md) |
| [pagedattention](pagedattention/) | PagedAttention workstream |

## Shared workload

The frozen team workload is checked into this private repository at
`traffic/data/shared-v1`. See [DATASETS.md](traffic/DATASETS.md) for counts,
sources, rate units and the bundle ID. From the repository root, verify it before
an experiment:

```bash
python -m traffic.bundle verify traffic/data/shared-v1
```

Verification uses the Python standard library and supports Python 3.10 or newer.
All workstreams should use this exact bundle, its complete request order and its
saved arrival schedules. Source downloads, preparation attempts, local environments,
credentials and raw benchmark runs are ignored by Git.
