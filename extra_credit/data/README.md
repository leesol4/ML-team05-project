# Input data (not in the repository)

Both archives come from the course's Google Drive folder `extra credit` (README 5.3 explains how to download and check them). Create `experiment_expansion_v3/inputs/` and place both archives there. Keep them compressed; the code reads the `.cell` files directly from the ZIP files.

| File | Required | Contents |
|---|---|---|
| `mon.zip` | Yes | Monitored visits: 95 sites, five `.cell` fragments per visit (BigEnough XL, TrafficSliver BWR) |
| `unmon.zip` | Yes | Unmonitored visits, five `.cell` fragments per visit |

Before it uses them, the code checks that both files match the SHA-256 values in [`../reference/expected.json`](../reference/expected.json). The split assignment comes with the repository in [`../reference/partition_xl.csv`](../reference/partition_xl.csv).

```
extra_credit/
└── experiment_expansion_v3/
    └── inputs/
        ├── mon.zip
        └── unmon.zip
```
