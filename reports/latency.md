# Latency per email

x86_64, CPU only · `python -m evaluation.latency`

| Step | Median | 95th percentile |
|---|---|---|
| ai reader | 25.325 s | 29.440 s |
| verify rules policy | 0.001 s | 0.001 s |
| classifier | 0.027 s | 0.036 s |
| explanation | 1.079 s | 3.587 s |
| manual search | 0.027 s | 0.044 s |
