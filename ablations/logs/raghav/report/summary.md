# Ablation results

Valid trials: 120/480. Missing: 360. Invalid attempts: 1.

Capacity is the highest passing frozen-grid rate. Incomplete repeats have no capacity estimate.

| CPKS | Workload | Complete | Capacity mean ± sample SD |
| --- | --- | --- | --- |
| 0000 | chat | False | unavailable |
| 0000 | agent | False | unavailable |
| 0001 | chat | False | unavailable |
| 0001 | agent | False | unavailable |
| 0010 | chat | False | unavailable |
| 0010 | agent | False | unavailable |
| 0011 | chat | False | unavailable |
| 0011 | agent | False | unavailable |
| 0100 | chat | False | unavailable |
| 0100 | agent | False | unavailable |
| 0101 | chat | False | unavailable |
| 0101 | agent | False | unavailable |
| 0110 | chat | False | unavailable |
| 0110 | agent | False | unavailable |
| 0111 | chat | False | unavailable |
| 0111 | agent | False | unavailable |
| 1000 | chat | True | unavailable |
| 1000 | agent | True | unavailable |
| 1001 | chat | True | unavailable |
| 1001 | agent | True | unavailable |
| 1010 | chat | True | unavailable |
| 1010 | agent | True | unavailable |
| 1011 | chat | True | unavailable |
| 1011 | agent | True | 0.5 ± 0 |
| 1100 | chat | False | unavailable |
| 1100 | agent | False | unavailable |
| 1101 | chat | False | unavailable |
| 1101 | agent | False | unavailable |
| 1110 | chat | False | unavailable |
| 1110 | agent | False | unavailable |
| 1111 | chat | False | unavailable |
| 1111 | agent | False | unavailable |

Chat rates are requests/s; agent rates are session starts/s. A capacity of 8 is a grid ceiling.
C and P use scheduling/reservation proxies; S uses four-token n-gram speculation.
comparisons.csv contains paired on-minus-off differences with the other three switches fixed.
Inspect SLO flags and dispatch lateness before interpreting throughput or cost differences.
