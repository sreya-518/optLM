# Actual GCP spend

What the project's runs actually cost on Google Cloud, compared with the list prices every result uses
($0.71/h for an L4, $3.67/h for an A100 40 GB), and why they differ. Source: the billing exports of the team's
GCP projects, read Dec 6–7, 2026 (see [Sources](#sources)).

## Budget

The course gave each team member $100 of Google Cloud credit: **$400 for the team**. The proposal planned about
$113 of measured runs.

| | Cost |
|---|---:|
| Course credit | $400.00 |
| **Spent (before credits)** | **$384.15** |
| Under the $400 | **$15.85** |
| **Paid out of pocket** | **$0.00** |

Credit is held per billing account, not pooled. Two accounts spent more than their $100 ($54.76 over in total),
which was covered by credit from other courses on those accounts ($9.53 of it still pending). The other two have
$70.61 of course credit left between them. So $329.39 of the course credit was used, $54.76 of other credit, and
nothing was paid.

The spend covers the four techniques' own experiments, the 2⁴ ablation (CPKS 0000–1111, three repeats each), the
A100 runs for H4 and the L4 SGLang engine comparison.

## Where the money went

| Item | Cost | Share |
|---|---:|---:|
| GPU machines (GPU, CPU cores and memory) | $256.21 | 67% |
| Snapshots | $57.61 | 15% |
| Disks | $48.62 | 13% |
| Networking | $19.24 | 5% |
| Data transfer, Cloud Storage, rounding | $2.47 | 1% |
| **Total** | **$384.15** | |

About a third of the bill was not GPU time. Snapshots and disks kept between runs ($106.23) cost more than
the Spot GPUs did. Most of the snapshot charge was downloading disk snapshots and copying them between
continents to move work between regions.

## GPU machines

Each VM-hour is billed as three parts: GPU, CPU cores and memory. Every L4 ran on `g2-standard-8` (1 L4,
8 cores, 32 GiB) and the A100 on `a2-highgpu-1g` (12 cores, 85 GiB).

| GPU | Region | Rental | GPU-hours | Machine $/h | Actual cost | At list price | Actual vs. list |
|---|---|---|---:|---:|---:|---:|---:|
| L4 | Iowa | Flex-start | 116.29 | **0.854** | $99.27 | $82.57 | **+20%** |
| L4 | Seoul | On-demand | 24.57 | **1.096** | $26.94 | $17.44 | **+54%** |
| L4 | Singapore | On-demand | 3.15 | **1.054** | $3.32 | $2.24 | **+48%** |
| L4 | Las Vegas | On-demand | 6.71 | **0.961** | $6.45 | $4.76 | **+36%** |
| L4 | Netherlands | On-demand | 3.94 | **0.896** | $3.53 | $2.80 | **+26%** |
| L4 | Americas | On-demand | 2.23 | **0.857** | $1.91 | $1.58 | **+21%** |
| L4 | Virginia | On-demand | 1.92 | **0.849** | $1.63 | $1.36 | **+20%** |
| L4 | Virginia | Spot | 45.53 | **0.474** | $21.59 | $32.33 | **−33%** |
| L4 | Americas | Spot | 0.64 | **0.516** | $0.33 | $0.45 | **−27%** |
| A100 40 GB | Las Vegas | Spot | 11.57 | **1.732** | $20.04 | $42.46 | **−53%** |
| **Subtotal (hours known)** | | | **204.98 L4 + 11.57 A100** | | **$185.01** | **$187.99** | **−2%** |
| L4 | Singapore, Las Vegas, Americas, Virginia | On-demand and Spot | not in export | | $71.20 | | |
| **Total** | | | | | **$256.21** | | |

"At list price" = GPU-hours × $0.71 (L4) or $3.67 (A100). One billing account's exports give costs but not
hours, so its $71.20 of L4 machines cannot be compared with list price. "Flex-start" is billed as "DWS
Defined Duration": the VM is stopped after each 4-hour run and restarted for the next.

### Why the real cost differs from $0.71 and $3.67

- **$0.71 is the price of a smaller L4 machine.** It is Google's on-demand list price for `g2-standard-4`
  (1 L4, 4 cores, 16 GB) in Iowa (us-central1), the course's reference price. Every run used
  `g2-standard-8` (8 cores, 32 GB), because 16 GB of host memory is tight for loading the 15 GB model. The extra
  cores and memory cost about $0.15/h, so the same machine in Iowa is about $0.85/h. That is exactly what the
  flex-start hours cost: their +20% is the larger machine, not the region or rental type.
- **Region.** On-demand prices are higher outside the US. For the same `g2-standard-8`: Netherlands $0.90,
  Las Vegas $0.96, Singapore $1.05, Seoul $1.10 per hour. Runs went wherever an L4 was free at the time, so
  some ran in Seoul, the most expensive region here.
- **Spot.** Spot VMs can be reclaimed by Google at any time, and cost much less: $0.47/h for the L4 in
  Virginia (a third below $0.71) and $1.73/h for the A100 in Las Vegas (under half of $3.67). The runs were
  built to survive restarts, so Spot was used where it was available.

Where hours are known, the GPU machines cost 2% less than the list prices would suggest: the Spot savings
(L4 and A100) roughly cancelled the larger machine and the on-demand L4s in expensive regions.

**Why results still use $0.71 and $3.67.** The actual hourly price ranged from $0.47 to $1.10 for the same L4
machine, depending only on region and rental type. Using one list price per GPU keeps every result
comparable. The measurements themselves (capacity, latency, throughput) do not depend on price, so a
different price scales every $ figure for that GPU by the same factor: for example ×1.20 for flex-start in
Iowa, ×1.54 for on-demand in Seoul, ×0.67 for Spot in Virginia.

## Everything else

| Item | Cost | Why |
|---|---:|---|
| Snapshots | $57.61 | Downloading snapshots ($33.12), copying them between North America, Europe and Asia ($14.92), and snapshot storage and uploads ($9.57) |
| Disks | $48.62 | Boot disks (balanced persistent disk) while VMs existed; billed even while a VM is stopped |
| Networking | $19.24 | Cloud NAT, which lets VMs without public IP addresses download the model and packages, plus Network Intelligence Center checks |
| Data transfer | $2.27 | Mostly 45 GiB sent from a Netherlands VM to the US ($2.24) |
| Cloud Storage | $0.17 | A results bucket |
| Rounding | $0.03 | Account totals minus the sum of cent-rounded rows |
| **Total** | **$127.94** | |

## Still billing

As of the exports, no GPU is running. One stopped L4 VM is kept until the report is final; its boot disk adds a
few cents a day. A results bucket costs a few cents a month. Billing can arrive up to a day late, so the totals
can still rise slightly.

## Sources

Each team member's billing exports, read in the GCP console on Dec 6–7, 2026. Some members' projects billed
to more than one account (course credit, then another course's credit), so there are more exports than members.

| Export | Covers | Before credits | File |
|---|---|---:|---|
| A | Sept 1–Dec 7 | $63.20 | [SKUs](billing/account-a-skus.csv) (33 non-zero SKUs) |
| B | Sept–Dec 6 | $91.41 | [Project total](billing/account-b-project.csv), [SKUs](billing/account-b-skus.csv) |
| C | Nov 1–Dec 6 | $53.82 | [Project services](billing/account-c-project-services.csv) |
| D | Nov 1–Dec 6 | $66.19 | Console report |
| E (three projects, two billing accounts) | Nov 17–Dec 6 | $109.53 | Console reports |
| **Total** | | **$384.15** | |

Exports B and C give costs but no hours.
