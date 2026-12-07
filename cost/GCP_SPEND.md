# Actual GCP spend

What the project's GPU runs actually cost on Google Cloud, compared with the list prices every result uses
($0.71/h for an L4, $3.67/h for an A100 40 GB), and why they differ. Source: each workstream's Google Cloud
billing export.

## Budget

The course gave each team member $100 of Google Cloud credit: **$400 for the team**. The proposal planned about
$113 of measured runs.

| Team member's workstream | Course credit | Spent (before credits) | Course credit left |
|---|---:|---:|---:|
| Speculative decoding (also ran the ablation share 1100–1111, repeat 2 of 0000–0011, and the A100 runs) | $100.00 | $109.53 | −$9.53 (covered by pending credit from another course) |
| Continuous batching (also ran the ablation share 0000–0011, repeats 0 and 1) | $100.00 | $66.19 | $33.81 |
| PagedAttention (also ran the ablation share 0100–0111, all three repeats, and the L4 SGLang engine comparison) | $100.00 | $63.20 | $36.80 |
| Prefix caching (also ran the ablation share 1000–1011, all three repeats) | $100.00 | $145.23 | −$45.23 (usage covered by credits across two billing accounts) |
| **Team** | **$400.00** | **$384.15** | **$15.85** |

Each team member's total comes from their own billing export. If the team total exceeds $400, the report says so.
The three reported workstreams total **$320.95 before credits**, leaving **$79.05 of the team allocation**
before PagedAttention is included. The team total is still pending that workstream's billing export.

## Speculative-decoding workstream

From three billing exports for this workstream's GCP projects (from Nov 17, 2026). The Seoul L4 hours are the
ablation share (CPKS 1100–1111); the A100 hours are the H4 runs.

**Total: $109.53 before credits.** $100.00 was covered by this course's credit and $9.53 by pending credit from
another course, so nothing was paid.

### GPU machines

Each VM-hour is billed as three parts: GPU, CPU cores and memory. Per GPU-hour the bills show 8 cores and
32 GiB for every L4 (machine type `g2-standard-8`) and 12 cores and 85 GiB for the A100 (`a2-highgpu-1g`).

| GPU | Region | Rental | GPU-hours | GPU $/h | Machine $/h | Actual cost | At list price | Actual vs. list |
|---|---|---|---:|---:|---:|---:|---:|---:|
| L4 | Seoul | On-demand | 24.57 | 0.719 | **1.096** | $26.94 | $17.44 | **+54%** |
| L4 | Singapore | On-demand | 3.15 | 0.692 | **1.054** | $3.32 | $2.24 | **+48%** |
| L4 | Las Vegas | On-demand | 4.00 | 0.631 | **0.961** | $3.84 | $2.84 | **+35%** |
| L4 | Netherlands | On-demand | 2.11 | 0.589 | **0.897** | $1.89 | $1.50 | **+26%** |
| L4 | Virginia | Spot | 45.53 | 0.311 | **0.474** | $21.59 | $32.33 | **−33%** |
| A100 40 GB | Las Vegas | Spot | 11.57 | 1.365 | **1.732** | $20.04 | $42.46 | **−53%** |
| **Total** | | | **79.36 L4 + 11.57 A100** | | | **$77.62** | **$98.80** | **−21%** |

"At list price" = GPU-hours × $0.71 (L4) or $3.67 (A100).

### Why the real cost differs from $0.71 and $3.67

- **$0.71 is the price of a smaller L4 machine.** It is Google's on-demand list price for `g2-standard-4`
  (1 L4, 4 cores, 16 GB) in Iowa (us-central1), the course's reference price. Every workstream ran on
  `g2-standard-8` (8 cores, 32 GB), because 16 GB of host memory is tight for loading the 15 GB model. The extra
  cores and memory cost about $0.15/h, so the same machine on-demand in Iowa is about $0.85/h.
- **Region.** On-demand prices are higher outside Iowa. For the same `g2-standard-8`: Netherlands $0.90,
  Las Vegas $0.96, Singapore $1.05, Seoul $1.10 per hour. Runs went wherever an L4 was free when the
  workstream needed one, which is why the ablation share ran in Seoul, the most expensive region here.
- **Spot.** Spot VMs can be reclaimed by Google at any time, and cost much less: $0.47/h for the L4 in
  Virginia (a third below $0.71) and $1.73/h for the A100 in Las Vegas (under half of $3.67). The runs were
  built to survive restarts, so Spot was the first choice and on-demand the fallback.

Overall the GPU machines cost 21% less than the list prices would suggest: the Spot savings (L4 and A100) were
larger than the extra cost of on-demand L4s in expensive regions.

**Why results still use $0.71 and $3.67.** The actual hourly price ranged from $0.47 to $1.10 for the same L4
machine, depending only on region and rental type. Using one list price per GPU keeps every workstream's
results comparable. The measurements themselves (capacity, latency, throughput) do not depend on price, so a
different price scales every $ figure for that GPU by the same factor: for example ×1.54 for on-demand in Seoul,
×0.67 for Spot in Virginia.

### Everything else

| Item | Cost | Why |
|---|---:|---|
| Snapshots | $19.53 | Mostly one day (Nov 26): copying a 108 GB disk snapshot from the US to Europe ($5.41) and downloading it ($12.98). No snapshots were made after that. |
| Networking | $8.03 | Cloud NAT, which lets VMs without public IP addresses download the model and packages |
| Disks | $4.34 | Boot disks (150 GB) while VMs existed |
| Other data transfer | $0.01 | |
| **Total** | **$31.91** | |

### Summary

| | Cost before credits |
|---|---:|
| GPU machines | $77.62 |
| Snapshots, networking, disks | $31.91 |
| **Total** | **$109.53** |
| This course's credit | −$100.00 |
| Pending credit from another course | −$9.53 |
| **Paid** | **$0.00** |

## Continuous-batching workstream

From the billing export for this workstream's GCP project, `coms4995-fme` (Nov 1 to Dec 6, 2026; the last day's
charges can appear up to a day late). Almost all of it is one L4 VM in Iowa (`us-central1-a`): the
continuous-batching sweeps, the Hugging Face baseline and full-load runs, and the ablation share (CPKS
0000–0011, repeats 0 and 1).

**Total: $66.19 before credits**, all covered by this course's credit, so nothing was paid and $33.81 of the
$100 is left.

### GPU machines

Same machine type as above (`g2-standard-8`: 1 L4, 8 cores, 32 GiB). The VM used flex-start provisioning
(billed as "DWS Defined Duration"), which stops the VM after each 4-hour run; it was restarted by hand
between runs.

| GPU | Region | Rental | GPU-hours | GPU $/h | Machine $/h | Actual cost | At list price | Actual vs. list |
|---|---|---|---:|---:|---:|---:|---:|---:|
| L4 | Iowa | Flex-start | 65.52 | 0.560 | **0.854** | $55.93 | $46.52 | **+20%** |
| L4 | Americas | Spot | 0.15 | 0.346 | **0.528** | $0.08 | $0.11 | **−26%** |
| **Total** | | | **65.67 L4** | | | **$56.01** | **$46.63** | **+20%** |

"At list price" = GPU-hours × $0.71. The flex-start machine cost $0.85/h, the price of `g2-standard-8` in Iowa
given above, so the +20% over $0.71 is the larger machine (8 cores and 32 GiB instead of `g2-standard-4`'s
4 cores and 16 GB), not the region or rental type. The Spot row is a 9-minute test VM.

### Everything else

| Item | Cost | Why |
|---|---:|---|
| Disks | $8.75 | Boot disk (balanced persistent disk) while the VM existed; billed even while the VM is stopped |
| Networking | $1.43 | Cloud NAT ($1.23, mostly 18 GiB of model and package downloads) and Network Intelligence Center checks ($0.20) |
| Data transfer, Deep Learning VM licence | $0.00 | |
| **Total** | **$10.18** | |

### Summary

| | Cost before credits |
|---|---:|
| GPU machines | $56.01 |
| Disks, networking, other | $10.18 |
| **Total** | **$66.19** |
| This course's credit | −$66.19 |
| **Paid** | **$0.00** |

The VM is stopped but kept until the report is final, so its disk adds a little each day until it is deleted.

## PagedAttention workstream

From the billing report for this workstream's GCP project, `coms4995-optlm` (Sept 1 to Dec 7, 2026, read Dec 7;
the last day's charges can appear up to a day late). It covers the PagedAttention r5–r7 runs (November), the
ablation share (CPKS 0100–0111, all three repeats, Dec 1–3) and the L4 SGLang engine comparison (CPKS 1111,
Dec 4–5). SKU export: [skus.csv](billing/mikul/skus.csv) (the 33 SKUs with non-zero cost; the other 33 SKUs
in the report cost $0.00).

**Total: $63.20 before credits**, all covered by this course's credit, so nothing was paid and $36.80 of the
$100 is left.

| Billing dates | Work | Cost |
|---|---|---:|
| Sept 1–Nov 30 | PagedAttention r5–r7, and test VMs while setting up the ablation share | $16.35 |
| Dec 1–3 | Ablation share CPKS 0100–0111 (120 trials) | $38.31 |
| Dec 4–7 | L4 SGLang engine comparison (CPKS 1111, 30 cells) | $8.54 |
| **Total** | | **$63.20** |

### GPU machines

Same machine type as above (`g2-standard-8`: 1 L4, 8 cores, 32 GiB). The ablation share and the L4 SGLang runs
used flex-start provisioning in Iowa (`us-central1-a`, billed as "DWS Defined Duration"); the PagedAttention
runs used on-demand L4s wherever one was free.

| GPU | Region | Rental | GPU-hours | GPU $/h | Machine $/h | Actual cost | At list price | Actual vs. list |
|---|---|---|---:|---:|---:|---:|---:|---:|
| L4 | Iowa | Flex-start | 50.77 | 0.560 | **0.854** | $43.34 | $36.05 | **+20%** |
| L4 | Americas | On-demand | 2.23 | 0.561 | **0.857** | $1.91 | $1.58 | **+21%** |
| L4 | Las Vegas | On-demand | 2.71 | 0.631 | **0.963** | $2.61 | $1.92 | **+36%** |
| L4 | Netherlands | On-demand | 1.83 | 0.590 | **0.896** | $1.64 | $1.30 | **+26%** |
| L4 | Virginia | On-demand | 1.92 | 0.557 | **0.849** | $1.63 | $1.36 | **+20%** |
| L4 | Americas | Spot | 0.49 | 0.327 | **0.510** | $0.25 | $0.35 | **−29%** |
| **Total** | | | **59.95 L4** | | | **$51.38** | **$42.56** | **+21%** |

"At list price" = GPU-hours × $0.71. As in the continuous-batching workstream, the flex-start machine cost
$0.85/h, the Iowa price of `g2-standard-8`, so most of the +21% is the larger machine, not the region or rental
type. The Spot row is test VMs from setting up the ablation share; Google reclaimed one after about 12 minutes, so
the runs moved to flex-start.

### Everything else

| Item | Cost | Why |
|---|---:|---|
| Networking | $7.96 | Cloud NAT ($7.74: mostly 163 GiB of model and package downloads by VMs without public IP addresses, across every VM created) and Network Intelligence Center checks ($0.22) |
| Data transfer | $2.26 | 45 GiB sent from the Netherlands VM to the US ($2.24), plus $0.02 of internet egress |
| Disks | $1.44 | Boot disks (balanced persistent disk) while VMs existed; every VM was deleted after its run |
| Cloud Storage | $0.17 | The project bucket holding run bundles, the model cache and results |
| Deep Learning VM licence, other data transfer | $0.00 | |
| **Total** | **$11.83** | |

### Summary

| | Cost before credits |
|---|---:|
| GPU machines | $51.38 |
| Networking, data transfer, disks, storage | $11.83 |
| Aggregate minus summed rounded SKU rows | −$0.01 |
| **Total** | **$63.20** |
| This course's credit | −$63.20 |
| **Paid** | **$0.00** |

No VMs, disks or NAT routers are left in the project; only the results bucket remains (a few cents a month).

## Prefix-caching workstream

Project `coms-4995-514220` (Raghav): prefix-caching experiments and the ablation share CPKS 1000–1011,
all three repeats. Billing was moved from Foundation Model Engineer to Agentic AI during the runs.
Reports checked in the GCP console on Dec 6, 2026 show **$145.23 before credits and $0.00 after credits**.
This is $45.23 above the workstream's $100 course allocation; the reports show that credits covered the
usage, rather than an out-of-pocket payment.

### Billing accounts and sources

| Billing account | Report range | Project usage before credits | After credits | Source |
|---|---|---:|---:|---|
| Foundation Model Engineer | September–December 2026, as of Dec 6 | $91.41 | $0.00 | [Project report](billing/raghav/foundation-project.csv) |
| Agentic AI | Nov 1–Dec 6, 2026 | $53.82 | $0.00 | [Project-filtered service report](billing/raghav/agentic-project-services.csv) and console total |
| **Total** | | **$145.23** | **$0.00** | |

The Foundation report is grouped by project and contains only `coms-4995-514220`. GCP expanded its
custom Sep 8–Dec 6 range to whole months because the chart used monthly grouping; future dates contain
no actual usage as of this check. The Agentic report explicitly filters to this project. Its displayed
service rows add to $53.81 ($53.09 Compute Engine + $0.72 Networking); the console's aggregate is $53.82
because rows are rounded independently. Both reports show offsetting credits under "Other savings".
The exports do not identify the credit program, so the $100 allocation above is a budget comparison,
not an allocation of individual credit transactions.

The supplied [Foundation SKU export](billing/raghav/foundation-skus.csv) totals $91.41 and matches the
project report. The supplied [Agentic account-wide SKU export](billing/raghav/agentic-account-skus.csv)
totals $66.31, but includes other projects. Filtering in the console removes Earth Engine ($12.08),
Artifact Registry ($0.40), and Cloud Storage ($0.01): $66.31 − $12.49 = $53.82. Those charges are excluded
from this workstream.

### GPU machines and everything else

SKU costs below are sums of the displayed, cent-rounded rows in the supplied exports. The project-filtered
Agentic service report confirms that Compute Engine and Networking are the project's only charged services.

| Item | Foundation Model Engineer | Agentic AI | Combined |
|---|---:|---:|---:|
| L4 GPU machines (GPU, CPU cores and RAM) | $25.36 | $45.84 | **$71.20** |
| Snapshots (storage and snapshot upload/download/transfer) | $36.85 | $1.23 | $38.08 |
| Balanced persistent disks | $28.07 | $6.02 | $34.09 |
| Networking (Cloud NAT and Network Intelligence Center) | $1.09 | $0.73 | $1.82 |
| Aggregate minus summed rounded SKU rows | $0.04 | $0.00 | $0.04 |
| **Total before credits** | **$91.41** | **$53.82** | **$145.23** |
| Credits (aggregate) | −$91.41 | −$53.82 | −$145.23 |
| **After credits** | **$0.00** | **$0.00** | **$0.00** |

The Foundation machine charges include on-demand L4s in Singapore, Las Vegas and the Americas, plus Spot
L4s in Singapore and Virginia. The Agentic machine charges are Singapore Spot L4 usage. Snapshot operations
and retained disks account for $72.17, slightly more than the $71.20 spent on GPU machines.

These exports contain costs but no usage quantities or hours, so exact GPU-hours, realized hourly machine
prices and an equivalent cost at $0.71/h cannot be calculated from them. The normalized cost table and
calculator continue to use the common reference prices described above. Billing can arrive late, and any
retained disks or snapshots can add charges after this report date.
