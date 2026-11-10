# Handoff: Jade Control Plane (Modern Cloud Computing project)

Written 14 Oct 2026 from the Jade chat; **updated 19 Oct 2026** (section below; schema review round closed the same evening). Paste this into the cloud project chat, or point that project at this doc. Owner: Karthik Mattu, solo, Prof. Fang's course, GKE + T4, Python/kopf operator.

## Update, 19 Oct 2026: what Jade decided today and what it changes here

Jade's question is now fixed (see `claude/jade-brief-v2-2026-10-19.md`): it measures the **flexibility envelope of live LLM inference** per pool and per lever, as five datasheet rows — depth, speed, duration, cost, release. This sharpens the boundary rather than moving it: Jade measures what one node can shed; this project decides which nodes shed across a cluster. Four consequences:

1. **No code crosses over (integrity).** Jade now has its own admission proxy (`Jade/disagg/jade_admission_proxy.py`, reject/defer by tier) and load generator (`jade_loadgen.py`). This project's admission proxy and tiered load generator are graded components here, so they are written independently. What may be shared is *interface convention only*: tier names `premium` / `standard` / `flex`, and the meaning of `reject` (shed work is lost, no rebound) vs `defer` (held until release, then all at once — the rebound). The tier **header name is project-local**: Jade uses `X-Jade-Tier`, this project `X-Service-Tier` (agreed 19 Oct). Do not open or copy Jade's files when writing this project's code.
2. **Schema v0.3, rev 2** (`Jade/schema/lever-curves-v0.3.json` + `README.md`, row definitions inside). Cloud-side review on 19 Oct accepted the rows, (name, pool, setting), authority, hardware/origin, tiers and the release block, and required four changes, all applied in rev 2:
   - **M1** `depth_frac` is the depth at the entry's own `at_load.tier_mix` (admission at the default mix ≈ 0.21, not 0.62); the per-unit figure is kept as `depth_per_unit_shed_share`.
   - **M2** `composition`: one lever per pool per event; drain is exclusive with anything, cap with clock lock; combined depth is not measured, and an operator may assume at most min(sum, busy − parked), marked `estimated` (depths do not simply add: admission lowers load, so a cap may stop binding).
   - **M3** `duration_s` carries `bound` (`"lower"` when no SLO broke during the hold); defer entries get one extra 600 s long-hold event, because deferred flex is capped by its 600 s TTLT SLO.
   - **M4** `interpolation` key `at_load.pool_busy_frac`, target 3 loads per entry, minimum 2; Update I (29 Oct) will have one.
   - Also in rev 2: cost key `all` = every tier together; fractions-of-nominal transfer A100 → T4 stated as an assumption (the T4 is a wiring test only).

   The operator needs exactly these fields: `speed_s` to know how early to act before a settlement interval, `release` for the rebound guard and ramp-limited recovery. Until Jade measures them, this project fills empty entries from published numbers with `origin: "published"` and a citation (e.g. Yan et al.'s ~1.3 min queue recovery after removing a decode instance), and never edits Jade's `measured` entries.
3. **Tier mix: equal thirds** by default, following QoServe (Goel et al., ASPLOS '26), which states it as an assumption; sensitivity 70/15/15 and 15/15/70. No production tier mix is published. Use the same parameter here so the two projects' numbers are comparable.
4. **GCP quota risk.** On 19 Oct, an A100 quota request on a new personal project (`jade-dvfs`) was refused automatically within the minute — new billing accounts with no spend history. A T4 request may meet the same filter. **File the T4 (`GPUS_ALL_REGIONS` + `NVIDIA_T4_GPUS`) request now**, not when the GPU pool is needed. If refused: reply to the ticket for the reason; fallback is the curve-driven mock / CPU-only vLLM, which keeps the grade intact.

Also corrected below: cap/clock curves will come from RIT SPORC (if Research Computing grants power-control access — meeting Wed 21 Oct) or a rented A100-PCIe VM, not from rented GCP A100s.

## Where the project stands

- A proposal page exists: `jade-control-plane-proposal.html` (last edited 14 Oct, three changes from the same day described below). A proposal presentation is due; date not yet recorded here.
- Infrastructure plan is unchanged and fine: Terraform-provisioned GKE, one vLLM replica on a T4 Spot node, DCGM to Managed Prometheus to Grafana, a `PowerBudget` custom resource, a kopf operator, an admission proxy, a tiered load generator, Pub/Sub replay of ERCOT/CAISO prices. Cost about $0.25/h all-Spot. Needs the course GCP credit and T4 quota (`GPUS_ALL_REGIONS`); GPUs are not available on the free trial.
- The 14 Oct edits added a "What exists and what this adds" section, a plain statement that headline numbers come from simulation, a reference list, and a note that Jade may add DVFS levers. Two of the edits should now be reverted (see "What changed").

## What changed on 14 Oct, and why

The original framing was "a software-only control plane, because power caps need root." A literature pass on 9 Oct (41 papers, notes in `claude/lit-pass-gaps-2026-10-09.md`) showed that framing does not hold:

1. **Node-level power control of live inference is published.** PowerSlider (Cornell + Microsoft Azure Research, arXiv:2608.21719, Aug 2026) follows a time-varying power cap on A100s with per-stage DVFS and admission control. PALS (Hankendi, Shahout, Yu, Coskun, arXiv:2605.21427, May 2026) co-tunes power caps and batch size inside vLLM and tracks a demand-response signal on 12 A100s. Yan et al. (NYU, arXiv:2609.24639, Sep 2026) remove a decode instance on live H200 serving: about 620 W saved, median TTFT 0.7 s to 8.5 s, queue recovers in about 1.3 min, loaded-idle GPU 115 W.
2. **"No root" is not a market.** The party paid for demand response is the facility operator on the interconnection agreement, who has root. A tenant on a managed cluster gets no grid signal and no payment. All three papers above assume root. So "software levers only" cannot be the project's reason to exist.
3. **The layer that is unbuilt is the cluster level.** PowerSlider and PALS decide how one node sheds. Nothing published decides which nodes, which services and which pools shed across a Kubernetes cluster, confirms the sum met the contract, and backs off on an SLO alert. Emerald's Conductor did this on Slurm for training jobs (Phoenix 2025; London 2026). Nobody has shown it on Kubernetes for inference.

Decision (14 Oct): the project is worth doing, reframed as the cluster-level allocation layer. The open problem is how to do it at cluster level.

## The reframed project

**Question.** Given a cluster-wide power budget and several services with different latency tiers, which nodes and pools should shed, in what order, and does the loop converge without breaking premium SLOs?

**Architecture.** Same loop as the current figure (declare, decide, act, sense), with one change in "act": the operator emits a per-node power budget, and each node spends it with whatever levers it has. On a node with root: caps or clocks (PowerSlider/PALS style). On a node without: admission, drain, replica count. The T4 is the one real node that tests the wiring; the allocation logic is exercised on a simulated multi-node cluster.

**Evaluation.** Live T4 run proves CRD, reconcile loop, proxy, telemetry path end to end. Simulated cluster (several nodes, two pools each, several services with premium/flex tiers) produces the numbers: depth reached versus target, time to reach it, premium p99 held or not, rebound on recovery, against a monolithic baseline and against a naive uniform cut. Per-node curves come from published measurements (PowerSlider's A100 power-frequency cubic, Yan's instance-removal numbers), entered in schema v0.3 with `origin: "published"`, until Jade's measured curves arrive.

**Delete from the proposal.** The "without node root" phrase in the problem paragraph and "software levers only" as a constraint. Replace the constraint with: the live testbed has no root, so only software levers are exercised live; cap and clock levers are simulated from published curves.

## Open questions to settle in the cloud chat

1. How the operator allocates a cluster budget across nodes: proportional, greedy by lever cost, or a small LP. PowerSlider's per-stage ranking ("impact per watt reclaimed") is the closest prior art for the ordering. Schema v0.3's `depth_frac` and `cost` per tier give the ingredients for a cost-per-watt ordering directly; `composition` says how far combined levers can be trusted.
2. Whether per-node budgets are enforced by the operator or only recommended (PowerSlider enforces at the GPU with NVML as a backstop; on GKE there is no backstop).
3. What "the sum met the contract" means with 5-minute settlement intervals (PowerSlider cites FERC Order 825; PALS tracks a 1-hour signal). `speed_s` and `release.recovery_s` bound how close to an interval boundary the operator can act.
4. Whether the prefill/decode split matters at cluster level or only at node level. Li et al. (arXiv:2601.08833) found split serving saves no energy on two small PCIe GPUs; the second-T4 stretch is a wiring test only. Jade's E1 (first run queued on SPORC, ~20 Oct) gives the first per-pool numbers on A100s.
5. Prior art in the Kubernetes ecosystem specifically (KEDA scalers, power-aware schedulers, Kepler) was not searched on 9 Oct. Search before claiming novelty to the professor.
6. ~~Review schema v0.3~~ Done 19 Oct (M1–M4 applied in rev 2). The tier SLOs (premium TTFT p99 2 s, standard 6 s, TPOT 50 ms, flex TTLT 600 s) remain `assumed`.

## Shared contract with Jade

The two projects share one JSON file: the lever-curve schema, values as fractions of nominal GPU power — v0.2 frozen, **v0.3 rev 2** reviewed by both sides (above). Jade measures curves on RIT A100s (and cap/clock curves on SPORC-with-RC or a rented A100-PCIe); the operator consumes them. No code, compute, experiments or graded artifact is shared; interface conventions (tier names, reject/defer semantics) are part of the contract; header names are project-local. Both professors are to be told the overlap.

## Papers to read for this project, in order

1. PowerSlider, arXiv:2608.21719, sections I–IV and VII-E (power tracking on a replayed CAISO day).
2. PALS, arXiv:2605.21427, sections on the multi-node evaluation and demand-response tracking.
3. Williams et al., Power-Flexible AI Data Centers, arXiv:2606.25098 (Conductor architecture: grid interface, orchestration, telemetry).
4. Sreekumar et al., Multi-Scale Datacenter Power Modulation, arXiv:2609.17809 (hierarchical controller: slow server transitions plus fast throttling; closest in shape to a cluster allocator, though for generic cloud services).
5. Goel et al., QoServe, ASPLOS '26 — source of the tier mix and SLO assumptions.
All except QoServe are in `Jade/papers/` with tier-prefixed filenames.
