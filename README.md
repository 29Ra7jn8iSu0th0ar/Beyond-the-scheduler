# Beyond the Scheduler
### Runtime reliability for long-running AI workloads — an engineering exploration prompted by TensorWave's public work

This isn't a claim to have solved anything for TensorWave, and it isn't a
GPU scheduler, a Kubernetes clone, or a ROCm/CUDA optimization — none of
which are my background. It's a small, tested prototype exploring one
architectural question that TensorWave's own public material raised for
me, built using patterns I already use in production-style backend work
(idempotent transactions, hash-chained audit logs, deterministic state
machines).

---

## 1. What I observed (verified, with sources)

- TensorWave is currently rated **Silver** — not Gold or Platinum — in
  SemiAnalysis's ClusterMAX rating system, the independent, industry-standard
  evaluation of GPU cloud reliability, networking, storage, and operational
  maturity. TensorWave's own blog confirms this rating.
  [Source: tensorwave.com/blog/our-clustermax-rank-confirms-the-ai-cloud-weve-been-building]

- TensorWave's **Managed Slurm** offering was in beta as of October 2025,
  per a SemiAnalysis benchmark article that credits TensorWave for compute
  access and separately notes that competitors including Crusoe, Nebius,
  Lambda, and Firmus already supported managed Slurm and shared home
  directories "out of the box" at that time.
  [Source: newsletter.semianalysis.com/p/mi300x-vs-h100-vs-h200-benchmark-part-1-training]

- TensorWave has **sponsored AMD's own RCCL (collective communication)
  engineering team with free GPU compute time**, specifically to help fix
  software issues in the ROCm ecosystem — a concrete, public signal that
  the underlying software stack (not just hardware supply) is an active
  area of investment for them.
  [Source: same SemiAnalysis benchmark article above]

- TensorWave's own writing on cloud-provider selection argues that
  infrastructure problems are usually not loud, one-time failures — they
  compound quietly over time in the form of lost margin, velocity, and
  optionality.
  [Source: tensorwave.com/blog/the-most-expensive-decision-an-ai-lab-makes-choosing-the-right-cloud-provider]

I want to be explicit about what these facts do *not* establish: TensorWave
has not publicly stated *why* they're rated Silver rather than Gold, and I
have not found any public statement from them describing a specific gap in
job-level fault recovery. The four points above are independently true and
sourced; any connection between them beyond that is my own inference, not
their claim.

## 2. The question those observations raised for me

Every GPU cloud, regardless of tier, eventually deals with the same
physical reality: in large clusters, node failures are a matter of when,
not if, and the failure rate scales with cluster size. Google Cloud,
Nebius, and academic large-cluster studies all describe the same core
mechanic — a single node failure can idle an entire multi-GPU job until
detection, checkpoint-restore, and restart complete.

That led me to a narrower, adjacent question, deliberately scoped *below*
the scheduler itself:

> **Once a GPU job has been successfully scheduled and is running, what
> runtime mechanisms are needed to keep it correct and recoverable when
> the node underneath it fails — especially if it fails in the middle of
> writing a checkpoint?**

That last clause is the interesting part. Most failure-handling writing
focuses on "restart from the last checkpoint." Fewer places address the
narrower race condition: what happens if the failure occurs *while* a
checkpoint is being committed — after the system has started writing it,
but before it's confirmed durable? Get that wrong and you either silently
lose the checkpoint or silently double-apply it.

## 3. My hypothesis

The same pattern I use for idempotent payment/booking systems — durably
recording *intent* to commit before doing the commit itself, so a crash
mid-write leaves an unambiguous, recoverable trail — should transfer
directly to GPU job checkpointing. The domain is different; the shape of
the correctness problem (a system that must never lose or duplicate state
across a crash) is the same one.

## 4. A minimal prototype testing that hypothesis

This repo implements:

| Component | File | Purpose |
|---|---|---|
| Deterministic job state machine | `src/job_state.py` | A job is always in exactly one of a small, closed set of named states — no ambiguous/implicit states |
| Idempotency ledger (write-receipt-before-execution) | `src/ledger.py` | Records *intent* to commit a checkpoint before committing it, so a crash mid-write is always detectable and resumable from the exact right point |
| Hash-chained execution timeline | `src/timeline.py` | Every state transition is an immutable, tamper-evident event — useful both for debugging and for the kind of auditable trail enterprise/compliance customers expect |
| Executor + Recovery Coordinator | `src/executor.py` | Runs a job through its checkpoints; on failure, a fresh "process" (the `RecoveryCoordinator`) determines the correct resume point using **only** the durable ledger and timeline — never the in-memory state that existed before the crash |

**The core proof is in `tests/test_recovery.py`**: a 9-scenario golden-case
matrix that injects a simulated node failure at 3 different checkpoint
positions × 3 different precise points in the write sequence (before
intent is recorded, after intent but before commit, after commit), and
asserts that every single scenario recovers to the correct final state —
all checkpoints committed exactly once, no duplicates, no silent loss.

Run it yourself:
```bash
pip install pytest
pytest -v          # 33 tests, all passing
python demo.py      # runnable walkthrough of one failure + recovery
```

## 5. Limitations and open questions

Being direct about what this prototype does **not** show:

- It's a single-job, in-memory simulation — not tested against a real
  Slurm-on-Kubernetes cluster, real RCCL/NCCL collectives, or real
  multi-thousand-GPU blast radius.
- It doesn't address networking-layer reliability (rail-optimized RDMA,
  topology-aware scheduling) at all — that's a different, real problem
  TensorWave's own docs describe handling separately.
- It doesn't touch ROCm/RCCL software maturity directly — that's a
  hardware/driver-level problem, not an application-runtime one.
- "Node failure" here is a single injected exception at a single point;
  real failures are messier (partial writes, flaky detection, network
  partitions that look like failures but aren't).
- I don't know whether TensorWave's actual internal architecture already
  handles this exact race condition — I have no visibility into their
  internals, and this prototype doesn't assume otherwise.

What I'd genuinely want to know, if given the chance to discuss it: how
does the durability boundary actually work at the point where a checkpoint
write meets shared/parallel filesystem semantics at TensorWave's scale —
is the intent record itself journaled to the same storage tier as the
checkpoint, or somewhere faster and more isolated?

---

*Built as part of independent research into TensorWave's public technical
direction — not affiliated with or reviewed by TensorWave.*
