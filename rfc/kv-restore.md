<!--
Template: sgl-project/sglang "Feature request" issue form (SGLang has no RFC template; RFCs are posted through it).
Title: [Feature] [RFC] Keep the KV cache and radix cache across server restarts (on the weight cache daemon)
Fields of the form: Checklist, Motivation, Related resources. The "##" sections below are free-form
sections inside Motivation; paste everything from "### Motivation

**The problem.** When an SGLang server restarts, it loses everything it had learned about recent prompts.

A serving server keeps the attention state of recent prompts in its KV cache, organised as a radix tree. A new request that starts with the same text (a long system prompt, a chat history, a shared document) reuses that state instead of computing it again. On a busy server this cache is what keeps time-to-first-token low.

Servers restart for ordinary reasons: a crash, an out-of-memory kill, a node drain, a rolling upgrade. The weight cache daemon (`sgl-project/sglang#27139`) already makes the restart itself cheap: it keeps the model weights in GPU memory, and the new server maps them instead of loading them from disk. But the KV cache is still thrown away. The restarted server starts cold, so every request that arrives in the next minutes computes its whole prompt again, at the moment when traffic that queued up during the outage is arriving all at once. The weight cache roadmap (`sgl-project/sglang#33522`) already names this gap: its "KV Restore?" section is empty and "KV reuse ... on restart" is an open item, and the LMSYS post on fast recovery lists "KV cache restore" among the open directions.

**The idea.** The daemon already outlives the server on the same GPU. If it also kept the server's KV memory, the next server could map the same memory and adopt the old radix cache. No KV is copied to the CPU, written to disk or recomputed; the bytes never leave the GPU.

**What this RFC proposes (v1, "restart survival"):**

- The KV cache and the radix cache survive a server restart, including a crash or `kill -9`, as long as the daemon keeps running.
- It is opt-in. Nothing changes for anyone who does not turn it on.
- Only one server writes to a given KV pool at a time.
- It needs no orchestrator: a plain `sglang.launch_server` restarted by a script or by Kubernetes gets it.

A second step, a warm standby server that takes over from a failed one within one to two seconds, already works in a prototype. It needs more API and some hardening, so it is summarised at the end and would get its own RFC.

It builds on the `vmm_fd` weight transport that `sgl-project/sglang#46953` merged (`--weight-cache-transport vmm_fd`). KV persistence itself does not need that transport, but it is the combination we test. `sgl-project/sglang#46953` lists "release and re-attach the KV cache together with the weights" among its planned follow-ups; this RFC covers the restart half of that item (the KV cache outlives the server and a new server re-attaches it), and we would like to coordinate with the authors of `sgl-project/sglang#46953` so the two efforts end up as one design. We did not find other KV persistence work in SGLang: the "KV Restore?" heading on `sgl-project/sglang#33522` is empty and its "KV reuse" and "standby orchestration ... KV handoff" items are unclaimed.

## How it works

1. **The daemon holds the KV memory as file descriptors.** With KV persistence on, the server allocates its KV buffers as exportable CUDA VMM memory, using the in-tree `cuda_vmm_utils`, and passes their POSIX fds to its daemon. Holding an fd keeps the memory alive after the server exits. The daemon makes no CUDA calls for KV.
2. **The open connection is the writer lease.** The server keeps one session open. When it dies, the daemon sees end-of-file and releases the lease, but keeps the fds and the directory.
3. **The daemon keeps a page directory of the radix cache.** For each page it stores the page id, the parent page, the tokens, the extra key and the cache salt:
   - **commit**: pages are sent only after the forward that wrote them has finished. Overlap scheduling can stash a chunked prefill while that chunk is still running, so the server records an event on the forward stream at insert time and commits once the event completes.
   - **evict**: sent before the pages can be reused, on the same ordered stream. An evict also cancels pending commits for those pages.
4. **The next server maps the same memory and adopts the directory.** A server with the same layout key maps the buffers without zero-filling them, and imports the directory root to leaf with `UnifiedRadixCache.import_prefix`. Its first request hits the old prefix cache.
5. **The new server quarantines what the old one may still have been writing.** A killed server's GPU work can outlive its socket. The server reports which pages it has allocated (`kv_live`) before the forward that writes them. A restarted server adopts only committed pages, and claims the pages the previous writer had allocated but not committed out of its allocator until 2 seconds after the previous connection closed. The release happens in the same step on every TP rank.

## User-facing API

Opt-in on a client-mode server:

```bash
python -m sglang.srt.weight_cache.daemon --model-path MODEL --weight-cache-transport vmm_fd ...   # the standalone daemon; no KV flag needed
python -m sglang.launch_server --model-path MODEL --weight-cache-mode client --weight-cache-kv-restore ...
```

`--weight-cache-kv-restore` is a server argument. It needs `--weight-cache-mode client` against the standalone daemon and is rejected otherwise: a daemon spawned with `--weight-cache-mode daemon` exits with its server, so it has nothing to restore from. The flag is the only switch; there is no environment variable for it.

If the daemon is unreachable or busy, the server logs a warning and starts with a normal KV cache.

To inspect or drop a retained pool (part of v1), use the `kv_status` and `kv_drop` requests on the daemon socket, exposed through a small status CLI:

```bash
python -m sglang.srt.weight_cache.status --gpu-id 0 --kv-status
python -m sglang.srt.weight_cache.status --gpu-id 0 --kv-drop [--force]   # refused while a server holds the lease, unless --force
```

Exit codes: 0 on success, 1 if `--kv-drop` was refused because a server is attached, 2 if the daemon could not be reached or gave an unexpected reply. With `--force` the server's session is cut first; the server keeps its own mapping until it exits. Restarting the daemon also drops the pool.

## Daemon protocol

These are new messages on the daemon's existing Unix socket, and they reuse its fd helpers (`weight_cache/transport.py`). The session runs on its own thread, so the daemon keeps serving weights.

| Message | From | Payload | Reply |
|---|---|---|---|
| `kv_attach` | server | `key` | `restore` (+ buffer descriptors, directory, pages the last writer had live, `token_capacity`, one fd per buffer), `fresh`, or `busy` |
| `kv_deposit` | server, after `fresh` | buffer descriptor `(shape, dtype, nbytes)` + its fd, once per buffer | none |
| `kv_layout_done` | server | buffer count, token capacity | none: seals the pool |
| `kv_commit` | server | `[(page_id, parent_page_id, token_ids, extra_key, cache_salt)]` | none (ordered stream) |
| `kv_evict` | server | `[page_id]` | none |
| `kv_clear` | server | (`flush_cache`) | none |
| `kv_live` | server | pages allocated, pages released, or a reset | none |
| `kv_discard` | server, after `restore` | none: a buffer does not fit the retained one | none: the daemon drops the pool and the session continues as a fresh writer |
| `kv_status` | CLI | none | whether a pool is retained, size, token capacity, page count, whether a server is attached |
| `kv_drop` | CLI | `force` | `ok`, or `busy` while a server holds the lease |

If a server dies before `kv_layout_done`, its partial pool is dropped and never restored.

## The layout key

The key sent with `kv_attach` is:

- the weight cache `CacheConfig` the daemon already matches on (model and architecture, quantization, parallel layout and ranks, dtype, revision, device capability, torch version);
- the KV layout: page size (`--page-size`), `--kv-cache-dtype` and the indexer KV cache dtype, which decide how a page id maps to token slots and what its bytes mean;
- the KV persistence protocol version.

The shape of the KV buffers is checked when the server allocates them, against the descriptors the daemon holds: same dtype and number of dimensions, and each wanted buffer may be equal to or a leading part of the held one along one dimension (the token or page rows). If the key differs, the daemon drops the old pool and the server starts fresh. If the key matches but a buffer does not fit (another attention layout, for example), the server sends `kv_discard` and the daemon drops the pool: when it is the first buffer the server continues with a fresh pool, otherwise (buffers already mapped are in use) startup fails with an error that names the buffer and asks for a restart. Nothing of a pool that does not fit is ever adopted.

KV sizing counts the held pool as available memory, the same way `preloaded_weights_bytes` counts resident weights (`sgl-project/sglang#34053`). It also caps the token capacity at the pool's, so a restart lines up by default. With TP, the ranks import only the directory entries every rank has, and quarantine every page any rank saw live, so all ranks end up with the same radix cache.

## Failure modes

| Case | What happens |
|---|---|
| Server crashes (any signal, OOM, `kill -9`) | Lease released; pool and directory kept. Pages not yet committed are not in the directory, so they are never adopted, and the new server keeps them out of its allocator for the grace period. |
| Layout key differs (new model, quantization, parallel layout, page size, KV cache dtype) | The daemon drops the old pool and the server starts fresh. |
| Key matches but the KV buffers do not fit | The pool is dropped (`kv_discard`). The server starts fresh if the first buffer differs, and otherwise stops with a message naming the buffer; the next start is fresh. |
| A second server attaches while a writer is alive | `busy`: it runs with a normal, private KV cache and no restore. |
| A directory chain is incomplete (orphan page) | Those pages are skipped. A shared prefix is claimed once, never twice. |
| Daemon dies or restarts | The pool is dropped; the next server starts fresh. With `vmm_fd` a running server keeps its own mapping and keeps serving. |
| Server shuts down gracefully | The pool is kept, because the next start is the point. Use `kv_drop` to free it. |
| HiCache, a memory saver or KV cache sharding is enabled | KV persistence turns itself off with a warning. HiCache demotes device KV without a device-remove notice, a memory saver would release KV under the daemon, and KV cache sharding allocates scratch outside the pool's buffers. |
| Rust TreeCore | Not used: with KV persistence the tree core selection falls back to the Python TreeCore, because the Rust core does not report page placements. If a different core is somehow in use, startup fails instead of silently committing nothing. |

## Warmup on a restored pool

CUDA graph capture writes KV through the reserved padding slot, never through real pages, so adopted pages are untouched. The server's warmup request is a normal request: it takes free pages, or evicts adopted ones through the normal path, which sends the evict first. We rely on both, and the end-to-end test's output check covers them: a write into an adopted page would change the greedy outputs.

## Engine changes

They are small and opt-in:

- **KV buffer allocation.** The KV pools allocate their buffers through one hook (`_kv_buffer_alloc`), which KV persistence supplies.
- **Claim specific pages.** `allocator.alloc_pages(page_ids)` claims specific free pages, and `UnifiedRadixCache.import_prefix(key, page_ids, cached_prefix_pages=, claimed=)` inserts them as a cached prefix. Adoption claims pages on the host and uses a constant number of GPU syncs.
- **`KVCacheEventRecorder.placement_listener`.** It is notified of device stores and removes whether or not KV events are on.
- **`allocator.page_listener`.** It is told which pages are allocated and released, before the forward that writes them. This feeds `kv_live`.

## Why not KV events?

KV events are close, but the directory needs page slots and a strict order: commit after the forward has finished, evict before the reuse. KV events carry hashes, not page slots, and are published over pub/sub. The placement listener is a small in-process hook on the same recorder.

## How this compares with HiCache, LMCache, offloading and KV connectors

These are complementary.

| | HiCache / LMCache / Mooncake / NIXL storage | KV persistence v1 |
|---|---|---|
| Where KV lives across a restart | Host memory, disk or a remote store | The same GPU memory, unchanged |
| Cost to get it back | A load back per hit, after the server is up | None: the memory is mapped at startup |
| After a crash | Only what was written through before the crash | Everything committed before the crash |
| Scope | Across GPUs and nodes; capacity beyond HBM | Same GPU only; capacity is the HBM pool |

`sgl-project/sglang#46953` notes that with `--enable-memory-saver` the KV cache already sits in CUDA VMM memory that keeps its addresses across pause and resume; that keeps KV within one process's lifetime, while KV persistence keeps it across processes. The transfer layer still sees an ordinary KV buffer. Where it is not a fit: moving KV to another GPU or node, capacity beyond HBM, HiCache today, a daemon that restarts together with the server (including the engine-spawned `--weight-cache-mode daemon`), and several servers writing one GPU's KV at once (`sgl-project/sglang#35648` proposed that; it is closed). Engine initialization snapshots (`sgl-project/sglang#43965`, `sgl-project/sglang#40736`) restore an initialized engine but explicitly not its KV cache, and AOT KV cartridges (`sgl-project/sglang#53151`) load precomputed prefixes; both are complementary. `sgl-project/sglang#44241` adds a weight-only warm standby for DeepSeek V4.1 on the weight cache daemon; the phase 2 standby below would add the KV pool to that kind of standby.

## Results

Measured:

- **Restart end to end, Qwen3-0.6B, TP1**: a `--weight-cache-mode client` server is killed while a streaming request is decoding, then a new server starts on the same daemon. Its first request reports cached tokens above zero, and its greedy outputs match the pre-crash server's.
- **Standby stall, Qwen3-0.6B, TP2:** two single-GPU ranks on one machine (launched as two nodes), deterministic inference, through NVIDIA Dynamo. Over 28 trials on four builds of this stack (2026-11-20 to 2026-11-28), the stall was 0.30 to 0.61 s in 26 trials (median 0.46 s), and 1.27 s and 1.45 s in two trials on the two earliest builds. On the current build: 0.33, 0.40, 0.49 and 0.61 s in four trials. The promotion itself (slowest rank) took 42 to 111 ms, and about 200 ms in two trials.

The stall is the time that streams which were generating when the active server was killed stop producing tokens before the promoted standby continues them. Requests that were queued at the fault, or arrived during it, wait longer: with the large model at TP4, their first token came 5.4 to 6.3 s after the fault in four trials, because the frontend holds them until the promoted engine registers and then works through the backlog.

On determinism: greedy outputs after a restore equal those of a run that hit the same cache, not necessarily those of a cold run, because a cached and an uncached prefill can differ numerically. The tests turn on `--enable-deterministic-inference --attention-backend fa4` so that the comparison is exact. Without it, a cache hit alone can flip a greedy token.

A restart still pays for process start, tokenizer setup and CUDA graph capture; KV persistence removes the weight load and the recomputation of prompts, not those. We therefore do not claim a faster time to ready.

Single node, large model (Qwen3-235B-A22B-FP8 on B200, TP4, one node, through NVIDIA Dynamo, `ai-dynamo/dynamo#15954`, open), build of 2026-11-20: standby stall of 1404 ms and 1380 ms in two trials.

Multi-node runs (TP8 and TP16 across two nodes) are being re-measured on the build described here. We will add them to this thread; they are not needed to evaluate v1, which is a single-server restart feature.

## Limits in v1

- Opt-in, client-mode servers only, against a standalone daemon.
- The radix cache must be on: with `--disable-radix-cache` startup fails with KV persistence.
- Python TreeCore only.
- No HiCache, no memory saver and no KV cache sharding. The server logs a warning and runs without KV persistence.
- The hooks cover the paged and token allocators only. SWA and hybrid pools and NPU allocators are not covered yet.
- Image prefixes of the causal-media models (those keyed by `RadixKey.media_identity`) are restored without their media identity, so after a restart an image request reuses only the text before its first image (text requests reuse them fully). This loses hits but cannot reuse wrong KV: matching stops at the first media boundary whose identity differs. Prefixes isolated by cache salt keep their isolation. Carrying the media identity through the daemon is a follow-up.
- Data-parallel attention (`--attn-dp-size` above 1) and pipeline parallelism (`--pp-size` above 1) are not supported; the server refuses them at startup with KV persistence on. Speculative decoding is refused with the weight cache on (`--weight-cache-mode` with `--speculative-algorithm`).
- A retained pool keeps its GPU memory after the server exits, until a matching server attaches, the pool is dropped, or the daemon stops.
- The restart path is tested end to end at TP1. The e2e test covers dense Qwen3-0.6B and MoE Qwen3-30B-A3B-FP8; our recorded runs are of the dense model, and the MoE case still has to run. Standby runs cover TP2 on one machine and TP4 on one node so far.

## Phase 2: warm standby (separate RFC)

A restart still pays for process start and graph capture. A warm standby, already loaded and captured on the same GPUs and sharing the daemon's weights and the writer's KV pool, can take over without a restart. This is the "standby orchestration ... KV handoff" item on `sgl-project/sglang#33522`. What exists now in the prototype (seven PRs stacked on v1, not part of this RFC):

- A standby role (the server argument `--weight-cache-kv-restore-role standby`, which needs `--weight-cache-kv-restore`). The standby maps the weights and the writer's KV buffers, never writes the pool, and holds every page until it is promoted.
- A promote call (`engine.kv_restore_promote`) that makes the standby the writer at once, without waiting for the old one, and adopts the committed radix cache. A partly failed promotion can be retried.
- Quarantine of the pages the old writer had allocated, or allocates or evicts after revocation, until its session ended plus a grace period. Its later commits are ignored.

Not in the standby PRs yet, and needed before we post the standby RFC:

- Bounding the daemon's I/O, so a server that stops reading cannot stall the daemon.
- Real fencing of the old writer: today the daemon revokes its lease and quarantines what it touches, but does not tell the old server to stop.

Standby is measured at TP2 on one machine and at TP4 on one node so far; multi-node runs are in progress.

## PR plan (v1, in stacking order)

1. `up/sglang-restart/01-claim-pages-import-prefix`: [Feat] mem_cache: Adopt KV from specific pages with alloc_pages and import_prefix
2. `up/sglang-restart/02-kv-store-daemon`: [Feat] weight_cache: Keep the KV pool's buffers and page directory in the daemon
3. `up/sglang-restart/03-kv-buffers-engine-flag`: [Feat] weight_cache: Map the daemon's KV buffers in a restarted engine with --weight-cache-kv-restore
4. `up/sglang-restart/04-kv-directory-stream`: [Feat] weight_cache: Stream the radix directory and page ownership to the daemon
5. `up/sglang-restart/05-kv-adopt-and-quarantine`: [Feat] weight_cache: Adopt the retained directory on restart and quarantine the dying writer's pages
6. `up/sglang-restart/06-kv-drop-status-cli`: [Feat] weight_cache: Add kv_drop and a status CLI to free the retained KV
7. `up/sglang-restart/07-kv-layout-key`: [Feat] weight_cache: Key the retained KV pool by page size and KV dtype and drop a pool that does not fit
8. `up/sglang-restart/08-kv-restore-docs`: [Doc] weight_cache: Document --weight-cache-kv-restore and KV persistence
9. `up/sglang-restart/09-restart-tests-deterministic`: [Test] weight_cache: Compare KV persistence restarts under deterministic inference

The `vmm_fd` weight transport is not part of these PRs: it is in main through `sgl-project/sglang#46953`.

Independent of this stack and reviewable on their own: "[Fix] weight_cache: Serve weights and module attributes that post-load processing changed" (block-FP8 on SM100 in client mode; a test that combines it with KV persistence follows once both land) and "[Perf] distributed: Pre-warm every group's communicators with --pre-warm-nccl" (the standby relies on it).

## Questions for maintainers

- Should `kv_status` / `kv_drop` live in the status CLI that `sgl-project/sglang#39256` (open) proposes? Our PR adds a small `weight_cache/status.py` with only these two; we would fold it into `sgl-project/sglang#39256` if that lands first.
- Should graceful shutdown keep the pool (proposed) or drop it by default?
- HiCache: would a device-remove notice on demotion be acceptable, so that KV persistence can work with HiCache later? How does this relate to the HiCache linker work on `sgl-project/sglang#43098`?
- Should the Rust TreeCore report page placements, so KV persistence is not tied to the Python core?

### Related resources

- Weight cache: `sgl-project/sglang#27139` (merged), roadmap `sgl-project/sglang#33522`, daemon and transport abstraction `sgl-project/sglang#33279` (merged), `vmm_fd` transport `sgl-project/sglang#46953` (merged; KV re-attach listed as a follow-up), daemon status CLI `sgl-project/sglang#39256` (open), resident weight memory in KV sizing `sgl-project/sglang#34053` (merged)
- Weight-only warm standby for DeepSeek V4.1: `sgl-project/sglang#44241` (open)
- Engine initialization snapshots: `sgl-project/sglang#43965` (RFC, open), `sgl-project/sglang#40736` (open); AOT KV cartridges: `sgl-project/sglang#53151` (open)
- LMSYS post: https://www.lmsys.org/blog/2026-08-21-sglang-fast-recovery
- KV owned outside the scheduler: `sgl-project/sglang#35648` (shared KV pool for same-GPU replicas, closed), `sgl-project/sglang#37372` (out-of-process HiCache data plane, open)
- Agentic cache roadmap (HiCache linker): `sgl-project/sglang#43098` (open)
- Earlier radix-tree preservation across sleep: `sgl-project/sglang#23231` (closed, not merged)
- Earlier GMS RFC: `sgl-project/sglang#27310` (closed)
- Orchestrator side of standby failover: `ai-dynamo/dynamo#15954` (open)

cc liusy58, QiuMike, alexnails, Shunkangz, hzh0425, hnyls2002, xiezhq-hermann

The prototype and this write-up were prepared with AI assistance; we have reviewed and tested them.
