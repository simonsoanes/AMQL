# Amql.Cluster — moving bytes between nodes, GPUs and disks

`src/Amql.Cluster` is the transport layer for tensor parallelism and CPU-node
parallelism, and the home for later cluster features. It moves bytes between
registered buffers (host RAM, pinned RAM, GPU memory) on two machines, and
between disks and those buffers, without copying through managed arrays or
the kernel's page cache.

It has no native build step and no NuGet dependency. Every system interface is
bound at run time from a library the OS or driver already ships. When one is
missing, the library falls back to the next best path and says which path it
took (`ClusterCapabilities.Describe()`).

| Interface | Library | Used for |
|---|---|---|
| CUDA driver API | `nvcuda.dll` / `libcuda.so.1` | GPU memory, pinned memory, copy-engine streams, dma-buf export |
| RDMA verbs | `libibverbs.so.1` (rdma-core) | Linux RoCE v2 / InfiniBand one-sided writes and reads, GPUDirect RDMA |
| NetworkDirect v2 | the NIC vendor's provider DLL, found in the Winsock catalog (`mlx5nd.dll` for ConnectX) | Windows RDMA: the same one-sided writes and reads |
| io_uring | raw syscalls (no liburing) | Linux NVMe queue, `O_DIRECT` |
| I/O rings | `KernelBase.dll` (Windows 11 / Server 2022) | Windows NVMe queue, `FILE_FLAG_NO_BUFFERING` |
| GPUDirect Storage | `libcufile.so.0` (Linux, optional) | NVMe → GPU DMA through nvidia-fs |

NCCL is not used. cuFile is the one NVIDIA library involved, and it is
optional: the nvidia-fs kernel driver only talks to cuFile, so there is no
other way to reach it.

## Memory

`NativeBuffer` is a span of native memory. Its `Kind` decides who can DMA
into it:

| Kind | What it is | NIC | Disk | GPU copy engine |
|---|---|---|---|---|
| `Host` | page-aligned `VirtualAlloc`/`mmap` | direct | direct | staged |
| `Pinned` | `cuMemHostAlloc` (page-locked, mapped) | direct | direct | direct |
| `Device` | `cuMemAlloc` (padded to 2 MiB for dma-buf export) | GPUDirect or staged | cuFile or staged | — |
| `Unified` | pinned host memory the GPU uses as device memory | direct | direct | not needed |

`NativeBuffer.AllocateDevice` returns `Unified` on an integrated GPU (the DGX
Spark's GB10). Device memory there *is* system memory, so the NIC and the
NVMe drive reach the bytes with ordinary host DMA and no GPUDirect is needed.
`NativeBuffer.Wrap` borrows memory owned elsewhere, such as the engine's
tensors.

## Links

```csharp
await using var listener = LinkListener.Start(7400);              // node B
await using var link = await LinkFactory.ConnectAsync("nodeB", 7400); // node A

var mine   = link.Register(buffer);              // pin for the NIC once, reuse
var theirs = await link.ExchangeAsync(mine);     // both sides call it, in the same order

await link.WriteAsync(mine, 0, theirs, 0, bytes, notify: step);   // one-sided put
uint step = await link.WaitNotificationAsync();                   // peer: bytes have landed
await link.ReadAsync(mine, 0, theirs, 0, bytes);                  // one-sided get
await link.SendAsync(mine, 0, n);  /  await link.ReceiveAsync(mine, 0, max);   // two-sided
```

`WriteAsync` completes only once the bytes are in the peer's memory, whether
that is host or GPU memory. A notification is delivered only after its bytes
have landed. Sends go straight into the receiver's posted buffer (a
rendezvous), so messages are not copied either.

### Choosing the transport

Each link opens with one TCP connection that carries both nodes' Hello
(platform, stripe count, and the RDMA queue-pair address if the node has one):

- **Both nodes are Linux with an active RDMA port on the same fabric:** RDMA
  over verbs.
- **Both nodes are Windows and the link's TCP connection runs over a
  NetworkDirect adapter's address at both ends:** RDMA over NetworkDirect.
- **Otherwise:** striped TCP (`TcpLink`). A Windows workstation and a DGX link
  this way (see "Not done yet").

`LinkOptions.Transport` (or `AMQL_LINK_TRANSPORT=rdma|tcp`) can force either
transport. `RdmaOnly` fails rather than quietly falling back.

### RDMA (`RdmaLink`)

`RdmaLink` holds everything above the queue pair (staging, control messages,
reads, sends). The queue pair underneath is `VerbsQueuePair` on Linux or
`NdQueuePair` on Windows.

- An RC queue pair. Data moves by `RDMA_WRITE`, `RDMA_WRITE_WITH_IMM` (the
  notification) and `RDMA_READ`.
- The CPU posts a work request and the NICs move the bytes.
- The completion thread spins while traffic flows, then arms the completion
  channel and sleeps in `poll(2)`, so an idle link costs no CPU.
- **GPU memory registration** is tried in this order:
  1. dma-buf (`cuMemGetHandleForAddressRange` → `ibv_reg_dmabuf_mr`; open
     GPU kernel modules, kernel 5.12+)
  2. plain `ibv_reg_mr` on the device pointer (works when `nvidia-peermem`
     is loaded)
  3. **staged**: the writer's NIC lands chunks in the owner's pinned slots,
     and the owner's copy engine moves them on. Same API, lower speed.
- The RoCE v2 GID is chosen from sysfs (the IPv4-mapped v2 entry).
  Override with `AMQL_RDMA_DEVICE`, `AMQL_RDMA_PORT` and
  `AMQL_RDMA_GID_INDEX`.
- Small control messages (region adverts, clear-to-send) go over the TCP
  connection the handshake opened. The hot path is write + notification,
  which never touches TCP.

### NetworkDirect (Windows)

- **User-mode RDMA, on every Windows edition.** Windows 11 Pro turns off
  *kernel* RDMA (NDK, which SMB Direct uses), so `Get-NetAdapterRdma` shows
  `OperationalState False` there. That does not affect ND.
- **Finding the provider.** No import library exists (ndutil is a static
  library in the ND SDK), so the provider is found the way ndutil finds it:
  `WSCEnumProtocols`, then `WSCGetProviderPath`, then
  `DllGetClassObject(IID_IND2Provider)`. The ND2 interfaces are called through
  their vtables, with slot numbers from `ndspi.h`.
- **The adapter** is the one that owns the local address of the link's TCP
  connection. So connect to the peer's address on the RDMA network (e.g.
  `198.18.1.x`), not its name on another network.
- **Connecting.** ND connects queue pairs through its own connection manager,
  so the TCP listener's node also opens an ND listener and puts its port in
  its Hello. The other node dials it.
- **Notifications.** ND has no write-with-immediate. A notification is a
  4-byte send posted behind the write (the write completes silently). On a
  reliable connection the receiver sees the send only after the write's
  bytes are in place.
- **GPU memory** is always staged through pinned memory. GPUDirect RDMA is a
  Linux driver feature.
- `AMQL_ND=0` turns ND off. `ClusterCapabilities.NetworkDirectAddresses()`
  lists the usable addresses, skipping ports that are down.

### Verbs data path

The data-path verbs (`post_send`, `post_recv`, `poll_cq`) are inline
functions in `verbs.h`. They are called the same way here: through the
provider's ops table in `struct ibv_context`, with the struct offsets for
LP64 written in `Interop/Verbs.cs`.

### TCP (`TcpLink`)

- One control connection plus `Stripes` data connections (default 8,
  `AMQL_LINK_STRIPES`). Each stripe has its own sender and receiver thread.
- Bytes go from the registered buffer to `send()`, and from `recv()` into
  the registered buffer. The only copies are the kernel's.
- GPU memory on either side moves through pinned slots, with the copy engine
  overlapped against the network.

## Storage

```csharp
using var engine = new StorageEngine();
using var file = DirectFile.Open(path);                     // O_DIRECT / NO_BUFFERING
await engine.ReadAsync(file, fileOffset, gpuBuffer, 0, length);
await engine.WriteAsync(outFile, 0, gpuBuffer, 0, length);
```

| Target | Path, best first |
|---|---|
| Host / pinned / unified | the drive DMAs straight in: io_uring (Linux 5.1+) → I/O ring (Windows 11) → pool threads (`pread`/overlapped `ReadFile`) |
| Discrete GPU, Linux | GPUDirect Storage (cuFile + nvidia-fs) → pinned pipeline |
| Discrete GPU, Windows | pinned pipeline. DirectStorage is D3D12-only and not part of the OS, so it is not used |

Each path falls back when the one before it is missing:

- **io_uring** is unavailable on kernels before 5.1, under seccomp profiles
  that block it (older Docker defaults), or when `kernel.io_uring_disabled`
  is set. Thread queue instead.
- **I/O rings** are missing on Windows 10. Thread queue instead. On rings
  before version 3, writes use the thread queue.
- **Unbuffered I/O** is refused by some file systems (tmpfs, some
  overlay/network mounts). The file opens buffered.
- **cuFile:** if libcufile is missing, the pinned pipeline is used. If
  nvidia-fs is missing, cuFile runs in its own compatibility mode, and
  `GpuPath` says so.

The **pinned pipeline** works like this:

- The drive DMAs into pinned slots, and the GPU copy engine DMAs them on.
- Up to `StagingSlots` slots are in flight, so the slower of the two links
  sets the pace.
- The CPU only queues work.

**Alignment.** Requests need no alignment:

- The aligned interior goes direct.
- Unaligned head and tail blocks pass through a slot.
- Partial-block writes read, merge and write the block.
- Chunks are split on file block boundaries, so concurrent chunks never share
  a block.
- A file written to an unaligned length is trimmed back when it is disposed.

Switches: `AMQL_IO_URING=0`, `AMQL_IORING=0`, `AMQL_GDS=0` and
`AMQL_CLUSTER_GPU=0` turn the corresponding paths off.

## Measured (2026-12-01, HYDRA2: RTX 5090, NVMe, Windows 11)

`.research/ClusterTest` (`cluster-test caps | loopback | serve | connect | disk | rawtcp`)
verifies every transfer against a position-dependent pattern.

| Test | Result |
|---|---|
| NVMe → host, 2 GiB, I/O ring, unbuffered | 7.2 GB/s |
| NVMe → GPU, 2 GiB, pinned pipeline | 7.4 GB/s |
| GPU → NVMe | 5.2 GB/s |
| `FileStream` → `byte[]` baseline | 4.0 GB/s |
| TCP link, Windows loopback, 8 stripes | 1.0–1.15 GB/s (raw .NET sockets on this machine's loopback: 1.2–1.4; the OS loopback is the ceiling) |
| TCP link, Linux (WSL) loopback, 8 stripes | 2.5–3.2 GB/s for every host/pinned/GPU pair (raw .NET sockets: 2.0) |
| Windows ↔ Linux (WSL), GPU memory both ends | verified on both nodes; read 4.2 GB/s, write 0.3 GB/s (Windows → Hyper-V vswitch send path) |
| io_uring and the thread-queue fallback (WSL kernel 6.6) | all checks pass |
| **NetworkDirect, ConnectX-4 Lx (10 GbE port), both ends on this machine** | all 9 host/pinned/GPU pairs pass. 6.5 GB/s host↔host and pinned, 6.0 into GPU, 4.7 GPU→GPU (staged). 4 KiB write round trip 5.5–7.5 µs; notified ping-pong 7.6 µs each way (TCP over the same address: 49 µs) |

The NetworkDirect run is a loopback: both queue pairs sit on the same port,
so the NIC turns the traffic around itself and the cable is never used. The
6.5 GB/s is the adapter's internal limit (Mellanox's `nd_write_bw` gets the
same). Over the 10 Gb/s cable a link tops out near 1.2 GB/s.

**Not yet run on hardware:**

- RDMA verbs: WSL has no `rdma_rxe`, and the workstation's ConnectX is
  reached through NetworkDirect on Windows.
- NetworkDirect between two machines (only the loopback above has run).
- GPUDirect RDMA.
- cuFile.
- The DGX Spark's unified-memory path.

The first run on two DGX nodes is:

```
cluster-test caps
cluster-test serve --gpu            # node B
cluster-test connect <B> --gpu      # node A
```

Then repeat `disk` there.

## DGX checklist

- `apt install ibverbs-providers rdma-core`, and set `ulimit -l unlimited`
  (memory registration pins pages).
- Give the ConnectX port an IPv4 address on both nodes (RoCE v2 GIDs follow
  the interface addresses). `ibv_devinfo` should show `PORT_ACTIVE`.
- Discrete GPUs need one of:
  - the open GPU kernel modules plus kernel 5.12+ (dma-buf), or
  - `modprobe nvidia-peermem`.
- The DGX Spark needs neither: buffers there are `Unified`.
- GPUDirect Storage needs the `nvidia-gds` package and `nvidia-fs` loaded
  (`/proc/driver/nvidia-fs/version`).

## Not done yet

- **RDMA between Windows and Linux.** The wire protocol (RoCE) is the same,
  but the two ends set up queue pairs differently:
  - ND sets them up through its own connection manager.
  - The Linux side here sets them up by hand, exchanging addresses over TCP.

  A mixed link would probably need the Linux end to use `librdmacm`, which is
  unexplored. Mixed links use TCP for now.
- **ND connection failure does not fall back to TCP.** If both Hellos offer
  ND and the ND connect then fails (e.g. a firewall or a route on another
  network), the link fails. `AMQL_LINK_TRANSPORT=tcp` forces TCP.
- **TCP small-write latency** (~100–350 µs round trip). Each write takes
  several thread hops. RDMA is the low-latency path. Posting small TCP writes
  inline on the caller's thread is the next step if TCP latency matters.
- **Collectives** (all-reduce, all-gather) on top of write + notify, and
  multi-node membership. These belong here next.
