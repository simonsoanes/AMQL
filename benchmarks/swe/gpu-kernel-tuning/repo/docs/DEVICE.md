# The device

`src/Device.cs` simulates a small GPU. It runs kernels exactly (every result is deterministic) and it
charges them: each launch has a **cost**, and `Device.Cost` is the sum over all launches so far. This
document is the whole cost model. Every rule has a worked example, and `tests/DeviceTests.cs` runs them.

The graders use their own copy of `src/Device.cs`. Changes to that file are discarded.

Contents: [memory](#memory), [launches](#launches), [values](#values), [steps](#steps-and-groups),
[what a step costs](#what-a-step-costs), [what a launch costs](#what-a-launch-costs), [races](#races),
[the host](#the-host), [limits](#limits), [the API](#the-api).

## Memory

All memory is made of 4-byte **words**. A word holds a float or an int; which one is up to the code that
reads it (`F32.Load` and `I32.Load` read the same bits).

- **Global memory** is a set of buffers (`GlobalBuffer`), each a row of words. It outlives launches. The
  host creates buffers with `Alloc` (all zero) or `Upload`.
- **Shared memory** belongs to one block of one launch: `sharedWords` words, addressed `0 .. sharedWords-1`,
  all zero when the block starts, gone when the block ends. It keeps its contents from one phase of the
  block to the next.

## Launches

```csharp
dev.Launch(blocks, threadsPerBlock, sharedWords, phases, t => { ... });
```

A launch runs `blocks` blocks. A block has `threadsPerBlock` threads, numbered from 0. Threads
`0..31` are the block's first **warp**, `32..63` the second, and so on; a thread's **lane** is its index
modulo 32. The last warp of a block may have fewer than 32 threads.

A block runs `phases` phases, one after another. In each phase the kernel (the lambda) is called once for
every thread of the block. Between two phases there is a barrier, like `__syncthreads()`: every thread of
the block has finished phase `p` before any starts phase `p + 1`.

The kernel gets a `ThreadCtx t` with `t.Block`, `t.Index` (the thread's index in its block) and `t.Phase`.
Everything else the kernel knows, it captured from the host code around the launch: sizes, buffer handles,
plain C# integers. Plain C# control flow on such values (loops, `if (row >= rows) return;`) is free and
invisible to the device.

Blocks do not share anything but global memory, and threads of different blocks may not pass data to each
other inside one launch ([races](#races)).

## Values

Data that comes from device memory lives in **registers**: the opaque types `F32` (a 32-bit float), `I32`
(a 32-bit int) and `Mask` (the result of a comparison). Host code cannot look inside them. They are made by
loads, by arithmetic on other registers, and from C# constants (`F32 acc = 0f;`, `I32 eight = 8;`,
`code - 8`, `x * 0.5f`).

- `F32`: `+`, `-`, `*`, unary `-`; comparisons `<`, `>`, `<=`, `>=`, `==`, `!=` (they give a `Mask`).
  Each operation is one IEEE 32-bit float operation, rounded to 32 bits, exactly as C# does `float` arithmetic.
  `(1e8f + 1f) - 1e8f` is `0`: the order of float additions matters.
- `I32`: `+`, `-`, `*`, `&`, `|`, `^`, unary `-`, shifts `<<` and `>>` by a C# `int` (the right shift keeps
  the sign), the same comparisons, and `ToF32()` (the C# cast `(float)`).
- `Mask`: `&`, `|`, `!`.
- `F32.Select(mask, a, b)` and `I32.Select(mask, a, b)`: `a` where the mask is set, else `b`.
- `Mask.Branch(t, mask)`: gives the mask to host code as a `bool`, so that C# can branch on data. It is the
  only way data leaves a register, and it is a charged step (below).

**Arithmetic, comparisons and selects are free.** Only steps cost.

**A register value belongs to the thread that made it, in the phase in which it was made.** A value made
from constants only belongs to nobody and can be used anywhere. Combining values of two different threads,
or using, storing or branching on a value in a later phase or in another thread, throws `DeviceException`.
So C# variables and arrays cannot carry data from one thread to another, or across a barrier: whatever a
thread needs in the next phase, it must store to shared (or global) memory and load again.

Example: thread 0 keeps `F32 v` in a captured C# array in phase 0. In phase 1, `F32.Store(t, buf, 0, v)`
throws, also when it is thread 0 that tries.

## Steps and groups

Six operations are **steps**:

| Step | Call |
|---|---|
| global load | `F32.Load(t, buffer, index)`, `I32.Load(t, buffer, index)` |
| global store | `F32.Store(t, buffer, index, value)`, `I32.Store(...)` |
| shared load | `F32.LoadShared(t, address)`, `I32.LoadShared(t, address)` |
| shared store | `F32.StoreShared(t, address, value)`, `I32.StoreShared(...)` |
| branch | `Mask.Branch(t, mask)` |
| idle | `t.Idle()` |

Each thread counts its steps from 0 in every phase. Cost is charged per warp: for each step number `k`, the
device looks at what the lanes of the warp did **as their k-th step of the phase**. Lanes that did the same
kind of thing form a **group**, and each group is charged once:

- global loads of the same buffer are one group; global stores to the same buffer are one group
  (loads and stores are different groups, and so are different buffers);
- all shared loads are one group; all shared stores are one group;
- all branches are one group;
- idle lanes, and lanes that have no k-th step, are in no group and cost nothing.

So lanes that stay in step share the cost of a step, and lanes that fall out of step pay separately.
`t.Idle()` exists to keep a lane in step when it has nothing to do.

Example (32 lanes, one phase, `buf` is one buffer): if every lane does `F32.Load(t, buf, t.Index)`, that is
one group of 32 lanes at step 0. If lanes 16..31 call `t.Idle()` first and then load, step 0 has a group of
16 lanes and step 1 has another group of 16 lanes: two groups, charged separately.

## What a step costs

**Global memory: 8 per segment.** A buffer is cut into segments of 32 words: words `0..31`, `32..63`, ...
A group of global loads (or stores) costs `8 x` the number of different segments its lanes touch.

| The 32 lanes of a warp load, in the same step | Segments | Cost |
|---|---|---|
| `buf[lane]` | 1 | 8 |
| `buf[5]` (all the same word) | 1 | 8 |
| `buf[16 + lane]` (words 16..47) | 2 | 16 |
| `buf[lane * 32]` | 32 | 256 |
| only lane 0 loads `buf[0]` | 1 | 8 |
| even lanes `a[lane]`, odd lanes `b[lane]` (two buffers: two groups) | 1 + 1 | 16 |
| lanes 0..15 `buf[lane]` at step 0, lanes 16..31 `buf[lane]` at step 1 | 1, then 1 | 16 |

**Shared memory: 1 per conflicting word.** Shared memory has 32 banks; the word at address `a` is in bank
`a % 32`. A group of shared loads (or stores) costs the largest number of *different addresses* that fall
in one bank. Lanes that load the same address count once.

| The 32 lanes of a warp, in the same step | Worst bank | Cost |
|---|---|---|
| store to `lane` | 1 | 1 |
| store to `lane * 33` | 1 | 1 |
| store to `lane * 2` (16 banks, 2 addresses each) | 2 | 2 |
| store to `lane * 32` (all in bank 0) | 32 | 32 |
| all load address `7` | 1 | 1 |
| only lane 3 loads | 1 | 1 |

**Branches: 1, and 16 more when the lanes disagree.** A group of branches costs 1 if every lane in it got
the same answer, and 17 if some got `true` and some `false`. A lane that takes a different path after a
branch usually also falls out of step with the others.

**Idle: 0.**

## What a launch costs

- Every phase of every block costs **4** (the barrier), whatever the threads do in it.
- A block's cost is its phases plus all the groups of all its warps.
- The device has **4 processors**. Block `b` runs on processor `b % 4`. A processor's load is the sum of
  the costs of its blocks.
- **A launch costs 300 plus the load of its busiest processor.**

Examples:

- One block, one thread, one phase, a kernel that does nothing: `300 + 4 = 304`. With two phases: `308`.
- Five blocks of one phase, each doing one global load group that touches one segment: each block costs
  `4 + 8 = 12`. Processor 0 runs blocks 0 and 4 (load 24), the others one block each (load 12). The launch
  costs `300 + 24 = 324`.
- The same work in one block (five such groups in one phase) costs `300 + 4 + 40 = 344`.

## Races

Inside a phase and inside a launch the order in which threads run is not something a kernel may rely on.
The device enforces that:

- **Shared memory:** a word that one thread stored in this phase cannot be loaded or stored by another
  thread in the same phase, and a word that one thread loaded in this phase cannot be stored by another
  thread in the same phase. From the next phase on, everyone can load it.
- **Global memory:** the same rule, for the whole launch and across blocks: a word that one thread stored
  in this launch cannot be loaded or stored by any other thread in this launch, and a word that one thread
  loaded cannot be stored by another. Later launches can use it freely.

A thread can always load what it stored itself. Many threads can load the same word. A race throws
`DeviceException`.

## The host

Host code (everything outside the kernel lambda) cannot touch device data:

- `Upload(float[])`, `Upload(int[])`, `DownloadF32(buffer)`, `DownloadI32(buffer)` move data between the
  host and global memory. `Alloc(length)` makes a zeroed buffer. All of these are free.
- `object key = dev.Lock()` locks host transfers until `dev.Unlock(key)`: while locked, `Upload` and
  `Download*` throw. `Alloc` and `Launch` still work. **The graders lock the device around every call of a
  kernel routine**, so a routine in `src/Kernels` gets its inputs only through launches and leaves its
  outputs only through launches. It may `Alloc` scratch buffers.
- Loads, stores, branches and `Idle` outside a kernel thread throw.

## Limits

| | |
|---|---|
| threads per block | 1 .. 256 |
| shared memory per block | 0 .. 2048 words; an address outside `0 .. sharedWords-1` throws |
| blocks, phases | at least 1 |
| global index | inside the buffer, else it throws |
| launches | not inside another launch |

## The API

```csharp
namespace Gpu;

public sealed class Device
{
    public const int WarpSize = 32, MaxThreadsPerBlock = 256, MaxSharedWords = 2048;
    public const int SegmentWords = 32, Banks = 32, Processors = 4;
    public const int LaunchCost = 300, PhaseCost = 4, SegmentCost = 8, BankCost = 1, BranchCost = 1, DivergeCost = 16;

    public long Cost { get; }            // every launch so far
    public int Launches { get; }

    public GlobalBuffer Alloc(int length);
    public GlobalBuffer Upload(float[] data);
    public GlobalBuffer Upload(int[] data);
    public float[] DownloadF32(GlobalBuffer buffer);
    public int[] DownloadI32(GlobalBuffer buffer);
    public object Lock();
    public void Unlock(object key);

    public void Launch(int blocks, int threadsPerBlock, int sharedWords, int phases, Action<ThreadCtx> kernel);

    public sealed class ThreadCtx { public int Block, Index, Phase; public void Idle(); }
    public readonly struct F32 { ... }   // Load, Store, LoadShared, StoreShared, Select, operators
    public readonly struct I32 { ... }   // the same, and ToF32()
    public readonly struct Mask { ... }  // &, |, !, Branch
}
```

`using static Gpu.Device;` brings `F32`, `I32`, `Mask`, `ThreadCtx` and the constants into scope.

A small kernel, to show the shape of one. It adds 1 to every word of `data` (`n` floats), one segment a
step, and costs `300 + 4 + 16 * ceil(n / 32)` on one block:

```csharp
dev.Launch(1, 32, 0, 1, t =>
{
    for (int i = t.Index; i < n; i += 32)
    {
        F32 v = F32.Load(t, data, i);       // step 2k:   one group, one segment: 8
        F32.Store(t, data, i, v + 1f);      // step 2k+1: one group, one segment: 8
    }
});
```
