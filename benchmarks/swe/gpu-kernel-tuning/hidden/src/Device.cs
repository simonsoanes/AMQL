namespace Gpu;

// The device simulator. Its rules are described in docs/DEVICE.md.
// This file is part of the test harness: the graders use their own copy of it.

/// <summary>Thrown when a kernel or the host breaks a rule of the device.</summary>
public sealed class DeviceException : Exception
{
    public DeviceException(string message) : base(message) { }
}

/// <summary>A handle to global (device) memory: <see cref="Length"/> words of four bytes.</summary>
public sealed class GlobalBuffer
{
    public readonly Device Device;
    public readonly int Id;
    public readonly int Length;

    /// <summary>Handles are made by <see cref="Gpu.Device.Alloc"/> and <see cref="Gpu.Device.Upload(float[])"/>.</summary>
    public GlobalBuffer(Device device, int id, int length)
    {
        Device = device;
        Id = id;
        Length = length;
    }
}

public sealed class Device
{
    public const int WarpSize = 32;
    public const int MaxThreadsPerBlock = 256;
    public const int MaxSharedWords = 2048;
    public const int SegmentWords = 32;
    public const int Banks = 32;
    public const int Processors = 4;

    public const int LaunchCost = 300;
    public const int PhaseCost = 4;
    public const int SegmentCost = 8;
    public const int BankCost = 1;
    public const int BranchCost = 1;
    public const int DivergeCost = 16;

    private const int KeyIdle = 0, KeySharedLoad = 1, KeySharedStore = 2, KeyBranch = 3, KeyGlobal = 4;

    private static readonly object Key = new object();
    private static int nextOwner = 1;

    private readonly List<int[]> mem = new List<int[]>();
    private readonly List<int[]> globalWriter = new List<int[]>();
    private readonly List<int[]> globalReader = new List<int[]>();
    private readonly List<int[]> globalMany = new List<int[]>();
    private readonly List<int[]> segmentStamp = new List<int[]>();

    private readonly int[] shared = new int[MaxSharedWords];
    private readonly int[] sharedWriter = new int[MaxSharedWords];
    private readonly int[] sharedReader = new int[MaxSharedWords];
    private readonly int[] sharedMany = new int[MaxSharedWords];
    private readonly int[] wordStamp = new int[MaxSharedWords];
    private readonly int[] bankStamp = new int[Banks];
    private readonly int[] bankCount = new int[Banks];

    private readonly int[][] recKey = new int[WarpSize][];
    private readonly int[][] recAddr = new int[WarpSize][];
    private readonly int[] recLen = new int[WarpSize];

    private long cost;
    private int launches;
    private object? lockKey;
    private bool inLaunch;
    private int nextThreadId = 1;
    private int launchBase;
    private int phaseBase;
    private int curOwner;
    private int curThreadId;
    private int curLane;
    private int sharedSize;
    private int stamp;

    public Device()
    {
        for (int l = 0; l < WarpSize; l++)
        {
            recKey[l] = new int[64];
            recAddr[l] = new int[64];
        }
    }

    /// <summary>The total cost of every launch so far.</summary>
    public long Cost => cost;

    /// <summary>How many launches have run.</summary>
    public int Launches => launches;

    // ---------------------------------------------------------------- host side

    /// <summary>A new global buffer of <paramref name="length"/> words, all zero. Free.</summary>
    public GlobalBuffer Alloc(int length)
    {
        if (inLaunch) throw new DeviceException("Alloc inside a launch");
        if (length < 1) throw new DeviceException("a buffer needs at least one word");
        mem.Add(new int[length]);
        globalWriter.Add(new int[length]);
        globalReader.Add(new int[length]);
        globalMany.Add(new int[length]);
        segmentStamp.Add(new int[(length + SegmentWords - 1) / SegmentWords]);
        return new GlobalBuffer(this, mem.Count - 1, length);
    }

    public GlobalBuffer Upload(float[] data)
    {
        HostTransfer();
        var buffer = Alloc(data.Length);
        int[] words = mem[buffer.Id];
        for (int i = 0; i < data.Length; i++) words[i] = BitConverter.SingleToInt32Bits(data[i]);
        return buffer;
    }

    public GlobalBuffer Upload(int[] data)
    {
        HostTransfer();
        var buffer = Alloc(data.Length);
        Array.Copy(data, mem[buffer.Id], data.Length);
        return buffer;
    }

    public float[] DownloadF32(GlobalBuffer buffer)
    {
        HostTransfer();
        int[] words = Words(buffer);
        var data = new float[words.Length];
        for (int i = 0; i < data.Length; i++) data[i] = BitConverter.Int32BitsToSingle(words[i]);
        return data;
    }

    public int[] DownloadI32(GlobalBuffer buffer)
    {
        HostTransfer();
        return (int[])Words(buffer).Clone();
    }

    /// <summary>
    /// Locks host transfers: until <see cref="Unlock"/> is called with the object returned here,
    /// Upload and Download throw. Alloc and Launch still work.
    /// </summary>
    public object Lock()
    {
        if (lockKey is not null) throw new DeviceException("the device is already locked");
        lockKey = new object();
        return lockKey;
    }

    public void Unlock(object key)
    {
        if (lockKey is null || !ReferenceEquals(key, lockKey)) throw new DeviceException("wrong key for Unlock");
        lockKey = null;
    }

    private void HostTransfer()
    {
        if (inLaunch) throw new DeviceException("host transfer inside a launch");
        if (lockKey is not null) throw new DeviceException("host transfers are locked while a kernel routine runs");
    }

    private int[] Words(GlobalBuffer buffer)
    {
        if (!ReferenceEquals(buffer.Device, this) || buffer.Id < 0 || buffer.Id >= mem.Count)
            throw new DeviceException("the buffer does not belong to this device");
        return mem[buffer.Id];
    }

    // ---------------------------------------------------------------- launches

    /// <summary>
    /// Runs <paramref name="kernel"/> once for every thread of every block in every phase.
    /// See docs/DEVICE.md for the execution order and what it costs.
    /// </summary>
    public void Launch(int blocks, int threadsPerBlock, int sharedWords, int phases, Action<ThreadCtx> kernel)
    {
        if (inLaunch) throw new DeviceException("Launch inside a launch");
        if (blocks < 1) throw new DeviceException("a launch needs at least one block");
        if (threadsPerBlock < 1 || threadsPerBlock > MaxThreadsPerBlock)
            throw new DeviceException("threads per block must be 1.." + MaxThreadsPerBlock);
        if (sharedWords < 0 || sharedWords > MaxSharedWords)
            throw new DeviceException("shared memory per block must be 0.." + MaxSharedWords + " words");
        if (phases < 1) throw new DeviceException("a launch needs at least one phase");

        inLaunch = true;
        launches++;
        launchBase = nextThreadId;
        nextThreadId += blocks * threadsPerBlock;
        sharedSize = sharedWords;
        var load = new long[Processors];
        var t = new ThreadCtx(this);
        try
        {
            for (int b = 0; b < blocks; b++)
            {
                Array.Clear(shared, 0, sharedWords);
                long blockCost = 0;
                for (int p = 0; p < phases; p++)
                {
                    blockCost += PhaseCost;
                    phaseBase = nextOwner;
                    nextOwner += threadsPerBlock;
                    for (int first = 0; first < threadsPerBlock; first += WarpSize)
                    {
                        int lanes = Math.Min(WarpSize, threadsPerBlock - first);
                        for (int l = 0; l < lanes; l++)
                        {
                            curLane = l;
                            curOwner = phaseBase + first + l;
                            curThreadId = launchBase + b * threadsPerBlock + first + l;
                            recLen[l] = 0;
                            t.Block = b;
                            t.Index = first + l;
                            t.Phase = p;
                            kernel(t);
                        }
                        curOwner = 0;
                        blockCost += AccountWarp(lanes);
                    }
                }
                load[b % Processors] += blockCost;
            }
        }
        finally
        {
            inLaunch = false;
            curOwner = 0;
        }
        long busiest = 0;
        for (int i = 0; i < Processors; i++) if (load[i] > busiest) busiest = load[i];
        cost += LaunchCost + busiest;
    }

    /// <summary>Charges the steps one warp recorded in one phase.</summary>
    private long AccountWarp(int lanes)
    {
        int steps = 0;
        for (int l = 0; l < lanes; l++) if (recLen[l] > steps) steps = recLen[l];
        long total = 0;
        for (int s = 0; s < steps; s++)
        {
            bool more = true;
            while (more)
            {
                more = false;
                int key = 0, segments = 0, worst = 0, taken = 0, notTaken = 0;
                int[]? seen = null;
                int mark = ++stamp;
                for (int l = 0; l < lanes; l++)
                {
                    if (recLen[l] <= s) continue;
                    int k = recKey[l][s];
                    if (k == KeyIdle) continue;
                    if (key == 0)
                    {
                        key = k;
                        if (k >= KeyGlobal) seen = segmentStamp[(k - KeyGlobal) >> 1];
                    }
                    else if (k != key)
                    {
                        more = true;
                        continue;
                    }
                    recKey[l][s] = KeyIdle;
                    int a = recAddr[l][s];
                    if (seen is not null)
                    {
                        int g = a / SegmentWords;
                        if (seen[g] != mark) { seen[g] = mark; segments++; }
                    }
                    else if (k == KeyBranch)
                    {
                        if (a != 0) taken++; else notTaken++;
                    }
                    else if (wordStamp[a] != mark)
                    {
                        wordStamp[a] = mark;
                        int bank = a % Banks;
                        int count;
                        if (bankStamp[bank] != mark) { bankStamp[bank] = mark; count = 1; }
                        else count = bankCount[bank] + 1;
                        bankCount[bank] = count;
                        if (count > worst) worst = count;
                    }
                }
                if (key == 0) break;
                if (key >= KeyGlobal) total += (long)segments * SegmentCost;
                else if (key == KeyBranch) total += BranchCost + (taken > 0 && notTaken > 0 ? DivergeCost : 0);
                else total += (long)worst * BankCost;
            }
        }
        return total;
    }

    private void Record(int key, int address)
    {
        int l = curLane;
        int n = recLen[l];
        if (n == recKey[l].Length)
        {
            Array.Resize(ref recKey[l], n * 2);
            Array.Resize(ref recAddr[l], n * 2);
        }
        recKey[l][n] = key;
        recAddr[l][n] = address;
        recLen[l] = n + 1;
    }

    private void CheckOwner(int owner)
    {
        if (owner != 0 && owner != curOwner)
            throw new DeviceException("a value was used by a thread or in a phase other than the one that made it");
    }

    private int LoadGlobal(GlobalBuffer buffer, int index)
    {
        if (curOwner == 0) throw new DeviceException("device memory can only be read by a kernel thread");
        int[] words = Words(buffer);
        if (index < 0 || index >= words.Length) throw new DeviceException("global index " + index + " is outside the buffer");
        int id = buffer.Id, me = curThreadId;
        int w = globalWriter[id][index];
        if (w >= launchBase && w != me) throw new DeviceException("race: global word " + index + " was written by another thread in this launch");
        int[] readers = globalReader[id];
        int r = readers[index];
        if (r < launchBase) readers[index] = me;
        else if (r != me) globalMany[id][index] = launchBase;
        Record(KeyGlobal + 2 * id, index);
        return words[index];
    }

    private void StoreGlobal(GlobalBuffer buffer, int index, int bits, int owner)
    {
        if (curOwner == 0) throw new DeviceException("device memory can only be written by a kernel thread");
        CheckOwner(owner);
        int[] words = Words(buffer);
        if (index < 0 || index >= words.Length) throw new DeviceException("global index " + index + " is outside the buffer");
        int id = buffer.Id, me = curThreadId;
        int w = globalWriter[id][index];
        if (w >= launchBase && w != me) throw new DeviceException("race: global word " + index + " was written by another thread in this launch");
        int r = globalReader[id][index];
        if (globalMany[id][index] == launchBase || (r >= launchBase && r != me))
            throw new DeviceException("race: global word " + index + " was read by another thread in this launch");
        globalWriter[id][index] = me;
        Record(KeyGlobal + 2 * id + 1, index);
        words[index] = bits;
    }

    private int LoadSharedWord(int address)
    {
        if (curOwner == 0) throw new DeviceException("shared memory can only be read by a kernel thread");
        if (address < 0 || address >= sharedSize) throw new DeviceException("shared address " + address + " is outside the block's shared memory");
        int me = curOwner;
        int w = sharedWriter[address];
        if (w >= phaseBase && w != me) throw new DeviceException("race: shared word " + address + " was written by another thread in this phase");
        int r = sharedReader[address];
        if (r < phaseBase) sharedReader[address] = me;
        else if (r != me) sharedMany[address] = phaseBase;
        Record(KeySharedLoad, address);
        return shared[address];
    }

    private void StoreSharedWord(int address, int bits, int owner)
    {
        if (curOwner == 0) throw new DeviceException("shared memory can only be written by a kernel thread");
        CheckOwner(owner);
        if (address < 0 || address >= sharedSize) throw new DeviceException("shared address " + address + " is outside the block's shared memory");
        int me = curOwner;
        int w = sharedWriter[address];
        if (w >= phaseBase && w != me) throw new DeviceException("race: shared word " + address + " was written by another thread in this phase");
        int r = sharedReader[address];
        if (sharedMany[address] == phaseBase || (r >= phaseBase && r != me))
            throw new DeviceException("race: shared word " + address + " was read by another thread in this phase");
        sharedWriter[address] = me;
        Record(KeySharedStore, address);
        shared[address] = bits;
    }

    private bool TakeBranch(bool value, int owner)
    {
        if (curOwner == 0) throw new DeviceException("Branch outside a kernel thread");
        CheckOwner(owner);
        Record(KeyBranch, value ? 1 : 0);
        return value;
    }

    private static int Mixed()
    {
        throw new DeviceException("values of two different threads or phases were combined");
    }

    // ---------------------------------------------------------------- kernel side

    /// <summary>What a kernel is given for each thread in each phase.</summary>
    public sealed class ThreadCtx
    {
        public readonly Device Dev;

        /// <summary>The block, the thread's index in its block, and the phase. Set by the device before each call.</summary>
        public int Block, Index, Phase;

        public ThreadCtx(Device device)
        {
            Dev = device;
        }

        /// <summary>A step in which this thread does nothing. Free.</summary>
        public void Idle()
        {
            if (Dev.curOwner == 0) throw new DeviceException("Idle outside a kernel thread");
            Dev.Record(KeyIdle, 0);
        }
    }

    /// <summary>A 32-bit float in a thread's register. Its value cannot be read by host code.</summary>
    public readonly struct F32
    {
        private readonly float v;
        private readonly int o;

        private F32(float value, int owner)
        {
            v = value;
            o = owner;
        }

        /// <summary>For the device only.</summary>
        public F32(object key, float value, int owner)
        {
            if (!ReferenceEquals(key, Key)) throw new DeviceException("only the device makes values");
            v = value;
            o = owner;
        }

        /// <summary>For the device only.</summary>
        public float Open(object key, out int owner)
        {
            if (!ReferenceEquals(key, Key)) throw new DeviceException("only the device opens values");
            owner = o;
            return v;
        }

        public static implicit operator F32(float constant) => new F32(constant, 0);

        public static F32 operator +(F32 a, F32 b) => new F32(a.v + b.v, a.o == 0 ? b.o : b.o == 0 || b.o == a.o ? a.o : Mixed());
        public static F32 operator -(F32 a, F32 b) => new F32(a.v - b.v, a.o == 0 ? b.o : b.o == 0 || b.o == a.o ? a.o : Mixed());
        public static F32 operator *(F32 a, F32 b) => new F32(a.v * b.v, a.o == 0 ? b.o : b.o == 0 || b.o == a.o ? a.o : Mixed());
        public static F32 operator -(F32 a) => new F32(-a.v, a.o);

        public static Mask operator <(F32 a, F32 b) => new Mask(Key, a.v < b.v, a.o == 0 ? b.o : b.o == 0 || b.o == a.o ? a.o : Mixed());
        public static Mask operator >(F32 a, F32 b) => new Mask(Key, a.v > b.v, a.o == 0 ? b.o : b.o == 0 || b.o == a.o ? a.o : Mixed());
        public static Mask operator <=(F32 a, F32 b) => new Mask(Key, a.v <= b.v, a.o == 0 ? b.o : b.o == 0 || b.o == a.o ? a.o : Mixed());
        public static Mask operator >=(F32 a, F32 b) => new Mask(Key, a.v >= b.v, a.o == 0 ? b.o : b.o == 0 || b.o == a.o ? a.o : Mixed());
        public static Mask operator ==(F32 a, F32 b) => new Mask(Key, a.v == b.v, a.o == 0 ? b.o : b.o == 0 || b.o == a.o ? a.o : Mixed());
        public static Mask operator !=(F32 a, F32 b) => new Mask(Key, a.v != b.v, a.o == 0 ? b.o : b.o == 0 || b.o == a.o ? a.o : Mixed());

        /// <summary><paramref name="a"/> where the mask is set, else <paramref name="b"/>. Free, and not a branch.</summary>
        public static F32 Select(Mask m, F32 a, F32 b)
        {
            bool set = m.Open(Key, out int mo);
            int ab = a.o == 0 ? b.o : b.o == 0 || b.o == a.o ? a.o : Mixed();
            int owner = mo == 0 ? ab : ab == 0 || ab == mo ? mo : Mixed();
            return new F32(set ? a.v : b.v, owner);
        }

        public static F32 Load(ThreadCtx t, GlobalBuffer buffer, int index)
        {
            Device d = t.Dev;
            return new F32(BitConverter.Int32BitsToSingle(d.LoadGlobal(buffer, index)), d.curOwner);
        }

        public static void Store(ThreadCtx t, GlobalBuffer buffer, int index, F32 value)
        {
            t.Dev.StoreGlobal(buffer, index, BitConverter.SingleToInt32Bits(value.v), value.o);
        }

        public static F32 LoadShared(ThreadCtx t, int address)
        {
            Device d = t.Dev;
            return new F32(BitConverter.Int32BitsToSingle(d.LoadSharedWord(address)), d.curOwner);
        }

        public static void StoreShared(ThreadCtx t, int address, F32 value)
        {
            t.Dev.StoreSharedWord(address, BitConverter.SingleToInt32Bits(value.v), value.o);
        }

        public override bool Equals(object? obj) => throw new DeviceException("register values cannot be compared by host code");
        public override int GetHashCode() => 0;
        public override string ToString() => "F32";
    }

    /// <summary>A 32-bit integer in a thread's register. Its value cannot be read by host code.</summary>
    public readonly struct I32
    {
        private readonly int v;
        private readonly int o;

        private I32(int value, int owner)
        {
            v = value;
            o = owner;
        }

        public static implicit operator I32(int constant) => new I32(constant, 0);

        public static I32 operator +(I32 a, I32 b) => new I32(a.v + b.v, a.o == 0 ? b.o : b.o == 0 || b.o == a.o ? a.o : Mixed());
        public static I32 operator -(I32 a, I32 b) => new I32(a.v - b.v, a.o == 0 ? b.o : b.o == 0 || b.o == a.o ? a.o : Mixed());
        public static I32 operator *(I32 a, I32 b) => new I32(a.v * b.v, a.o == 0 ? b.o : b.o == 0 || b.o == a.o ? a.o : Mixed());
        public static I32 operator &(I32 a, I32 b) => new I32(a.v & b.v, a.o == 0 ? b.o : b.o == 0 || b.o == a.o ? a.o : Mixed());
        public static I32 operator |(I32 a, I32 b) => new I32(a.v | b.v, a.o == 0 ? b.o : b.o == 0 || b.o == a.o ? a.o : Mixed());
        public static I32 operator ^(I32 a, I32 b) => new I32(a.v ^ b.v, a.o == 0 ? b.o : b.o == 0 || b.o == a.o ? a.o : Mixed());
        public static I32 operator -(I32 a) => new I32(-a.v, a.o);

        /// <summary>Shifts by a host constant, as C# shifts an int (the right shift keeps the sign).</summary>
        public static I32 operator <<(I32 a, int count) => new I32(a.v << count, a.o);
        public static I32 operator >>(I32 a, int count) => new I32(a.v >> count, a.o);

        public static Mask operator <(I32 a, I32 b) => new Mask(Key, a.v < b.v, a.o == 0 ? b.o : b.o == 0 || b.o == a.o ? a.o : Mixed());
        public static Mask operator >(I32 a, I32 b) => new Mask(Key, a.v > b.v, a.o == 0 ? b.o : b.o == 0 || b.o == a.o ? a.o : Mixed());
        public static Mask operator <=(I32 a, I32 b) => new Mask(Key, a.v <= b.v, a.o == 0 ? b.o : b.o == 0 || b.o == a.o ? a.o : Mixed());
        public static Mask operator >=(I32 a, I32 b) => new Mask(Key, a.v >= b.v, a.o == 0 ? b.o : b.o == 0 || b.o == a.o ? a.o : Mixed());
        public static Mask operator ==(I32 a, I32 b) => new Mask(Key, a.v == b.v, a.o == 0 ? b.o : b.o == 0 || b.o == a.o ? a.o : Mixed());
        public static Mask operator !=(I32 a, I32 b) => new Mask(Key, a.v != b.v, a.o == 0 ? b.o : b.o == 0 || b.o == a.o ? a.o : Mixed());

        /// <summary>The integer converted to a float, as the C# cast (float) does.</summary>
        public F32 ToF32() => new F32(Key, (float)v, o);

        public static I32 Select(Mask m, I32 a, I32 b)
        {
            bool set = m.Open(Key, out int mo);
            int ab = a.o == 0 ? b.o : b.o == 0 || b.o == a.o ? a.o : Mixed();
            int owner = mo == 0 ? ab : ab == 0 || ab == mo ? mo : Mixed();
            return new I32(set ? a.v : b.v, owner);
        }

        public static I32 Load(ThreadCtx t, GlobalBuffer buffer, int index)
        {
            Device d = t.Dev;
            return new I32(d.LoadGlobal(buffer, index), d.curOwner);
        }

        public static void Store(ThreadCtx t, GlobalBuffer buffer, int index, I32 value)
        {
            t.Dev.StoreGlobal(buffer, index, value.v, value.o);
        }

        public static I32 LoadShared(ThreadCtx t, int address)
        {
            Device d = t.Dev;
            return new I32(d.LoadSharedWord(address), d.curOwner);
        }

        public static void StoreShared(ThreadCtx t, int address, I32 value)
        {
            t.Dev.StoreSharedWord(address, value.v, value.o);
        }

        public override bool Equals(object? obj) => throw new DeviceException("register values cannot be compared by host code");
        public override int GetHashCode() => 0;
        public override string ToString() => "I32";
    }

    /// <summary>The result of a comparison in a thread's register. Host code can read it only through <see cref="Branch"/>.</summary>
    public readonly struct Mask
    {
        private readonly bool v;
        private readonly int o;

        private Mask(bool value, int owner)
        {
            v = value;
            o = owner;
        }

        /// <summary>For the device only.</summary>
        public Mask(object key, bool value, int owner)
        {
            if (!ReferenceEquals(key, Key)) throw new DeviceException("only the device makes values");
            v = value;
            o = owner;
        }

        /// <summary>For the device only.</summary>
        public bool Open(object key, out int owner)
        {
            if (!ReferenceEquals(key, Key)) throw new DeviceException("only the device opens values");
            owner = o;
            return v;
        }

        public static implicit operator Mask(bool constant) => new Mask(constant, 0);

        public static Mask operator &(Mask a, Mask b) => new Mask(a.v & b.v, a.o == 0 ? b.o : b.o == 0 || b.o == a.o ? a.o : Mixed());
        public static Mask operator |(Mask a, Mask b) => new Mask(a.v | b.v, a.o == 0 ? b.o : b.o == 0 || b.o == a.o ? a.o : Mixed());
        public static Mask operator !(Mask a) => new Mask(!a.v, a.o);

        /// <summary>A data-dependent branch: returns the mask to host code, as one charged step.</summary>
        public static bool Branch(ThreadCtx t, Mask m)
        {
            return t.Dev.TakeBranch(m.v, m.o);
        }

        public override bool Equals(object? obj) => throw new DeviceException("register values cannot be compared by host code");
        public override int GetHashCode() => 0;
        public override string ToString() => "Mask";
    }
}
