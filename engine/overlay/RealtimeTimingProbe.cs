namespace CaValAim.AgentLab;

// Bounded diagnostic storage. No frame, action, physics or scheduling decisions.
public sealed class RealtimeTimingProbe
{
    public readonly record struct Sample(int sequence, int phase, int tick, int thread,
        double wall, long gc_pause_ticks, int gen0, int gen1, int gen2, long allocated_bytes);
    readonly Sample[] rows;
    readonly object gate = new();
    int count, dropped;
    // A measured 60-second episode produced over 56k diagnostic events.
    // Keep a finite buffer and explicit overflow reporting for slower/longer runs.
    public RealtimeTimingProbe(int capacity = 65536)
    {
        if (capacity < 1 || capacity > 65536) throw new ArgumentOutOfRangeException(nameof(capacity));
        rows = new Sample[capacity];
    }
    public void Reset() { lock (gate) { count = dropped = 0; } }
    public void Record(int phase, int tick, double wall)
    {
        lock (gate)
        {
            if (count == rows.Length) { dropped++; return; }
            rows[count] = new Sample(count, phase, tick, Environment.CurrentManagedThreadId,
                wall, GC.GetTotalPauseDuration().Ticks, GC.CollectionCount(0), GC.CollectionCount(1),
                GC.CollectionCount(2), GC.GetTotalAllocatedBytes(false));
            count++;
        }
    }
    public object Snapshot()
    {
        lock (gate)
        {
            var copy = new Sample[count]; Array.Copy(rows, copy, count);
            return new { schema = "realtime-timing-probe-v1", capacity = rows.Length,
                dropped, complete = dropped == 0, samples = copy, audit_only = true,
                train_eligible = false };
        }
    }
    public Sample[] Samples() { lock (gate) { var copy = new Sample[count]; Array.Copy(rows, copy, count); return copy; } }
}
