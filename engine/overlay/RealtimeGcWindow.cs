using System.Runtime;

namespace CaValAim.AgentLab;

// A process-local, bounded diagnostic. Never enables itself or nests regions.
public sealed class RealtimeGcWindow
{
    public const long TotalBytes = 256L * 1024 * 1024;
    public const long LargeObjectBytes = 128L * 1024 * 1024;
    public const double MaximumSeconds = 30;
    public bool Active { get; private set; }
    public bool Started { get; private set; }
    public string Failure { get; private set; } = "";
    public string EndReason { get; private set; } = "";
    double began, ended, preparation;
    long allocated, pause, used, paused;
    static double Clock => (double)System.Diagnostics.Stopwatch.GetTimestamp() / System.Diagnostics.Stopwatch.Frequency;
    public bool Start()
    {
        if (Active || GCSettings.LatencyMode == GCLatencyMode.NoGCRegion)
            throw new InvalidOperationException("No nested or unowned GC window");
        double start = Clock;
        Started = false; Failure = EndReason = ""; used = paused = 0;
        try { Active = GC.TryStartNoGCRegion(TotalBytes, LargeObjectBytes, disallowFullBlockingGC: false); }
        catch (Exception e) when (e is ArgumentOutOfRangeException or InvalidOperationException)
        { Failure = e.GetType().Name + ": " + e.Message; return false; }
        preparation = Clock - start;
        if (!Active) { Failure = "reservation_unavailable"; return false; }
        Started = true; began = Clock;
        allocated = GC.GetTotalAllocatedBytes(false); pause = GC.GetTotalPauseDuration().Ticks;
        return true;
    }
    public void Check()
    {
        if (!Active) return;
        if (GCSettings.LatencyMode != GCLatencyMode.NoGCRegion)
        { End("runtime_ended_window"); throw new InvalidOperationException("Bounded GC window was lost"); }
        if (Clock - began >= MaximumSeconds) End("time_bound");
    }
    public void End(string reason)
    {
        if (!Active) return;
        ended = Clock; used = GC.GetTotalAllocatedBytes(false) - allocated;
        paused = GC.GetTotalPauseDuration().Ticks - pause; EndReason = reason;
        try
        {
            if (GCSettings.LatencyMode == GCLatencyMode.NoGCRegion) GC.EndNoGCRegion();
            else Failure = "runtime_ended_window_before_release";
        }
        catch (InvalidOperationException e) { Failure = e.Message; }
        finally { Active = false; }
    }
    public object Snapshot() => new { schema = "bounded-realtime-gc-v1", active = Active,
        started = Started, failure = Failure, end_reason = EndReason,
        reserved_total_bytes = TotalBytes, reserved_loh_bytes = LargeObjectBytes,
        max_seconds = MaximumSeconds, preparation_seconds = preparation,
        protected_seconds = Started ? (Active ? Clock : ended) - began : 0,
        allocated_bytes = Active ? GC.GetTotalAllocatedBytes(false) - allocated : used,
        pause_ticks = Active ? GC.GetTotalPauseDuration().Ticks - pause : paused,
        audit_only = true, train_eligible = false };
}
