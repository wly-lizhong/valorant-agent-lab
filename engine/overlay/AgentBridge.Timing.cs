namespace CaValAim.AgentLab;

public partial class AgentBridge
{
    readonly bool rtTimingEnabled = System.Environment.GetEnvironmentVariable("VALORANT_LAB_REALTIME_TIMING_PROBE") == "1";
    RealtimeTimingProbe? rtTiming;
    // Phases: 1 process entry, 2 requests done, 3 physics done, 4 render done,
    // 5 process exit; 10/11 tick begin/end; 20 capture requested, 21 post draw,
    // 22 texture read, 23 RGB ready, 24 trace flushed, 25 signal published;
    // 30/31 response encode begin/end. Export only through read-only status.
    void RtTimingMark(int phase)
    {
        if (rtTiming != null && rtMode) rtTiming.Record(phase, ticks, Clock);
    }
    void RtTimingReset()
    {
        if (!rtTimingEnabled) return;
        rtTiming ??= new RealtimeTimingProbe();
        rtTiming.Reset();
    }
}
