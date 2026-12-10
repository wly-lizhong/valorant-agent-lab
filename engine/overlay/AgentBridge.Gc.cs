namespace CaValAim.AgentLab;

public partial class AgentBridge
{
    readonly bool rtGcEnabled = System.Environment.GetEnvironmentVariable("VALORANT_LAB_REALTIME_GC_WINDOW") == "1";
    RealtimeGcWindow? rtGc;
    void RtGcBegin()
    {
        if (!rtGcEnabled) return;
        if (running || ticks != 0) throw new InvalidOperationException("GC preparation must precede the physical episode clock");
        rtGc ??= new RealtimeGcWindow();
        if (!rtGc.Start()) throw new InvalidOperationException("GC diagnostic unavailable: " + rtGc.Failure);
    }
    bool RtGcCheck()
    {
        try { rtGc?.Check(); return true; }
        catch (InvalidOperationException e)
        {
            rtError = e.Message; RealtimeRelease(); running = false; resetRequired = true; RtWake(); return false;
        }
    }
}
