using System;
using System.Linq;

namespace CaValAim.AgentLab;

// Pure tick executor. No Godot, policy, target positions or automatic aiming.
public sealed class SourceActuator
{
    public record Command(int Epoch, int Decision, int Observation, int Start, int End,
                          bool[] Keys, double Yaw, double Pitch, string Episode);
    public record Applied(int Tick, int Decision, bool[] Keys, double Yaw, double Pitch);
    public int Epoch { get; private set; }
    public string Episode { get; private set; } = "";
    public int Tick { get; private set; }
    public int Accepted { get; private set; } = -1;
    public int Duplicates { get; private set; }
    public int Late { get; private set; }
    public int Stale { get; private set; }
    public int Releases { get; private set; }
    public double TotalYaw { get; private set; }
    public double TotalPitch { get; private set; }
    bool[] held = new bool[7];
    double yawRemaining, pitchRemaining;
    int end;
    bool applied;
    public static int Boundary(int decision) => checked(decision * 60 / 16);
    public static int Window(int tick) => ((tick + 1) * 16 - 1) / 60;
    public void Reset()
    {
        Epoch++; Episode = Guid.NewGuid().ToString("N"); Tick = 0; Accepted = -1; end = 0;
        Duplicates = Late = Stale = Releases = 0;
        TotalYaw = TotalPitch = 0;
        Release();
    }
    public void Release()
    {
        if (held.Any(x => x)) Releases++;
        held = new bool[7]; yawRemaining = pitchRemaining = 0;
    }
    public void ResetAt(int tick)
    {
        if (tick < 0) throw new ArgumentException("Invalid preserved clock");
        // Control handoff changes the command generation, not the game episode.
        string episode=Episode; Reset(); Episode=episode; Tick = tick;
    }
    public string Submit(Command c, int issuedObservation, int? wallTick = null)
    {
        if (c.Epoch != Epoch || c.Episode != Episode) { Stale++; return "stale_epoch"; }
        if (c.Decision < 0 || c.Start != Boundary(c.Decision) || c.End != Boundary(c.Decision + 1)
            || c.Observation != c.Decision || c.Observation > issuedObservation || c.Keys.Length != 7
            || !double.IsFinite(c.Yaw) || !double.IsFinite(c.Pitch)
            || Math.Abs(c.Yaw) > 300 * .00096 * 180 / Math.PI + 1e-8
            || Math.Abs(c.Pitch) > 200 * .00096 * 180 / Math.PI + 1e-8)
            throw new ArgumentException("Invalid source command/observation");
        if (c.Decision <= Accepted) { Duplicates++; return "duplicate"; }
        if (Math.Max(Tick, wallTick ?? Tick) >= c.End) { Late++; return "late"; }
        if (Tick < c.Start) throw new ArgumentException("Future command");
        Accepted = c.Decision; end = c.End; held = c.Keys.ToArray();
        applied = false;
        yawRemaining = c.Yaw; pitchRemaining = c.Pitch;
        return "accepted";
    }
    public Applied Next(int? wallTick = null)
    {
        int clock = Math.Max(Tick, wallTick ?? Tick);
        if (clock >= end)
        {
            yawRemaining = pitchRemaining = 0;
            if (!applied) Release();
        }
        if (Accepted >= 0 && clock >= Boundary(Accepted + 2)) Release();
        int window = Window(Tick);
        if (Tick == Boundary(window) && window > 0 && Accepted < window - 1) Release();
        // A delayed main thread can have several simulation ticks to catch up.
        // Distribute over the actual remaining wall-clock slots, not slots which
        // have already elapsed and will be discarded at the real deadline.
        int remaining = end - clock;
        double yaw = remaining > 0 ? yawRemaining / remaining : 0;
        double pitch = remaining > 0 ? pitchRemaining / remaining : 0;
        yawRemaining -= yaw; pitchRemaining -= pitch;
        TotalYaw += yaw; TotalPitch += pitch;
        applied = true;
        return new Applied(Tick++, Accepted, held.ToArray(), yaw, pitch);
    }
}
