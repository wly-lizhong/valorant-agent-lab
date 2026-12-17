namespace CaValAim.AgentLab;

/// <summary>Explicit one-window-ahead 20Hz commands on a continuous 60Hz clock (supports 8D/9D buttons + optional continuous sub-tick look_deg).</summary>
public sealed class RealtimeActionSchedule
{
    public const int Repeat = 3;
    public record Command(int Epoch, string Episode, long Id, int Observation,
        int ObservationTick, int Start, int End, int[] Action, float[]? ContinuousLookDeg = null);
    public record Receipt(string Disposition, long Replaced = 0);
    public record Execution(long Id, int[] Action, bool First, int Start, int End, string Disposition,
        long CancelledActionId = 0, string Cancellation = "", float[]? ContinuousLookDeg = null, int SubTick = 0);
    sealed class Slot(Command command) { public Command Command = command; public bool Started; }
    readonly int[] sizes, noop;
    readonly SortedDictionary<int, Slot> pending = new();
    readonly Dictionary<int, (int Tick, bool Issued)> observations = new();
    Slot? active;
    long lastSubmitted;
    int lastTick = -1, lastObservation = -1;
    bool closed;
    public int Epoch { get; private set; }
    public string Episode { get; private set; } = "";
    public int Late { get; private set; }
    public int DroppedTicks { get; private set; }
    public int Rejected { get; private set; }

    public RealtimeActionSchedule(int[] actionSizes, int[] noOperation)
    {
        sizes = actionSizes.ToArray(); noop = noOperation.ToArray();
        Validate(noop, null);
        if (sizes.Length is not (8 or 9 or 10 or 11) || sizes[3] != 9 || sizes[4] != 9
            || (sizes.Length >= 9 && sizes[8] != 2)
            || (sizes.Length == 10 && sizes[9] != 6)
            || (sizes.Length == 11 && (sizes[9] != 9 || sizes[10] != 5)))
            throw new ArgumentException("Sequence realtime requires 8-head, 9-head, 10-head (match) or 11-head (utility match) nine-look actions");
    }
    void Validate(int[] a, float[]? lookDeg)
    {
        if (a.Length != sizes.Length || a.Where((x, i) => x < 0 || x >= sizes[i]).Any())
            throw new ArgumentException("Invalid categorical action");
        if (lookDeg != null && (lookDeg.Length != 2 || !float.IsFinite(lookDeg[0]) || !float.IsFinite(lookDeg[1])))
            throw new ArgumentException("Invalid continuous look_deg [dyaw_deg, dpitch_deg]");
    }
    public void Reset(int completedTick = 0, bool newEpisode = true)
    {
        if (completedTick < 0)
            throw new ArgumentException("Negative completed tick");
        Epoch++;
        if (newEpisode || Episode == "") Episode = Guid.NewGuid().ToString("N");
        pending.Clear(); observations.Clear(); active = null;
        lastSubmitted = 0; lastObservation = -1; lastTick = completedTick - 1;
        closed = false; Late = DroppedTicks = Rejected = 0;
    }
    public void Release() { pending.Clear(); active = null; closed = true; }
    public Command[] Unfinished(int completedTick) => pending.Values.Select(s => s.Command)
        .Concat(active == null ? Array.Empty<Command>() : new[] { active.Command })
        .Where(c => c.End > completedTick).DistinctBy(c => c.Id).OrderBy(c => c.Id).ToArray();
    public void RegisterObservation(int id, int completedTick)
    {
        if (closed || id <= lastObservation || completedTick < 0 || completedTick % Repeat != 0
            || completedTick > lastTick + 1)
            throw new ArgumentException("Only actual completed observation boundaries may be registered");
        observations.Add(id, (completedTick, false)); lastObservation = id;
        foreach (int old in observations.Keys.Where(k => k < id - 256).ToArray()) observations.Remove(old);
    }
    public void IssueObservation(int id)
    {
        if (!observations.TryGetValue(id, out var item)) throw new ArgumentException("Unknown observation");
        observations[id] = (item.Tick, true);
    }
    public Receipt Submit(Command c, int completedTick, int wallTick)
    {
        if (closed) return new("closed");
        if (c.Epoch != Epoch || c.Episode != Episode) { Rejected++; return new("stale_generation"); }
        if (c.Id <= lastSubmitted) { Rejected++; return new("duplicate_or_out_of_order"); }
        Validate(c.Action, c.ContinuousLookDeg);
        if (!observations.TryGetValue(c.Observation, out var observed) || !observed.Issued
            || c.ObservationTick != observed.Tick)
        { Rejected++; return new("unissued_observation"); }
        if (c.Start != observed.Tick + Repeat || c.End != c.Start + Repeat)
            throw new ArgumentException("A command must name the next complete three-tick window");
        lastSubmitted = c.Id;
        if (Math.Max(completedTick, wallTick) > c.Start)
        { Late++; return new("late_whole_command"); }
        if (c.Start - completedTick > Repeat * 2 || pending.Count >= 8)
            throw new ArgumentException("Bounded future action horizon");
        long replaced = pending.TryGetValue(c.Start, out var previous) ? previous.Command.Id : 0;
        pending[c.Start] = new Slot(c with {
            Action = c.Action.ToArray(),
            ContinuousLookDeg = c.ContinuousLookDeg?.ToArray()
        });
        return new("accepted", replaced);
    }
    public Execution Next(int completedTick, int wallTick)
    {
        if (completedTick != lastTick + 1 || wallTick < 0)
            throw new ArgumentException("Record every physical tick once in order");
        lastTick = completedTick;
        if (active != null && completedTick >= active.Command.End) active = null;
        if (pending.Remove(completedTick, out var next)) active = next;
        foreach (int expired in pending.Keys.Where(t => t < completedTick).ToArray()) pending.Remove(expired);
        if (closed || active == null) return new(0, noop.ToArray(), false, completedTick, completedTick + 1, "noop");
        var c = active.Command;
        if (wallTick > completedTick + 1)
        {
            string reason = active.Started ? "deadline_after_partial_execution" : "deadline_before_execution";
            active = null; DroppedTicks++;
            return new(0, noop.ToArray(), false, c.Start, c.End, "expired_slot", c.Id, reason);
        }
        bool first = !active.Started; active.Started = true;
        int subTick = Math.Clamp(completedTick - c.Start, 0, Repeat - 1);
        return new(c.Id, c.Action.ToArray(), first, c.Start, c.End, "executed", 0, "", c.ContinuousLookDeg, subTick);
    }
}
