namespace CaValAim.AgentLab;

/// <summary>Consume a relative look command at most once over its fixed ticks.
/// Legacy lockstep/native control remains unbounded between explicit commands.
/// Replacing/resetting cancels the old remainder; expired input is never caught up.
/// This class controls no buttons, targets, simulation clock or movement speed.</summary>
public sealed class RelativeLookWindow
{
    public int Remaining { get; private set; }
    public void Reset() => Remaining = 0;
    public void Begin(int ticks, bool bounded)
    {
        if (ticks < 1 || ticks > 30) throw new System.ArgumentOutOfRangeException(nameof(ticks));
        Remaining = bounded ? ticks : -1;
    }
    public bool Consume()
    {
        if (Remaining == 0) return false;
        if (Remaining > 0) Remaining--;
        return true;
    }
}
