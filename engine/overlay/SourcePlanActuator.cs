namespace CaValAim.AgentLab;

// An observation i forecasts i+1. No retrospective writes or deadline squeezing.
public sealed class SourcePlanActuator
{
    public record Command(int Epoch,int Decision,int Observation,int Start,int End,
        bool[] Valid,bool[][] Keys,double Yaw,double Pitch,string Episode);
    readonly Dictionary<int,Command> plans=new();
    public int Tick {get;private set;}
    public int Epoch {get;private set;}
    public string Episode {get;private set;}="";
    public int Accepted {get;private set;}=-1;
    public int Late {get;private set;}
    public int Duplicates {get;private set;}
    public int Stale {get;private set;}
    public int DroppedSlots {get;private set;}
    public void Reset(int epoch,string episode,int tick=0)
    { Epoch=epoch;Episode=episode;Tick=tick;Accepted=-1;Late=Duplicates=Stale=DroppedSlots=0;Release(); }
    public void Release()=>plans.Clear();
    public string Submit(Command c,int issued,int? wallTick=null)
    {
        if(c.Epoch!=Epoch || c.Episode!=Episode){Stale++;return "stale_epoch";}
        if(c.Decision<0 || c.Observation!=c.Decision || c.Observation>issued
            || c.Start!=SourceActuator.Boundary(c.Decision+1) || c.End!=SourceActuator.Boundary(c.Decision+2)
            || c.Valid.Length!=4 || c.Keys.Length!=4 || c.Keys.Any(k=>k.Length!=7)
            || !double.IsFinite(c.Yaw) || !double.IsFinite(c.Pitch)
            || Math.Abs(c.Yaw)>300*.00096*180/Math.PI+1e-8 || Math.Abs(c.Pitch)>200*.00096*180/Math.PI+1e-8)
            throw new ArgumentException("Invalid source-plan-v2 forecast");
        int n=c.End-c.Start;
        if(c.Valid.Where((v,i)=>v!=(i<n)).Any() || c.Keys.Skip(n).Any(k=>k.Any(v=>v)))
            throw new ArgumentException("Invalid physical slot mask");
        if(c.Decision<=Accepted){Duplicates++;return "duplicate";}
        if(Math.Max(Tick,wallTick??Tick)>=c.Start){Late++;return "late";}
        if(Tick<SourceActuator.Boundary(c.Decision))throw new ArgumentException("Observation from future");
        // Capture occurs after the final tick of a window. Its old queue entry
        // may therefore still exist until the next Next(); reclaim it before
        // accepting the following forecast, not one physics callback later.
        foreach(int id in plans.Where(x=>x.Value.End<=Tick).Select(x=>x.Key).ToArray())plans.Remove(id);
        if(plans.Count>=2)throw new InvalidOperationException("Bounded plan queue full");
        // Own immutable copies; a caller cannot alter an accepted plan.
        plans[c.Decision]=c with {Keys=c.Keys.Select(k=>k.ToArray()).ToArray(),Valid=c.Valid.ToArray()};
        Accepted=c.Decision;return "accepted";
    }
    public SourceActuator.Applied Next(int? wallTick=null)
    {
        int t=Tick++;
        foreach(int id in plans.Where(x=>x.Value.End<=t).Select(x=>x.Key).ToArray())plans.Remove(id);
        var c=plans.Values.FirstOrDefault(x=>x.Start<=t && t<x.End);
        if(c==null)return new(t,-1,new bool[7],0,0);
        // Physics catch-up must not consume several old controls on the last slot.
        // AgentTick integrates [t,t+1]; the normal callback is at its end boundary.
        // Anything older than that one integration interval is expired.
        if((wallTick??t)>t+1){DroppedSlots++;return new(t,c.Decision,new bool[7],0,0);}
        int n=c.End-c.Start;
        return new(t,c.Decision,c.Keys[t-c.Start].ToArray(),c.Yaw/n,c.Pitch/n);
    }
}
