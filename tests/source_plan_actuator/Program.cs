using CaValAim.AgentLab;
static void Check(bool ok,string why){if(!ok)throw new Exception(why);}
var a=new SourcePlanActuator();a.Reset(1,"test");
SourcePlanActuator.Command Make(int d,double yaw=.15){int n=SourceActuator.Boundary(d+2)-SourceActuator.Boundary(d+1);
 return new(1,d,d,SourceActuator.Boundary(d+1),SourceActuator.Boundary(d+2),Enumerable.Range(0,4).Select(i=>i<n).ToArray(),
 Enumerable.Range(0,4).Select(i=>new[]{false,false,false,false,false,false,i<n-1}).ToArray(),yaw,-.03,"test");}
var c=Make(0);Check(a.Submit(c,0)=="accepted","initial forecast");Check(a.Submit(c,0)=="duplicate","duplicate");
for(int i=0;i<3;i++)Check(a.Next(i+1).Yaw==0,"prediction fired before future window");
double yaw=0;for(int i=0;i<4;i++){var x=a.Next(i+4);yaw+=x.Yaw;Check(x.Keys[6]==(i<3),"release slot extended");}
Check(Math.Abs(yaw-.15)<1e-12,"total angle consumed once");Check(a.Next(8).Yaw==0,"mouse tail");
Check(!a.Next(9).Keys.Any(x=>x),"missing plan held input");
a.Reset(1,"test");Check(a.Submit(c,0,3)=="late","deadline allows partial plan");
Check(a.Submit(c with {Epoch=2},0)=="stale_epoch","epoch isolation");
Check(a.Submit(c,0)=="accepted","recovered reset");
for(int i=0;i<3;i++)a.Next();
Check(a.Next(6).Yaw==0,"expired subslot replayed");Check(a.Next(6).Yaw==0,"second expired subslot replayed");
Check(Math.Abs(a.Next(6).Yaw-.15/4)<1e-12,"late angle squeezed into remaining slot");
a.Release();Check(a.Next().Yaw==0,"cancel pending plan");
a.Reset(2,"new",30);Check(a.Submit(c,0)=="stale_epoch","handoff accepts old plan");
a.Reset(1,"test",SourceActuator.Boundary(3));var bad=Make(3);bad.Keys[3][6]=true;
try{a.Submit(bad,3);throw new Exception("padding accepted");}catch(ArgumentException){}
a.Reset(1,"test");double total=0;
for(int d=0;d<256;d++)
{
    Check(a.Tick==SourceActuator.Boundary(d),"observation clock");
    Check(a.Submit(Make(d),d)=="accepted","continuous forecast queue overflow");
    while(a.Tick<SourceActuator.Boundary(d+1))total+=a.Next(a.Tick+1).Yaw;
}
while(a.Tick<SourceActuator.Boundary(257))total+=a.Next(a.Tick+1).Yaw;
Check(Math.Abs(total-256*.15)<1e-10,"continuous plans lost or repeated angles");
var legacy=new SourceActuator();legacy.Reset();string episode=legacy.Episode;int epoch=legacy.Epoch;
legacy.ResetAt(7);Check(legacy.Tick==7 && legacy.Episode==episode && legacy.Epoch==epoch+1,"handoff world identity");
Console.WriteLine("Plan actuator passed: causal schedule, zero bootstrap, exact release, padding, deadlines, no catch-up, dedup, cancellation and epochs");
