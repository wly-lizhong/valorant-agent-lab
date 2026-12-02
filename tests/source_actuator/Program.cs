using CaValAim.AgentLab;
static void Check(bool ok,string why) { if(!ok)throw new Exception(why); }
var a=new SourceActuator();a.Reset();double expected=0;
for(int k=0;k<16;k++) {
    var c=new SourceActuator.Command(a.Epoch,k,k,SourceActuator.Boundary(k),SourceActuator.Boundary(k+1),new[]{true,false,false,false,false,false,false},.11,-.11,a.Episode);
    Check(a.Submit(c,k)=="accepted","accept");Check(a.Submit(c,k)=="duplicate","dedup");
    while(a.Tick<c.End)a.Next();expected+=.11;
}
Check(a.Tick==60,"16 decisions != 60 ticks");Check(Math.Abs(a.TotalYaw-expected)<1e-10,"mouse conservation");
var held=a.Next();Check(held.Keys[0] && held.Yaw==0,"hold keys not mouse");
while(a.Tick<SourceActuator.Boundary(17))a.Next();
Check(!a.Next().Keys.Any(x=>x),"missed deadline release");
var late=new SourceActuator.Command(a.Epoch,16,16,60,63,new bool[7],.11,0,a.Episode);
Check(a.Submit(late,17)=="late","late command accepted");
int old=a.Epoch;a.Reset();Check(a.Submit(late,17)=="stale_epoch","reset generation");
var b=new SourceActuator.Command(a.Epoch,0,0,0,3,new bool[7],.11,0,a.Episode);
a.Next();a.Next();Check(a.Submit(b,0)=="accepted","last tick");
Check(Math.Abs(a.Next().Yaw-.11)<1e-12,"remaining ticks distribution");
a.Release();Check(a.Next().Yaw==0,"disconnect repeat");
a.Reset();
var stalled=new SourceActuator.Command(a.Epoch,0,0,0,3,new[]{true,false,false,false,false,false,false},.11,0,a.Episode);
Check(a.Submit(stalled,0,3)=="late","wall deadline ignored while physics stalled");
Check(a.Submit(stalled,0,0)=="accepted","fresh wall command rejected");
var expired=a.Next(3);
Check(expired.Yaw==0 && !expired.Keys.Any(x=>x),"never-applied command started after wall deadline");
a.Reset();stalled=stalled with {Epoch=a.Epoch,Episode=a.Episode};
Check(a.Submit(stalled,0,0)=="accepted","clocked accept");
Check(a.Next(0).Yaw>0,"clocked first effect");
expired=a.Next(3);Check(expired.Yaw==0 && expired.Keys[0],"mouse repeated beyond wall window or valid hold lost");
Check(!a.Next(7).Keys.Any(x=>x),"held keys outlived next wall deadline");
a.Reset();stalled=stalled with {Epoch=a.Epoch,Episode=a.Episode};
Check(a.Submit(stalled,0,1)=="accepted","remaining wall slots rejected");
a.Next(1);a.Next(2);a.Next(3);
Check(Math.Abs(a.TotalYaw-.11)<1e-12,"wall slots lost part of an accepted angle");
Console.WriteLine("SourceActuator invariants passed: schedule, conservation, dedup, deadline, epoch, release");
