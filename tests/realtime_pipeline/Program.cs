using CaValAim.AgentLab;
static void Need(bool ok, string name) { if (!ok) throw new Exception(name); }
int[] sizes = {3,3,3,9,9,2,2,2}, noop = {0,0,0,4,4,0,0,0}, fire = {1,0,0,6,5,0,1,1};
RealtimeActionSchedule New()
{
    var s = new RealtimeActionSchedule(sizes,noop); s.Reset(); s.RegisterObservation(0,0); s.IssueObservation(0); return s;
}
RealtimeActionSchedule.Command Cmd(RealtimeActionSchedule s, long id = 1) =>
    new(s.Epoch,s.Episode,id,0,0,3,6,fire);
var normal=New(); var command=Cmd(normal); Need(normal.Submit(command,0,0).Disposition=="accepted","accept early");
command.Action[0]=2; // accepted input must own its snapshot
int count=0, first=0;
for(int tick=0;tick<9;tick++) {
    var a=normal.Next(tick,tick+1);
    if(a.Id==1) { count++; if(a.First)first++; Need(a.Action[0]==1,"copy ownership"); }
    else Need(a.Action.SequenceEqual(noop),"outside interval release");
}
Need(count==3&&first==1,"exact three slots/reload once");
fire[0]=1;
foreach(int delayTicks in new[]{4,6,9}) {
    var s=New();Need(s.Submit(Cmd(s),delayTicks,delayTicks).Disposition=="late_whole_command","late reject");
    for(int t=0;t<12;t++)Need(s.Next(t,t+1).Id==0,"late never replayed");
}
var replace=New();Need(replace.Submit(Cmd(replace),0,0).Disposition=="accepted","first");
Need(replace.Submit(Cmd(replace,2),1,1).Replaced==1,"replacement receipt");
Need(replace.Submit(Cmd(replace,1),1,1).Disposition=="duplicate_or_out_of_order","older ID");
for(int t=0;t<7;t++)Need(replace.Next(t,t+1).Id==(t>=3&&t<6?2:0),"only replacement executes");
var stale=New();var old=Cmd(stale);stale.Reset();stale.RegisterObservation(0,0);stale.IssueObservation(0);
Need(stale.Submit(old,0,0).Disposition=="stale_generation","old epoch cancelled");
var closed=New();closed.Submit(Cmd(closed),0,0);closed.Release();
Need(closed.Submit(Cmd(closed,2),0,0).Disposition=="closed","closed submit");
for(int t=0;t<7;t++)Need(closed.Next(t,t+1).Id==0,"disconnect releases all");
var missedStart=New();missedStart.Submit(Cmd(missedStart),0,0);count=first=0;
for(int t=0;t<7;t++) {
 var a=missedStart.Next(t,t==3?6:t+1);
 if(a.Id==1){count++;if(a.First)first++;}
 if(t==3)Need(a.CancelledActionId==1&&a.Cancellation=="deadline_before_execution","missed start receipt");
}
Need(count==0&&first==0&&missedStart.DroppedTicks==1,"missed first slot cancels entire suffix");
var partial=New();partial.Submit(Cmd(partial),0,0);count=first=0;
for(int t=0;t<7;t++) {
 var a=partial.Next(t,t==4?7:t+1);
 if(a.Id==1){count++;if(a.First)first++;}
 if(t==4)Need(a.CancelledActionId==1&&a.Cancellation=="deadline_after_partial_execution","partial receipt retained");
}
Need(count==1&&first==1&&partial.DroppedTicks==1,"mid-window expiration never resumes old suffix");
var unknown=New();
Need(unknown.Submit(Cmd(unknown) with { Observation=88 },0,0).Disposition=="unissued_observation","future image not allowed");
try {unknown.Submit(Cmd(unknown) with { Start=0,End=3 },0,0);throw new Exception("wrong domain accepted");}
catch(ArgumentException){}
Console.WriteLine("realtime scheduler: ownership,3ticks,late,replace,order,epoch,disconnect,partial and unissued image passed");
foreach(int stoppedAt in new[]{3,4,6}) {
    var s=New();s.Submit(Cmd(s),0,0);
    for(int t=0;t<stoppedAt;t++)s.Next(t,t+1);
    var unfinished=s.Unfinished(stoppedAt);
    Need(unfinished.Length==(stoppedAt<6?1:0),"stop identifies only unfinished intervals");
    if(unfinished.Length==1)Need(unfinished[0].Id==1,"stop preserves original command ID");
    s.Release();Need(s.Unfinished(stoppedAt).Length==0,"release clears future ownership");
    Need(s.Next(stoppedAt,stoppedAt+1).Action.SequenceEqual(noop),"stop neutralizes next real tick");
}
Console.WriteLine("stop receipt: future, partial and completed commands remain distinct");
var probe=new RealtimeTimingProbe(8);
Parallel.For(0,64,i=>probe.Record(1,i,i));
var captured=probe.Samples();
Need(captured.Length==8 && captured.Select(x=>x.sequence).SequenceEqual(Enumerable.Range(0,8)),"bounded concurrent timing sequence");
captured[0]=default;
Need(probe.Samples()[0].phase==1,"timing snapshots own their storage");
probe.Reset();probe.Record(20,3,1.5);
Need(probe.Samples().Length==1 && probe.Samples()[0].sequence==0 && probe.Samples()[0].tick==3,"timing reset generation clears history");
Console.WriteLine("timing probe: bounded concurrent append, snapshot isolation and reset passed");
var fullEpisodeProbe=new RealtimeTimingProbe();
for(int i=0;i<56465;i++)fullEpisodeProbe.Record(1,i/16,i/960.0);
var episodeAudit=System.Text.Json.JsonSerializer.SerializeToElement(fullEpisodeProbe.Snapshot());
Need(episodeAudit.GetProperty("complete").GetBoolean() && episodeAudit.GetProperty("samples").GetArrayLength()==56465,
    "observed full timeout episode fits diagnostic capacity");
for(int i=56465;i<65537;i++)fullEpisodeProbe.Record(1,i/16,i/960.0);
var overflowAudit=System.Text.Json.JsonSerializer.SerializeToElement(fullEpisodeProbe.Snapshot());
Need(!overflowAudit.GetProperty("complete").GetBoolean() && overflowAudit.GetProperty("dropped").GetInt32()==1
    && overflowAudit.GetProperty("samples").GetArrayLength()==65536,"overflow remains explicit and bounded");
fullEpisodeProbe.Reset();
Need(fullEpisodeProbe.Samples().Length==0,"full episode reset clears diagnostics");
try {new RealtimeTimingProbe(65537);throw new Exception("unbounded timing probe accepted");}
catch(ArgumentOutOfRangeException){}
Console.WriteLine("timing probe: measured60s capacity, explicit overflow and reset passed");
var gcWindow=new RealtimeGcWindow();
Need(gcWindow.Start(),"bounded GC reservation on isolated test host");
try { gcWindow.Start(); throw new Exception("nested GC region accepted"); }
catch(InvalidOperationException){}
gcWindow.Check();gcWindow.End("test_release");gcWindow.End("idempotent_release");
Need(!gcWindow.Active&&gcWindow.Started&&gcWindow.Failure=="","GC window released without hiding failure");
Need(System.Runtime.GCSettings.LatencyMode!=System.Runtime.GCLatencyMode.NoGCRegion,"original GC mode restored");
Console.WriteLine("bounded GC window: explicit reserve, nested rejection, check and idempotent release passed");

