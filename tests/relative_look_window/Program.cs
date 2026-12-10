using CaValAim.AgentLab;
static void Require(bool ok) { if (!ok) throw new Exception("Relative look window regression"); }
var window = new RelativeLookWindow();
Require(!window.Consume());
window.Begin(3,true);
Require(window.Consume() && window.Consume() && window.Consume());
for (int i=0;i<30;i++) Require(!window.Consume());
Require(window.Remaining==0);
window.Begin(3,true);Require(window.Consume());
window.Begin(1,true);Require(window.Consume() && !window.Consume()); // no old remainder
window.Begin(3,true);window.Reset();Require(!window.Consume());
window.Begin(3,false);
for (int i=0;i<30;i++) Require(window.Consume()); // old lockstep/native semantics
Require(window.Remaining==-1);
foreach (var invalid in new[]{0,31}) {
    try { window.Begin(invalid,true);throw new Exception("Invalid lease accepted"); }
    catch (ArgumentOutOfRangeException) { }
}
Console.WriteLine("relative look: bounded, late, replacement, reset, legacy and limits passed");
