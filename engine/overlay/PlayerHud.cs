using Godot;
using CaValAim.Core;
using CaValAim.Game;
using CaValAim.UI;
using CaValAim.Maps;

namespace CaValAim.AgentLab;

/// <summary>
/// Strictly player-visible HUD. Never displays enemy positions, distances, or hidden rewards.
/// Supports both single-round `tactical_round` (v25-v28) and autonomous BO24 `tactical_match` (v29)
/// with authentic player-visible scoreboard, halftime side badge, alive pips, economy/weapon bar,
/// and friendly-only minimap teammate/spike markers (enemies strictly spotted: null).
/// </summary>
public partial class PlayerHud : Control
{
    readonly GameSession session;
    readonly AgentConfig config;
    MinimapCanvas? minimap;
    public static readonly Rect2I NavigationRoi = new(12, 12, 224, 224);

    public PlayerHud(GameSession s, AgentConfig c)
    {
        session = s;
        config = c;
        MouseFilter = MouseFilterEnum.Ignore;
    }

    public override void _Ready()
    {
        if (!config.NavigationMinimap) return;
        if (MapArt.Get(config.Map) == null) throw new InvalidOperationException("Normal minimap art missing");
        minimap = new MinimapCanvas(session, config.Map)
        {
            Position = new Vector2(NavigationRoi.Position.X, NavigationRoi.Position.Y),
            Size = new Vector2(NavigationRoi.Size.X, NavigationRoi.Size.Y),
            ClipContents = true,
            MouseFilter = MouseFilterEnum.Ignore,
        };
        AddChild(minimap);
    }

    public void Refresh()
    {
        QueueRedraw();
        minimap?.QueueRedraw();
    }

    public partial class MinimapCanvas : Control
    {
        readonly GameSession session;
        readonly MapSpot map;
        public MinimapCanvas(GameSession s, string key)
        {
            session = s;
            map = MapSpots.All.First(x => x.Key == key);
        }

        // Strictly spotted: null so hidden OR visible enemies NEVER appear on the minimap.
        // Dynamically tracks session.Mode.Map so multi-map v31 renders Lotus / Ascent / Bind / Haven seamlessly!
        public override void _Draw()
        {
            const float viewMetres = 52f;
            var eye = session.View.Eye;
            var activeMap = session.Mode?.Map ?? map;
            MapArt.Minimap(this, new Rect2(Vector2.Zero, Size), activeMap, 1,
                eye, -session.View.ViewYaw, 1, spotted: null, rotate: false, viewMetres: viewMetres);

            if (session.Mode is not FullMatchGameplayMode fm) return;

            var inner = new Rect2(Vector2.Zero, Size).Grow(-3f);
            var centre = inner.GetCenter();
            float pxPerM = inner.Size.X / viewMetres;
            const float maxRadPx = 97f; // VALORANT-style edge-clamped ring for distant (>23m) teammates

            Vector2 ProjectFriendly(Vector3 world, bool pushOffEgoArrow = true)
            {
                var d = new Vector2(world.X - eye.X, world.Z - eye.Z) * pxPerM;
                float len = d.Length();
                // Keep friendly teammate rings outside 9.5px of centre so adjacent teammates NEVER occlude the ego white arrow at (112,112),
                // while allowing DroppedSpikePos (pushOffEgoArrow: false) to project at 0.00m true world precision all the way to pickup!
                if (pushOffEgoArrow && len < 9.5f) d = len > 0.01f ? d * (9.5f / len) : new Vector2(0f, 9.5f);
                else if (len > maxRadPx) d = d * (maxRadPx / len);
                return centre + d;
            }

            foreach (var m in fm.GetFriendlyMinimapMarkers())
            {
                var p = ProjectFriendly(m.Pos);
                if (m.Alive)
                {
                    if (m.InCombat)
                    {
                        // Friendly radio gunfire ring around own teammate
                        DrawArc(p, 7.2f, 0, Mathf.Tau, 18, new Color(1.0f, 0.48f, 0.10f, 0.98f), 2.2f, true);
                    }
                    if (m.HasSpike)
                    {
                        DrawArc(p, 5.8f, 0, Mathf.Tau, 16, new Color(1.0f, 0.82f, 0.12f, 0.98f), 1.8f, true);
                    }
                    DrawCircle(p, 3.8f, new Color(0.10f, 0.94f, 0.76f, 0.99f));
                    DrawArc(p, 3.9f, 0, Mathf.Tau, 14, new Color(0.02f, 0.04f, 0.06f, 0.90f), 1.0f, true);
                }
                else
                {
                    // Brief friendly casualty marker ('X' / violet-blue diamond) so Defender sees teammate fell at other site
                    DrawCircle(p, 4.4f, new Color(0.28f, 0.48f, 0.98f, 0.96f));
                    DrawLine(p + new Vector2(-3f, -3f), p + new Vector2(3f, 3f), Colors.White, 1.6f);
                    DrawLine(p + new Vector2(-3f, 3f), p + new Vector2(3f, -3f), Colors.White, 1.6f);
                }
            }

            // Friendly dropped Spike marker on Attack drawn ON TOP of casualty markers (true unshifted projection!)
            if (fm.IsAttacker && fm.FriendlySpikeDropped && !fm.SpikePlanted)
            {
                var sp = ProjectFriendly(fm.DroppedSpikePos, pushOffEgoArrow: false);
                DrawCircle(sp, 5.5f, new Color(1.0f, 0.78f, 0.10f, 0.99f));
                DrawArc(sp, 5.8f, 0, Mathf.Tau, 16, new Color(0.05f, 0.05f, 0.06f, 0.95f), 1.3f, true);
            }
        }
    }

    public override void _Draw()
    {
        var size = GetViewportRect().Size;
        float scale = size.X / 640f;
        int fontSize = Math.Max(18, (int)(20 * scale));
        var font = ThemeDB.FallbackFont;

        // Subtle red screen-edge damage vignette when hit by enemy fire
        float dmgFlash = (session.Mode as TacticalGameplayMode)?.RecentDamageFlash
            ?? (session.Mode as FullMatchGameplayMode)?.RecentDamageFlash
            ?? 0f;
        if (dmgFlash > 0.01f)
        {
            float a = 0.32f * dmgFlash;
            float bw = 10f * scale;
            var hitCol = new Color(0.95f, 0.12f, 0.12f, a);
            DrawRect(new Rect2(0, 0, size.X, bw), hitCol);
            DrawRect(new Rect2(0, size.Y - bw, size.X, bw), hitCol);
            DrawRect(new Rect2(0, 0, bw, size.Y), hitCol);
            DrawRect(new Rect2(size.X - bw, 0, bw, size.Y), hitCol);
        }

        // Bottom HUD bar (HP, Shield, Ammo, Reloading)
        bool isFullMatch = session.Mode is FullMatchGameplayMode;
        float botH = isFullMatch ? 58f : 40f * scale;
        DrawRect(new Rect2(0, size.Y - botH, size.X, botH), new Color(0, 0, 0, isFullMatch ? 0.68f : 0.65f));
        int hpInt = Math.Max(0, (int)session.Player.Hp);
        int shInt = Math.Max(0, (int)session.Player.Shield);
        var hpColor = hpInt <= 35 ? new Color(1f, 0.35f, 0.35f) : Colors.White;
        DrawString(font, new Vector2(12 * scale, size.Y - 12 * scale),
            $"HP {hpInt}   SHIELD {shInt}", fontSize: fontSize, modulate: hpColor);

        string ammo = session.Gun == null
            ? ""
            : (isFullMatch ? $"{session.Gun.Ammo}/{session.Gun.Reserve}" : $"{session.Gun.Ammo} / {session.Gun.Reserve}");
        if (session.Gun?.Reloading == true) ammo = (isFullMatch ? "RLD " : "RELOADING  ") + ammo;
        float ammoX = isFullMatch ? size.X - 96f : size.X - 240f * scale;
        DrawString(font, new Vector2(ammoX, size.Y - 12 * scale),
            ammo, fontSize: isFullMatch ? Math.Max(15, (int)(14 * scale)) : fontSize, modulate: Colors.White);

        // 1. Legacy Stage N4/N5/v28 Single-Round HUD (100% preserved)
        if (session.Mode is TacticalGameplayMode tac && tac.IsRoundMode)
        {
            float topW = 128f * scale, topH = 30f * scale;
            float topX = 0.5f * (size.X - topW), topY = 8f * scale;
            if (!tac.SpikePlanted)
            {
                DrawRect(new Rect2(topX, topY, topW, topH), new Color(0.05f, 0.08f, 0.12f, 0.80f));
                int sec = Math.Max(0, (int)Math.Ceiling(tac.RoundTimeLeft));
                string clk = $"{sec / 60}:{sec % 60:D2}";
                var clkCol = sec <= 10 ? new Color(1f, 0.45f, 0.25f) : Colors.White;
                DrawString(font, new Vector2(topX + 34f * scale, topY + 22f * scale), clk, fontSize: fontSize, modulate: clkCol);
            }
            else if (!tac.SpikeDefused)
            {
                float pulse = 0.65f + 0.35f * Mathf.Sin((float)session.Now * (tac.PostPlantTimeLeft < 10f ? 18f : 8f));
                DrawRect(new Rect2(topX, topY, topW, topH), new Color(0.75f * pulse, 0.08f, 0.08f, 0.90f));
                DrawString(font, new Vector2(topX + 18f * scale, topY + 22f * scale), "SPIKE", fontSize: fontSize, modulate: Colors.White);
            }
            else
            {
                DrawRect(new Rect2(topX, topY, topW, topH), new Color(0.08f, 0.65f, 0.78f, 0.90f));
                DrawString(font, new Vector2(topX + 10f * scale, topY + 22f * scale), "DEFUSED", fontSize: fontSize, modulate: Colors.White);
            }

            DrawPlantDefuseCenterPrompt(size, scale, tac.IsPlanting, tac.PlantProgress / TacticalGameplayMode.PlantDuration,
                tac.IsDefusing, tac.DefuseProgress / TacticalGameplayMode.DefuseDuration,
                tac.InPlantZone, tac.InDefuseRange, tac.DefuseCheckpoint >= TacticalGameplayMode.HalfDefuseTime);

            if (tac.HasSpike)
            {
                DrawRect(new Rect2(0.5f * size.X - 24f * scale, size.Y - 34f * scale, 48f * scale, 22f * scale),
                    tac.InPlantZone ? new Color(0.95f, 0.65f, 0.10f, 0.95f) : new Color(0.45f, 0.35f, 0.12f, 0.85f));
            }
            return;
        }

        // 2. Stage v29 Autonomous BO24 Full-Match HUD:
        //    - Center [x=384..576] & [x=274..685 bottom] match v25-v28 round_net crops 1:1 (zero domain shift!)
        //    - Match wings [x=246..356] & [x=604..758] and economy panels [x=160..268] & [x=690..856] sit cleanly outside!
        if (session.Mode is FullMatchGameplayMode fm)
        {
            int smallFs = Math.Max(14, (int)(13 * scale));

            // A1. Top-Left Friendly Side/Score Wing (x=246..354, y=8..38 -> x=72..103 in 280x150, disjoint from 12..236 minimap & 105..175 round_net!)
            var sideCol = fm.IsAttacker
                ? new Color(0.86f, 0.20f, 0.14f, 0.95f)
                : new Color(0.08f, 0.64f, 0.78f, 0.95f);
            DrawRect(new Rect2(246f, 8f, 108f, 30f), sideCol);
            DrawString(font, new Vector2(254f, 30f), $"{(fm.IsAttacker ? "ATK" : "DEF")} {fm.MyScore}", fontSize: smallFs, modulate: Colors.White);

            // Friendly Alive Pips (5 slots at x=248..352, y=41..52)
            int alAlive = fm.AliveFriendlyCount;
            for (int i = 0; i < 5; i++)
            {
                var c = i < alAlive ? new Color(0.12f, 0.94f, 0.68f, 0.98f) : new Color(0.14f, 0.16f, 0.20f, 0.88f);
                DrawRect(new Rect2(248f + i * 21f, 41f, 17f, 11f), c);
            }

            // A2. Top-Center Clock / Phase Banner (exact v25-v28 topW=192, topH=45 at x=384..576 during RoundActive & PostPlant!)
            float topW = 128f * scale, topH = 30f * scale;
            float topX = 0.5f * (size.X - topW), topY = 8f * scale;
            var phRect = new Rect2(topX, topY, topW, topH);
            if (fm.Phase == MatchPhase.BuyPhase)
            {
                DrawRect(phRect, new Color(0.88f, 0.66f, 0.08f, 0.95f));
                int sec = Math.Max(0, (int)Math.Ceiling(fm.PhaseTimeLeft));
                string buyTxt = fm.HalftimeSwappedThisRound ? $"SWAP 0:{sec:D2}" : $"BUY  0:{sec:D2}";
                DrawString(font, new Vector2(topX + 26f, topY + 30f), buyTxt, fontSize: fontSize - 4, modulate: new Color(0.05f, 0.05f, 0.08f));
            }
            else if (fm.Phase == MatchPhase.RoundActive)
            {
                DrawRect(phRect, new Color(0.05f, 0.08f, 0.12f, 0.80f));
                int sec = Math.Max(0, (int)Math.Ceiling(fm.PhaseTimeLeft));
                string clk = $"{sec / 60}:{sec % 60:D2}";
                var clkCol = sec <= 10 ? new Color(1f, 0.45f, 0.25f) : Colors.White;
                DrawString(font, new Vector2(topX + 34f * scale, topY + 22f * scale), clk, fontSize: fontSize, modulate: clkCol);
            }
            else if (fm.Phase == MatchPhase.PostPlant)
            {
                float pulse = 0.65f + 0.35f * Mathf.Sin((float)session.Now * (fm.PhaseTimeLeft < 10f ? 18f : 8f));
                DrawRect(phRect, new Color(0.75f * pulse, 0.08f, 0.08f, 0.90f));
                DrawString(font, new Vector2(topX + 18f * scale, topY + 22f * scale), "SPIKE", fontSize: fontSize, modulate: Colors.White);
            }
            else // Settlement
            {
                var setCol = fm.LastRoundWon
                    ? new Color(0.10f, 0.78f, 0.36f, 0.96f)
                    : new Color(0.52f, 0.18f, 0.72f, 0.96f);
                DrawRect(phRect, setCol);
                DrawString(font, new Vector2(topX + 22f, topY + 30f), fm.LastRoundWon ? "ROUND WON" : "ROUND LOST", fontSize: fontSize - 4, modulate: Colors.White);
            }

            // A3. Top-Right Enemy Score Wing (x=604..712, y=8..38 -> x=176..207 in 280x150) & Enemy Alive Pips (x=606..710, y=41..52)
            DrawRect(new Rect2(604f, 8f, 108f, 30f), new Color(0.20f, 0.14f, 0.18f, 0.92f));
            DrawString(font, new Vector2(614f, 30f), $"{fm.EnemyScore}  R{fm.RoundNumber}", fontSize: smallFs, modulate: Colors.White);

            int enAlive = fm.AliveEnemyCount;
            for (int i = 0; i < 5; i++)
            {
                var c = i < enAlive ? new Color(0.96f, 0.26f, 0.22f, 0.98f) : new Color(0.14f, 0.16f, 0.20f, 0.88f);
                DrawRect(new Rect2(606f + i * 21f, 41f, 17f, 11f), c);
            }

            // Force-Round Badge (x=718..756, y=8..28) & Critical <7s Spike Detonation Warning Badge (x=718..756, y=32..52)
            var mpCol = fm.IsForceBuySituation
                ? new Color(1.0f, 0.82f, 0.10f, 0.97f)
                : new Color(0.10f, 0.12f, 0.15f, 0.65f);
            DrawRect(new Rect2(718f, 8f, 38f, 20f), mpCol);
            var critCol = (fm.Phase == MatchPhase.PostPlant && fm.PhaseTimeLeft < 7.0f)
                ? new Color(0.96f, 0.20f, 0.88f, 0.98f)
                : new Color(0.10f, 0.12f, 0.15f, 0.65f);
            DrawRect(new Rect2(718f, 32f, 38f, 20f), critCol);

            // B. Center-Lower Plant/Defuse Prompt, Progress Bar & Carrier Badge (100% identical to v25-v28!)
            DrawPlantDefuseCenterPrompt(size, scale, fm.IsPlanting, fm.PlantProgress / FullMatchGameplayMode.PlantDuration,
                fm.IsDefusing, fm.DefuseProgress / FullMatchGameplayMode.DefuseDuration,
                fm.InPlantZone, fm.InDefuseRange, fm.DefuseCheckpoint >= FullMatchGameplayMode.HalfDefuseTime);

            if (fm.HasSpike)
            {
                DrawRect(new Rect2(0.5f * size.X - 24f * scale, size.Y - 34f * scale, 48f * scale, 22f * scale),
                    fm.InPlantZone ? new Color(0.95f, 0.65f, 0.10f, 0.95f) : new Color(0.45f, 0.35f, 0.12f, 0.85f));
            }

            // C0. Stage v32 Pure-Screen Self-HP 4-Tier Bar & Injured-Teammate Medical Badge (x=14..148, y=486..504 -> [134:141, 4:44] in 280x150, 100% disjoint from bl [46:78]!)
            int selfHpTier = hpInt <= 35 ? 0 : hpInt <= 65 ? 1 : hpInt <= 90 ? 2 : 3;
            Color hpTierActiveCol = selfHpTier switch
            {
                0 => new Color(0.98f, 0.14f, 0.20f, 0.99f),
                1 => new Color(1.00f, 0.52f, 0.08f, 0.99f),
                2 => new Color(0.82f, 0.96f, 0.16f, 0.98f),
                _ => new Color(0.10f, 0.96f, 0.52f, 0.98f),
            };
            for (int hIdx = 0; hIdx < 4; hIdx++)
            {
                var hBlkCol = hIdx <= selfHpTier ? hpTierActiveCol : new Color(0.12f, 0.14f, 0.18f, 0.88f);
                DrawRect(new Rect2(14f + hIdx * 25f, size.Y - 54f, 22f, 18f), hBlkCol);
            }
            bool allyInjuredHud = fm.HasNearbyInjuredAllyForHud;
            var allyMedCol = allyInjuredHud
                ? new Color(0.98f, 0.28f, 0.68f, 0.99f)
                : new Color(0.12f, 0.14f, 0.18f, 0.88f);
            DrawRect(new Rect2(118f, size.Y - 54f, 30f, 18f), allyMedCol);
            if (allyInjuredHud)
            {
                DrawRect(new Rect2(131f, size.Y - 51f, 4f, 12f), Colors.White);
                DrawRect(new Rect2(127f, size.Y - 47f, 12f, 4f), Colors.White);
            }

            // C1. Bottom-Left Shield Tier Box (x=160..210, y=486..504) & Spike Status Box (x=216..266, y=486..504) -> x=46..78 in 280x150!
            var shTierCol = shInt >= 50
                ? new Color(0.10f, 0.96f, 0.62f, 0.98f)
                : shInt >= 25
                    ? new Color(0.32f, 0.72f, 0.98f, 0.96f)
                    : new Color(0.14f, 0.16f, 0.20f, 0.88f);
            DrawRect(new Rect2(160f, size.Y - 54f, 50f, 18f), shTierCol);

            var spkStatusCol = fm.HasSpike
                ? new Color(0.96f, 0.68f, 0.10f, 0.97f)
                : (fm.IsAttacker && fm.FriendlySpikeDropped && !fm.SpikePlanted)
                    ? new Color(0.88f, 0.22f, 0.95f, 0.97f)
                    : new Color(0.14f, 0.16f, 0.20f, 0.85f);
            DrawRect(new Rect2(216f, size.Y - 54f, 50f, 18f), spkStatusCol);

            // C1b. Stage v30 Fixed-Hero Utility Bar (x=288..420, y=485..528 -> [134:148, 83:123] in 280x150, 100% disjoint from bl [45:79], center [129:151], br [200:250]!)
            if (config.IsUtilityMatch)
            {
                var castStripCol = session.AbilityInHand
                    ? new Color(0.98f, 0.32f, 0.96f, 0.98f)
                    : new Color(0.10f, 0.12f, 0.15f, 0.72f);
                DrawRect(new Rect2(288f, size.Y - 55f, 132f, 6f), castStripCol);

                var smokeCol = fm.SmokeCharges >= 1
                    ? new Color(0.12f, 0.82f, 0.98f, 0.97f)
                    : new Color(0.14f, 0.16f, 0.20f, 0.88f);
                DrawRect(new Rect2(288f, size.Y - 46f, 36f, 34f), smokeCol);
                DrawString(font, new Vector2(300f, size.Y - 23f), "C", fontSize: smallFs, modulate: Colors.White);

                var mollyCol = fm.MollyCharges >= 1
                    ? new Color(0.98f, 0.38f, 0.08f, 0.97f)
                    : new Color(0.14f, 0.16f, 0.20f, 0.88f);
                DrawRect(new Rect2(330f, size.Y - 46f, 36f, 34f), mollyCol);
                DrawString(font, new Vector2(342f, size.Y - 23f), "Q", fontSize: smallFs, modulate: Colors.White);

                var fl1Col = fm.FlashCharges >= 1
                    ? new Color(1.00f, 0.78f, 0.10f, 0.98f)
                    : new Color(0.14f, 0.16f, 0.20f, 0.88f);
                var fl2Col = fm.FlashCharges >= 2
                    ? new Color(1.00f, 0.78f, 0.10f, 0.98f)
                    : new Color(0.14f, 0.16f, 0.20f, 0.88f);
                DrawRect(new Rect2(372f, size.Y - 46f, 22f, 34f), fl1Col);
                DrawRect(new Rect2(398f, size.Y - 46f, 22f, 34f), fl2Col);
                DrawString(font, new Vector2(378f, size.Y - 23f), "E", fontSize: smallFs, modulate: new Color(0.06f, 0.06f, 0.08f));

                // C1c. Stage v32 4-Agent Identity Emblem + Generalized C/Q/E (0..2) Pips + KAY/O Suppression Pulse Badge
                //      (x=532..676, y=486..528 -> [134:148, 155:197] in 280x150, 100% disjoint from center [129:151] & br [201:249]!)
                var (agOuter, agAccent, agCode) = fm.ActivePlayerAgent switch
                {
                    TacticalAgentRole.Omen => (
                        new Color(0.48f, 0.18f, 0.96f, 0.99f),
                        new Color(0.78f, 0.64f, 1.00f, 0.99f),
                        "OM"),
                    TacticalAgentRole.Kayo => (
                        new Color(0.06f, 0.52f, 1.00f, 0.99f),
                        new Color(0.86f, 0.98f, 1.00f, 0.99f),
                        "KO"),
                    TacticalAgentRole.Sage => (
                        new Color(0.04f, 0.88f, 0.64f, 0.99f),
                        new Color(0.84f, 1.00f, 0.94f, 0.99f),
                        "SA"),
                    _ => (
                        new Color(1.00f, 0.42f, 0.06f, 0.99f),
                        new Color(1.00f, 0.92f, 0.20f, 0.99f),
                        "PH"),
                };
                DrawRect(new Rect2(532f, size.Y - 54f, 48f, 42f), agOuter);
                if (fm.ActivePlayerAgent == TacticalAgentRole.Phoenix)
                    DrawRect(new Rect2(538f, size.Y - 50f, 36f, 8f), agAccent);
                else if (fm.ActivePlayerAgent == TacticalAgentRole.Omen)
                {
                    for (int s = 0; s < 3; s++)
                        DrawRect(new Rect2(540f + s * 11f, size.Y - 50f, 6f, 8f), agAccent);
                }
                else if (fm.ActivePlayerAgent == TacticalAgentRole.Kayo)
                    DrawRect(new Rect2(536f, size.Y - 49f, 40f, 7f), agAccent);
                else
                    DrawRect(new Rect2(548f, size.Y - 50f, 16f, 10f), agAccent);
                DrawString(font, new Vector2(541f, size.Y - 19f), agCode, fontSize: smallFs,
                    modulate: fm.ActivePlayerAgent == TacticalAgentRole.Sage ? new Color(0.04f, 0.10f, 0.08f) : Colors.White);

                // Generalized 2-Pip Columns for C (x=584..602), Q (x=606..624), E (x=628..646)
                int[] slotCharges = { fm.SlotCCharges, fm.SlotQCharges, fm.SlotECharges };
                Color[] slotCols =
                {
                    new(0.12f, 0.84f, 0.98f, 0.98f),
                    new(0.98f, 0.38f, 0.12f, 0.98f),
                    new(1.00f, 0.80f, 0.10f, 0.98f),
                };
                var offPip = new Color(0.12f, 0.14f, 0.18f, 0.88f);
                for (int colIdx = 0; colIdx < 3; colIdx++)
                {
                    float px = 584f + colIdx * 22f;
                    int chg = slotCharges[colIdx];
                    DrawRect(new Rect2(px, size.Y - 54f, 18f, 19f), chg >= 2 ? slotCols[colIdx] : offPip);
                    DrawRect(new Rect2(px, size.Y - 31f, 18f, 19f), chg >= 1 ? slotCols[colIdx] : offPip);
                }

                // KAY/O ZERO/point Public Suppression Active Badge (x=650..676, y=486..528)
                bool suppOn = fm.IsEnemyCurrentlySuppressedHudBadge;
                DrawRect(new Rect2(650f, size.Y - 54f, 26f, 42f),
                    suppOn ? new Color(0.90f, 0.22f, 1.00f, 0.99f) : offPip);
                if (suppOn)
                    DrawRect(new Rect2(656f, size.Y - 46f, 14f, 26f), new Color(0.20f, 0.94f, 1.00f, 0.99f));
            }

            // C2. Bottom-Right 8-Bracket Credits Meter & 4-Color Weapon Badge (x=690..852, y=485..534 -> x=201..249 in 280x150!)
            int[] credThresholds = { 400, 800, 1000, 1600, 2000, 2900, 3300, 3900 };
            for (int b = 0; b < credThresholds.Length; b++)
            {
                var cc = fm.MyCredits >= credThresholds[b]
                    ? new Color(0.55f, 0.95f, 0.25f, 0.97f)
                    : new Color(0.14f, 0.16f, 0.20f, 0.88f);
                DrawRect(new Rect2(690f + b * 20f, size.Y - 54f, 17f, 13f), cc);
            }

            var wKind = fm.CurrentPlayerWeapon;
            var (wCol, wName) = wKind switch
            {
                WeaponKind.Vandal => (new Color(0.08f, 0.76f, 0.48f, 0.96f), "VANDAL"),
                WeaponKind.Spectre => (new Color(0.58f, 0.24f, 0.92f, 0.96f), "SPECTRE"),
                WeaponKind.Sheriff => (new Color(0.92f, 0.46f, 0.12f, 0.96f), "SHERIFF"),
                _ => (new Color(0.42f, 0.46f, 0.54f, 0.94f), "CLASSIC"),
            };
            DrawRect(new Rect2(690f, size.Y - 37f, 158f, 29f), wCol);
            DrawString(font, new Vector2(696f, size.Y - 15f), $"${fm.MyCredits} {wName}", fontSize: smallFs, modulate: Colors.White);
        }
    }

    void DrawPlantDefuseCenterPrompt(Vector2 size, float scale, bool planting, float plant01,
        bool defusing, float defuse01, bool inPlantZone, bool inDefuseRange, bool halfReached)
    {
        float barW = 190f * scale, barH = 16f * scale;
        float barX = 0.5f * (size.X - barW), barY = size.Y - 76f * scale;

        if (planting)
        {
            float p01 = Mathf.Clamp(plant01, 0f, 1f);
            DrawRect(new Rect2(barX - 3f, barY - 3f, barW + 6f, barH + 6f), new Color(0f, 0f, 0f, 0.88f));
            DrawRect(new Rect2(barX, barY, barW * p01, barH), new Color(1.0f, 0.62f, 0.10f, 0.98f));
        }
        else if (defusing)
        {
            float p01 = Mathf.Clamp(defuse01, 0f, 1f);
            DrawRect(new Rect2(barX - 3f, barY - 3f, barW + 6f, barH + 6f), new Color(0f, 0f, 0f, 0.88f));
            DrawRect(new Rect2(barX, barY, barW * p01, barH), new Color(0.18f, 0.88f, 1.0f, 0.98f));
            DrawRect(new Rect2(barX + 0.5f * barW - 1.5f, barY - 2f, 3f, barH + 4f), Colors.White);
        }
        else if (inPlantZone)
        {
            DrawRect(new Rect2(barX, barY + 4f, barW, 8f * scale), new Color(0.95f, 0.72f, 0.15f, 0.85f));
        }
        else if (inDefuseRange)
        {
            DrawRect(new Rect2(barX, barY + 4f, barW, 8f * scale), new Color(0.15f, 0.82f, 0.95f, 0.85f));
            if (halfReached)
                DrawRect(new Rect2(barX, barY + 4f, 0.5f * barW, 8f * scale), Colors.White);
        }
    }
}
