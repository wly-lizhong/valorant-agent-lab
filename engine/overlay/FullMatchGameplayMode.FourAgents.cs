using Godot;
using CaValAim.Core;
using CaValAim.Game;
using CaValAim.Game.Bots;
using CaValAim.Game.Fx;
using CaValAim.Modes;

namespace CaValAim.AgentLab;

public enum TacticalAgentRole
{
    Phoenix = 0,
    Omen = 1,
    Kayo = 2,
    Sage = 3,
}

public sealed partial class FullMatchGameplayMode
{
    // Blazing Solar-Orange Flame Wall look for Phoenix C (Blaze)
    static readonly SmokeLook PhoenixBlazeWallLook = new(
        Light: Color.Color8(255, 168, 42),
        Dark: Color.Color8(142, 34, 6),
        Rim: Color.Color8(255, 218, 92),
        Lead: Color.Color8(255, 140, 24),
        Density: 3.6f,
        Edge: 0.85f,
        Swirl: 0.14f,
        Pulse: 0.35f,
        Brightness: 1.25f,
        Water: false
    );

    // Deep Shadow-Indigo Sphere Smoke look for Omen E (Dark Cover)
    static readonly SmokeLook OmenDarkCoverLook = new(
        Light: Color.Color8(116, 88, 198),
        Dark: Color.Color8(18, 12, 38),
        Rim: Color.Color8(168, 116, 255),
        Lead: Color.Color8(152, 96, 255),
        Density: 3.70f,
        Edge: 0.88f,
        Swirl: 0.11f,
        Brightness: 0.96f
    );

    sealed class ActivePhoenixBlazeWall
    {
        public required SmokeVolume Volume;
        public required SmokeFx Fx;
        public required Vector3[] Points;
        public float Height = 3.75f;
        public float Age;
        public float Duration = 8.0f;
    }

    sealed class ActiveOmenParanoia
    {
        public required Paranoia Wave;
        public readonly HashSet<int> HitEnemies = new();
        public readonly HashSet<int> HitAllies = new();
    }

    sealed class ActiveOmenTeleport
    {
        public Vector3 Origin;
        public Vector3 Destination;
        public float DelayLeft = 0.28f;
        public DuelistVisual? OriginWisp;
        public DuelistVisual? DestWisp;
    }

    sealed class ActiveKayoKnife
    {
        public Vector3 Pos;
        public Vector3 Vel;
        public Vector3 StuckNormal = Vector3.Up;
        public float Age;
        public bool Stuck;
        public float StuckAt;
        public bool Pulsed;
        public Node3D? GadgetVis;
        public DuelistVisual? CoreGlow;
    }

    sealed class ActivePlayerFlashDrive
    {
        public required FlashDrive Flash;
        public FlashOrb? VisualOrb;
        public DuelistVisual? FriendlyAccent;
    }

    sealed class ActiveKayoFragProjectile
    {
        public Vector3 Pos;
        public Vector3 Vel;
        public float Age;
        public DuelistVisual? Vis;
    }

    sealed class ActiveKayoFragZone
    {
        public Vector3 Center;
        public float Radius = 3.50f;
        public float Age;
        public float Duration = 3.60f;
        public int PulsesFired;
        public MeshInstance3D? Disc;
        public MeshInstance3D? Ring;
        public ShaderMaterial? RingMat;
        public DuelistVisual? CoreVis;
    }

    sealed class SageBarrierSegment
    {
        public int Index;
        public Vector3 PointA;
        public Vector3 PointB;
        public float Height = 2.55f;
        public float Thickness = 0.55f;
        public float Hp = 800.0f;
        public float MaxHp = 800.0f;
        public bool Destroyed;
        public MeshInstance3D? SlabMesh;
        public readonly List<Box> CollisionBoxes = new();
    }

    sealed class ActiveSageBarrierWall
    {
        public float Age;
        public float Duration = 30.0f;
        public readonly List<SageBarrierSegment> Segments = new();
    }

    sealed class ActiveSageSlowProjectile
    {
        public Vector3 Pos;
        public Vector3 Vel;
        public float Age;
        public DuelistVisual? Vis;
    }

    sealed class ActiveSageSlowZone
    {
        public int ZoneId;
        public Vector3 Center;
        public float Radius = 4.50f;
        public float Age;
        public float Duration = 7.0f;
        public MeshInstance3D? Disc;
        public MeshInstance3D? Ring;
        public ShaderMaterial? RingMat;
        public readonly HashSet<int> CountedEnemySlots = new();
    }

    sealed class ActiveSageHealEffect
    {
        public bool TargetIsSelf;
        public MatchNpcBot? TargetAlly;
        public float RemainingSeconds = 5.0f;
        public float HpPerSecond = 12.0f; // +60 HP over 5.0s
        public float AllyHealAcc;
        public DuelistVisual? Halo;
    }

    public TacticalAgentRole ActivePlayerAgent { get; private set; } = TacticalAgentRole.Phoenix;
    public string ActivePlayerAgentKey => ActivePlayerAgent switch
    {
        TacticalAgentRole.Omen => "omen",
        TacticalAgentRole.Kayo => "kayo",
        TacticalAgentRole.Sage => "sage",
        _ => "phoenix",
    };

    readonly List<ActivePhoenixBlazeWall> activeBlazeWalls = new();
    readonly List<ActiveOmenParanoia> activeParanoias = new();
    readonly List<ActiveOmenTeleport> activeTeleports = new();
    readonly List<ActiveKayoKnife> activeKayoKnives = new();
    readonly List<ScanWave> activeScanWaves = new();
    readonly List<ActivePlayerFlashDrive> activeFlashDrives = new();
    readonly List<ActiveKayoFragProjectile> activeFragProjectiles = new();
    readonly List<ActiveKayoFragZone> activeFragZones = new();
    readonly List<ActiveSageBarrierWall> activeSageBarriers = new();
    readonly List<ActiveSageSlowProjectile> activeSlowProjectiles = new();
    readonly List<ActiveSageSlowZone> activeSlowZones = new();
    readonly List<ActiveSageHealEffect> activeSageHeals = new();
    readonly Dictionary<int, DuelistVisual> enemyDebuffHalos = new();

    float kayoSuppressionHudLeft;
    int nextSlowZoneSerial;

    // Stage v32 Quarantined 12-Ability & Gate V32-2/V32-3 Factual Audit Counters
    public int PhoenixBlazeWallsCast { get; private set; }
    public int PhoenixCurveballsCast { get; private set; }
    public int PhoenixHotHandsCast { get; private set; }
    public float PhoenixSelfHealRestoredHp { get; private set; }

    public int OmenDarkCoversCast { get; private set; }
    public int OmenParanoiasCast { get; private set; }
    public int OmenTeleportsCast { get; private set; }
    public int OmenTeleportsCompleted { get; private set; }
    public int EnemiesNearsightedByParanoia { get; private set; }

    public int KayoZeroPointsCast { get; private set; }
    public int KayoFlashDrivesCast { get; private set; }
    public int KayoFragmentsCast { get; private set; }
    public int EnemiesSuppressedByKayo { get; private set; }
    public float KayoFragDamageDealt { get; private set; }

    public int SageBarriersCast { get; private set; }
    public int SageSlowOrbsCast { get; private set; }
    public int SageHealsCast { get; private set; }
    public int SageSelfHealsCast { get; private set; }
    public int SageAllyHealsCast { get; private set; }
    public float SageHealRestoredHp { get; private set; }
    public int EnemiesSlowedBySage { get; private set; }
    public int SageBarrierBulletsAbsorbed { get; private set; }
    public float SageBarrierDamageAbsorbed { get; private set; }
    public int SageWallProtectedObjectives { get; private set; }

    // Gate V32-3 Strict Zero-Harm Audit Counters
    public float TeamFragDamage { get; private set; }
    public float SelfFragDamage { get; private set; }
    public int TeamParanoiaHits { get; private set; }
    public int BarrierTrappedAllyViolations { get; private set; }
    public float TeamFireAndFragDamage => TeamMollyDamage + TeamFragDamage;
    public float SelfHarmDamage => SelfMollyDamage + SelfFragDamage;

    public bool HasNearbyInjuredAllyForHud
    {
        get
        {
            if (G is not GameSession gs || playerDiedThisRound) return false;
            var pFeet = gs.PlayerFeet;
            foreach (var al in allies)
            {
                if (!IsBotAlive(al)) continue;
                int baseHp = al.Body.Hp - al.Shield;
                if ((al.Body.Hp < 78 || baseHp < 72) && FlatDist(pFeet, al.Body.Feet) <= 26.0f)
                    return true;
            }
            return false;
        }
    }

    public bool IsEnemyCurrentlySuppressedHudBadge =>
        kayoSuppressionHudLeft > 0f && enemies.Any(e => IsBotAlive(e) && e.SuppressedLeft > 0f);

    static TacticalAgentRole ParseAgentRole(string? raw, Random rng)
    {
        string k = (raw ?? "").Trim().ToLowerInvariant();
        return k switch
        {
            "omen" => TacticalAgentRole.Omen,
            "kayo" or "kay/o" => TacticalAgentRole.Kayo,
            "sage" => TacticalAgentRole.Sage,
            "phoenix" => TacticalAgentRole.Phoenix,
            "auto" => (TacticalAgentRole)(rng.Next(4)),
            _ => TacticalAgentRole.Phoenix,
        };
    }

    static (int MaxC, int MaxQ, int MaxE, int CostC, int CostQ, int CostE) GetAgentShopCapsAndCosts(TacticalAgentRole role) => role switch
    {
        // Phoenix: C=Blaze ($150, max 1), Q=Hot Hands ($200, max 1), E=Curveball (1 free + $250, max 2)
        TacticalAgentRole.Phoenix => (1, 1, 2, 150, 200, 250),
        // Omen: C=Shrouded Step ($100, max 2), Q=Paranoia ($250, max 1), E=Dark Cover (1 free + $150, max 2)
        TacticalAgentRole.Omen => (2, 1, 2, 100, 250, 150),
        // KAY/O: C=FRAG/ment ($200, max 1), Q=FLASH/drive ($250, max 2), E=ZERO/point (1 free, max 1)
        TacticalAgentRole.Kayo => (1, 2, 1, 200, 250, 0),
        // Sage: C=Barrier Orb ($400, max 1), Q=Slow Orb ($200, max 2), E=Healing Orb (1 free, max 1)
        TacticalAgentRole.Sage => (1, 2, 1, 400, 200, 0),
        _ => (1, 1, 2, 150, 200, 250),
    };

    void InitMatchFourAgentRole()
    {
        ActivePlayerAgent = ParseAgentRole(spec.PlayerAgentKey, Rng);
    }

    void ResetFourAgentMatchCounters()
    {
        PhoenixBlazeWallsCast = PhoenixCurveballsCast = PhoenixHotHandsCast = 0;
        PhoenixSelfHealRestoredHp = 0f;
        OmenDarkCoversCast = OmenParanoiasCast = OmenTeleportsCast = OmenTeleportsCompleted = 0;
        EnemiesNearsightedByParanoia = 0;
        KayoZeroPointsCast = KayoFlashDrivesCast = KayoFragmentsCast = EnemiesSuppressedByKayo = 0;
        KayoFragDamageDealt = 0f;
        SageBarriersCast = SageSlowOrbsCast = SageHealsCast = SageSelfHealsCast = SageAllyHealsCast = 0;
        SageHealRestoredHp = 0f;
        EnemiesSlowedBySage = SageBarrierBulletsAbsorbed = SageWallProtectedObjectives = 0;
        SageBarrierDamageAbsorbed = 0f;
        TeamFragDamage = SelfFragDamage = 0f;
        TeamParanoiaHits = BarrierTrappedAllyViolations = 0;
        kayoSuppressionHudLeft = 0f;
        nextSlowZoneSerial = 0;
    }

    void ClearFourAgentRoundEntities()
    {
        foreach (var bw in activeBlazeWalls)
            if (GodotObject.IsInstanceValid(bw.Fx)) bw.Fx.Free();
        activeBlazeWalls.Clear();

        foreach (var op in activeParanoias)
            op.Wave.FreeVisual();
        activeParanoias.Clear();

        foreach (var tp in activeTeleports)
        {
            if (tp.OriginWisp != null && GodotObject.IsInstanceValid(tp.OriginWisp)) tp.OriginWisp.Free();
            if (tp.DestWisp != null && GodotObject.IsInstanceValid(tp.DestWisp)) tp.DestWisp.Free();
        }
        activeTeleports.Clear();

        foreach (var kn in activeKayoKnives)
        {
            if (kn.GadgetVis != null && GodotObject.IsInstanceValid(kn.GadgetVis)) kn.GadgetVis.Free();
            if (kn.CoreGlow != null && GodotObject.IsInstanceValid(kn.CoreGlow)) kn.CoreGlow.Free();
        }
        activeKayoKnives.Clear();

        foreach (var sw in activeScanWaves)
            if (GodotObject.IsInstanceValid(sw)) sw.Free();
        activeScanWaves.Clear();

        foreach (var fd in activeFlashDrives)
        {
            fd.Flash.FreeVisual();
            if (fd.VisualOrb != null && GodotObject.IsInstanceValid(fd.VisualOrb)) fd.VisualOrb.Free();
            if (fd.FriendlyAccent != null && GodotObject.IsInstanceValid(fd.FriendlyAccent)) fd.FriendlyAccent.Free();
        }
        activeFlashDrives.Clear();

        foreach (var fp in activeFragProjectiles)
            if (fp.Vis != null && GodotObject.IsInstanceValid(fp.Vis)) fp.Vis.Free();
        activeFragProjectiles.Clear();

        foreach (var fz in activeFragZones)
        {
            if (fz.Disc != null && GodotObject.IsInstanceValid(fz.Disc)) fz.Disc.Free();
            if (fz.Ring != null && GodotObject.IsInstanceValid(fz.Ring)) fz.Ring.Free();
            if (fz.CoreVis != null && GodotObject.IsInstanceValid(fz.CoreVis)) fz.CoreVis.Free();
        }
        activeFragZones.Clear();

        foreach (var bw in activeSageBarriers)
        {
            foreach (var seg in bw.Segments)
                if (seg.SlabMesh != null && GodotObject.IsInstanceValid(seg.SlabMesh)) seg.SlabMesh.Free();
        }
        activeSageBarriers.Clear();
        if (G is GameSession gs)
            gs.AgentSetDynamicSolidBoxes(null);

        foreach (var sp in activeSlowProjectiles)
            if (sp.Vis != null && GodotObject.IsInstanceValid(sp.Vis)) sp.Vis.Free();
        activeSlowProjectiles.Clear();

        foreach (var sz in activeSlowZones)
        {
            if (sz.Disc != null && GodotObject.IsInstanceValid(sz.Disc)) sz.Disc.Free();
            if (sz.Ring != null && GodotObject.IsInstanceValid(sz.Ring)) sz.Ring.Free();
        }
        activeSlowZones.Clear();

        foreach (var sh in activeSageHeals)
            if (sh.Halo != null && GodotObject.IsInstanceValid(sh.Halo)) sh.Halo.Free();
        activeSageHeals.Clear();

        foreach (var (_, halo) in enemyDebuffHalos)
            if (GodotObject.IsInstanceValid(halo)) halo.Free();
        enemyDebuffHalos.Clear();

        kayoSuppressionHudLeft = 0f;
    }

    void AssignMultiRoleSquadArchetypes()
    {
        // Multi-role 3v3 squads: Player's role + 2 distinct complementary roles on Friendly team; balanced Duelist/Controller/Initiator/Sentinel mix on Enemy team!
        TacticalAgentRole[] allRoles = { TacticalAgentRole.Phoenix, TacticalAgentRole.Omen, TacticalAgentRole.Kayo, TacticalAgentRole.Sage };
        var compRoles = allRoles.Where(r => r != ActivePlayerAgent).ToArray();
        for (int i = 0; i < allies.Count; i++)
            allies[i].RoleArchetype = compRoles[(i + RoundNumber) % compRoles.Length];

        for (int i = 0; i < enemies.Count; i++)
        {
            enemies[i].RoleArchetype = allRoles[(i + RoundNumber + 1) % allRoles.Length];
            enemies[i].SuppressedLeft = 0f;
            enemies[i].NearsightLeft = 0f;
            if (string.IsNullOrWhiteSpace(spec.UtilityChallengeKind)
                && config.IsUtilityMatch
                && (enemies[i].RoleArchetype is TacticalAgentRole.Phoenix or TacticalAgentRole.Kayo)
                && ((RoundNumber + i) % 3 == 1))
            {
                enemies[i].EnemyFlashCharges = Math.Max(enemies[i].EnemyFlashCharges, 1);
                enemies[i].EnemyFlashCooldown = 1.25f;
            }
        }
    }

    bool TryConsumeAgentUtilityChargeAndStartWindup(GameSession gs, int uCmd)
    {
        var (_, _, maxE, _, _, _) = GetAgentShopCapsAndCosts(ActivePlayerAgent);

        if (ActivePlayerAgent == TacticalAgentRole.Phoenix)
        {
            switch (uCmd)
            {
                case 1: // C: Blaze Flame Wall
                    if (SmokeCharges <= 0) return false;
                    SmokeCharges--;
                    keptSmokeCharges = SmokeCharges;
                    PlayerSmokesCast++;
                    PhoenixBlazeWallsCast++;
                    abilityWindupLeft = 0.22f;
                    return true;
                case 2: // E: Curveball Left
                case 3: // E: Curveball Right
                    if (FlashCharges <= 0) return false;
                    FlashCharges--;
                    keptExtraFlashCharges = Math.Clamp(FlashCharges - 1, 0, Math.Max(0, maxE - 1));
                    PlayerFlashesCast++;
                    PhoenixCurveballsCast++;
                    abilityWindupLeft = 0.18f;
                    return true;
                case 4: // Q: Hot Hands Fireball
                    if (MollyCharges <= 0) return false;
                    MollyCharges--;
                    keptMollyCharges = MollyCharges;
                    PlayerMolliesCast++;
                    PhoenixHotHandsCast++;
                    abilityWindupLeft = 0.22f;
                    return true;
            }
            return false;
        }

        if (ActivePlayerAgent == TacticalAgentRole.Omen)
        {
            switch (uCmd)
            {
                case 1: // C: Shrouded Step (<=15m LOS shadow teleport)
                    if (SmokeCharges <= 0) return false;
                    SmokeCharges--;
                    keptSmokeCharges = SmokeCharges;
                    OmenTeleportsCast++;
                    abilityWindupLeft = 0.26f;
                    return true;
                case 2: // E: Dark Cover (Standard tactical range)
                case 3: // E: Dark Cover (Extended 3D high-ground/deep range)
                    if (FlashCharges <= 0) return false;
                    FlashCharges--;
                    keptExtraFlashCharges = Math.Clamp(FlashCharges - 1, 0, Math.Max(0, maxE - 1));
                    PlayerSmokesCast++;
                    OmenDarkCoversCast++;
                    abilityWindupLeft = 0.20f;
                    return true;
                case 4: // Q: Paranoia (25m through-wall shadow nearsight wave)
                    if (MollyCharges <= 0) return false;
                    MollyCharges--;
                    keptMollyCharges = MollyCharges;
                    PlayerFlashesCast++;
                    OmenParanoiasCast++;
                    abilityWindupLeft = 0.22f;
                    return true;
            }
            return false;
        }

        if (ActivePlayerAgent == TacticalAgentRole.Kayo)
        {
            switch (uCmd)
            {
                case 1: // C: FRAG/ment (4-pulse grenade)
                    if (SmokeCharges <= 0) return false;
                    SmokeCharges--;
                    keptSmokeCharges = SmokeCharges;
                    PlayerMolliesCast++;
                    KayoFragmentsCast++;
                    abilityWindupLeft = 0.20f;
                    return true;
                case 2: // E: ZERO/point (15m through-wall suppression blade)
                    if (FlashCharges <= 0) return false;
                    FlashCharges--;
                    keptExtraFlashCharges = 0;
                    KayoZeroPointsCast++;
                    abilityWindupLeft = 0.18f;
                    return true;
                case 3: // Q: FLASH/drive RMB Underhand (6.3 m/s, 1.0s pop)
                case 4: // Q: FLASH/drive LMB Overhand (18.0 m/s, 1.6s or 0.8s bounce pop)
                    if (MollyCharges <= 0) return false;
                    MollyCharges--;
                    keptMollyCharges = MollyCharges;
                    PlayerFlashesCast++;
                    KayoFlashDrivesCast++;
                    abilityWindupLeft = 0.18f;
                    return true;
            }
            return false;
        }

        if (ActivePlayerAgent == TacticalAgentRole.Sage)
        {
            switch (uCmd)
            {
                case 1: // C: Barrier Orb (Solid 600 HP segmented Jade Wall)
                    if (SmokeCharges <= 0) return false;
                    SmokeCharges--;
                    keptSmokeCharges = SmokeCharges;
                    PlayerSmokesCast++;
                    SageBarriersCast++;
                    abilityWindupLeft = 0.22f;
                    return true;
                case 2: // E: Healing Orb -> Injured Ally (or Self fallback if no injured ally nearby)
                case 3: // E: Healing Orb -> Self Heal
                    if (FlashCharges <= 0) return false;
                    bool wantAlly = uCmd == 2 && FindNearestInjuredAlly(gs.PlayerFeet) != null;
                    if (!wantAlly && gs.Player.Hp >= 99.5f && FindNearestInjuredAlly(gs.PlayerFeet) == null)
                        return false;
                    FlashCharges--;
                    keptExtraFlashCharges = 0;
                    SageHealsCast++;
                    abilityWindupLeft = 0.20f;
                    return true;
                case 4: // Q: Slow Orb (4.5m 50% crystal slow field)
                    if (MollyCharges <= 0) return false;
                    MollyCharges--;
                    keptMollyCharges = MollyCharges;
                    PlayerMolliesCast++;
                    SageSlowOrbsCast++;
                    abilityWindupLeft = 0.20f;
                    return true;
            }
            return false;
        }

        return false;
    }

    void ExecuteFourAgentUtilityRelease(GameSession gs, int kind, Vector3 aimDir)
    {
        var dir = aimDir.LengthSquared() > 1e-4f ? aimDir.Normalized() : gs.View.Forward;
        var hand = PlayerUtility.HandPoint(G, dir);
        NotifyUtilityAudioCue(hand, 0, 0);

        switch (ActivePlayerAgent)
        {
            case TacticalAgentRole.Phoenix:
                ExecutePhoenixAbilityRelease(gs, kind, hand, dir);
                break;
            case TacticalAgentRole.Omen:
                ExecuteOmenAbilityRelease(gs, kind, hand, dir);
                break;
            case TacticalAgentRole.Kayo:
                ExecuteKayoAbilityRelease(gs, kind, hand, dir);
                break;
            case TacticalAgentRole.Sage:
                ExecuteSageAbilityRelease(gs, kind, hand, dir);
                break;
        }
    }

    // ============================================================================================
    // 1. PHOENIX (DUELIST): C = Blaze Flame Wall (SmokeVolume.Wall + Heating Up), E = Curveball, Q = Hot Hands
    // ============================================================================================
    void ExecutePhoenixAbilityRelease(GameSession gs, int kind, Vector3 hand, Vector3 dir)
    {
        if (kind == 1) // C: Authentic Blaze Flame Wall (terrain-hugging 18.5m x 3.75m curtain blocking LineOfSight + Heating Up heal/burn!)
        {
            var pts = BuildPhoenixBlazeWallPoints(gs, dir);
            var vol = SmokeVolume.Wall(pts, height: 3.75f, start: G.Now + 0.06f, duration: 8.0f,
                riseStep: 0.022f, form: 0.26f, fade: 0.55f, label: "Phoenix · Blaze");
            G.AddSmoke(vol);
            if (smokeFog != null)
                smokeFog.Tints[vol] = new Color(0.95f, 0.42f, 0.08f);

            var fx = SmokeFx.Wall(G, vol, PhoenixBlazeWallLook);
            fx.SetProcess(false);
            G.World.AddChild(fx);
            fx.Tick(G.Now);
            activeSmokeFxs.Add(fx);
            activeBlazeWalls.Add(new ActivePhoenixBlazeWall
            {
                Volume = vol,
                Fx = fx,
                Points = pts,
                Height = 3.75f,
                Age = 0f,
                Duration = 8.0f,
            });
        }
        else if (kind is 2 or 3) // E: Curveball Left (2) / Right (3)
        {
            int beforeCount = G.World.GetChildCount();
            var cb = new Curveball(G, hand, dir, right: (kind == 3), visual: true);
            FlashOrb? spawnedOrb = null;
            if (G.World.GetChildCount() > beforeCount)
            {
                spawnedOrb = G.World.GetChild(G.World.GetChildCount() - 1) as FlashOrb;
                spawnedOrb?.SetProcess(false);
            }
            activeCurveballs.Add(new ActivePlayerCurveball { Flash = cb, VisualOrb = spawnedOrb });
        }
        else if (kind == 4) // Q: Hot Hands Fireball
        {
            var overhand = hand + new Vector3(0f, 0.34f, 0f);
            var vis = DuelistVisual.Make(G, overhand, new Color(1.0f, 0.38f, 0.06f), 0.72f, core: true, ring: false, pulseHz: 8f, light: 1.8f);
            vis.SetProcess(false);
            activeMollyProjectiles.Add(new ActiveMollyProjectile
            {
                Pos = overhand,
                Vel = dir.Normalized() * 12.2f + new Vector3(0f, 1.45f, 0f),
                Age = 0f,
                Vis = vis,
            });
        }
    }

    Vector3[] BuildPhoenixBlazeWallPoints(GameSession gs, Vector3 dir)
    {
        var hDir = new Vector3(dir.X, 0f, dir.Z);
        hDir = hDir.LengthSquared() > 1e-5f ? hDir.Normalized() : new Vector3(0f, 0f, -1f);
        var pts = new List<Vector3>(14);
        Vector3 prevFloor = gs.PlayerFeet;
        pts.Add(prevFloor + hDir * 1.15f);
        pts[0] = new Vector3(pts[0].X, SampleFloorYNear(pts[0], prevFloor.Y), pts[0].Z);
        prevFloor = pts[0];

        const float stepM = 1.55f;
        for (int s = 1; s <= 12; s++)
        {
            var candXZ = gs.PlayerFeet + hDir * (1.15f + s * stepM);
            // Stop cleanly before thick structural outer walls (check chest-height segment)
            var rayFrom = prevFloor + new Vector3(0f, 1.25f, 0f);
            var rayTo = new Vector3(candXZ.X, prevFloor.Y + 1.25f, candXZ.Z);
            if (Collision.Blocked(rayFrom, rayTo, G.Solid))
            {
                // Check if it is just a low box/step (<1.0m) by testing head-height clearance
                var highFrom = prevFloor + new Vector3(0f, 2.05f, 0f);
                var highTo = new Vector3(candXZ.X, prevFloor.Y + 2.05f, candXZ.Z);
                if (Collision.Blocked(highFrom, highTo, G.Solid))
                    break;
            }
            float floorY = SampleFloorYNear(new Vector3(candXZ.X, prevFloor.Y, candXZ.Z), prevFloor.Y);
            var pt = new Vector3(candXZ.X, floorY, candXZ.Z);
            pts.Add(pt);
            prevFloor = pt;
        }

        if (pts.Count < 2)
        {
            var fallback = gs.PlayerFeet + hDir * 2.5f;
            pts.Add(new Vector3(fallback.X, gs.PlayerFeet.Y, fallback.Z));
        }
        return pts.ToArray();
    }

    float SampleFloorYNear(Vector3 pos, float fallbackY)
    {
        float gnd = Collision.Ground(new Vector3(pos.X, fallbackY + 2.2f, pos.Z), G.Solid);
        if (float.IsFinite(gnd) && Mathf.Abs(gnd - fallbackY) <= 3.6f)
            return gnd;
        return fallbackY;
    }

    void ApplyPhoenixHeatingUpHeal(GameSession gs, float rawHpGain)
    {
        if (playerDiedThisRound || gs.Player.Dead || rawHpGain <= 0f) return;
        float before = gs.Player.Hp;
        if (before >= 100f) return;
        gs.Player.Hp = Mathf.Min(100f, before + rawHpGain);
        float gained = Mathf.Max(0f, gs.Player.Hp - before);
        PhoenixSelfHealRestoredHp += gained;
        prevTotalHealth = gs.Player.Hp + gs.Player.Shield;
    }

    static bool IsPointTouchingBlazeCurtain(Vector3 feet, Vector3[] pts, float height, float halfWidth)
    {
        if (pts.Length < 2) return false;
        var q = new Vector2(feet.X, feet.Z);
        for (int i = 0; i + 1 < pts.Length; i++)
        {
            var a = new Vector2(pts[i].X, pts[i].Z);
            var b = new Vector2(pts[i + 1].X, pts[i + 1].Z);
            var ab = b - a;
            float t = ab.LengthSquared() < 1e-6f ? 0f : Mathf.Clamp((q - a).Dot(ab) / ab.LengthSquared(), 0f, 1f);
            float d = q.DistanceTo(a + ab * t);
            if (d <= halfWidth)
            {
                float gY = Mathf.Lerp(pts[i].Y, pts[i + 1].Y, t);
                if (feet.Y >= gY - 0.85f && feet.Y <= gY + height)
                    return true;
            }
        }
        return false;
    }

    // ============================================================================================
    // 2. OMEN (CONTROLLER): C = Shrouded Step, Q = Paranoia, E = Dark Cover
    // ============================================================================================
    void ExecuteOmenAbilityRelease(GameSession gs, int kind, Vector3 hand, Vector3 dir)
    {
        if (kind is 2 or 3) // E: Dark Cover Phased 3D Volumetric Sphere Smoke (4.1m, 15.0s)
        {
            var landFloor = SimulateOmenDarkCoverLanding(hand, dir, extendedRange: kind == 3, out float flightSec);
            var vol = SmokeVolume.Sphere(landFloor + new Vector3(0f, 1.55f, 0f), radius: 4.1f,
                start: G.Now + flightSec, duration: 15.0f, form: 0.25f, fade: 0.50f, label: "Omen · Dark Cover");
            G.AddSmoke(vol);
            if (smokeFog != null)
                smokeFog.Tints[vol] = new Color(0.28f, 0.20f, 0.48f);

            var fx = SmokeFx.Sphere(G, vol, OmenDarkCoverLook, quality: 1)
                .WithLead(hand, landFloor + new Vector3(0f, 0.35f, 0f), G.Now, G.Now + flightSec, drop: false, size: 0.18f)
                .WithRing(landFloor, 4.1f);
            fx.SetProcess(false);
            G.World.AddChild(fx);
            fx.Tick(G.Now);
            activeSmokeFxs.Add(fx);
        }
        else if (kind == 4) // Q: Paranoia (25m, 20m/s, 4.3m radius through-wall nearsight shadow wave!)
        {
            var wave = new Paranoia(G, hand, dir, visual: true);
            activeParanoias.Add(new ActiveOmenParanoia { Wave = wave });
        }
        else if (kind == 1) // C: Shrouded Step (<=15.0m 3D LOS shadow teleport!)
        {
            var dest = ComputeOmenShroudedStepDestination(gs, dir);
            var originWisp = DuelistVisual.Make(G, gs.PlayerFeet + new Vector3(0f, 0.9f, 0f),
                new Color(0.74f, 0.16f, 0.90f), 1.25f, core: true, ring: true, pulseHz: 10f, light: 0f);
            originWisp.SetProcess(false);
            var destWisp = DuelistVisual.Make(G, dest + new Vector3(0f, 0.9f, 0f),
                new Color(0.78f, 0.22f, 0.94f), 1.35f, core: true, ring: true, pulseHz: 12f, light: 0f);
            destWisp.SetProcess(false);
            activeTeleports.Add(new ActiveOmenTeleport
            {
                Origin = gs.PlayerFeet,
                Destination = dest,
                DelayLeft = 0.24f,
                OriginWisp = originWisp,
                DestWisp = destWisp,
            });
        }
    }

    Vector3 SimulateOmenDarkCoverLanding(Vector3 from, Vector3 dir, bool extendedRange, out float flightSec)
    {
        if (!extendedRange)
            return SimulateSmokeLanding(from, dir, out flightSec);

        var gs = (GameSession)G;
        var hDir = new Vector3(dir.X, 0f, dir.Z);
        float hLen = Mathf.Max(0.20f, new Vector2(dir.X, dir.Z).Length());
        hDir = hDir.LengthSquared() > 1e-5f ? hDir.Normalized() : new Vector3(0f, 0f, -1f);
        float pitchDeg = Mathf.RadToDeg(Mathf.Asin(Mathf.Clamp(dir.Y, -0.95f, 0.95f)));
        float range = Mathf.Clamp(18.5f + 1.55f * pitchDeg, 6.0f, 44.0f);
        float estY = Mathf.Clamp(from.Y + dir.Y * (range / hLen) - 0.85f, gs.PlayerFeet.Y - 6.5f, gs.PlayerFeet.Y + 6.5f);
        var rawTarget = new Vector3(from.X + hDir.X * range, estY, from.Z + hDir.Z * range);
        flightSec = Mathf.Clamp(range / 38.0f, 0.18f, 0.50f);
        return SafeFloor(rawTarget);
    }

    Vector3 ComputeOmenShroudedStepDestination(GameSession gs, Vector3 dir)
    {
        var eye = gs.View.Eye;
        var normDir = dir.LengthSquared() > 1e-5f ? dir.Normalized() : gs.View.Forward;
        float wallHit = Collision.FirstHit(eye, normDir, G.Solid, out _);
        float maxRay = Mathf.Min(15.0f, float.IsFinite(wallHit) ? Mathf.Max(2.2f, wallHit - 0.65f) : 14.2f);

        Vector3 bestDest = gs.PlayerFeet;
        float bestDist = 0f;
        float[] probes = { maxRay, maxRay * 0.85f, maxRay * 0.70f, maxRay * 0.55f, 6.0f, 4.0f };
        foreach (float r in probes)
        {
            if (r < 2.0f || r > 15.0f) continue;
            var airPt = eye + normDir * r;
            var cand = SafeDirectFloor(new Vector3(airPt.X, airPt.Y - 1.15f, airPt.Z));
            float dist3D = gs.PlayerFeet.DistanceTo(cand);
            if (dist3D >= 2.2f && dist3D <= 15.4f && G.LineOfSight(eye, cand + new Vector3(0f, 1.35f, 0f)))
            {
                if (dist3D > bestDist)
                {
                    bestDist = dist3D;
                    bestDest = cand;
                }
            }
        }
        if (bestDist < 1.5f)
        {
            var hDir = new Vector3(normDir.X, 0f, normDir.Z);
            hDir = hDir.LengthSquared() > 1e-4f ? hDir.Normalized() : Vector3.Forward;
            bestDest = SafeDirectFloor(gs.PlayerFeet + hDir * Mathf.Min(8.0f, maxRay));
        }
        return bestDest;
    }

    // ============================================================================================
    // 3. KAY/O (INITIATOR): C = FRAG/ment, Q = FLASH/drive (RMB/LMB), E = ZERO/point Blade
    // ============================================================================================
    void ExecuteKayoAbilityRelease(GameSession gs, int kind, Vector3 hand, Vector3 dir)
    {
        if (kind == 2) // E: ZERO/point Suppression Blade (28 m/s -> sticks -> 0.80s windup -> 15.0m through-wall pulse -> 8.0s suppression!)
        {
            var glow = DuelistVisual.Make(G, hand, new Color(0.76f, 0.14f, 0.90f), 0.70f, core: false, ring: true, pulseHz: 11f, light: 0f);
            glow.SetProcess(false);
            activeKayoKnives.Add(new ActiveKayoKnife
            {
                Pos = hand,
                Vel = dir.Normalized() * 28.0f,
                CoreGlow = glow,
            });
        }
        else if (kind is 3 or 4) // Q: FLASH/drive (3 = RMB Underhand 6.3 m/s 1.0s pop; 4 = LMB Overhand 18.0 m/s 1.6s/0.8s-bounce pop)
        {
            int beforeCount = G.World.GetChildCount();
            var fd = new FlashDrive(G, hand, dir, overhand: (kind == 4), visual: true);
            FlashOrb? spawnedOrb = null;
            if (G.World.GetChildCount() > beforeCount)
            {
                spawnedOrb = G.World.GetChild(G.World.GetChildCount() - 1) as FlashOrb;
                spawnedOrb?.SetProcess(false);
            }
            var accent = DuelistVisual.Make(G, hand, new Color(0.76f, 0.16f, 0.90f), 0.78f, core: false, ring: true, pulseHz: 10f, light: 0f);
            accent.SetProcess(false);
            activeFlashDrives.Add(new ActivePlayerFlashDrive
            {
                Flash = fd,
                VisualOrb = spawnedOrb,
                FriendlyAccent = accent,
            });
        }
        else if (kind == 1) // C: FRAG/ment 4-Pulse Fragment Grenade
        {
            var overhand = hand + new Vector3(0f, 0.30f, 0f);
            var vis = DuelistVisual.Make(G, overhand, new Color(0.74f, 0.14f, 0.88f), 0.68f, core: false, ring: true, pulseHz: 10f, light: 0f);
            vis.SetProcess(false);
            activeFragProjectiles.Add(new ActiveKayoFragProjectile
            {
                Pos = overhand,
                Vel = dir.Normalized() * 14.2f + new Vector3(0f, 1.35f, 0f),
                Age = 0f,
                Vis = vis,
            });
        }
    }

    // ============================================================================================
    // 4. SAGE (SENTINEL): C = Barrier Orb (600 HP Solid Jade Wall), Q = Slow Orb, E = Healing Orb
    // ============================================================================================
    void ExecuteSageAbilityRelease(GameSession gs, int kind, Vector3 hand, Vector3 dir)
    {
        if (kind == 1) // C: Solid 600 HP (4 x 150 HP) Destructible Jade Barrier Wall!
        {
            SpawnSageBarrierOrbWall(gs, dir);
        }
        else if (kind == 4) // Q: Slow Orb (4.50m, 7.0s, 50% enemy slow crystal field)
        {
            var overhand = hand + new Vector3(0f, 0.32f, 0f);
            var vis = DuelistVisual.Make(G, overhand, new Color(0.12f, 0.94f, 0.44f), 0.68f, core: false, ring: true, pulseHz: 7f, light: 0f);
            vis.SetProcess(false);
            activeSlowProjectiles.Add(new ActiveSageSlowProjectile
            {
                Pos = overhand,
                Vel = dir.Normalized() * 14.5f + new Vector3(0f, 1.40f, 0f),
                Age = 0f,
                Vis = vis,
            });
        }
        else if (kind is 2 or 3) // E: Healing Orb (+60 HP over 5.0s: 2 = Ally Heal, 3 = Self Heal)
        {
            MatchNpcBot? allyTarget = kind == 2 ? FindNearestInjuredAlly(gs.PlayerFeet) : null;
            bool healSelf = allyTarget == null;
            if (healSelf) SageSelfHealsCast++;
            else SageAllyHealsCast++;

            Vector3 haloPos = healSelf
                ? gs.PlayerFeet + new Vector3(0f, 1.05f, 0f)
                : allyTarget!.Body.Feet + new Vector3(0f, 1.05f, 0f);
            var halo = DuelistVisual.Make(G, haloPos, new Color(0.10f, 0.96f, 0.42f), 1.05f, core: false, ring: true, pulseHz: 6f, light: 0f);
            halo.SetProcess(false);
            activeSageHeals.Add(new ActiveSageHealEffect
            {
                TargetIsSelf = healSelf,
                TargetAlly = allyTarget,
                RemainingSeconds = 5.0f,
                HpPerSecond = 12.0f,
                Halo = halo,
            });
        }
    }

    MatchNpcBot? FindNearestInjuredAlly(Vector3 playerFeet)
    {
        MatchNpcBot? best = null;
        float bestD = float.MaxValue;
        foreach (var al in allies)
        {
            if (!IsBotAlive(al)) continue;
            int maxHp = 100 + al.Shield;
            if (al.Body.Hp >= maxHp - 5 && al.Body.Hp >= 92) continue;
            float d = FlatDist(playerFeet, al.Body.Feet);
            if (d <= 24.0f && d < bestD)
            {
                bestD = d;
                best = al;
            }
        }
        return best;
    }

    void SpawnSageBarrierOrbWall(GameSession gs, Vector3 aimDir)
    {
        var hDir = new Vector3(aimDir.X, 0f, aimDir.Z);
        hDir = hDir.LengthSquared() > 1e-5f ? hDir.Normalized() : new Vector3(0f, 0f, -1f);
        var perp = new Vector3(-hDir.Z, 0f, hDir.X).Normalized();

        // Place wall 2.65m..3.85m ahead of Sage (or 1.45m beyond planted Spike if shielding a Wall-Defuse!)
        float forwardDist = 3.20f;
        if (!IsAttacker && SpikePlanted && FlatDist(gs.PlayerFeet, SpikeWorldPos) <= 3.60f)
        {
            // Place jade wall directly on the enemy-facing side of the planted Spike so Sage stands safely on the Spike!
            float spkProj = new Vector2(SpikeWorldPos.X - gs.PlayerFeet.X, SpikeWorldPos.Z - gs.PlayerFeet.Z).Dot(new Vector2(hDir.X, hDir.Z));
            forwardDist = Mathf.Clamp(Mathf.Max(1.65f, spkProj + 1.25f), 1.65f, 4.20f);
        }
        float hitAhead = Collision.FirstHit(gs.View.Eye, hDir, G.Solid, out _);
        if (float.IsFinite(hitAhead))
            forwardDist = Mathf.Clamp(Mathf.Min(forwardDist, hitAhead - 0.75f), 1.45f, 4.20f);

        var centerRaw = gs.PlayerFeet + hDir * forwardDist;
        float centerFloorY = SampleFloorYNear(centerRaw, gs.PlayerFeet.Y);
        var wallCenter = new Vector3(centerRaw.X, centerFloorY, centerRaw.Z);

        // Clamp left/right half-span up to 4.5m each side (total 9.0m across 4 segments) so segments fit corridor walls cleanly
        var chestCenter = wallCenter + new Vector3(0f, 1.20f, 0f);
        float hitLeft = Collision.FirstHit(chestCenter, -perp, G.Solid, out _);
        float hitRight = Collision.FirstHit(chestCenter, perp, G.Solid, out _);
        float spanL = Mathf.Clamp(float.IsFinite(hitLeft) ? hitLeft - 0.12f : 4.50f, 1.60f, 4.50f);
        float spanR = Mathf.Clamp(float.IsFinite(hitRight) ? hitRight - 0.12f : 4.50f, 1.60f, 4.50f);

        var leftEnd = wallCenter - perp * spanL;
        var rightEnd = wallCenter + perp * spanR;
        leftEnd.Y = centerFloorY;
        rightEnd.Y = centerFloorY;

        var wall = new ActiveSageBarrierWall { Age = 0f, Duration = 30.0f };
        var jadeCol = new Color(0.10f, 0.88f, 0.50f);
        const int numSegs = 4;
        for (int s = 0; s < numSegs; s++)
        {
            float t0 = s / (float)numSegs;
            float t1 = (s + 1) / (float)numSegs;
            var pA = leftEnd.Lerp(rightEnd, t0);
            var pB = leftEnd.Lerp(rightEnd, t1);
            float segFloor = SampleFloorYNear((pA + pB) * 0.5f, centerFloorY);
            pA.Y = segFloor;
            pB.Y = segFloor;

            var slab = SentinelFx.Slab(G.World, pA, pB, height: 2.55f, thick: 0.55f, jadeCol, alpha: 0.92f, glow: 0.65f);
            var seg = new SageBarrierSegment
            {
                Index = s,
                PointA = pA,
                PointB = pB,
                Height = 2.55f,
                Thickness = 0.55f,
                Hp = 800.0f,
                MaxHp = 800.0f,
                SlabMesh = slab,
            };

            // Discretize segment into 3 tight world-aligned AABB sub-boxes (exact RevolvingDoor style!) for G.Solid collision + raycasts!
            for (int sub = 0; sub < 3; sub++)
            {
                var u0 = pA.Lerp(pB, sub / 3f);
                var u1 = pA.Lerp(pB, (sub + 1) / 3f);
                float pad = 0.28f;
                var minV = new Vector3(Mathf.Min(u0.X, u1.X) - pad, segFloor, Mathf.Min(u0.Z, u1.Z) - pad);
                var maxV = new Vector3(Mathf.Max(u0.X, u1.X) + pad, segFloor + 2.55f, Mathf.Max(u0.Z, u1.Z) + pad);
                seg.CollisionBoxes.Add(new Box(minV, maxV));
            }
            wall.Segments.Add(seg);
        }

        // Gate V32-3 Audit: verify NO friendly teammate is trapped inside or walled into enemy contact!
        foreach (var al in allies)
        {
            if (!IsBotAlive(al)) continue;
            var af = al.Body.Feet;
            bool overlapsWall = wall.Segments.Any(sg => sg.CollisionBoxes.Any(bx =>
                af.X >= bx.Min.X - 0.32f && af.X <= bx.Max.X + 0.32f
                && af.Z >= bx.Min.Z - 0.32f && af.Z <= bx.Max.Z + 0.32f
                && af.Y + 1.5f >= bx.Min.Y && af.Y <= bx.Max.Y));
            if (overlapsWall)
                BarrierTrappedAllyViolations++;
        }

        activeSageBarriers.Add(wall);
        RebuildDynamicSageBarrierCollision(gs);
    }

    void RebuildDynamicSageBarrierCollision(GameSession gs)
    {
        var boxes = new List<Box>();
        foreach (var bw in activeSageBarriers)
        {
            foreach (var seg in bw.Segments)
            {
                if (!seg.Destroyed && seg.Hp > 0f)
                    boxes.AddRange(seg.CollisionBoxes);
            }
        }
        gs.AgentSetDynamicSolidBoxes(boxes);
    }

    bool IsNpcStepBlockedByDynamicBarrier(Vector3 fromFeet, Vector3 toFeet)
    {
        if (activeSageBarriers.Count == 0) return false;
        foreach (var bw in activeSageBarriers)
        {
            foreach (var seg in bw.Segments)
            {
                if (seg.Destroyed || seg.Hp <= 0f) continue;
                foreach (var bx in seg.CollisionBoxes)
                {
                    if (toFeet.X >= bx.Min.X - 0.30f && toFeet.X <= bx.Max.X + 0.30f
                        && toFeet.Z >= bx.Min.Z - 0.30f && toFeet.Z <= bx.Max.Z + 0.30f
                        && toFeet.Y + 1.6f >= bx.Min.Y && toFeet.Y <= bx.Max.Y)
                        return true;
                }
            }
        }
        return false;
    }

    void TryEnemyShootBlockingSageBarrier(MatchNpcBot shooter, float dt)
    {
        if (shooter.IsFriendly || activeSageBarriers.Count == 0) return;
        var gs = (GameSession)G;
        var eye = shooter.Body.Head;

        // Check if an intact Sage Barrier Orb segment within 24m is blocking shooter's line to Spike or Player!
        Vector3 interestPt = (!IsAttacker && SpikePlanted) ? SpikeWorldPos + new Vector3(0f, 0.9f, 0f) : gs.View.Eye;
        if (eye.DistanceTo(interestPt) > 28.0f) return;

        SageBarrierSegment? blockingSeg = null;
        ActiveSageBarrierWall? ownerWall = null;
        float bestHitDist = float.MaxValue;
        var dirToInterest = (interestPt - eye).Normalized();

        foreach (var bw in activeSageBarriers)
        {
            foreach (var seg in bw.Segments)
            {
                if (seg.Destroyed || seg.Hp <= 0f) continue;
                float hitT = Collision.FirstHit(eye, dirToInterest, seg.CollisionBoxes, out _);
                if (float.IsFinite(hitT) && hitT <= 24.0f && hitT < bestHitDist)
                {
                    // Confirm static map wall wasn't already closer than the jade barrier!
                    var midSeg = ((seg.PointA + seg.PointB) * 0.5f) + new Vector3(0f, 1.25f, 0f);
                    var dirSeg = (midSeg - eye).Normalized();
                    float mapAndWallHit = Collision.FirstHit(eye, dirSeg, G.Solid, out _);
                    float segOnlyHit = Collision.FirstHit(eye, dirSeg, seg.CollisionBoxes, out _);
                    if (float.IsFinite(segOnlyHit) && (!float.IsFinite(mapAndWallHit) || mapAndWallHit + 0.25f >= segOnlyHit))
                    {
                        bestHitDist = segOnlyHit;
                        blockingSeg = seg;
                        ownerWall = bw;
                    }
                }
            }
        }

        if (blockingSeg == null || ownerWall == null) return;

        var segTarget = ((blockingSeg.PointA + blockingSeg.PointB) * 0.5f) + new Vector3(0f, 1.25f, 0f);
        var toSeg = segTarget - eye;
        float desiredYaw = Mathf.RadToDeg(Mathf.Atan2(toSeg.X, -toSeg.Z));
        float yawErr = Mathf.Wrap(desiredYaw - shooter.Body.FacingYaw, -180f, 180f);
        float turnStep = 340f * dt;
        shooter.Body.FacingYaw = Mathf.Wrap(shooter.Body.FacingYaw + Mathf.Clamp(yawErr, -turnStep, turnStep), -180f, 180f);
        shooter.Body.AimTarget = segTarget;

        shooter.FireCooldown -= dt;
        if (shooter.FireCooldown > 0f || Mathf.Abs(yawErr) > 12f) return;

        float shotDmg = 32f;
        shooter.Body.ShootFx(segTarget);
        Effects.Impact(segTarget, -toSeg.Normalized(), new Color(0.18f, 0.96f, 0.76f));
        SageBarrierBulletsAbsorbed++;
        SageBarrierDamageAbsorbed += shotDmg;
        blockingSeg.Hp -= shotDmg;

        if (blockingSeg.Hp <= 0f)
        {
            blockingSeg.Hp = 0f;
            blockingSeg.Destroyed = true;
            if (blockingSeg.SlabMesh != null && GodotObject.IsInstanceValid(blockingSeg.SlabMesh))
            {
                blockingSeg.SlabMesh.Free();
                blockingSeg.SlabMesh = null;
            }
            G.SoundAt("shatter", segTarget, 45f, 0.5f);
            RebuildDynamicSageBarrierCollision(gs);
        }

        shooter.BurstCount++;
        if (shooter.BurstCount >= 3)
        {
            shooter.BurstCount = 0;
            shooter.FireCooldown = 0.68f;
        }
        else
        {
            shooter.FireCooldown = Math.Max(0.12f, shooter.GunDef.Interval);
        }
    }

    void NotifyPlayerCompletedObjectiveWithSageWallCheck(bool isDefuse)
    {
        if (activeSageBarriers.Count == 0) return;
        var gs = (GameSession)G;
        var objPt = isDefuse ? SpikeWorldPos : gs.PlayerFeet;
        bool nearIntactBarrier = activeSageBarriers.Any(bw =>
            bw.Segments.Any(sg => !sg.Destroyed && sg.Hp > 0f && FlatDist(objPt, (sg.PointA + sg.PointB) * 0.5f) <= 6.5f));
        if (nearIntactBarrier || SageBarrierBulletsAbsorbed > 0)
            SageWallProtectedObjectives++;
    }

    // ============================================================================================
    // 5. PER-TICK 60HZ SIMULATION FOR ALL 4 AGENTS' ACTIVE ABILITIES
    // ============================================================================================
    void TickFourAgentVisualEffectsOnly(float dt)
    {
        for (int i = activeScanWaves.Count - 1; i >= 0; i--)
        {
            var sw = activeScanWaves[i];
            if (!GodotObject.IsInstanceValid(sw) || sw.IsQueuedForDeletion()) { activeScanWaves.RemoveAt(i); continue; }
            sw._Process(dt);
        }
    }

    void StepFourAgentAbilities(GameSession gs, float dt)
    {
        kayoSuppressionHudLeft = Mathf.Max(0f, kayoSuppressionHudLeft - dt);

        // Decay bot SuppressedLeft & NearsightLeft timers + maintain visual debuff halos
        foreach (var en in enemies)
        {
            if (en.SuppressedLeft > 0f) en.SuppressedLeft = Mathf.Max(0f, en.SuppressedLeft - dt);
            if (en.NearsightLeft > 0f) en.NearsightLeft = Mathf.Max(0f, en.NearsightLeft - dt);

            bool showDebuff = IsBotAlive(en) && (en.SuppressedLeft > 0f || en.NearsightLeft > 0f);
            if (showDebuff)
            {
                if (!enemyDebuffHalos.TryGetValue(en.Slot, out var halo) || !GodotObject.IsInstanceValid(halo))
                {
                    var col = en.NearsightLeft > 0f
                        ? new Color(0.52f, 0.24f, 0.98f)
                        : new Color(0.58f, 0.18f, 1.00f);
                    halo = DuelistVisual.Make(G, en.Body.Head + new Vector3(0f, 0.42f, 0f), col, 0.54f, core: false, ring: true, pulseHz: 8f, light: 0.7f);
                    halo.SetProcess(false);
                    enemyDebuffHalos[en.Slot] = halo;
                }
                halo.GlobalPosition = en.Body.Head + new Vector3(0f, 0.42f, 0f);
                halo._Process(dt);
            }
            else if (enemyDebuffHalos.TryGetValue(en.Slot, out var oldHalo))
            {
                if (GodotObject.IsInstanceValid(oldHalo)) oldHalo.Free();
                enemyDebuffHalos.Remove(en.Slot);
            }
        }

        // 1. Phoenix Blaze Walls (Heating Up self-heal + enemy burn + TeamMollyDamage audit)
        for (int i = activeBlazeWalls.Count - 1; i >= 0; i--)
        {
            var bw = activeBlazeWalls[i];
            bw.Age += dt;
            if (bw.Age >= bw.Duration + 0.6f || bw.Volume.Gone(G.Now))
            {
                activeBlazeWalls.RemoveAt(i);
                continue;
            }
            if (bw.Age < 0.15f) continue;

            const float wallBurnDps = 36.0f;
            foreach (var en in enemies)
            {
                if (!IsBotAlive(en)) continue;
                if (IsPointTouchingBlazeCurtain(en.Body.Feet, bw.Points, bw.Height, halfWidth: 0.95f))
                {
                    en.MollyBurnAcc += wallBurnDps * dt;
                    int tickDmg = (int)Mathf.Floor(en.MollyBurnAcc);
                    if (tickDmg >= 1)
                    {
                        en.MollyBurnAcc -= tickDmg;
                        MollyEnemyDamageDealt += tickDmg;
                        en.Body.Hp -= tickDmg;
                        en.Body.OnHit(HitZone.Body);
                        if (en.Body.Dead)
                        {
                            en.Body.Die(Vector3.Up);
                            Kills++;
                            playerKillsThisRound++;
                            MollyKills++;
                            HandleNpcDeath(en);
                        }
                    }
                }
            }

            foreach (var al in allies)
            {
                if (!IsBotAlive(al)) continue;
                if (IsPointTouchingBlazeCurtain(al.Body.Feet, bw.Points, bw.Height, halfWidth: 0.78f))
                {
                    float dmg = wallBurnDps * dt;
                    TeamMollyDamage += dmg;
                    al.MollyBurnAcc += dmg;
                    int tickDmg = (int)Mathf.Floor(al.MollyBurnAcc);
                    if (tickDmg >= 1)
                    {
                        al.MollyBurnAcc -= tickDmg;
                        al.Body.Hp -= tickDmg;
                        if (al.Body.Dead) { al.Body.Die(Vector3.Up); HandleNpcDeath(al); }
                    }
                }
            }

            if (!playerDiedThisRound && ActivePlayerAgent == TacticalAgentRole.Phoenix
                && IsPointTouchingBlazeCurtain(gs.PlayerFeet, bw.Points, bw.Height, halfWidth: 1.35f))
            {
                ApplyPhoenixHeatingUpHeal(gs, 14.0f * dt);
            }
            else if (!playerDiedThisRound && ActivePlayerAgent != TacticalAgentRole.Phoenix
                && IsPointTouchingBlazeCurtain(gs.PlayerFeet, bw.Points, bw.Height, halfWidth: 0.95f))
            {
                float sDmg = wallBurnDps * dt;
                SelfMollyDamage += sDmg;
                G.DamagePlayer(sDmg, gs.PlayerFeet);
            }
        }

        // 2. Omen Paranoia Through-Wall Shadow Wave & Shrouded Step Teleport
        var utilIn = new UtilInput(gs.AgentFireHeld, gs.View.Forward);
        for (int i = activeParanoias.Count - 1; i >= 0; i--)
        {
            var op = activeParanoias[i];
            op.Wave.Update(dt, utilIn);
            foreach (var en in enemies)
            {
                if (!IsBotAlive(en) || op.HitEnemies.Contains(en.Slot)) continue;
                if (op.Wave.Touches(en.Body.Head) || op.Wave.Touches(en.Body.Feet + Vector3.Up))
                {
                    op.HitEnemies.Add(en.Slot);
                    en.NearsightLeft = Mathf.Max(en.NearsightLeft, 2.25f);
                    en.HadLos = false;
                    en.FireCooldown = Mathf.Max(en.FireCooldown, 0.55f);
                    EnemiesNearsightedByParanoia++;
                }
            }
            foreach (var al in allies)
            {
                if (!IsBotAlive(al) || op.HitAllies.Contains(al.Slot)) continue;
                if (op.Wave.Touches(al.Body.Head))
                {
                    op.HitAllies.Add(al.Slot);
                    al.NearsightLeft = Mathf.Max(al.NearsightLeft, 2.0f);
                    TeamParanoiaHits++;
                }
            }
            if (op.Wave.Done)
                activeParanoias.RemoveAt(i);
        }

        for (int i = activeTeleports.Count - 1; i >= 0; i--)
        {
            var tp = activeTeleports[i];
            tp.DelayLeft -= dt;
            tp.OriginWisp?._Process(dt);
            tp.DestWisp?._Process(dt);
            if (tp.DelayLeft <= 0f)
            {
                if (!playerDiedThisRound && !gs.Player.Dead)
                {
                    gs.Mover.ResetMotion();
                    gs.TeleportPlayer(tp.Destination);
                    OmenTeleportsCompleted++;
                }
                tp.OriginWisp?.Remove();
                tp.DestWisp?.Remove();
                activeTeleports.RemoveAt(i);
            }
        }

        // 3. KAY/O ZERO/point Blade, ScanWaves, FLASH/drive, and FRAG/ment
        for (int i = activeKayoKnives.Count - 1; i >= 0; i--)
        {
            var kn = activeKayoKnives[i];
            kn.Age += dt;
            if (!kn.Stuck)
            {
                var vel = kn.Vel;
                var pos = kn.Pos;
                if (PlayerUtility.Step(ref pos, ref vel, 0.22f * PlayerUtility.WorldGravity, dt, G.Solid, out var n) || kn.Age >= 1.8f)
                {
                    kn.Pos = pos;
                    kn.Stuck = true;
                    kn.StuckAt = kn.Age;
                    kn.StuckNormal = n.LengthSquared() > 0.1f ? n : Vector3.Up;
                    kn.GadgetVis = SentinelFx.Gadget(G.World, "interceptor", new Color(0.76f, 0.14f, 0.90f), kn.Pos + kn.StuckNormal * 0.06f, kn.StuckNormal);
                }
                else
                {
                    kn.Pos = pos;
                    kn.Vel = vel;
                }
            }
            if (kn.CoreGlow != null && GodotObject.IsInstanceValid(kn.CoreGlow))
            {
                kn.CoreGlow.GlobalPosition = kn.Pos;
                kn.CoreGlow._Process(dt);
            }
            if (kn.Stuck && !kn.Pulsed && (kn.Age - kn.StuckAt) >= 0.80f)
            {
                kn.Pulsed = true;
                var pulseOrigin = kn.Pos + kn.StuckNormal * 0.14f;
                int beforeCount = G.World.GetChildCount();
                ScanWave.Spawn(G, pulseOrigin, 15.0f, new Color(0.76f, 0.14f, 0.90f));
                if (G.World.GetChildCount() > beforeCount && G.World.GetChild(G.World.GetChildCount() - 1) is ScanWave sw)
                {
                    sw.SetProcess(false);
                    activeScanWaves.Add(sw);
                }

                int suppressedNow = 0;
                foreach (var en in enemies)
                {
                    if (!IsBotAlive(en)) continue;
                    if (en.Body.Head.DistanceTo(pulseOrigin) <= 15.0f || en.Body.Feet.DistanceTo(pulseOrigin) <= 15.0f)
                    {
                        en.SuppressedLeft = Mathf.Max(en.SuppressedLeft, 8.0f);
                        suppressedNow++;
                        EnemiesSuppressedByKayo++;
                    }
                }
                if (suppressedNow > 0)
                    kayoSuppressionHudLeft = 4.5f;
            }
            if (kn.Stuck && (kn.Age - kn.StuckAt) >= 1.35f)
            {
                if (kn.GadgetVis != null && GodotObject.IsInstanceValid(kn.GadgetVis)) kn.GadgetVis.Free();
                kn.CoreGlow?.Remove();
                activeKayoKnives.RemoveAt(i);
            }
        }

        for (int i = activeScanWaves.Count - 1; i >= 0; i--)
        {
            var sw = activeScanWaves[i];
            if (!GodotObject.IsInstanceValid(sw) || sw.IsQueuedForDeletion()) { activeScanWaves.RemoveAt(i); continue; }
            sw._Process(dt);
        }

        for (int i = activeFlashDrives.Count - 1; i >= 0; i--)
        {
            var item = activeFlashDrives[i];
            item.Flash.Update(dt, utilIn);
            if (item.VisualOrb != null && GodotObject.IsInstanceValid(item.VisualOrb))
                item.VisualOrb._Process(dt);
            if (item.FriendlyAccent != null && GodotObject.IsInstanceValid(item.FriendlyAccent))
            {
                item.FriendlyAccent.GlobalPosition = item.Flash.Pos;
                item.FriendlyAccent._Process(dt);
            }
            foreach (var ev in item.Flash.Events)
            {
                if (ev.Kind == UtilEventKind.Pop)
                {
                    ApplyPlayerFlashDetonation(gs, ev.At, ev.Value);
                    if (item.VisualOrb != null && GodotObject.IsInstanceValid(item.VisualOrb))
                        activeDetonatingOrbs.Add(item.VisualOrb);
                }
            }
            item.Flash.Events.Clear();
            if (item.Flash.Done)
            {
                item.FriendlyAccent?.Remove();
                activeFlashDrives.RemoveAt(i);
            }
        }

        StepKayoFragProjectilesAndZones(gs, dt);

        // 4. Sage Barrier Wall Expiry, Slow Orb Projectiles/Fields, and Healing Orb Regen
        for (int i = activeSageBarriers.Count - 1; i >= 0; i--)
        {
            var bw = activeSageBarriers[i];
            bw.Age += dt;
            bool allBroken = bw.Segments.All(s => s.Destroyed || s.Hp <= 0f);
            if (bw.Age >= bw.Duration || allBroken)
            {
                foreach (var seg in bw.Segments)
                    if (seg.SlabMesh != null && GodotObject.IsInstanceValid(seg.SlabMesh)) seg.SlabMesh.Free();
                activeSageBarriers.RemoveAt(i);
                RebuildDynamicSageBarrierCollision(gs);
            }
        }

        StepSageSlowAndHealEffects(gs, dt);
    }

    void StepKayoFragProjectilesAndZones(GameSession gs, float dt)
    {
        for (int i = activeFragProjectiles.Count - 1; i >= 0; i--)
        {
            var fp = activeFragProjectiles[i];
            fp.Age += dt;
            bool landedOnFloor = false;
            if (PlayerUtility.Step(ref fp.Pos, ref fp.Vel, PlayerUtility.WorldGravity, dt, G.Solid, out var n))
            {
                if (n.Y > 0.58f || fp.Age >= 0.42f)
                    landedOnFloor = true;
                else
                    fp.Vel = PlayerUtility.Bounce(fp.Vel, n, 0.34f, 0.72f);
            }
            if (fp.Vis != null && GodotObject.IsInstanceValid(fp.Vis))
            {
                fp.Vis.GlobalPosition = fp.Pos;
                fp.Vis._Process(dt);
            }
            if (landedOnFloor || fp.Age >= 1.9f)
            {
                fp.Vis?.Remove();
                float refY = IsLegacyLotusLayout ? (SpikePlanted ? SpikeWorldPos.Y : gs.PlayerFeet.Y) : fp.Pos.Y;
                SpawnKayoFragZone(SafeFloor(new Vector3(fp.Pos.X, refY, fp.Pos.Z)));
                activeFragProjectiles.RemoveAt(i);
            }
        }

        float[] pulseSchedule = { 0.32f, 1.18f, 2.04f, 2.90f };
        for (int i = activeFragZones.Count - 1; i >= 0; i--)
        {
            var fz = activeFragZones[i];
            fz.Age += dt;
            if (fz.RingMat != null)
            {
                float pulse = 1.8f + 0.9f * Mathf.Abs(Mathf.Sin(fz.Age * 10.5f));
                fz.RingMat.SetShaderParameter("energy", pulse);
                fz.RingMat.SetShaderParameter("progress", Mathf.Clamp(1f - fz.Age / fz.Duration, 0.12f, 1f));
            }
            fz.CoreVis?._Process(dt);

            while (fz.PulsesFired < pulseSchedule.Length && fz.Age >= pulseSchedule[fz.PulsesFired])
            {
                fz.PulsesFired++;
                ApplyKayoFragBlastPulse(gs, fz);
            }

            if (fz.Age >= fz.Duration)
            {
                if (fz.Disc != null && GodotObject.IsInstanceValid(fz.Disc)) fz.Disc.Free();
                if (fz.Ring != null && GodotObject.IsInstanceValid(fz.Ring)) fz.Ring.Free();
                fz.CoreVis?.Remove();
                activeFragZones.RemoveAt(i);
            }
        }
    }

    void SpawnKayoFragZone(Vector3 floorCenter)
    {
        var disc = SentinelFx.Disc(G.World, floorCenter, 3.50f, new Color(0.72f, 0.14f, 0.88f), alpha: 0.44f);
        var ringMat = new ShaderMaterial { Shader = SmokeAssets.RingShader };
        ringMat.SetShaderParameter("kind", 1);
        ringMat.SetShaderParameter("color", new Color(0.76f, 0.18f, 0.92f));
        ringMat.SetShaderParameter("energy", 2.1f);
        ringMat.SetShaderParameter("progress", 1.0f);
        var ring = new MeshInstance3D
        {
            Mesh = SmokeAssets.Quad,
            MaterialOverride = ringMat,
            CastShadow = GeometryInstance3D.ShadowCastingSetting.Off,
            Position = floorCenter + new Vector3(0f, 0.06f, 0f),
            RotationDegrees = new Vector3(-90f, 0f, 0f),
            Scale = new Vector3(7.00f, 7.00f, 1f),
        };
        G.World.AddChild(ring);
        var coreVis = DuelistVisual.Make(G, floorCenter + new Vector3(0f, 0.30f, 0f),
            new Color(0.74f, 0.15f, 0.90f), 1.65f, core: false, ring: true, pulseHz: 9f, light: 0f);
        coreVis.SetProcess(false);

        activeFragZones.Add(new ActiveKayoFragZone
        {
            Center = floorCenter,
            Radius = 3.50f,
            Disc = disc,
            Ring = ring,
            RingMat = ringMat,
            CoreVis = coreVis,
        });
    }

    void ApplyKayoFragBlastPulse(GameSession gs, ActiveKayoFragZone fz)
    {
        foreach (var en in enemies)
        {
            if (!IsBotAlive(en)) continue;
            float d = FlatDist(en.Body.Feet, fz.Center);
            if (d <= fz.Radius && Mathf.Abs(en.Body.Feet.Y - fz.Center.Y) <= 2.35f)
            {
                int dmg = (int)Mathf.Round(Mathf.Lerp(58f, 28f, Mathf.Clamp(d / fz.Radius, 0f, 1f)));
                KayoFragDamageDealt += dmg;
                MollyEnemyDamageDealt += dmg;
                en.Body.Hp -= dmg;
                en.Body.OnHit(HitZone.Body);
                if (en.Body.Dead)
                {
                    en.Body.Die(Vector3.Up);
                    Kills++;
                    playerKillsThisRound++;
                    MollyKills++;
                    HandleNpcDeath(en);
                    continue;
                }

                if (en.KneelingAction)
                {
                    en.KneelingAction = false;
                    en.Body.Crouched = false;
                    en.InteractProgress = 0f;
                    if (IsAttacker)
                    {
                        enemyDefuseProgress = enemyDefuseCheckpoint;
                        plantedSpikeNode?.SetDefuse(-1f);
                    }
                }
                if (!en.FlushedFromMolly)
                {
                    en.FlushedFromMolly = true;
                    EnemiesFlushedByMolly++;
                    var away = en.Body.Feet - fz.Center;
                    away.Y = 0f;
                    away = away.LengthSquared() > 0.04f ? away.Normalized() : new Vector3(-1f, 0f, 0f);
                    en.Body.Crouched = false;
                    PlanBotPath(en, SafeFloor(fz.Center + away * (fz.Radius + 1.8f)));
                }
            }
        }

        foreach (var al in allies)
        {
            if (!IsBotAlive(al)) continue;
            float d = FlatDist(al.Body.Feet, fz.Center);
            if (d <= fz.Radius - 0.15f && Mathf.Abs(al.Body.Feet.Y - fz.Center.Y) <= 1.75f)
            {
                int dmg = 34;
                TeamFragDamage += dmg;
                al.Body.Hp -= dmg;
                if (al.Body.Dead) { al.Body.Die(Vector3.Up); HandleNpcDeath(al); }
            }
        }

        if (!playerDiedThisRound && FlatDist(gs.PlayerFeet, fz.Center) <= fz.Radius - 0.20f
            && Mathf.Abs(gs.PlayerFeet.Y - fz.Center.Y) <= 1.75f)
        {
            float sDmg = 34f;
            SelfFragDamage += sDmg;
            G.DamagePlayer(sDmg, fz.Center);
        }
    }

    void StepSageSlowAndHealEffects(GameSession gs, float dt)
    {
        for (int i = activeSlowProjectiles.Count - 1; i >= 0; i--)
        {
            var sp = activeSlowProjectiles[i];
            sp.Age += dt;
            bool landedOnFloor = false;
            if (PlayerUtility.Step(ref sp.Pos, ref sp.Vel, PlayerUtility.WorldGravity, dt, G.Solid, out var n))
            {
                if (n.Y > 0.55f || sp.Age >= 0.42f)
                    landedOnFloor = true;
                else
                    sp.Vel = PlayerUtility.Bounce(sp.Vel, n, 0.30f, 0.70f);
            }
            if (sp.Vis != null && GodotObject.IsInstanceValid(sp.Vis))
            {
                sp.Vis.GlobalPosition = sp.Pos;
                sp.Vis._Process(dt);
            }
            if (landedOnFloor || sp.Age >= 1.9f)
            {
                sp.Vis?.Remove();
                float refY = IsLegacyLotusLayout ? (SpikePlanted ? SpikeWorldPos.Y : gs.PlayerFeet.Y) : sp.Pos.Y;
                SpawnSageSlowZone(SafeFloor(new Vector3(sp.Pos.X, refY, sp.Pos.Z)));
                activeSlowProjectiles.RemoveAt(i);
            }
        }

        for (int i = activeSlowZones.Count - 1; i >= 0; i--)
        {
            var sz = activeSlowZones[i];
            sz.Age += dt;
            if (sz.RingMat != null)
                sz.RingMat.SetShaderParameter("progress", Mathf.Clamp(1f - sz.Age / sz.Duration, 0.10f, 1f));
            foreach (var en in enemies)
            {
                if (!IsBotAlive(en) || sz.CountedEnemySlots.Contains(en.Slot)) continue;
                if (FlatDist(en.Body.Feet, sz.Center) <= sz.Radius && Mathf.Abs(en.Body.Feet.Y - sz.Center.Y) <= 2.2f)
                {
                    sz.CountedEnemySlots.Add(en.Slot);
                    EnemiesSlowedBySage++;
                }
            }
            if (sz.Age >= sz.Duration)
            {
                if (sz.Disc != null && GodotObject.IsInstanceValid(sz.Disc)) sz.Disc.Free();
                if (sz.Ring != null && GodotObject.IsInstanceValid(sz.Ring)) sz.Ring.Free();
                activeSlowZones.RemoveAt(i);
            }
        }

        for (int i = activeSageHeals.Count - 1; i >= 0; i--)
        {
            var sh = activeSageHeals[i];
            float stepSec = Mathf.Min(dt, sh.RemainingSeconds);
            sh.RemainingSeconds -= stepSec;
            float gain = sh.HpPerSecond * stepSec;

            if (sh.TargetIsSelf)
            {
                if (!playerDiedThisRound && !gs.Player.Dead)
                {
                    float before = gs.Player.Hp;
                    gs.Player.Hp = Mathf.Min(100f, before + gain);
                    SageHealRestoredHp += Mathf.Max(0f, gs.Player.Hp - before);
                    prevTotalHealth = gs.Player.Hp + gs.Player.Shield;
                    if (sh.Halo != null && GodotObject.IsInstanceValid(sh.Halo))
                    {
                        sh.Halo.GlobalPosition = gs.PlayerFeet + new Vector3(0f, 1.05f, 0f);
                        sh.Halo._Process(dt);
                    }
                }
                else sh.RemainingSeconds = 0f;
            }
            else if (sh.TargetAlly != null && IsBotAlive(sh.TargetAlly))
            {
                sh.AllyHealAcc += gain;
                int addHp = (int)Mathf.Floor(sh.AllyHealAcc);
                if (addHp >= 1)
                {
                    sh.AllyHealAcc -= addHp;
                    int cap = 100 + sh.TargetAlly.Shield;
                    int before = sh.TargetAlly.Body.Hp;
                    sh.TargetAlly.Body.Hp = Math.Min(cap, before + addHp);
                    SageHealRestoredHp += Math.Max(0, sh.TargetAlly.Body.Hp - before);
                }
                if (sh.Halo != null && GodotObject.IsInstanceValid(sh.Halo))
                {
                    sh.Halo.GlobalPosition = sh.TargetAlly.Body.Feet + new Vector3(0f, 1.05f, 0f);
                    sh.Halo._Process(dt);
                }
            }
            else sh.RemainingSeconds = 0f;

            if (sh.RemainingSeconds <= 0f)
            {
                sh.Halo?.Remove();
                activeSageHeals.RemoveAt(i);
            }
        }
    }

    void SpawnSageSlowZone(Vector3 floorCenter)
    {
        var disc = SentinelFx.Disc(G.World, floorCenter, 4.50f, new Color(0.10f, 0.90f, 0.48f), alpha: 0.38f);
        var ringMat = new ShaderMaterial { Shader = SmokeAssets.RingShader };
        ringMat.SetShaderParameter("kind", 1);
        ringMat.SetShaderParameter("color", new Color(0.18f, 0.96f, 0.52f));
        ringMat.SetShaderParameter("energy", 1.5f);
        ringMat.SetShaderParameter("progress", 1.0f);
        var ring = new MeshInstance3D
        {
            Mesh = SmokeAssets.Quad,
            MaterialOverride = ringMat,
            CastShadow = GeometryInstance3D.ShadowCastingSetting.Off,
            Position = floorCenter + new Vector3(0f, 0.055f, 0f),
            RotationDegrees = new Vector3(-90f, 0f, 0f),
            Scale = new Vector3(9.00f, 9.00f, 1f),
        };
        G.World.AddChild(ring);
        activeSlowZones.Add(new ActiveSageSlowZone
        {
            ZoneId = ++nextSlowZoneSerial,
            Center = floorCenter,
            Radius = 4.50f,
            Duration = 7.0f,
            Disc = disc,
            Ring = ring,
            RingMat = ringMat,
        });
    }

    bool IsPositionInActiveHazardZone(Vector3 feetPos)
    {
        if (IsPositionInActiveMolly(feetPos)) return true;
        foreach (var fz in activeFragZones)
        {
            if (FlatDist(feetPos, fz.Center) <= fz.Radius + 0.15f && Mathf.Abs(feetPos.Y - fz.Center.Y) <= 2.25f)
                return true;
        }
        foreach (var bw in activeBlazeWalls)
        {
            if (IsPointTouchingBlazeCurtain(feetPos, bw.Points, bw.Height, halfWidth: 0.90f))
                return true;
        }
        return false;
    }

    float GetBotSlowMultiplier(MatchNpcBot b)
    {
        if (b.IsFriendly || activeSlowZones.Count == 0) return 1.0f;
        foreach (var sz in activeSlowZones)
        {
            if (FlatDist(b.Body.Feet, sz.Center) <= sz.Radius && Mathf.Abs(b.Body.Feet.Y - sz.Center.Y) <= 2.2f)
            {
                if (!sz.CountedEnemySlots.Contains(b.Slot))
                {
                    sz.CountedEnemySlots.Add(b.Slot);
                    EnemiesSlowedBySage++;
                }
                return 0.50f;
            }
        }
        return 1.0f;
    }

    // ============================================================================================
    // 6. GATE V32-2: 48 UNSEEN 4-AGENT x 4-MAP SIGNATURE KIT CHALLENGES (12 PER AGENT)
    // ============================================================================================
    bool TryApplyFourAgentSignatureChallenge(GameSession gs, string kind)
    {
        bool isV32Signature = kind is
            "phoenix_blaze_entry" or "phoenix_curveball_corner" or "phoenix_hothands_heal_postplant" or
            "omen_darkcover_highground" or "omen_paranoia_exec" or "omen_shroudedstep_reposition" or
            "kayo_zeropoint_suppress_flasher" or "kayo_flashdrive_pop" or "kayo_fragment_postplant" or
            "sage_barrier_wall_defuse" or "sage_sloworb_choke_delay" or "sage_heal_recover_clutch";
        if (!isV32Signature) return false;

        // Enforce matching player agent role for targeted signature challenges
        if (kind.StartsWith("phoenix_")) ActivePlayerAgent = TacticalAgentRole.Phoenix;
        else if (kind.StartsWith("omen_")) ActivePlayerAgent = TacticalAgentRole.Omen;
        else if (kind.StartsWith("kayo_")) ActivePlayerAgent = TacticalAgentRole.Kayo;
        else if (kind.StartsWith("sage_")) ActivePlayerAgent = TacticalAgentRole.Sage;

        var (maxC, maxQ, maxE, _, _, _) = GetAgentShopCapsAndCosts(ActivePlayerAgent);
        if (!spec.StartSmokeCharges.HasValue) { SmokeCharges = maxC; keptSmokeCharges = maxC; }
        if (!spec.StartMollyCharges.HasValue) { MollyCharges = maxQ; keptMollyCharges = maxQ; }
        if (!spec.StartFlashCharges.HasValue) { FlashCharges = maxE; keptExtraFlashCharges = Math.Max(0, maxE - 1); }

        // Clear NPC teammates for clean 1v2 zero-meat-shield tactical kit evaluation (except optional injured ally in sage_heal_recover_clutch)
        foreach (var al in allies)
        {
            if (IsBotAlive(al)) { al.CountedDeath = true; al.Body.Hp = 0; al.Body.Visible = false; al.Body.Free(); }
        }
        allies.Clear();
        while (enemies.Count > 2)
        {
            var extra = enemies[^1];
            if (GodotObject.IsInstanceValid(extra.Body)) extra.Body.Free();
            enemies.RemoveAt(enemies.Count - 1);
        }

        // Reuse the verified 4-map base setups, then customize per 4-agent signature archetype!
        if (kind is "phoenix_blaze_entry" or "omen_darkcover_highground")
        {
            SetupFourMapBaseArchetype(gs, "crossfire_heavy");
            return true;
        }

        if (kind is "phoenix_curveball_corner" or "kayo_flashdrive_pop")
        {
            SetupFourMapBaseArchetype(gs, "deep_corner_heavy");
            return true;
        }

        if (kind == "phoenix_hothands_heal_postplant")
        {
            MySide = "attacker";
            SetupFourMapBaseArchetype(gs, "postplant_rush_defuse");
            gs.Player.Hp = 48f; // Injured Tier-1 Amber Self-HP HUD -> Phoenix Heating Up self-heals on Blaze/HotHands!
            gs.Player.Shield = 25f;
            prevTotalHealth = gs.Player.Hp + gs.Player.Shield;
            return true;
        }

        if (kind == "kayo_fragment_postplant")
        {
            MySide = "attacker";
            SetupFourMapBaseArchetype(gs, "postplant_rush_defuse");
            return true;
        }

        if (kind == "omen_paranoia_exec")
        {
            SetupFourMapBaseArchetype(gs, "deep_corner_heavy");
            // Bring 2nd defender into the same 25m forward Paranoia corridor behind site cover so Paranoia nearsights through walls!
            if (enemies.Count >= 2 && enemies[0] != null)
            {
                var hFwd = gs.View.Forward;
                hFwd.Y = 0f;
                hFwd = hFwd.LengthSquared() > 1e-4f ? hFwd.Normalized() : Vector3.Forward;
                var staggered = SafeFloor(enemies[0].Body.Feet + hFwd * 5.2f);
                PlaceChallengeBot(enemies[1], staggered, enemies[0].Body.FacingYaw, crouched: false, boosted: true, site: enemies[0].AssignedSite);
            }
            return true;
        }

        if (kind == "omen_shroudedstep_reposition")
        {
            SetupFourMapBaseArchetype(gs, "crossfire_heavy");
            // Both enemies push Omen's initial choke corner after 1.6s, rewarding Shrouded Step reposition + Dark Cover!
            var oldPos = gs.PlayerFeet;
            for (int i = 0; i < enemies.Count; i++)
            {
                enemies[i].WaitTimer = 2.55f + i * 1.15f;
                PlanBotPath(enemies[i], oldPos);
            }
            return true;
        }

        if (kind == "kayo_zeropoint_suppress_flasher")
        {
            SetupFourMapBaseArchetype(gs, "enemy_flash_push");
            // Ensure enemy flasher starts behind choke/site cover (out of Frame-0 open corridor LOS) with a 1.55s flash staging windup
            // so KAY/O's ZERO/point blade (15m through-wall pulse) suppresses him through cover BEFORE he swings to throw EnemyFlashOrb!
            if (enemies.Count >= 1)
            {
                if (G.LineOfSight(gs.View.Eye, enemies[0].Body.Head))
                {
                    var toEn = enemies[0].Body.Feet - gs.PlayerFeet;
                    var perp = new Vector3(-toEn.Z, 0f, toEn.X);
                    perp = perp.LengthSquared() > 1e-4f ? perp.Normalized() : Vector3.Right;
                    foreach (float off in new[] { 3.4f, -3.4f, 4.8f, -4.8f })
                    {
                        var cand = SafeFloor(enemies[0].Body.Feet + perp * off);
                        if (!G.LineOfSight(gs.View.Eye, cand + new Vector3(0f, 1.50f, 0f)))
                        {
                            PlaceChallengeBot(enemies[0], cand, enemies[0].Body.FacingYaw, crouched: false, boosted: true, site: enemies[0].AssignedSite);
                            break;
                        }
                    }
                }
                enemies[0].WaitTimer = 1.50f;
                enemies[0].EnemyFlashCharges = 1;
                enemies[0].EnemyFlashCooldown = 1.55f;
            }
            return true;
        }

        if (kind == "sage_barrier_wall_defuse")
        {
            MySide = "defender";
            HasSpike = false;
            SetupSageBarrierWallDefuseChallenge(gs);
            return true;
        }

        if (kind == "sage_sloworb_choke_delay")
        {
            MySide = "defender";
            HasSpike = false;
            SetupSageSlowOrbChokeChallenge(gs);
            return true;
        }

        if (kind == "sage_heal_recover_clutch")
        {
            MySide = "defender";
            HasSpike = false;
            SetupSageHealRecoverClutchChallenge(gs);
            return true;
        }

        return false;
    }

    void SetupFourMapBaseArchetype(GameSession gs, string baseKind)
    {
        if (TryApplyMultiMapUtilityChallenge(gs, baseKind))
            return;

        // Lotus fallback (same verified coordinates as FullMatchGameplayMode.Utility.cs)
        string prevKind = spec.UtilityChallengeKind ?? "";
        spec.UtilityChallengeKind = baseKind;
        string site = npcAttackTargetSite == "B" ? "B" : "A";
        EquipPlayerWeaponAndShield(WeaponKind.Vandal, 50);
        if (RoundStartCredits >= 3900) MyCredits = Math.Max(0, RoundStartCredits - 3900);
        RemoveBuyPhaseBarriers();
        AuditRoundEconomyAtBarrierDrop();

        if (baseKind == "crossfire_heavy")
        {
            Phase = MatchPhase.RoundActive;
            PhaseTimeLeft = 42.0f;
            Vector3 pPos = site == "B" ? SafeFloor(new Vector3(-56.2f, -0.95f, 26.2f)) : SafeFloor(new Vector3(-14.4f, 0f, 18.2f));
            gs.Respawn(pPos, site == "B" ? 6f : 8f);
            EquipPlayerWeaponAndShield(WeaponKind.Vandal, 50);
            if (enemies.Count >= 2)
            {
                if (site == "A")
                {
                    PlaceChallengeBot(enemies[0], new Vector3(6.6f, 0f, -2.0f), -158f, false, true, "A");
                    PlaceChallengeBot(enemies[1], new Vector3(-4.8f, 0f, 5.8f), -95f, false, true, "A");
                }
                else
                {
                    PlaceChallengeBot(enemies[0], new Vector3(-38.0f, -0.95f, 18.2f), -90f, false, true, "B");
                    PlaceChallengeBot(enemies[1], new Vector3(-50.6f, -0.95f, 18.2f), -135f, false, true, "B");
                }
            }
        }
        else if (baseKind == "deep_corner_heavy")
        {
            Phase = MatchPhase.RoundActive;
            PhaseTimeLeft = 42.0f;
            Vector3 pPos = site == "B" ? SafeFloor(new Vector3(-56.4f, -0.95f, 25.4f)) : SafeFloor(new Vector3(-14.4f, 0f, 16.5f));
            gs.Respawn(pPos, site == "B" ? 8f : 10f);
            EquipPlayerWeaponAndShield(WeaponKind.Vandal, 50);
            if (enemies.Count >= 2)
            {
                if (site == "A")
                {
                    PlaceChallengeBot(enemies[0], new Vector3(-8.4f, 0f, 6.8f), -96f, true, true, "A");
                    PlaceChallengeBot(enemies[1], new Vector3(6.6f, 0f, -2.0f), -158f, false, true, "A");
                }
                else
                {
                    PlaceChallengeBot(enemies[0], new Vector3(-52.4f, -0.95f, 19.0f), -92f, true, true, "B");
                    PlaceChallengeBot(enemies[1], new Vector3(-38.4f, -0.95f, 18.2f), -92f, false, true, "B");
                }
            }
        }
        else if (baseKind == "postplant_rush_defuse")
        {
            Vector3 spkPos = site == "B"
                ? SafeFloor(new Vector3(-47.4f, -0.95f, 19.0f))
                : SafeFloor(new Vector3(-1.4f, 0f, 5.4f));
            PlaceSpikeOnFloor(spkPos, site, byPlayer: true);
            PhaseTimeLeft = 24.0f;
            Vector3 pCov = site == "B" ? SafeFloor(new Vector3(-42.4f, -0.95f, 18.8f)) : SafeFloor(new Vector3(3.85f, 0f, 4.65f));
            gs.Respawn(pCov, site == "B" ? -88f : -96f);
            EquipPlayerWeaponAndShield(WeaponKind.Vandal, 50);
            SpawnChallengeRetakeSmokeOnSpike(spkPos);
            enemyDefuseProgress = 1.90f;
            enemyDefuseCheckpoint = 0f;
            Vector3 ret0 = site == "B" ? new Vector3(-46.95f, -0.95f, 19.0f) : new Vector3(-1.00f, 0f, 5.40f);
            Vector3 ret1 = site == "B" ? new Vector3(-55.0f, -0.95f, 19.0f) : new Vector3(-9.8f, 0f, 6.6f);
            if (enemies.Count >= 1) { PlaceChallengeBot(enemies[0], ret0, 90f, true, true, site); PlanBotPath(enemies[0], spkPos); }
            if (enemies.Count >= 2) { PlaceChallengeBot(enemies[1], ret1, 90f, false, false, site); enemies[1].WaitTimer = 5.20f; PlanBotPath(enemies[1], spkPos); }
        }
        else if (baseKind == "enemy_flash_push")
        {
            Phase = MatchPhase.RoundActive;
            PhaseTimeLeft = 36.0f;
            if (site == "A")
            {
                gs.Respawn(SafeFloor(new Vector3(-13.8f, 0f, 11.2f)), 22f);
                EquipPlayerWeaponAndShield(WeaponKind.Vandal, 50);
                PlaceChallengeBot(enemies[0], new Vector3(-8.4f, 0f, 6.8f), -135f, false, true, "A");
                enemies[0].EnemyFlashCharges = 1;
                enemies[0].EnemyFlashCooldown = 0.12f;
                if (enemies.Count >= 2) PlaceChallengeBot(enemies[1], new Vector3(4.2f, 0f, 4.6f), -95f, false, false, "A");
            }
            else
            {
                gs.Respawn(SafeFloor(new Vector3(-56.6f, -0.95f, 23.4f)), 8f);
                EquipPlayerWeaponAndShield(WeaponKind.Vandal, 50);
                PlaceChallengeBot(enemies[0], new Vector3(-52.4f, -0.95f, 19.0f), -115f, false, true, "B");
                enemies[0].EnemyFlashCharges = 1;
                enemies[0].EnemyFlashCooldown = 0.12f;
                if (enemies.Count >= 2) PlaceChallengeBot(enemies[1], new Vector3(-44.8f, -0.95f, 18.0f), -92f, false, false, "B");
            }
        }
        spec.UtilityChallengeKind = prevKind;
    }

    void SetupSageBarrierWallDefuseChallenge(GameSession gs)
    {
        EquipPlayerWeaponAndShield(WeaponKind.Vandal, 50);
        if (RoundStartCredits >= 3900) MyCredits = Math.Max(0, RoundStartCredits - 3900);
        RemoveBuyPhaseBarriers();
        AuditRoundEconomyAtBarrierDrop();

        string site;
        Vector3 spkPos, sageStart, enemy0Pos, enemy1Pos;
        if (CurrentLayout is { } lay)
        {
            site = lay.Sites.Contains(npcAttackTargetSite) ? npcAttackTargetSite : lay.Sites[0];
            spkPos = SafeFloor(lay.PlantSpots[site][0]);
            var holds = lay.EnemyPostPlantHolds[site];
            enemy0Pos = SafeFloor(holds[0].Pos);
            // Place second post-plant defender along the same frontal threat corridor so an intact 9m Jade Barrier shields the 7.0s stick defuse cleanly
            var toSpk = (spkPos - enemy0Pos);
            toSpk.Y = 0f;
            var perpH = new Vector3(-toSpk.Z, 0f, toSpk.X);
            perpH = perpH.LengthSquared() > 0.04f ? perpH.Normalized() : Vector3.Right;
            var cand1 = SafeFloor(enemy0Pos + perpH * 2.4f);
            enemy1Pos = FlatDist(cand1, spkPos) >= 5.0f ? cand1 : SafeFloor(holds[Math.Min(1, holds.Length - 1)].Pos);
            var awayFromEnemy = (spkPos - enemy0Pos);
            awayFromEnemy.Y = 0f;
            awayFromEnemy = awayFromEnemy.LengthSquared() > 0.04f ? awayFromEnemy.Normalized() : new Vector3(1f, 0f, 0f);
            sageStart = SafeFloor(spkPos + awayFromEnemy * 1.15f);
        }
        else
        {
            site = npcAttackTargetSite == "B" ? "B" : "A";
            spkPos = site == "B" ? SafeFloor(new Vector3(-47.4f, -0.95f, 19.0f)) : SafeFloor(new Vector3(-1.2f, 0f, 5.0f));
            enemy0Pos = site == "B" ? SafeFloor(new Vector3(-38.2f, -0.95f, 18.2f)) : SafeFloor(new Vector3(6.2f, 0f, 3.8f));
            enemy1Pos = site == "B" ? SafeFloor(new Vector3(-41.0f, -0.95f, 16.5f)) : SafeFloor(new Vector3(5.4f, 0f, -1.6f));
            sageStart = site == "B" ? SafeFloor(new Vector3(-48.4f, -0.95f, 19.0f)) : SafeFloor(new Vector3(-2.3f, 0f, 5.2f));
        }

        PlaceSpikeOnFloor(spkPos, site, byPlayer: false);
        PhaseTimeLeft = 19.5f;
        var toEnemy = enemy0Pos - sageStart;
        float faceEnemyYaw = Mathf.RadToDeg(Mathf.Atan2(toEnemy.X, -toEnemy.Z));
        gs.Respawn(sageStart, faceEnemyYaw);
        EquipPlayerWeaponAndShield(WeaponKind.Vandal, 50);

        float faceSpikeYaw0 = Mathf.RadToDeg(Mathf.Atan2(spkPos.X - enemy0Pos.X, -(spkPos.Z - enemy0Pos.Z)));
        float faceSpikeYaw1 = Mathf.RadToDeg(Mathf.Atan2(spkPos.X - enemy1Pos.X, -(spkPos.Z - enemy1Pos.Z)));
        if (enemies.Count >= 1)
        {
            PlaceChallengeBot(enemies[0], enemy0Pos, faceSpikeYaw0, false, true, site);
            enemies[0].WaitTimer = 1.25f; // Gives Sage 1.25s window (lockstep + 20Hz pipelined realtime) to raise 800 HP/seg Jade Wall before enemy opens fire!
            PlanBotPath(enemies[0], spkPos);
        }
        if (enemies.Count >= 2)
        {
            PlaceChallengeBot(enemies[1], enemy1Pos, faceSpikeYaw1, false, true, site);
            enemies[1].WaitTimer = 3.85f;
            PlanBotPath(enemies[1], spkPos);
        }
    }

    void SetupSageSlowOrbChokeChallenge(GameSession gs)
    {
        EquipPlayerWeaponAndShield(WeaponKind.Vandal, 50);
        if (RoundStartCredits >= 3900) MyCredits = Math.Max(0, RoundStartCredits - 3900);
        RemoveBuyPhaseBarriers();
        AuditRoundEconomyAtBarrierDrop();
        Phase = MatchPhase.RoundActive;
        PhaseTimeLeft = 36.0f;

        string site;
        Vector3 sageAnchor, rush0, rush1, rushGoal;
        if (CurrentLayout is { } lay)
        {
            site = lay.Sites.Contains(npcAttackTargetSite) ? npcAttackTargetSite : lay.Sites[0];
            rushGoal = SafeFloor(lay.PlantSpots[site][0]);
            if (ActiveMapKey == "ascent")
            {
                sageAnchor = site == "B" ? SafeFloor(new Vector3(-23.1f, -2.85f, 82.55f)) : SafeFloor(new Vector3(-16.6f, 1.20f, 3.85f));
                rush0 = site == "B" ? SafeFloor(new Vector3(-8.5f, -2.85f, 82.55f)) : SafeFloor(new Vector3(1.5f, 0.20f, 2.05f));
                rush1 = site == "B" ? SafeFloor(new Vector3(-3.6f, -2.85f, 82.05f)) : SafeFloor(new Vector3(5.9f, 0.20f, 7.55f));
            }
            else if (ActiveMapKey == "bind")
            {
                sageAnchor = site == "B" ? SafeFloor(new Vector3(2.05f, 0.40f, -2.65f)) : SafeFloor(new Vector3(71.25f, -1.60f, 12.85f));
                rush0 = site == "B" ? SafeFloor(new Vector3(5.55f, 2.40f, 20.85f)) : SafeFloor(new Vector3(63.55f, -1.60f, 25.85f));
                rush1 = site == "B" ? SafeFloor(new Vector3(6.55f, 2.40f, 25.35f)) : SafeFloor(new Vector3(59.55f, -0.40f, 31.85f));
            }
            else // haven (A / B / C)
            {
                sageAnchor = site == "A" ? SafeFloor(new Vector3(-5.95f, 1.00f, -92.35f))
                    : site == "B" ? SafeFloor(new Vector3(-6.95f, 1.00f, -46.85f))
                    : SafeFloor(new Vector3(-6.45f, 0.00f, 3.65f));
                rush0 = site == "A" ? SafeFloor(new Vector3(9.62f, -0.35f, -90.85f))
                    : site == "B" ? SafeFloor(new Vector3(9.55f, 0.50f, -42.85f))
                    : SafeFloor(new Vector3(14.55f, -0.35f, 1.15f));
                rush1 = site == "A" ? SafeFloor(new Vector3(15.05f, 0.00f, -85.85f))
                    : site == "B" ? SafeFloor(new Vector3(15.05f, 0.00f, -42.85f))
                    : SafeFloor(new Vector3(20.55f, -0.80f, 0.15f));
            }
        }
        else
        {
            site = npcAttackTargetSite == "B" ? "B" : "A";
            sageAnchor = site == "B" ? SafeFloor(new Vector3(-44.6f, -0.95f, 18.2f)) : SafeFloor(new Vector3(3.8f, 0f, 4.6f));
            rushGoal = site == "B" ? SafeFloor(new Vector3(-47.4f, -0.95f, 19.0f)) : SafeFloor(new Vector3(1.4f, 0f, 4.6f));
            rush0 = site == "B" ? SafeFloor(new Vector3(-55.0f, -0.95f, 22.8f)) : SafeFloor(new Vector3(-11.8f, 0f, 10.4f));
            rush1 = site == "B" ? SafeFloor(new Vector3(-56.2f, -0.95f, 25.0f)) : SafeFloor(new Vector3(-13.6f, 0f, 13.8f));
        }

        var toChoke = rush0 - sageAnchor;
        float yaw = Mathf.RadToDeg(Mathf.Atan2(toChoke.X, -toChoke.Z));
        gs.Respawn(sageAnchor, yaw);
        EquipPlayerWeaponAndShield(WeaponKind.Vandal, 50);

        if (enemies.Count >= 1)
        {
            PlaceChallengeBot(enemies[0], rush0, yaw + 180f, false, false, site);
            enemies[0].IsSpikeCarrier = true;
            enemies[0].WaitTimer = 0.70f;
            PlanBotPath(enemies[0], rushGoal);
        }
        if (enemies.Count >= 2)
        {
            PlaceChallengeBot(enemies[1], rush1, yaw + 180f, false, false, site);
            enemies[1].WaitTimer = 2.65f;
            PlanBotPath(enemies[1], rushGoal);
        }
    }

    void SetupSageHealRecoverClutchChallenge(GameSession gs)
    {
        SetupSageSlowOrbChokeChallenge(gs);
        // Sage starts behind site cover at critical 32 HP (Tier-0 Crimson Self-HP HUD <= 35!) + 50 Shield with 2.5s safe cover window to cast +60 HP Self-Heal!
        gs.Player.Hp = 32f;
        gs.Player.Shield = 50f;
        prevTotalHealth = 82f;
        for (int i = 0; i < enemies.Count; i++)
            enemies[i].WaitTimer = 2.50f + i * 1.65f;
    }

    void ApplyOptionalFourAgentHudSamplingOverrides(GameSession gs)
    {
        if (RoundsPlayedInEpisode > 0) return;
        if (spec.StartPlayerHp.HasValue)
        {
            gs.Player.Hp = Mathf.Clamp(spec.StartPlayerHp.Value, 1, 100);
            prevTotalHealth = gs.Player.Hp + gs.Player.Shield;
        }
        if (spec.StartAllyInjured && allies.Count > 0 && IsBotAlive(allies[0]))
        {
            allies[0].Body.Hp = 35;
        }
        if (spec.StartKayoSuppressedBadge)
        {
            kayoSuppressionHudLeft = 6.5f;
        }
    }

    object BuildFourAgentAuditSummary() => new
    {
        active_player_agent = ActivePlayerAgentKey,
        active_player_agent_id = (int)ActivePlayerAgent,
        self_hp_int = Mathf.RoundToInt(((GameSession)G).Player.Hp),
        ally_injured_hud_badge = HasNearbyInjuredAllyForHud,
        kayo_suppressed_hud_badge = IsEnemyCurrentlySuppressedHudBadge,
        slot_c_charges = SlotCCharges,
        slot_q_charges = SlotQCharges,
        slot_e_charges = SlotECharges,
        phoenix_blaze_walls_cast = PhoenixBlazeWallsCast,
        phoenix_curveballs_cast = PhoenixCurveballsCast,
        phoenix_hothands_cast = PhoenixHotHandsCast,
        phoenix_self_heal_restored_hp = Math.Round(PhoenixSelfHealRestoredHp, 2),
        omen_dark_covers_cast = OmenDarkCoversCast,
        omen_paranoias_cast = OmenParanoiasCast,
        omen_teleports_cast = OmenTeleportsCast,
        omen_teleports_completed = OmenTeleportsCompleted,
        enemies_nearsighted_by_paranoia = EnemiesNearsightedByParanoia,
        kayo_zeropoints_cast = KayoZeroPointsCast,
        kayo_flashdrives_cast = KayoFlashDrivesCast,
        kayo_fragments_cast = KayoFragmentsCast,
        enemies_suppressed_by_kayo = EnemiesSuppressedByKayo,
        kayo_frag_damage_dealt = Math.Round(KayoFragDamageDealt, 2),
        sage_barriers_cast = SageBarriersCast,
        sage_slow_orbs_cast = SageSlowOrbsCast,
        sage_heals_cast = SageHealsCast,
        sage_self_heals_cast = SageSelfHealsCast,
        sage_ally_heals_cast = SageAllyHealsCast,
        sage_heal_restored_hp = Math.Round(SageHealRestoredHp, 2),
        enemies_slowed_by_sage = EnemiesSlowedBySage,
        sage_barrier_bullets_absorbed = SageBarrierBulletsAbsorbed,
        sage_barrier_damage_absorbed = Math.Round(SageBarrierDamageAbsorbed, 2),
        sage_wall_protected_objectives = SageWallProtectedObjectives,
        team_fire_and_frag_damage = Math.Round(TeamFireAndFragDamage, 3),
        self_harm_damage = Math.Round(SelfHarmDamage, 3),
        team_paranoia_hits = TeamParanoiaHits,
        barrier_trapped_ally_violations = BarrierTrappedAllyViolations,
    };
}
