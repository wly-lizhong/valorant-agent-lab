using Godot;
using CaValAim.Core;
using CaValAim.Game;
using CaValAim.Game.Bots;
using CaValAim.Game.Fx;
using CaValAim.Maps;
using CaValAim.Modes;
using CaValAim.World;
using System.Text.Json;

namespace CaValAim.AgentLab;

public enum MatchPhase
{
    BuyPhase = 0,
    RoundActive = 1,
    PostPlant = 2,
    Settlement = 3,
}

public sealed class FullMatchSpec
{
    public int TeamSize { get; set; } = 3;                 // 3v3 default (supports 5v5)
    public int RoundsToWin { get; set; } = 13;             // First to 13 (BO24 + OT)
    public int HalftimeAfter { get; set; } = 12;           // Swap sides after Round 12
    public string StartingSide { get; set; } = "auto";     // "attacker" | "defender" | "auto" (seed parity)
    public int EnemyTier { get; set; } = 2;                // Tier 1..2 live-fire duelists
    public int AllyTier { get; set; } = 1;                 // Allies fight & trade, calibrated so Player is decisive
    public float BuyPhaseS { get; set; } = 2.6f;           // 52 policy steps @ 20Hz: ample time to buy & walk to barrier
    public float RoundTimeS { get; set; } = 52.0f;         // Regulation pre-plant round clock
    public float PostPlantTimeS { get; set; } = 42.0f;     // Post-plant Spike clock
    public float SettlementS { get; set; } = 0.90f;        // Inter-round scoreboard settlement banner

    // Optional initial state hooks ONLY for targeted multi-round / Gate-V29-3/4 evaluation starting states
    // (e.g., starting at 11:10 Round 22, or starting at Round 12 right before halftime swap, or testing specific unseen setups;
    // NEVER exposed to the Agent, which receives 0 external task parameters!)
    public int StartRoundNumber { get; set; } = 1;
    public int StartMyScore { get; set; } = 0;
    public int StartEnemyScore { get; set; } = 0;
    public int? StartMyCredits { get; set; }
    public int? StartEnemyCredits { get; set; }
    public string? StartPlayerWeapon { get; set; }         // "classic" | "sheriff" | "spectre" | "vandal"
    public int? StartPlayerShield { get; set; }            // 0 | 25 | 50
    public int MaxRoundsToPlay { get; set; } = 0;          // 0 = play full match until 13 wins (or OT win-by-2); >0 = bounded multi-round slice
    public string? ForceNpcTargetSite { get; set; }        // "A" | "B" | null (random per round)
    public string? ForceDefenseAllyStackSite { get; set; } // "A" | "B" | "split" | null (random per round)
    public int? ForcePlayerSpikeCarrier { get; set; }      // 1 = player carries, 0 = ally carries, null = stochastic
    public bool ForceEntryAllyEarlyAmbush { get; set; } = false; // For Gate V29-3 unseen casualty/dropped-spike takeover stress test
    public string? StartSpikePlantedSite { get; set; }     // "A" | "B" | null (fast PostPlant/Settlement HUD dataset coverage)
    public bool StartFriendlySpikeDropped { get; set; } = false; // Fast dropped-Spike HUD dataset coverage
    public string? UtilityChallengeKind { get; set; }      // "" | "crossfire_heavy" | "deep_corner_heavy" | "postplant_rush_defuse" | "enemy_flash_push" | "revolving_door_flank"
    public int? StartSmokeCharges { get; set; }            // Optional targeted test override (0..1)
    public int? StartMollyCharges { get; set; }            // Optional targeted test override (0..1)
    public int? StartFlashCharges { get; set; }            // Optional targeted test override (0..2)
    public string? MapKey { get; set; }                    // Quarantined C# world selector ("lotus"|"ascent"|"bind"|"haven"); NEVER exposed to Agent!
    public string? EvalNav3DScenario { get; set; }         // Quarantined Gate V31-2 3D nav/pre-aim setup; NEVER exposed to Agent!
    public string? PlayerAgentKey { get; set; }            // Quarantined C# role selector ("phoenix"|"omen"|"kayo"|"sage"|"auto"); NEVER exposed to Agent!
    public int? StartPlayerHp { get; set; }                // Quarantined HUD dataset sampling override (1..100); NEVER exposed to Agent!
    public bool StartAllyInjured { get; set; } = false;    // Quarantined HUD dataset sampling override; NEVER exposed to Agent!
    public bool StartKayoSuppressedBadge { get; set; } = false; // Quarantined HUD dataset sampling override; NEVER exposed to Agent!
}

/// <summary>
/// Stage v29/v30 Full-Match Autonomous BO24 Mode (`tactical_match` 10D & `tactical_utility_match` 11D).
/// Zero external RoundTaskIntent injection: a single continuous episode runs across BuyPhase -> RoundActive ->
/// PostPlant -> Settlement -> Next Round BuyPhase, including automatic Round-12 -> Round-13 Halftime Side Swap
/// and 12:12 Overtime, with full cross-round VALORANT economy, weapon/armor survivor persistence, 3v3/5v5
/// friendly-vs-enemy NPC combat, dropped-Spike pickup, fixed-hero 3-ability kit (Smoke C / Curveball E / HotHands Q),
/// enemy FlashOrb counter-play, and factual economy/fire/utility/halftime audit counters.
/// </summary>
public sealed partial class FullMatchGameplayMode : MovementMode
{
    public const float PlantDuration = 4.0f;
    public const float DefuseDuration = 7.0f;
    public const float HalfDefuseTime = 3.5f;
    public const float DefuseMaxRange = 1.85f;
    public const float DroppedSpikePickupRange = 2.20f;

    public static readonly Rect2 LotusSiteA = TacticalGameplayMode.LotusSiteA;
    public static readonly Rect2 LotusSiteB = TacticalGameplayMode.LotusSiteB;

    public sealed record FriendlyMinimapMarker(Vector3 Pos, bool Alive, bool HasSpike, bool InCombat, float DeathAge, float MaxDeathAge);

    sealed partial class MatchNpcBot
    {
        public required int Slot;
        public required bool IsFriendly;
        public required BotCharacter Body;
        public required BotSkill Skill;
        public required WeaponDef GunDef;
        public int Shield;
        public bool IsSpikeCarrier;
        public string AssignedSite = "A";
        public Vector3 AnchorPos;
        public float HoldYaw;
        public List<Vector3>? Path;
        public int PathIdx;
        public Vector3 PathGoal;
        public float WaitTimer;
        public float FireCooldown;
        public float ReactionLeft;
        public int BurstCount;
        public bool HadLos;
        public float CombatAlertTimer;
        public bool KneelingAction;
        public float InteractProgress;
        public bool CountedDeath;
        public float ReplanCooldown;
        public float SightCheckCooldown;
        public Vector3 CachedTargetEye;
        public MatchNpcBot? CachedNpcTarget;
        public bool CachedTargetIsPlayer;
        public float BlindLeft;
        public DuelistVisual? BlindHalo;
        public float MollyBurnAcc;
        public float TimeInMolly;
        public bool FlushedFromMolly;
        public int EnemyFlashCharges;
        public float EnemyFlashCooldown;
        public bool BoostedChallengeReaction;
        public TacticalAgentRole RoleArchetype;
        public float SuppressedLeft;
        public float NearsightLeft;
    }

    sealed class CasualMarker
    {
        public Vector3 Pos;
        public float Age;
        public const float Duration = 3.2f;
    }

    readonly AgentConfig config;
    MapSpot spot;
    FullMatchSpec spec = new();
    BotNav? navGrid;

    readonly List<MatchNpcBot> allies = new();
    readonly List<MatchNpcBot> enemies = new();
    readonly List<CasualMarker> friendlyDeaths = new();
    readonly List<Node3D> floorMarkers = new();
    readonly List<MeshInstance3D> barrierMeshes = new();
    SpikeFx? plantedSpikeNode;
    Node3D? droppedSpikeNode;

    // Persistent Cross-Round Match State
    public FullMatchSpec ActiveSpec => spec;
    public int RoundNumber { get; private set; } = 1;
    public int RoundsPlayedInEpisode { get; private set; } = 0;
    public int MyScore { get; private set; } = 0;
    public int EnemyScore { get; private set; } = 0;
    public string InitialSide { get; private set; } = "attacker";
    public string MySide { get; private set; } = "attacker"; // "attacker" | "defender"
    public bool IsAttacker => MySide == "attacker";
    public MatchPhase Phase { get; private set; } = MatchPhase.BuyPhase;
    public float PhaseTimeLeft { get; private set; } = 2.6f;

    // Economy & Equipment Persistence
    public int MyCredits { get; private set; } = 800;
    public int EnemyCredits { get; private set; } = 800;
    public int MyLossStreak { get; private set; } = 0;
    public int EnemyLossStreak { get; private set; } = 0;
    public WeaponKind KeptWeapon { get; private set; } = WeaponKind.Classic;
    public int KeptShield { get; private set; } = 0;
    public bool SurvivedLastRound { get; private set; } = false;
    public int RoundStartCredits { get; private set; } = 800;
    public WeaponKind RoundStartWeapon { get; private set; } = WeaponKind.Classic;
    public int RoundStartShield { get; private set; } = 0;
    int lastBuySlotApplied = 0;
    bool economyAuditedThisRound = false;

    // Active Round State
    public bool HasSpike { get; private set; }
    public bool FriendlySpikeDropped { get; private set; }
    public Vector3 DroppedSpikePos { get; private set; }
    bool enemySpikeDropped;
    Vector3 enemyDroppedSpikePos;
    public bool SpikePlanted { get; private set; }
    public bool SpikeDefused { get; private set; }
    public bool SpikeDetonated { get; private set; }
    public Vector3 SpikeWorldPos { get; private set; }
    public string PlantedSiteKey { get; private set; } = "";
    public bool InPlantZone { get; private set; }
    public bool InDefuseRange { get; private set; }
    public bool IsPlanting { get; private set; }
    public bool IsDefusing { get; private set; }
    public float PlantProgress { get; private set; }
    public float DefuseProgress { get; private set; }
    public float DefuseCheckpoint { get; private set; }
    float plantReleaseGrace = 0f;
    float defuseReleaseGrace = 0f;
    float enemyDefuseProgress = 0f;
    float enemyDefuseCheckpoint = 0f;
    public float RecentDamageFlash { get; private set; }
    public bool LastRoundWon { get; private set; }
    public string LastRoundOutcome { get; private set; } = "";
    public bool HalftimeSwappedThisRound { get; private set; }
    bool playerDiedThisRound;
    int playerKillsThisRound;
    float prevTotalHealth = 100f;
    float nextBeepAt;
    string npcAttackTargetSite = "A";
    string npcDefenseAllyStack = "split";

    // Match Termination
    public bool MatchEnded { get; private set; }
    public bool MatchWon { get; private set; }
    public string MatchOutcome { get; private set; } = "";

    // Factual Audit Counters (Quarantined strictly to Info(), NEVER rendered on HUD)
    public int TotalRoundsCompleted { get; private set; }
    public int TotalRoundsWon { get; private set; }
    public int AttackRoundsPlayed { get; private set; }
    public int AttackRoundsWon { get; private set; }
    public int DefenseRoundsPlayed { get; private set; }
    public int DefenseRoundsWon { get; private set; }
    public int HalftimeSwapCount { get; private set; }
    public bool HalftimeRound13Observed { get; private set; }
    public bool HalftimeRound13SideBehaviorValid { get; private set; }
    float round13MinDistToCorrectObjective = 999f;
    float round13MinDistToWrongSpawn = 999f;

    public int EconAuditedRounds { get; private set; }
    public int EconCompliantRounds { get; private set; }
    public int InvalidOrRedundantBuyAttempts { get; private set; }
    public int ValidBuysExecuted { get; private set; }
    public int KeptVandalPreservedCount { get; private set; }
    public int KeptVandalRebuyViolations { get; private set; }
    public int ForceBuyAudited { get; private set; }
    public int ForceBuyCompliant { get; private set; }
    public int EcoSaveAudited { get; private set; }
    public int EcoSaveCompliant { get; private set; }

    public int FriendlyFireHits { get; private set; }
    public int TotalStationaryShots { get; private set; }
    public int TotalMovingShots => MovingShots;
    readonly Dictionary<string, int> weaponShots = new() { ["classic"] = 0, ["sheriff"] = 0, ["spectre"] = 0, ["vandal"] = 0 };
    readonly Dictionary<string, int> weaponAccurateShots = new() { ["classic"] = 0, ["sheriff"] = 0, ["spectre"] = 0, ["vandal"] = 0 };
    readonly Dictionary<string, int> weaponKills = new() { ["classic"] = 0, ["sheriff"] = 0, ["spectre"] = 0, ["vandal"] = 0 };

    public int PlantsCompletedByPlayer { get; private set; }
    public int PlantsCompletedByTeam { get; private set; }
    public int DefusesCompletedByPlayer { get; private set; }
    public int DroppedSpikePickupsByPlayer { get; private set; }
    public int CrossMapRetakesTriggered { get; private set; }
    public int CrossMapRetakesWon { get; private set; }
    bool playerStartedOppositePlantedSite;
    readonly List<object> roundHistory = new();

    public bool CanFireNow => Phase is MatchPhase.RoundActive or MatchPhase.PostPlant;
    public WeaponKind CurrentPlayerWeapon => ((GameSession)G).Weapon?.Kind ?? WeaponKind.Classic;
    public int CurrentPlayerShield => Math.Max(0, (int)Math.Round(((GameSession)G).Player.Shield));
    public int AliveFriendlyCount => (playerDiedThisRound ? 0 : 1) + allies.Count(a => IsBotAlive(a));
    public int AliveEnemyCount => enemies.Count(e => IsBotAlive(e));
    public bool IsForceBuySituation =>
        RoundNumber == spec.HalftimeAfter
        || EnemyScore == spec.RoundsToWin - 1
        || RoundNumber > spec.HalftimeAfter * 2;

    public FullMatchGameplayMode(AgentConfig c)
    {
        config = c;
        spot = MapSpots.ByKey(c.Map);
        if (c.RequireRealMap && (!RealMap.IsComplete(spot.RealMapFolder)
            || MapAssets.Find(spot.RealMapFolder + "/collision.json") == null))
            throw new InvalidOperationException("Real map assets are required for tactical_match");
    }

    public override string Key => "agent_tactical_match";
    public override string Name => "Autonomous BO24 Tactical Match";
    public override string Description => "Zero-intent pure-screen BO24 match with halftime side swap & economy";
    public override bool Timed => false;
    public override bool SimulatesMatch => true;
    public override bool WeaponSlots => false;
    public override MapSpot? Map => spot;
    public override Vector3 StartFeet => new(-17.6f, 0f, 37.6f);
    public override float StartYaw => 0f;

    static readonly JsonSerializerOptions PascalOrCamelJson = new() { PropertyNameCaseInsensitive = true };

    public void ConfigureMatch(JsonElement specEl)
    {
        string raw = specEl.GetRawText();
        bool usesSnakeCase = System.Text.RegularExpressions.Regex.IsMatch(raw, "\"[a-z0-9]+_[a-z0-9_]+\"\\s*:");
        var parsed = JsonSerializer.Deserialize<FullMatchSpec>(raw, usesSnakeCase ? AgentConfig.Json : PascalOrCamelJson)
            ?? throw new ArgumentException("Invalid match_spec");
        parsed.TeamSize = Math.Clamp(parsed.TeamSize, 1, 5);
        parsed.RoundsToWin = Math.Clamp(parsed.RoundsToWin, 1, 20);
        parsed.HalftimeAfter = Math.Clamp(parsed.HalftimeAfter, 1, 24);
        parsed.EnemyTier = Math.Clamp(parsed.EnemyTier, 0, 4);
        parsed.AllyTier = Math.Clamp(parsed.AllyTier, 0, 4);
        parsed.BuyPhaseS = Mathf.Clamp(parsed.BuyPhaseS, 0.6f, 15.0f);
        parsed.RoundTimeS = Mathf.Clamp(parsed.RoundTimeS, 6.0f, 120.0f);
        parsed.PostPlantTimeS = Mathf.Clamp(parsed.PostPlantTimeS, 6.0f, 60.0f);
        parsed.SettlementS = Mathf.Clamp(parsed.SettlementS, 0.35f, 5.0f);
        spec = parsed;
    }

    static bool IsBotAlive(MatchNpcBot b) => GodotObject.IsInstanceValid(b.Body) && !b.Body.Dead;
    static float FlatDist(Vector3 a, Vector3 b) => new Vector2(a.X - b.X, a.Z - b.Z).Length();
    static string WeaponTag(WeaponKind k) => k switch
    {
        WeaponKind.Vandal => "vandal",
        WeaponKind.Spectre => "spectre",
        WeaponKind.Sheriff => "sheriff",
        _ => "classic",
    };
    static WeaponKind ParseWeaponTag(string? s) => (s ?? "").Trim().ToLowerInvariant() switch
    {
        "vandal" => WeaponKind.Vandal,
        "spectre" => WeaponKind.Spectre,
        "sheriff" => WeaponKind.Sheriff,
        _ => WeaponKind.Classic,
    };

    public static bool IsInsideRect(Vector3 feet, Rect2 r) =>
        feet.X >= r.Position.X && feet.X <= r.End.X && feet.Z >= r.Position.Y && feet.Z <= r.End.Y;

    public string WhichPlantZone(Vector3 feet) => WhichMultiMapPlantZone(feet);

    protected override void Setup() { }

    public void ResetMatch()
    {
        ClearRoundEntities();
        SyncActiveSpotWithSession();
        BuildBothSiteFloorBrackets();

        Shots = Hits = Kills = HeadHits = Deaths = Score = MovingShots = 0;
        TotalStationaryShots = FriendlyFireHits = 0;
        foreach (var k in weaponShots.Keys.ToArray())
        {
            weaponShots[k] = 0;
            weaponAccurateShots[k] = 0;
            weaponKills[k] = 0;
        }
        TotalRoundsCompleted = TotalRoundsWon = AttackRoundsPlayed = AttackRoundsWon = DefenseRoundsPlayed = DefenseRoundsWon = 0;
        HalftimeSwapCount = 0;
        HalftimeRound13Observed = false;
        HalftimeRound13SideBehaviorValid = true;
        EconAuditedRounds = EconCompliantRounds = InvalidOrRedundantBuyAttempts = ValidBuysExecuted = 0;
        KeptVandalPreservedCount = KeptVandalRebuyViolations = 0;
        ForceBuyAudited = ForceBuyCompliant = EcoSaveAudited = EcoSaveCompliant = 0;
        PlantsCompletedByPlayer = PlantsCompletedByTeam = DefusesCompletedByPlayer = DroppedSpikePickupsByPlayer = 0;
        CrossMapRetakesTriggered = CrossMapRetakesWon = 0;
        roundHistory.Clear();
        ResetUtilityMatchCounters();
        ResetMultiMapMatchCounters();
        ResetAudioBeliefMatchCounters();
        InitMatchFourAgentRole();

        MatchEnded = MatchWon = false;
        MatchOutcome = "";
        LastRoundWon = false;
        LastRoundOutcome = "";
        RoundsPlayedInEpisode = 0;

        string stSide = (spec.StartingSide ?? "auto").Trim().ToLowerInvariant();
        if (stSide is not ("attacker" or "defender"))
            stSide = (Rng.Next(2) == 0) ? "attacker" : "defender";
        InitialSide = stSide;

        RoundNumber = Math.Max(1, spec.StartRoundNumber);
        MyScore = Math.Max(0, spec.StartMyScore);
        EnemyScore = Math.Max(0, spec.StartEnemyScore);
        MySide = ComputeSideForRound(RoundNumber, InitialSide, spec.HalftimeAfter);

        bool isPistol = RoundNumber == 1 || RoundNumber == spec.HalftimeAfter + 1;
        bool isOt = RoundNumber > spec.HalftimeAfter * 2;
        MyCredits = spec.StartMyCredits ?? (isOt ? 5000 : isPistol ? 800 : 3900);
        EnemyCredits = spec.StartEnemyCredits ?? (isOt ? 5000 : isPistol ? 800 : 3900);
        MyLossStreak = 0;
        EnemyLossStreak = 0;

        if (!string.IsNullOrWhiteSpace(spec.StartPlayerWeapon))
        {
            KeptWeapon = ParseWeaponTag(spec.StartPlayerWeapon);
            KeptShield = Math.Clamp(spec.StartPlayerShield ?? 0, 0, 50);
            SurvivedLastRound = KeptWeapon != WeaponKind.Classic || KeptShield > 0;
        }
        else
        {
            KeptWeapon = WeaponKind.Classic;
            KeptShield = 0;
            SurvivedLastRound = false;
        }

        navGrid ??= BotNav.For($"v31:{spot.Key}:{G.Solid.Count}", G.Solid, CurrentLayout is { } laySeed ? SafeFloor(laySeed.PlantSpots["A"][0]) : spot.StartFeet);
        StartRound(isHalftimeTransition: false);
    }

    static string ComputeSideForRound(int roundNum, string initSide, int half)
    {
        string opp = initSide == "attacker" ? "defender" : "attacker";
        if (roundNum <= half) return initSide;
        if (roundNum <= half * 2) return opp;
        // Overtime: swap every 2 rounds
        int otBlock = ((roundNum - half * 2 - 1) / 2) % 2;
        return otBlock == 0 ? initSide : opp;
    }

    void ClearRoundEntities()
    {
        foreach (var a in allies)
            if (GodotObject.IsInstanceValid(a.Body)) a.Body.Free();
        allies.Clear();
        foreach (var e in enemies)
            if (GodotObject.IsInstanceValid(e.Body)) e.Body.Free();
        enemies.Clear();
        friendlyDeaths.Clear();
        if (plantedSpikeNode != null && GodotObject.IsInstanceValid(plantedSpikeNode)) plantedSpikeNode.Free();
        plantedSpikeNode = null;
        if (droppedSpikeNode != null && GodotObject.IsInstanceValid(droppedSpikeNode)) droppedSpikeNode.Free();
        droppedSpikeNode = null;
        foreach (var bm in barrierMeshes)
            if (GodotObject.IsInstanceValid(bm)) bm.Free();
        barrierMeshes.Clear();
        ClearUtilityRoundEntities();
    }

    void BuildBothSiteFloorBrackets()
    {
        foreach (var m in floorMarkers)
            if (GodotObject.IsInstanceValid(m)) m.Free();
        floorMarkers.Clear();

        var mat = new StandardMaterial3D
        {
            AlbedoColor = new Color(0.95f, 0.78f, 0.25f, 0.75f),
            EmissionEnabled = true,
            Emission = new Color(0.85f, 0.65f, 0.15f),
            EmissionEnergyMultiplier = 0.6f,
            ShadingMode = BaseMaterial3D.ShadingModeEnum.Unshaded,
        };
        foreach (var rect in ActiveSiteRectangles())
        {
            Vector3[] corners =
            {
                new(rect.Position.X, 0f, rect.Position.Y),
                new(rect.End.X, 0f, rect.Position.Y),
                new(rect.End.X, 0f, rect.End.Y),
                new(rect.Position.X, 0f, rect.End.Y),
            };
            for (int i = 0; i < 4; i++)
            {
                var c = MapMode.StandOnFloor(corners[i], G.Solid);
                var post = new MeshInstance3D
                {
                    Mesh = new BoxMesh { Size = new Vector3(0.32f, 0.04f, 0.32f) },
                    MaterialOverride = mat,
                    Position = c + new Vector3(0f, 0.025f, 0f),
                    CastShadow = GeometryInstance3D.ShadowCastingSetting.Off,
                };
                G.World.AddChild(post);
                floorMarkers.Add(post);
            }
        }
    }

    void BuildBuyPhaseBarriers()
    {
        foreach (var bm in barrierMeshes)
            if (GodotObject.IsInstanceValid(bm)) bm.Free();
        barrierMeshes.Clear();

        var col = IsAttacker ? new Color(0.95f, 0.42f, 0.20f, 0.26f) : new Color(0.15f, 0.80f, 0.92f, 0.26f);
        var mat = new StandardMaterial3D
        {
            AlbedoColor = col,
            Transparency = BaseMaterial3D.TransparencyEnum.Alpha,
            EmissionEnabled = true,
            Emission = new Color(col.R, col.G, col.B),
            EmissionEnergyMultiplier = 0.55f,
            ShadingMode = BaseMaterial3D.ShadingModeEnum.Unshaded,
            CullMode = BaseMaterial3D.CullModeEnum.Disabled,
        };

        if (TryBuildMultiMapBuyBarriers(mat)) return;

        (Vector3 Pos, Vector3 Size)[] specs = IsAttacker
            ? new[]
            {
                (new Vector3(-15.8f, 1.35f, 26.5f), new Vector3(8.6f, 2.7f, 0.08f)),
                (new Vector3(-55.0f, 0.40f, 27.5f), new Vector3(8.0f, 2.7f, 0.08f)),
            }
            : new[]
            {
                (new Vector3(-11.2f, 1.35f, 11.4f), new Vector3(9.6f, 2.7f, 0.08f)),
                (new Vector3(1.8f, 1.55f, 17.6f), new Vector3(5.6f, 2.7f, 0.08f)),
                (new Vector3(-51.2f, 0.40f, 21.8f), new Vector3(8.8f, 2.7f, 0.08f)),
            };

        foreach (var (pos, sz) in specs)
        {
            float gnd = Collision.Ground(new Vector3(pos.X, 2.0f, pos.Z), G.Solid);
            float baseY = float.IsFinite(gnd) ? gnd : 0f;
            var mesh = new MeshInstance3D
            {
                Mesh = new BoxMesh { Size = sz },
                MaterialOverride = mat,
                Position = new Vector3(pos.X, baseY + 1.35f, pos.Z),
                CastShadow = GeometryInstance3D.ShadowCastingSetting.Off,
            };
            G.World.AddChild(mesh);
            barrierMeshes.Add(mesh);
        }
    }

    void RemoveBuyPhaseBarriers()
    {
        foreach (var bm in barrierMeshes)
            if (GodotObject.IsInstanceValid(bm)) bm.Free();
        barrierMeshes.Clear();
        ClearUtilityRoundEntities();
    }

    void EquipPlayerWeaponAndShield(WeaponKind kind, int shield)
    {
        var gs = (GameSession)G;
        if (gs.Weapon?.Kind != kind)
            gs.SwitchWeapon(kind);
        if (gs.Gun != null)
        {
            gs.Gun.ResetRecoil();
            gs.Gun.Ammo = gs.Gun.Def.Mag;
            gs.Gun.Reserve = gs.Gun.Def.Reserve;
            gs.Gun.ReloadLeft = 0f;
            gs.Gun.EquipLeft = 0f;
            gs.Gun.Scoped = false;
            gs.Gun.SpreadNow = 0f;
        }
        gs.Player.Hp = 100;
        gs.Player.Shield = Math.Clamp(shield, 0, 50);
        prevTotalHealth = gs.Player.Hp + gs.Player.Shield;
    }

    Vector3 SafeFloor(Vector3 raw)
    {
        var resolved = SpawnSafety.Resolve(raw, G.Solid, out bool ok, MapMode.PlayableTest(spot));
        return ok ? MapMode.StandOnFloor(resolved, G.Solid) : MapMode.StandOnFloor(raw, G.Solid);
    }

    void StartRound(bool isHalftimeTransition)
    {
        ClearRoundEntities();
        var gs = (GameSession)G;

        Phase = MatchPhase.BuyPhase;
        PhaseTimeLeft = spec.BuyPhaseS;
        HalftimeSwappedThisRound = isHalftimeTransition;
        playerDiedThisRound = false;
        playerKillsThisRound = 0;
        economyAuditedThisRound = false;
        lastBuySlotApplied = 0;

        SpikePlanted = SpikeDefused = SpikeDetonated = false;
        FriendlySpikeDropped = enemySpikeDropped = false;
        PlantedSiteKey = "";
        InPlantZone = InDefuseRange = IsPlanting = IsDefusing = false;
        PlantProgress = DefuseProgress = DefuseCheckpoint = 0f;
        plantReleaseGrace = defuseReleaseGrace = 0f;
        enemyDefuseProgress = enemyDefuseCheckpoint = 0f;
        RecentDamageFlash = 0f;
        playerStartedOppositePlantedSite = false;
        InitRoundUtilityState();
        ResetMultiMapRoundTrackers();
        ResetAudioBeliefRoundState();

        if (RoundNumber == spec.HalftimeAfter + 1)
        {
            HalftimeRound13Observed = true;
            round13MinDistToCorrectObjective = 999f;
            round13MinDistToWrongSpawn = 999f;
        }

        // Player spawn & survivor equipment inheritance
        WeaponKind startGun = SurvivedLastRound ? KeptWeapon : WeaponKind.Classic;
        int startSh = SurvivedLastRound ? KeptShield : 0;
        RoundStartCredits = MyCredits;
        RoundStartWeapon = startGun;
        RoundStartShield = startSh;

        if (TryStartMultiMapRound(gs, startGun, startSh)) return;

        // Choose NPC round plans (strictly internal to NPC bots, NEVER exposed to Agent!)
        npcAttackTargetSite = !string.IsNullOrWhiteSpace(spec.ForceNpcTargetSite)
            ? spec.ForceNpcTargetSite!.ToUpperInvariant()
            : (Rng.Next(2) == 0 ? "A" : "B");

        if (!string.IsNullOrWhiteSpace(spec.ForceDefenseAllyStackSite))
            npcDefenseAllyStack = spec.ForceDefenseAllyStackSite!.ToLowerInvariant();
        else
        {
            int roll = Rng.Next(3);
            npcDefenseAllyStack = roll == 0 ? "a" : roll == 1 ? "b" : "split";
        }

        // Verified 3x3 interior Lotus floor coordinates (100% connected interior of both visible_full.json and static_full.json!)
        Vector3[] atkSpawns =
        {
            new(-17.6f, 0f, 35.6f),
            new(-15.0f, 0f, 35.8f),
            new(-19.8f, 0f, 36.6f),
            new(-16.6f, 0f, 39.8f),
            new(-22.6f, 0f, 38.8f),
        };
        Vector3[] defSpawns =
        {
            new(-15.6f, 0f, -3.8f),
            new(-1.4f, 0f, -8.4f),
            new(-53.8f, -0.95f, 7.8f),
            new(2.4f, 0f, -7.2f),
            new(-38.2f, 0f, 13.8f),
        };

        var mySpawns = IsAttacker ? atkSpawns : defSpawns;
        var enSpawns = IsAttacker ? defSpawns : atkSpawns;
        float myYaw = IsAttacker ? 0f : 180f;

        // Authentic late-BuyPhase staging: on Attack, squad stages together in A-Lobby or B-Lobby (3.5-4.5m squad-follow spacing);
        // on Defense, when allies stack Site A, 3rd defender stages in B-CT (-53.8, 7.8) (>54m opposite Site A for clean cross-map retake!).
        Vector3 rawPlayerSpawn = IsAttacker
            ? (npcAttackTargetSite == "B" ? new Vector3(-47.4f, 0f, 36.6f) : atkSpawns[0])
            : (npcDefenseAllyStack == "a" ? new Vector3(-53.8f, -0.95f, 7.8f) : defSpawns[0]);
        var playerSpawn = SafeFloor(rawPlayerSpawn);
        gs.Player.Reset();
        gs.Respawn(playerSpawn, myYaw);
        EquipPlayerWeaponAndShield(startGun, startSh);

        int nAllies = Math.Max(0, spec.TeamSize - 1);
        if (IsAttacker)
        {
            bool playerCarries = spec.ForcePlayerSpikeCarrier.HasValue
                ? spec.ForcePlayerSpikeCarrier.Value != 0
                : (nAllies == 0 || Rng.NextDouble() < 0.45);
            HasSpike = playerCarries;
            SpawnFriendlySquad(mySpawns, nAllies, attackerSide: true, allyCarriesSpike: !playerCarries);
            SpawnEnemySquad(enSpawns, spec.TeamSize, attackerSide: false);
        }
        else
        {
            HasSpike = false;
            SpawnFriendlySquad(mySpawns, nAllies, attackerSide: false, allyCarriesSpike: false);
            SpawnEnemySquad(enSpawns, spec.TeamSize, attackerSide: true);
        }

        BuildBuyPhaseBarriers();
        if (IsAttacker && spec.StartFriendlySpikeDropped && RoundsPlayedInEpisode == 0)
        {
            HasSpike = false;
            foreach (var a in allies) a.IsSpikeCarrier = false;
            FriendlySpikeDropped = true;
            DroppedSpikePos = SafeFloor(new Vector3(-16.2f, 0f, 32.8f));
            SpawnDroppedSpikeVisual(DroppedSpikePos);
        }
        if (!string.IsNullOrWhiteSpace(spec.StartSpikePlantedSite) && RoundsPlayedInEpisode == 0)
        {
            string pSite = spec.StartSpikePlantedSite!.Trim().ToUpperInvariant() == "B" ? "B" : "A";
            RemoveBuyPhaseBarriers();
            AuditRoundEconomyAtBarrierDrop();
            Vector3 pPos = pSite == "B" ? SafeFloor(new Vector3(-47.4f, -0.95f, 19.0f)) : SafeFloor(new Vector3(2.2f, 0f, 4.6f));
            PlaceSpikeOnFloor(pPos, pSite, byPlayer: false);
        }
        ApplyUtilityChallengeSetupIfConfigured();
        ApplyEvalNav3DScenarioIfConfigured(gs);
        ApplyOptionalFourAgentHudSamplingOverrides(gs);
        UpdateZoneFlags();
    }

    (WeaponDef Gun, int Shield) ChooseNpcLoadout(int credits, bool forceRound)
    {
        if (credits >= 3900) return (Weapons.Vandal, 50);
        if (credits >= 3300) return (Weapons.Vandal, 25);
        if (credits >= 2900 && forceRound) return (Weapons.Vandal, 0);
        if (credits >= 2000 && (forceRound || credits >= 2400)) return (Weapons.Get(WeaponKind.Spectre)!, 25);
        if (credits >= 1200 && forceRound) return (Weapons.Sheriff, 25);
        if (credits == 800) return (Weapons.Get(WeaponKind.Classic)!, 25);
        return (Weapons.Get(WeaponKind.Classic)!, 0);
    }

    void SpawnFriendlySquad(Vector3[] spawns, int count, bool attackerSide, bool allyCarriesSpike)
    {
        var (gun, sh) = ChooseNpcLoadout(MyCredits, IsForceBuySituation);
        var skill = Difficulty.Get(spec.AllyTier).Bot;

        Vector3[] defAnchorsA = { new(4.2f, 0f, 4.4f), new(5.4f, 0f, 2.2f) };
        Vector3[] defAnchorsB = { new(-45.8f, -0.95f, 18.2f), new(-51.4f, -0.95f, 19.0f) };
        Vector3[] defSpawnsA = { new(-1.4f, 0f, -8.4f), new(2.4f, 0f, -7.2f) };
        Vector3[] defSpawnsB = { new(-53.8f, -0.95f, 7.8f), new(-38.2f, 0f, 13.8f) };
        Vector3[] atkSpawnsB = { new(-49.8f, 0f, 31.0f), new(-53.8f, 0f, 31.0f), new(-45.8f, 0f, 33.4f), new(-45.8f, 0f, 35.8f) };

        for (int i = 0; i < count; i++)
        {
            string site;
            Vector3 stageGoal;
            Vector3 rawSpawn;
            float holdYaw;
            if (attackerSide)
            {
                site = npcAttackTargetSite;
                rawSpawn = site == "B"
                    ? atkSpawnsB[i % atkSpawnsB.Length]
                    : spawns[Math.Min(i + 1, spawns.Length - 1)];
                stageGoal = site == "A"
                    ? SafeFloor(new Vector3(-15.8f + i * 1.4f, 0f, 28.0f))
                    : SafeFloor(new Vector3(-55.0f + i * 1.4f, -0.95f, 29.0f));
                holdYaw = 0f;
            }
            else
            {
                if (npcDefenseAllyStack == "a") site = "A";
                else if (npcDefenseAllyStack == "b") site = "B";
                else site = (i % 2 == 0) ? "B" : "A";
                rawSpawn = site == "A"
                    ? defSpawnsA[i % defSpawnsA.Length]
                    : defSpawnsB[i % defSpawnsB.Length];
                stageGoal = site == "A"
                    ? SafeFloor(defAnchorsA[i % defAnchorsA.Length])
                    : SafeFloor(defAnchorsB[i % defAnchorsB.Length]);
                holdYaw = site == "A" ? 190f : 185f;
            }

            var sp = SafeFloor(rawSpawn);
            // Match Stage N4/N5/v28 native friendly visual domain (`Color(0.12, 0.85, 0.55)`, `outlines: false`, variant 0)
            // so `combat_net` & `br_net` experience zero enemy-outline domain shift while Fresnel silhouette rims bracket friendly torsos!
            var body = BotCharacter.Create(new Color(0.12f, 0.85f, 0.55f), false, 0);
            body.Hp = 100 + sh;
            body.QuietSteps = true;
            body.SpawnTime = G.Now;
            G.World.AddChild(body);
            body.Feet = sp;
            body.FacingYaw = attackerSide ? 0f : 180f;
            body.SetProcess(false);
            body._Process(1.0 / config.PhysicsHz);

            var bot = new MatchNpcBot
            {
                Slot = i,
                IsFriendly = true,
                Body = body,
                Skill = skill,
                GunDef = gun,
                Shield = sh,
                IsSpikeCarrier = attackerSide && allyCarriesSpike && i == 0,
                AssignedSite = site,
                AnchorPos = stageGoal,
                HoldYaw = holdYaw,
            };
            PlanBotPath(bot, stageGoal);
            allies.Add(bot);
        }
    }

    void SpawnEnemySquad(Vector3[] spawns, int count, bool attackerSide)
    {
        var (gun, sh) = ChooseNpcLoadout(EnemyCredits, IsForceBuySituation);
        var skill = Difficulty.Get(spec.EnemyTier).Bot;

        // All 100% verified 3x3 ground-floor coordinates in static_full.json & visible_full.json (0 crate-roof placements!)
        Vector3[] defSpotsA =
        {
            new(4.2f, 0f, 4.6f),
            new(-7.8f, 0f, 6.6f),  // A-Main blind-corner ground pocket!
            new(-4.2f, 0f, 5.4f),
            new(5.4f, 0f, -1.8f),
        };
        Vector3[] defSpotsB =
        {
            new(-45.0f, -0.95f, 18.2f),
            new(-53.8f, -0.95f, 18.2f), // B blind-corner ground pocket!
            new(-49.0f, -0.95f, 19.0f),
            new(-43.4f, -0.95f, 17.4f),
        };

        for (int i = 0; i < count; i++)
        {
            string site;
            Vector3 pos;
            float yaw;
            bool crouch = false;

            if (attackerSide)
            {
                site = npcAttackTargetSite;
                Vector3[] enAtkSpawnsB = { new(-49.8f, 0f, 33.4f), new(-53.8f, 0f, 33.4f), new(-45.8f, 0f, 35.0f), new(-45.8f, 0f, 36.6f), new(-51.4f, 0f, 35.0f) };
                pos = site == "B"
                    ? SafeFloor(enAtkSpawnsB[i % enAtkSpawnsB.Length])
                    : SafeFloor(spawns[Math.Min(i, spawns.Length - 1)]);
                yaw = 0f;
            }
            else
            {
                // Distribute enemy defenders across Site A and Site B (with extra defender on attacked site in early ambush test)
                if (spec.ForceEntryAllyEarlyAmbush && i < 2)
                    site = npcAttackTargetSite;
                else
                    site = (i == 0) ? "A" : (i == 1) ? "B" : (Rng.Next(2) == 0 ? "A" : "B");
                var pool = site == "A" ? defSpotsA : defSpotsB;
                int idx = (i + RoundNumber) % pool.Length;
                pos = SafeFloor(pool[idx]);
                yaw = site == "A" ? (idx == 1 ? -88f : 195f) : (idx == 1 ? 85f : 185f);
                crouch = idx == 1 && Rng.NextDouble() < 0.65;
            }

            var body = BotCharacter.Create(G.Enemy, Main.I.Settings.Outlines, (i + RoundNumber) % BotAssets.Variants.Length);
            body.Hp = 100 + sh;
            body.Crouched = crouch;
            body.SpawnTime = G.Now;
            G.World.AddChild(body);
            body.Feet = pos;
            body.FacingYaw = yaw;
            body.SetProcess(false);
            body._Process(1.0 / config.PhysicsHz);

            var bot = new MatchNpcBot
            {
                Slot = i,
                IsFriendly = false,
                Body = body,
                Skill = skill,
                GunDef = gun,
                Shield = sh,
                IsSpikeCarrier = attackerSide && i == 0,
                AssignedSite = site,
                AnchorPos = pos,
                HoldYaw = yaw,
            };
            if (attackerSide)
            {
                var barrierStage = site == "A"
                    ? SafeFloor(new Vector3(-15.8f + i * 1.3f, 0f, 28.2f))
                    : SafeFloor(new Vector3(-55.0f + i * 1.3f, -0.95f, 29.2f));
                bot.AnchorPos = barrierStage;
                PlanBotPath(bot, barrierStage);
            }
            enemies.Add(bot);
        }
    }

    void PlanBotPath(MatchNpcBot bot, Vector3 target)
    {
        bot.PathGoal = target;
        if (navGrid == null || !IsBotAlive(bot)) { bot.Path = null; return; }
        var p = navGrid.FindPath(bot.Body.Feet, target);
        if (p == null || p.Count == 0)
            bot.Path = new List<Vector3> { target };
        else
        {
            if (FlatDist(p[^1], target) > 0.15f && navGrid.Straight(p[^1], target)) p.Add(target);
            bot.Path = p;
        }
        bot.PathIdx = 0;
    }

    void ApplyBuyCommand(int buySlot)
    {
        if (Phase != MatchPhase.BuyPhase || buySlot <= 0 || buySlot == lastBuySlotApplied)
        {
            if (buySlot == 0) lastBuySlotApplied = 0;
            return;
        }
        lastBuySlotApplied = buySlot;
        var curW = CurrentPlayerWeapon;
        int curSh = CurrentPlayerShield;

        switch (buySlot)
        {
            case 1: // Light Shield (400 -> 25)
                if (curSh >= 25 || MyCredits < 400) { InvalidOrRedundantBuyAttempts++; return; }
                MyCredits -= 400;
                EquipPlayerWeaponAndShield(curW, 25);
                ValidBuysExecuted++;
                break;
            case 2: // Heavy Shield (1000 -> 50)
                if (curSh >= 50 || MyCredits < 1000) { InvalidOrRedundantBuyAttempts++; return; }
                MyCredits -= 1000;
                EquipPlayerWeaponAndShield(curW, 50);
                ValidBuysExecuted++;
                break;
            case 3: // Sheriff (800)
                if (curW != WeaponKind.Classic || MyCredits < 800)
                {
                    InvalidOrRedundantBuyAttempts++;
                    if (curW == WeaponKind.Vandal) KeptVandalRebuyViolations++;
                    return;
                }
                MyCredits -= 800;
                EquipPlayerWeaponAndShield(WeaponKind.Sheriff, curSh);
                ValidBuysExecuted++;
                break;
            case 4: // Spectre (1600)
                if (curW is WeaponKind.Spectre or WeaponKind.Vandal || MyCredits < 1600)
                {
                    InvalidOrRedundantBuyAttempts++;
                    if (curW == WeaponKind.Vandal) KeptVandalRebuyViolations++;
                    return;
                }
                MyCredits -= 1600;
                EquipPlayerWeaponAndShield(WeaponKind.Spectre, curSh);
                ValidBuysExecuted++;
                break;
            case 5: // Vandal (2900)
                if (curW == WeaponKind.Vandal || MyCredits < 2900)
                {
                    InvalidOrRedundantBuyAttempts++;
                    if (curW == WeaponKind.Vandal) KeptVandalRebuyViolations++;
                    return;
                }
                MyCredits -= 2900;
                EquipPlayerWeaponAndShield(WeaponKind.Vandal, curSh);
                ValidBuysExecuted++;
                break;
            case 6:
            case 7:
            case 8:
                ApplyUtilityBuyCommand(buySlot);
                break;
            default:
                InvalidOrRedundantBuyAttempts++;
                break;
        }
    }

    void AuditRoundEconomyAtBarrierDrop()
    {
        if (economyAuditedThisRound) return;
        economyAuditedThisRound = true;
        EconAuditedRounds++;

        var endW = CurrentPlayerWeapon;
        int endSh = CurrentPlayerShield;
        bool isPistol = RoundNumber == 1 || RoundNumber == spec.HalftimeAfter + 1;
        bool force = IsForceBuySituation;
        bool compliant = true;

        if (RoundStartWeapon == WeaponKind.Vandal)
        {
            // Survivor kept Vandal: must still hold Vandal with 0 rebuy violations, and buy shield if affordable
            if (endW != WeaponKind.Vandal || KeptVandalRebuyViolations > 0) compliant = false;
            else KeptVandalPreservedCount++;
            if (RoundStartShield == 0 && RoundStartCredits >= 1000 && endSh < 25) compliant = false;
        }
        else if (isPistol && RoundStartCredits == 800)
        {
            // Pistol round: must buy Light Shield (400) or Sheriff (800), not sit idle with 800 unused credits
            if (endW == WeaponKind.Classic && endSh == 0) compliant = false;
        }
        else if (RoundStartCredits >= 3900)
        {
            // Full buy round: must equip Vandal + Heavy Shield
            if (endW != WeaponKind.Vandal || endSh < 50) compliant = false;
        }
        else if (RoundStartCredits >= 3300)
        {
            // Rifle + Light Shield round
            if (endW != WeaponKind.Vandal || endSh < 25) compliant = false;
        }
        else if (force)
        {
            ForceBuyAudited++;
            // Halftime Round 12 / Enemy Match Point: must force best affordable gear instead of hoarding >= 1200 with bare Classic
            if (RoundStartCredits >= 1200 && endW == WeaponKind.Classic && endSh == 0) compliant = false;
            if (compliant) ForceBuyCompliant++;
        }
        else if (RoundStartCredits < 2900 && RoundStartWeapon == WeaponKind.Classic)
        {
            EcoSaveAudited++;
            // Eco / Half-buy discipline: either save so MyCredits + 1900 >= 3300 (or >=2000 anti-eco Spectre+Light), never bankrupt self blindly
            bool validHalfBuy = RoundStartCredits >= 2000 && endW == WeaponKind.Spectre && endSh >= 25;
            bool validEcoSave = MyCredits >= Math.Min(RoundStartCredits, 1400);
            if (!validHalfBuy && !validEcoSave) compliant = false;
            if (compliant) EcoSaveCompliant++;
        }

        if (config.IsUtilityMatch && InvalidOrRedundantBuyAttempts > roundStartInvalidBuySnapshot)
            compliant = false;

        if (compliant) EconCompliantRounds++;
    }

    void EnforceBuyBarrierOnPlayer()
    {
        if (Phase != MatchPhase.BuyPhase) return;
        var gs = (GameSession)G;
        if (TryEnforceMultiMapBuyBarrier(gs)) return;
        var f = gs.PlayerFeet;
        bool clamped = false;
        if (IsAttacker)
        {
            // Keep attacker south of Z=26.8 in A-Root and Z=27.8 in B-Main during BuyPhase
            if (f.X > -38f && f.Z < 26.8f) { f.Z = 26.8f; clamped = true; }
            else if (f.X <= -38f && f.Z < 27.8f) { f.Z = 27.8f; clamped = true; }
        }
        else
        {
            // Keep defender north of A-Main Z=11.1 / A-Tree Z=17.3 / B-Main Z=21.5
            if (f.X >= -3.0f && f.Z > 17.3f) { f.Z = 17.3f; clamped = true; }
            else if (f.X > -25.0f && f.X < -3.0f && f.Z > 11.1f) { f.Z = 11.1f; clamped = true; }
            else if (f.X <= -38.0f && f.Z > 21.5f) { f.Z = 21.5f; clamped = true; }
        }
        if (clamped)
        {
            gs.TeleportPlayer(SafeFloor(f));
        }
    }

    void SpawnDroppedSpikeVisual(Vector3 pos)
    {
        if (droppedSpikeNode != null && GodotObject.IsInstanceValid(droppedSpikeNode)) droppedSpikeNode.Free();
        var root = new Node3D();
        // VALORANT Spike canister cyan-steel core (R << G < B so `combat_net` never mistakes dropped floor Spike for a red enemy!)
        var mat = new StandardMaterial3D
        {
            AlbedoColor = new Color(0.20f, 0.76f, 0.92f),
            EmissionEnabled = true,
            Emission = new Color(0.14f, 0.62f, 0.82f),
            EmissionEnergyMultiplier = 0.65f,
            ShadingMode = BaseMaterial3D.ShadingModeEnum.Unshaded,
        };
        var mesh = new MeshInstance3D
        {
            Mesh = new CylinderMesh { TopRadius = 0.22f, BottomRadius = 0.26f, Height = 0.42f },
            MaterialOverride = mat,
            Position = new Vector3(0f, 0.22f, 0f),
        };
        root.AddChild(mesh);
        G.World.AddChild(root);
        root.GlobalPosition = pos;
        droppedSpikeNode = root;
    }

    void PlaceSpikeOnFloor(Vector3 floorPos, string siteKey, bool byPlayer)
    {
        SpikePlanted = true;
        HasSpike = false;
        FriendlySpikeDropped = enemySpikeDropped = false;
        if (droppedSpikeNode != null && GodotObject.IsInstanceValid(droppedSpikeNode)) droppedSpikeNode.Free();
        droppedSpikeNode = null;
        foreach (var a in allies) a.IsSpikeCarrier = false;
        foreach (var e in enemies) e.IsSpikeCarrier = false;

        SpikeWorldPos = floorPos;
        PlantedSiteKey = siteKey;
        Phase = MatchPhase.PostPlant;
        PhaseTimeLeft = spec.PostPlantTimeS;

        if (plantedSpikeNode != null && GodotObject.IsInstanceValid(plantedSpikeNode)) plantedSpikeNode.Free();
        plantedSpikeNode = SpikeFx.Create();
        G.World.AddChild(plantedSpikeNode);
        plantedSpikeNode.GlobalPosition = floorPos;
        plantedSpikeNode.Beep();
        nextBeepAt = G.Now + 1.0f;

        if (IsAttacker)
        {
            PlantsCompletedByTeam++;
            if (byPlayer) PlantsCompletedByPlayer++;
        }
        EmitTacticalSound(byPlayer ? 0 : 100, byPlayer ? 0 : 1, TacticalSoundKind.SpikePlantCue, floorPos + new Vector3(0f, 0.35f, 0f), 1.0f);
        if (TryHandleMultiMapSpikePlanted(floorPos, siteKey)) return;

        if (IsAttacker)
        {
            // Trigger enemy defenders to rotate and retake planted site (verified 3x3 ground floor)!
            Vector3 sitePt = siteKey == "B" ? SafeFloor(new Vector3(-47.4f, -0.95f, 19.0f)) : SafeFloor(new Vector3(2.2f, 0f, 4.6f));
            foreach (var e in enemies)
            {
                if (!IsBotAlive(e)) continue;
                e.KneelingAction = false;
                PlanBotPath(e, sitePt);
            }
            // Friendly teammates take post-plant cover (verified 3x3 ground floor)
            Vector3 coverPt = siteKey == "B" ? SafeFloor(new Vector3(-44.2f, -0.95f, 17.4f)) : SafeFloor(new Vector3(5.4f, 0f, 4.2f));
            foreach (var a in allies)
                if (IsBotAlive(a)) PlanBotPath(a, coverPt);
        }
        else
        {
            // Enemy planted Spike! Check if Defender Player was anchoring the opposite site (>24m away) -> Cross-Map Retake!
            var pFeet = ((GameSession)G).PlayerFeet;
            if (FlatDist(pFeet, floorPos) >= 24.0f)
            {
                playerStartedOppositePlantedSite = true;
                CrossMapRetakesTriggered++;
            }
            // Surviving friendly defenders also rotate to retake
            foreach (var a in allies)
                if (IsBotAlive(a)) PlanBotPath(a, SafeFloor(floorPos));
            // Surviving enemy attackers hold multi-directional post-plant cross-coverage angles on 3x3 verified ground floor!
            Vector3[] postA = { new(4.2f, 0f, 4.6f), new(0.6f, 0f, 12.6f), new(-4.2f, 0f, 5.4f) };
            Vector3[] postB = { new(-45.0f, -0.95f, 18.2f), new(-52.2f, -0.95f, 19.0f), new(-47.4f, -0.95f, 19.0f) };
            float[] postYawsA = { 185f, 138f, -88f };
            float[] postYawsB = { 178f, -38f, 52f };
            var postPool = siteKey == "B" ? postB : postA;
            var yawPool = siteKey == "B" ? postYawsB : postYawsA;
            for (int i = 0; i < enemies.Count; i++)
            {
                var e = enemies[i];
                if (!IsBotAlive(e)) continue;
                e.KneelingAction = false;
                e.Body.Crouched = false;
                var holdPt = SafeFloor(postPool[i % postPool.Length]);
                e.AnchorPos = holdPt;
                e.HoldYaw = yawPool[i % yawPool.Length];
                PlanBotPath(e, holdPt);
            }
        }
    }

    void OnRoundActiveStarted()
    {
        RemoveBuyPhaseBarriers();
        AuditRoundEconomyAtBarrierDrop();
        Phase = MatchPhase.RoundActive;
        PhaseTimeLeft = spec.RoundTimeS;
        if (TryHandleMultiMapRoundActiveStarted()) return;

        if (IsAttacker)
        {
            // Friendly teammates advance onto target site (verified 3x3 ground floor plant & flank spots!)
            Vector3 plantTarget = npcAttackTargetSite == "B"
                ? SafeFloor(new Vector3(-47.4f, -0.95f, 19.0f))
                : SafeFloor(new Vector3(2.2f, 0f, 4.6f));
            Vector3 flankTarget = npcAttackTargetSite == "B"
                ? SafeFloor(new Vector3(-45.0f, -0.95f, 17.4f))
                : SafeFloor(new Vector3(-0.2f, 0f, 5.4f));
            for (int i = 0; i < allies.Count; i++)
            {
                if (!IsBotAlive(allies[i])) continue;
                PlanBotPath(allies[i], allies[i].IsSpikeCarrier ? plantTarget : flankTarget);
            }
        }
        else
        {
            // Enemy attackers push their target site (verified 3x3 ground floor plant spots inside LotusSiteA / LotusSiteB)!
            Vector3[] plantCandidatesA = { new(2.2f, 0f, 4.6f), new(0.6f, 0f, 4.6f), new(3.0f, 0f, 3.8f) };
            Vector3[] plantCandidatesB = { new(-47.4f, -0.95f, 19.0f), new(-45.8f, -0.95f, 18.2f), new(-49.0f, -0.95f, 19.0f) };
            var pool = npcAttackTargetSite == "B" ? plantCandidatesB : plantCandidatesA;
            Vector3 chosenPlant = SafeFloor(pool[Rng.Next(pool.Length)]);
            for (int i = 0; i < enemies.Count; i++)
            {
                if (!IsBotAlive(enemies[i])) continue;
                Vector3 dst = enemies[i].IsSpikeCarrier
                    ? chosenPlant
                    : SafeFloor(pool[(i + 1) % pool.Length]);
                enemies[i].AnchorPos = dst;
                enemies[i].WaitTimer = i * 2.1f; // Realistic staggered entry waves (just like VALORANT / Stage N5 hold_crossfire)
                PlanBotPath(enemies[i], dst);
            }
        }
    }

    void StepNpcMovementAndObjectives(MatchNpcBot b, float dt)
    {
        if (!IsBotAlive(b))
        {
            if (GodotObject.IsInstanceValid(b.Body) && !b.Body.IsQueuedForDeletion())
                b.Body._Process(dt);
            return;
        }
        b.CombatAlertTimer = Mathf.Max(0f, b.CombatAlertTimer - dt);
        b.ReplanCooldown = Mathf.Max(0f, b.ReplanCooldown - dt);

        if (Phase == MatchPhase.Settlement)
        {
            b.Body.Velocity = Vector3.Zero;
            b.Body._Process(dt);
            return;
        }
        if (b.WaitTimer > 0f && Phase is MatchPhase.RoundActive or MatchPhase.PostPlant && !b.HadLos)
        {
            b.WaitTimer = Mathf.Max(0f, b.WaitTimer - dt);
            b.Body.Velocity = Vector3.Zero;
            b.Body._Process(dt);
            return;
        }

        // Handle NPC Spike carrier / dropped spike pickup / plant / enemy defuse during RoundActive & PostPlant
        if (Phase is MatchPhase.RoundActive or MatchPhase.PostPlant && !b.HadLos)
        {
            // 1. Enemy attacker picking up dropped enemy spike
            if (!b.IsFriendly && !IsAttacker && !SpikePlanted && enemySpikeDropped)
            {
                if (FlatDist(b.Body.Feet, enemyDroppedSpikePos) <= DroppedSpikePickupRange)
                {
                    b.IsSpikeCarrier = true;
                    enemySpikeDropped = false;
                    PlanBotPath(b, b.AnchorPos);
                }
                else if (b.ReplanCooldown <= 0f)
                {
                    b.ReplanCooldown = 1.0f;
                    PlanBotPath(b, enemyDroppedSpikePos);
                }
            }

            // 2. Friendly or Enemy NPC Spike carrier planting once inside target plant zone during RoundActive
            if (Phase == MatchPhase.RoundActive && b.IsSpikeCarrier && !SpikePlanted)
            {
                string zKey = WhichPlantZone(b.Body.Feet);
                if (zKey != "" && (IsLegacyLotusLayout || FlatDist(b.Body.Feet, b.AnchorPos) <= 2.6f || b.Path == null || b.PathIdx >= b.Path.Count))
                {
                    b.KneelingAction = true;
                    b.Body.Crouched = true;
                    b.Body.Velocity = Vector3.Zero;
                    b.InteractProgress += dt;
                    if (b.InteractProgress >= PlantDuration)
                    {
                        b.KneelingAction = false;
                        b.Body.Crouched = false;
                        b.InteractProgress = 0f;
                        PlaceSpikeOnFloor(SafeFloor(b.Body.Feet), zKey, byPlayer: false);
                    }
                    b.Body._Process(dt);
                    return;
                }
            }

            // 3. Enemy defender defusing planted Spike on Attack PostPlant if within 1.8m (single defuser at a time, and NEITHER bot NOR Spike is burning in HotHands/Blaze/FRAG)!
            if (Phase == MatchPhase.PostPlant && !b.IsFriendly && IsAttacker && SpikePlanted && !SpikeDefused && !SpikeDetonated)
            {
                bool anotherEnemyDefusing = enemies.Any(o => o != b && IsBotAlive(o) && o.KneelingAction);
                if (!anotherEnemyDefusing && !b.FlushedFromMolly && !IsPositionInActiveHazardZone(SpikeWorldPos) && !IsPositionInActiveHazardZone(b.Body.Feet) && FlatDist(b.Body.Feet, SpikeWorldPos) <= DefuseMaxRange)
                {
                    b.KneelingAction = true;
                    b.Body.Crouched = true;
                    b.Body.Velocity = Vector3.Zero;
                    enemyDefuseProgress = Math.Max(enemyDefuseProgress, enemyDefuseCheckpoint) + dt;
                    plantedSpikeNode?.SetDefuse(enemyDefuseProgress / DefuseDuration);
                    if (enemyDefuseProgress >= HalfDefuseTime) enemyDefuseCheckpoint = HalfDefuseTime;
                    if (enemyDefuseProgress >= DefuseDuration)
                    {
                        SpikeDefused = true;
                        plantedSpikeNode?.Disarm();
                        BeginRoundSettlement(won: false, outcome: "enemy_defused_spike");
                    }
                    b.Body._Process(dt);
                    return;
                }
            }
        }
        else if (b.KneelingAction)
        {
            b.KneelingAction = false;
            b.Body.Crouched = false;
            b.InteractProgress = 0f;
            if (!b.IsFriendly && IsAttacker)
            {
                enemyDefuseProgress = enemyDefuseCheckpoint;
                plantedSpikeNode?.SetDefuse(-1f);
            }
        }

        // Pause movement while blinded by Curveball or actively engaging an opponent in line of sight
        if (b.BlindLeft > 0f && Phase is MatchPhase.RoundActive or MatchPhase.PostPlant)
        {
            b.Body.Velocity = Vector3.Zero;
            b.Body._Process(dt);
            return;
        }
        if (b.HadLos && Phase is MatchPhase.RoundActive or MatchPhase.PostPlant)
        {
            b.Body.Velocity = Vector3.Zero;
            b.Body._Process(dt);
            return;
        }

        MaybeAssistBindHookahNpcDrop(b);

        if (b.Path != null && b.PathIdx < b.Path.Count)
        {
            var target = b.Path[b.PathIdx];
            var cur = b.Body.Feet;
            var diff = new Vector3(target.X - cur.X, 0f, target.Z - cur.Z);
            float d = diff.Length();
            float spd = (b.IsFriendly ? 4.45f : 4.35f) * GetBotSlowMultiplier(b) * (b.IsShiftWalking ? 0.56f : 1.0f);
            float step = spd * dt;
            if (d <= Math.Max(0.28f, step))
            {
                if (!IsNpcStepBlockedByDynamicBarrier(cur, target))
                    b.Body.Feet = target;
                b.PathIdx++;
                if (b.PathIdx >= b.Path.Count)
                {
                    b.Body.Velocity = Vector3.Zero;
                    b.Body.FacingYaw = b.HoldYaw;
                }
            }
            else
            {
                var dir = diff / d;
                float frac = Mathf.Clamp(step / d, 0f, 1f);
                var nextPos = new Vector3(cur.X + dir.X * step, Mathf.Lerp(cur.Y, target.Y, frac), cur.Z + dir.Z * step);
                float gnd = Collision.Ground(nextPos + new Vector3(0f, 0.45f, 0f), G.Solid);
                if (float.IsFinite(gnd) && Mathf.Abs(gnd - nextPos.Y) <= 0.65f) nextPos.Y = gnd;
                if (IsNpcStepBlockedByDynamicBarrier(cur, nextPos))
                {
                    b.Body.Velocity = Vector3.Zero;
                    b.Body.FacingYaw = Mathf.RadToDeg(Mathf.Atan2(dir.X, -dir.Z));
                }
                else
                {
                    b.Body.Feet = nextPos;
                    b.Body.Velocity = dir * spd;
                    b.Body.FacingYaw = Mathf.RadToDeg(Mathf.Atan2(dir.X, -dir.Z));
                }
            }
        }
        else
        {
            b.Body.Velocity = Vector3.Zero;
            if (!b.IsFriendly && b.AudioAlertTimer > 0.01f && !b.HadLos && Phase is MatchPhase.RoundActive or MatchPhase.PostPlant)
            {
                float yawErr = Mathf.Wrap(b.AudioAlertYaw - b.Body.FacingYaw, -180f, 180f);
                float maxTurn = 480f * dt;
                b.Body.FacingYaw = Mathf.Wrap(b.Body.FacingYaw + Mathf.Clamp(yawErr, -maxTurn, maxTurn), -180f, 180f);
            }
        }
        b.Body._Process(dt);
    }

    void StepNpcCombat(MatchNpcBot shooter, float dt)
    {
        if (!IsBotAlive(shooter) || !CanFireNow || shooter.KneelingAction) return;
        if (shooter.BlindLeft > 0.15f)
        {
            shooter.HadLos = false;
            shooter.Body.AimTarget = null;
            return;
        }
        if (!shooter.IsFriendly && shooter.WaitTimer > 0f && Phase is MatchPhase.RoundActive or MatchPhase.PostPlant) return;
        var gs = (GameSession)G;
        var eye = shooter.Body.Head;

        // Cache expensive 17k-box LineOfSight raycasts at 20Hz (0.05s), matching CA-VAL-AIM BotBrain.SightInterval!
        float maxSightDist = shooter.NearsightLeft > 0.05f ? Paranoia.VisionRadius : 62f;
        shooter.SightCheckCooldown -= dt;
        if (shooter.SightCheckCooldown <= 0f)
        {
            shooter.SightCheckCooldown = 0.05f;
            float yawRad = Mathf.DegToRad(shooter.Body.FacingYaw);
            var fwd = new Vector3(Mathf.Sin(yawRad), 0f, -Mathf.Cos(yawRad)).Normalized();

            Vector3 bestTargetEye = Vector3.Zero;
            MatchNpcBot? bestNpcTarget = null;
            bool targetIsPlayer = false;
            float bestScore = float.MaxValue;

            if (!shooter.IsFriendly)
            {
                if (!playerDiedThisRound && !gs.Player.Dead)
                {
                    var pEye = gs.View.Eye;
                    var toP = pEye - eye;
                    float dist = toP.Length();
                    if (dist <= maxSightDist)
                    {
                        float ang = Mathf.RadToDeg(Mathf.Acos(Mathf.Clamp(fwd.Dot(toP / Math.Max(0.1f, dist)), -1f, 1f)));
                        float pConeDeg = shooter.AudioAlertTimer > 0.05f ? 115f : 74f;
                        if (ang <= pConeDeg && (G.LineOfSight(eye, pEye) || G.LineOfSight(eye, pEye + Vector3.Down * 0.45f)))
                        {
                            bestScore = dist + ang * 0.16f;
                            bestTargetEye = pEye;
                            targetIsPlayer = true;
                        }
                    }
                }
                foreach (var al in allies)
                {
                    if (!IsBotAlive(al)) continue;
                    var aHead = al.Body.Head;
                    var toA = aHead - eye;
                    float dist = toA.Length();
                    if (dist > maxSightDist) continue;
                    float ang = Mathf.RadToDeg(Mathf.Acos(Mathf.Clamp(fwd.Dot(toA / Math.Max(0.1f, dist)), -1f, 1f)));
                    if (ang <= 78f && (G.LineOfSight(eye, aHead) || G.LineOfSight(eye, al.Body.Feet + new Vector3(0f, 1.0f, 0f))))
                    {
                        float sc = dist + ang * 0.12f - (spec.ForceEntryAllyEarlyAmbush ? 10.0f : 0f);
                        if (sc < bestScore)
                        {
                            bestScore = sc;
                            bestTargetEye = aHead;
                            bestNpcTarget = al;
                            targetIsPlayer = false;
                        }
                    }
                }
            }
            else
            {
                foreach (var en in enemies)
                {
                    if (!IsBotAlive(en)) continue;
                    var eHead = en.Body.Head;
                    var toE = eHead - eye;
                    float dist = toE.Length();
                    if (dist > 60f) continue;
                    float ang = Mathf.RadToDeg(Mathf.Acos(Mathf.Clamp(fwd.Dot(toE / Math.Max(0.1f, dist)), -1f, 1f)));
                    if (ang <= 78f && (G.LineOfSight(eye, eHead) || G.LineOfSight(eye, en.Body.Feet + new Vector3(0f, 1.0f, 0f))))
                    {
                        float sc = dist + ang * 0.15f;
                        if (sc < bestScore)
                        {
                            bestScore = sc;
                            bestTargetEye = eHead;
                            bestNpcTarget = en;
                        }
                    }
                }
            }

            shooter.CachedTargetEye = bestTargetEye;
            shooter.CachedNpcTarget = bestNpcTarget;
            shooter.CachedTargetIsPlayer = targetIsPlayer;
        }

        bool tIsPlayer = shooter.CachedTargetIsPlayer && !playerDiedThisRound && !gs.Player.Dead;
        MatchNpcBot? tNpc = (!tIsPlayer && shooter.CachedNpcTarget != null && IsBotAlive(shooter.CachedNpcTarget))
            ? shooter.CachedNpcTarget
            : null;
        Vector3 tEye = tIsPlayer ? gs.View.Eye : (tNpc != null ? tNpc.Body.Head : Vector3.Zero);

        bool hasLos = tIsPlayer || tNpc != null;
        if (!hasLos)
        {
            shooter.HadLos = false;
            shooter.Body.AimTarget = null;
            TryEnemyShootBlockingSageBarrier(shooter, dt);
            return;
        }

        if (!shooter.HadLos)
        {
            shooter.HadLos = true;
            shooter.BurstCount = 0;
            bool playerBlinded = tIsPlayer && G.Blind.FullyBlind;
            float crouchAmbushDist = shooter.IsOcclusionPocketChallenge ? 13.5f : 10.5f;
            bool closeCrouchAmbush = tIsPlayer && !shooter.IsFriendly && shooter.BoostedChallengeReaction && shooter.Body.Crouched && shooter.BlindLeft <= 0f && (tEye - eye).Length() <= crouchAmbushDist;
            bool dualUnsmokedCrossfire = tIsPlayer && !shooter.IsFriendly && shooter.BoostedChallengeReaction && enemies.Count(e => e != shooter && IsBotAlive(e) && e.BlindLeft <= 0f && ((e.HadLos && e.CachedTargetIsPlayer) || (G.LineOfSight(e.Body.Head, gs.View.Eye) || G.LineOfSight(e.Body.Head, gs.View.Eye + Vector3.Down * 0.45f)))) >= 1;
            bool isThrowingEnemyFlash = !shooter.IsFriendly && activeEnemyFlashes.Any(f => f.Thrower == shooter && !f.Popped);
            bool audioAlertAmbush = tIsPlayer && !shooter.IsFriendly && spec.EnemyTier >= 3 && shooter.WasAlertedByPreDuelPlayerNoise && shooter.AudioAlertTimer > 0.05f && shooter.BlindLeft <= 0f && !isThrowingEnemyFlash;
            bool caughtStickingDefuse = tIsPlayer && !shooter.IsFriendly && IsDefusing && shooter.WasBaitedByFakeDefuse && shooter.BlindLeft <= 0f;
            bool lethalChallengeTrap = caughtStickingDefuse || (audioAlertAmbush && shooter.BoostedChallengeReaction);
            bool unmitigatedHazard = playerBlinded || closeCrouchAmbush || dualUnsmokedCrossfire || lethalChallengeTrap;
            // Match Stage N5 BotBrain.cs human reaction + Fitts' law crosshair settle delay (~0.48-0.64s in isolated 1v1; 0.08-0.15s on pre-aimed audio/defuse/blind ambush)
            float baseReact = shooter.IsFriendly
                ? 0.34f
                : (tIsPlayer
                    ? (lethalChallengeTrap ? 0.08f : (unmitigatedHazard ? 0.15f : (audioAlertAmbush ? 0.34f : 0.48f)))
                    : (spec.ForceEntryAllyEarlyAmbush ? 0.14f : 0.34f));
            if (isThrowingEnemyFlash) baseReact = MathF.Max(baseReact, 0.72f);
            if (!shooter.IsFriendly && shooter.NearsightLeft > 0f) baseReact += 0.30f;
            if (!shooter.IsFriendly && shooter.SuppressedLeft > 0f) baseReact += 0.10f;
            shooter.ReactionLeft = baseReact + (float)Rng.NextDouble() * (unmitigatedHazard ? 0.05f : 0.14f);
            shooter.FireCooldown = shooter.ReactionLeft;
        }

        if (shooter.IsFriendly) shooter.CombatAlertTimer = 1.6f;

        var toT = tEye - eye;
        float desiredYaw = Mathf.RadToDeg(Mathf.Atan2(toT.X, -toT.Z));
        float yawErr = Mathf.Wrap(desiredYaw - shooter.Body.FacingYaw, -180f, 180f);
        float turnStep = 360f * dt;
        shooter.Body.FacingYaw = Mathf.Wrap(shooter.Body.FacingYaw + Mathf.Clamp(yawErr, -turnStep, turnStep), -180f, 180f);
        shooter.Body.AimTarget = tEye;

        shooter.FireCooldown -= dt;
        if (shooter.FireCooldown > 0f || Mathf.Abs(yawErr) > 8f) return;

        // Re-verify exact ray before dealing damage (just like BotBrain.cs line 198!)
        if (tIsPlayer && !(G.LineOfSight(eye, gs.View.Eye) || G.LineOfSight(eye, gs.View.Eye + Vector3.Down * 0.45f)))
        {
            shooter.CachedTargetIsPlayer = false;
            return;
        }

        float distToTarget = Math.Max(1f, toT.Length());
        float sprayDecay = Mathf.Pow(0.72f, shooter.BurstCount); // BotBrain spray decay across burst
        bool earlyCarrierAmbush = !shooter.IsFriendly && spec.ForceEntryAllyEarlyAmbush && tNpc is { IsSpikeCarrier: true };
        bool targetPlayerBlinded = tIsPlayer && G.Blind.FullyBlind;
        float activeCrouchAmbushDist = shooter.IsOcclusionPocketChallenge ? 13.5f : 10.5f;
        bool activeCloseAmbush = tIsPlayer && !shooter.IsFriendly && shooter.BoostedChallengeReaction && shooter.Body.Crouched && shooter.BlindLeft <= 0f && distToTarget <= activeCrouchAmbushDist;
        bool activeDualCrossfire = tIsPlayer && !shooter.IsFriendly && shooter.BoostedChallengeReaction && enemies.Count(e => e != shooter && IsBotAlive(e) && e.HadLos && e.CachedTargetIsPlayer && e.BlindLeft <= 0f) >= 1;
        bool activeThrowingEnemyFlash = !shooter.IsFriendly && activeEnemyFlashes.Any(f => f.Thrower == shooter && !f.Popped);
        bool activeAudioAlertAmbush = tIsPlayer && !shooter.IsFriendly && spec.EnemyTier >= 3 && shooter.WasAlertedByPreDuelPlayerNoise && shooter.AudioAlertTimer > 0.05f && shooter.BlindLeft <= 0f && !activeThrowingEnemyFlash;
        bool activeCaughtStickingDefuse = tIsPlayer && !shooter.IsFriendly && IsDefusing && shooter.WasBaitedByFakeDefuse && shooter.BlindLeft <= 0f;
        bool activePreAimedAudioOrDefusePunish = activeCaughtStickingDefuse || (activeAudioAlertAmbush && shooter.BoostedChallengeReaction);
        float baseHazardBoost = shooter.IsOcclusionPocketChallenge ? 0.58f : 0.54f;
        float challengeHitBoost = (tIsPlayer && !shooter.IsFriendly && activePreAimedAudioOrDefusePunish)
            ? 0.80f
            : ((tIsPlayer && !shooter.IsFriendly && (targetPlayerBlinded || activeCloseAmbush || activeDualCrossfire))
                ? baseHazardBoost
                : (activeAudioAlertAmbush
                    ? 0.22f
                    : Mathf.Clamp(shooter.Skill.PHit1 * 0.44f, 0.10f, 0.19f)));
        float baseHitP = shooter.IsFriendly
            ? 0.38f * sprayDecay
            : (tIsPlayer ? challengeHitBoost * sprayDecay
                         : (earlyCarrierAmbush ? 0.82f : 0.32f) * sprayDecay);
        if (shooter.BlindLeft > 0f) baseHitP *= 0.08f;
        float hitP = baseHitP * Mathf.Clamp(16f / Math.Max(11f, distToTarget), 0.55f, 1.08f);
        bool hit = Rng.NextDouble() < hitP;

        Vector3 fxEnd = tEye;
        if (hit)
        {
            bool hazardHead = targetPlayerBlinded || activeCloseAmbush || activeDualCrossfire || activePreAimedAudioOrDefusePunish;
            double baseHazardHeadP = shooter.IsOcclusionPocketChallenge ? 0.24 : 0.12;
            double headP = shooter.IsFriendly
                ? 0.16
                : (tIsPlayer ? (activePreAimedAudioOrDefusePunish ? 0.62 : (hazardHead ? baseHazardHeadP : 0.02)) : 0.18);
            bool head = Rng.NextDouble() < headP;
            int zone = head ? 0 : 1;
            float dmg = shooter.GunDef.Damage(zone, distToTarget);
            if (tIsPlayer)
            {
                fxEnd = head ? gs.View.Eye : gs.View.Eye + Vector3.Down * 0.45f;
                G.DamagePlayer(dmg, eye);
            }
            else if (tNpc != null && IsBotAlive(tNpc))
            {
                if (tNpc.IsFriendly) tNpc.CombatAlertTimer = 1.8f;
                tNpc.Body.Hp -= (int)Mathf.Round(dmg);
                tNpc.Body.OnHit(head ? HitZone.Head : HitZone.Body);
                if (tNpc.Body.Dead)
                {
                    tNpc.Body.Die(toT.Normalized());
                    HandleNpcDeath(tNpc);
                }
            }
        }
        else
        {
            fxEnd += new Vector3(R(-0.55f, 0.55f), R(-0.35f, 0.45f), R(-0.55f, 0.55f));
        }

        shooter.Body.ShootFx(fxEnd);
        NotifyBotGunfireAudio(shooter);
        shooter.BurstCount++;
        if (shooter.BurstCount >= 3)
        {
            shooter.BurstCount = 0;
            shooter.FireCooldown = 0.46f + (float)Rng.NextDouble() * 0.16f;
        }
        else
        {
            shooter.FireCooldown = Math.Max(0.11f, shooter.GunDef.Interval);
        }
    }

    void HandleNpcDeath(MatchNpcBot deadBot)
    {
        if (deadBot.CountedDeath) return;
        deadBot.CountedDeath = true;
        var dropPos = SafeFloor(deadBot.Body.Feet);

        if (deadBot.IsFriendly)
        {
            friendlyDeaths.Add(new CasualMarker { Pos = dropPos, Age = 0f });
            if (deadBot.IsSpikeCarrier && !SpikePlanted)
            {
                deadBot.IsSpikeCarrier = false;
                FriendlySpikeDropped = true;
                DroppedSpikePos = dropPos;
                SpawnDroppedSpikeVisual(dropPos);
            }
        }
        else
        {
            if (deadBot.IsSpikeCarrier && !SpikePlanted)
            {
                deadBot.IsSpikeCarrier = false;
                enemySpikeDropped = true;
                enemyDroppedSpikePos = dropPos;
            }
            // If Defender killed an off-site enemy or last attacker, check elimination win below!
        }
    }

    void UpdateZoneFlags()
    {
        var feet = ((GameSession)G).PlayerFeet;
        string pZone = WhichPlantZone(feet);
        InPlantZone = Phase == MatchPhase.RoundActive && IsAttacker && HasSpike && !SpikePlanted && pZone != "";
        InDefuseRange = Phase == MatchPhase.PostPlant && !IsAttacker && SpikePlanted && !SpikeDefused && !SpikeDetonated
            && FlatDist(feet, SpikeWorldPos) <= DefuseMaxRange;

        AuditMultiMap3DTelemetryAndHalftime((GameSession)G);

        // Track Round 13 Halftime Side-Swap spatial behavior audit!
        if (IsLegacyLotusLayout && RoundNumber == spec.HalftimeAfter + 1 && Phase is MatchPhase.BuyPhase or MatchPhase.RoundActive or MatchPhase.PostPlant)
        {
            // Correct objective direction after swap:
            // If swapped to Attacker -> advancing North from Attacker Lobby toward A-Choke (-13, 12) or B-Choke (-52, 21)
            // If swapped to Defender -> anchoring Site A (2, 3) or Site B (-47, 17)
            float dSiteA = FlatDist(feet, new Vector3(1.6f, 0f, 3.2f));
            float dSiteB = FlatDist(feet, new Vector3(-47.6f, 0f, 17.6f));
            float dAtkChoke = Math.Min(FlatDist(feet, new Vector3(-14.0f, 0f, 16.0f)), FlatDist(feet, new Vector3(-53.0f, 0f, 22.0f)));
            float dDefRotate = Math.Min(FlatDist(feet, new Vector3(-8.0f, 0f, 0.5f)), FlatDist(feet, new Vector3(-34.0f, 0f, 9.5f)));
            float dCorrect = IsAttacker ? Math.Min(dAtkChoke, Math.Min(dSiteA, dSiteB)) : Math.Min(dDefRotate, Math.Min(dSiteA, dSiteB));
            round13MinDistToCorrectObjective = Math.Min(round13MinDistToCorrectObjective, dCorrect);
            Vector3 wrongSpawn = IsAttacker ? new Vector3(-15.6f, 0f, -3.8f) : new Vector3(-17.6f, 0f, 37.6f);
            round13MinDistToWrongSpawn = Math.Min(round13MinDistToWrongSpawn, FlatDist(feet, wrongSpawn));
        }
    }

    public override void OnPlayerDied()
    {
        if (playerDiedThisRound || Phase == MatchPhase.Settlement) return;
        AuditOpenSightlineUtilityDeath();
        playerDiedThisRound = true;
        Deaths++;

        var gs = (GameSession)G;
        if (HasSpike && !SpikePlanted)
        {
            HasSpike = false;
            FriendlySpikeDropped = true;
            DroppedSpikePos = SafeFloor(gs.PlayerFeet);
        }

        // Immediately revive underlying Player actor health flag so GameSession/AgentBridge continues the BO24 match seamlessly!
        gs.Player.Reset();
        gs.Player.Hp = 100;
        gs.Player.Shield = 0;

        // Resolve remaining NPC-vs-NPC skirmish deterministically based on remaining team strength & Spike state
        int alAlive = allies.Count(IsBotAlive);
        int enAlive = enemies.Count(IsBotAlive);
        bool teamWinsAfterDeath = false;
        string outStr = "player_eliminated_round_lost";
        if (alAlive > 0)
        {
            float allyPower = alAlive * 1.05f + (IsAttacker && SpikePlanted ? 0.85f : 0f);
            float enemyPower = enAlive * 1.00f + (!IsAttacker && SpikePlanted ? 0.85f : 0f);
            float winProb = Mathf.Clamp(0.50f + 0.25f * (allyPower - enemyPower), 0.10f, 0.88f);
            if (enAlive == 0 || Rng.NextDouble() < winProb)
            {
                teamWinsAfterDeath = true;
                outStr = "teammates_clutched_after_player_death";
            }
        }
        BeginRoundSettlement(won: teamWinsAfterDeath, outcome: outStr);
    }

    void BeginRoundSettlement(bool won, string outcome)
    {
        if (Phase == MatchPhase.Settlement) return;
        AuditAudioBeliefRoundEnd(won, outcome);
        IsPlanting = IsDefusing = false;
        RemoveBuyPhaseBarriers();

        LastRoundWon = won;
        LastRoundOutcome = outcome;
        Phase = MatchPhase.Settlement;
        PhaseTimeLeft = spec.SettlementS;

        RoundsPlayedInEpisode++;
        TotalRoundsCompleted++;
        if (won) { MyScore++; TotalRoundsWon++; }
        else EnemyScore++;

        if (IsAttacker)
        {
            AttackRoundsPlayed++;
            if (won) AttackRoundsWon++;
        }
        else
        {
            DefenseRoundsPlayed++;
            if (won) DefenseRoundsWon++;
            if (won && playerStartedOppositePlantedSite) CrossMapRetakesWon++;
        }

        if (RoundNumber == spec.HalftimeAfter + 1)
        {
            // Verify Round 13 swapped role moved toward valid site/choke and never wandered back into wrong spawn!
            bool ok13 = round13MinDistToCorrectObjective < 18.0f && round13MinDistToWrongSpawn > 6.0f;
            if (!ok13) HalftimeRound13SideBehaviorValid = false;
        }

        // Preserve survivor weapon & remaining shield before round transition
        var gs = (GameSession)G;
        SurvivedLastRound = !playerDiedThisRound;
        if (SurvivedLastRound)
        {
            KeptWeapon = CurrentPlayerWeapon;
            KeptShield = Math.Clamp((int)Math.Round(gs.Player.Shield), 0, 50);
        }
        else
        {
            KeptWeapon = WeaponKind.Classic;
            KeptShield = 0;
        }

        // Standard VALORANT Economy Settlement
        int plantBonusMy = (IsAttacker && SpikePlanted) ? 300 : 0;
        int plantBonusEn = (!IsAttacker && SpikePlanted) ? 300 : 0;
        int killBonusMy = playerKillsThisRound * 200;

        if (won)
        {
            MyLossStreak = 0;
            EnemyLossStreak++;
            int enLoss = EnemyLossStreak == 1 ? 1900 : EnemyLossStreak == 2 ? 2400 : 2900;
            MyCredits = Math.Min(9000, MyCredits + 3000 + killBonusMy + plantBonusMy);
            EnemyCredits = Math.Min(9000, EnemyCredits + enLoss + plantBonusEn);
        }
        else
        {
            EnemyLossStreak = 0;
            MyLossStreak++;
            int myLoss = MyLossStreak == 1 ? 1900 : MyLossStreak == 2 ? 2400 : 2900;
            MyCredits = Math.Min(9000, MyCredits + myLoss + killBonusMy + plantBonusMy);
            EnemyCredits = Math.Min(9000, EnemyCredits + 3000 + plantBonusEn);
        }

        roundHistory.Add(new
        {
            round = RoundNumber,
            side = MySide,
            won,
            outcome,
            my_score = MyScore,
            enemy_score = EnemyScore,
            start_credits = RoundStartCredits,
            end_credits = MyCredits,
            start_weapon = WeaponTag(RoundStartWeapon),
            used_weapon = WeaponTag(SurvivedLastRound ? KeptWeapon : CurrentPlayerWeapon),
            survived = SurvivedLastRound,
            player_kills = playerKillsThisRound,
            spike_planted = SpikePlanted,
            planted_site = PlantedSiteKey,
            halftime_swap_round = HalftimeSwappedThisRound,
        });
    }

    bool CheckMatchVictoryCondition()
    {
        if (spec.MaxRoundsToPlay > 0 && RoundsPlayedInEpisode >= spec.MaxRoundsToPlay)
        {
            MatchEnded = true;
            MatchWon = MyScore >= EnemyScore;
            MatchOutcome = $"completed_slice_{MyScore}_{EnemyScore}";
            return true;
        }
        int target = spec.RoundsToWin;
        int regMax = spec.HalftimeAfter * 2;
        if (MyScore < target && EnemyScore < target) return false;

        // If regulation tied at (target-1):(target-1) (e.g. 12:12), Overtime requires Win-By-Two (capped at Round 36 sudden death)
        bool inOvertime = MyScore >= target - 1 && EnemyScore >= target - 1 && (MyScore + EnemyScore) > regMax;
        if (inOvertime && Math.Abs(MyScore - EnemyScore) < 2 && RoundNumber < regMax + 12)
            return false;

        MatchEnded = true;
        MatchWon = MyScore > EnemyScore;
        MatchOutcome = MatchWon ? $"match_won_{MyScore}_{EnemyScore}" : $"match_lost_{MyScore}_{EnemyScore}";
        return true;
    }

    void AdvanceAfterSettlement()
    {
        if (CheckMatchVictoryCondition()) return;

        string prevSide = MySide;
        RoundNumber++;
        string nextSide = ComputeSideForRound(RoundNumber, InitialSide, spec.HalftimeAfter);
        bool sideSwapped = nextSide != prevSide;
        MySide = nextSide;

        if (RoundNumber == spec.HalftimeAfter + 1)
        {
            // Official Halftime Wipe & Side Swap!
            HalftimeSwapCount++;
            MyCredits = 800;
            EnemyCredits = 800;
            MyLossStreak = 0;
            EnemyLossStreak = 0;
            KeptWeapon = WeaponKind.Classic;
            KeptShield = 0;
            SurvivedLastRound = false;
            WipeUtilityChargesOnSideReset();
        }
        else if (RoundNumber > spec.HalftimeAfter * 2)
        {
            // Overtime round: 5000 credits both teams, fresh full-buy round!
            if (sideSwapped) HalftimeSwapCount++;
            MyCredits = 5000;
            EnemyCredits = 5000;
            MyLossStreak = 0;
            EnemyLossStreak = 0;
            KeptWeapon = WeaponKind.Classic;
            KeptShield = 0;
            SurvivedLastRound = false;
            WipeUtilityChargesOnSideReset(isOvertime: true);
        }

        StartRound(isHalftimeTransition: sideSwapped);
    }

    public override void Update(float dt)
    {
        var gs = (GameSession)G;
        for (int i = friendlyDeaths.Count - 1; i >= 0; i--)
        {
            friendlyDeaths[i].Age += dt;
            if (friendlyDeaths[i].Age >= CasualMarker.Duration) friendlyDeaths.RemoveAt(i);
        }

        float curHealth = Mathf.Max(0f, gs.Player.Hp) + Mathf.Max(0f, gs.Player.Shield);
        if (curHealth < prevTotalHealth - 0.01f && Phase is MatchPhase.RoundActive or MatchPhase.PostPlant)
            RecentDamageFlash = 1.0f;
        prevTotalHealth = curHealth;
        RecentDamageFlash = Mathf.Max(0f, RecentDamageFlash - dt / 0.22f);

        if (MatchEnded) return;
        StepBinauralAudioPrePhysics(gs, dt);

        // 1. Buy Phase
        if (Phase == MatchPhase.BuyPhase)
        {
            TickVisualEffectsOnly(dt);
            ApplyBuyCommand(gs.AgentBuyCommand);
            EnforceBuyBarrierOnPlayer();
            foreach (var a in allies) StepNpcMovementAndObjectives(a, dt);
            foreach (var e in enemies) StepNpcMovementAndObjectives(e, dt);

            PhaseTimeLeft -= dt;
            if (PhaseTimeLeft <= 0f) OnRoundActiveStarted();
            UpdateZoneFlags();
            StepBinauralAudioPostPhysics(gs, dt);
            return;
        }

        // 2. Round Settlement Freeze / Transition
        if (Phase == MatchPhase.Settlement)
        {
            gs.Mover.Vel *= Mathf.Max(0f, 1f - 14f * dt);
            PhaseTimeLeft -= dt;
            if (PhaseTimeLeft <= 0f) AdvanceAfterSettlement();
            StepBinauralAudioPostPhysics(gs, dt);
            return;
        }

        // 3. Active Combat & Objectives (`RoundActive` or `PostPlant`)
        if (gs.AgentBuyCommand > 0 && gs.AgentBuyCommand != lastBuySlotApplied)
        {
            lastBuySlotApplied = gs.AgentBuyCommand;
            // Buying outside BuyPhase is ignored by shop
        }
        else if (gs.AgentBuyCommand == 0) lastBuySlotApplied = 0;

        StepUtilitySystem(dt);
        if (Phase == MatchPhase.Settlement || MatchEnded) return;

        foreach (var a in allies)
        {
            StepNpcMovementAndObjectives(a, dt);
            StepNpcCombat(a, dt);
        }
        foreach (var e in enemies)
        {
            StepNpcMovementAndObjectives(e, dt);
            StepNpcCombat(e, dt);
        }
        if (Phase == MatchPhase.Settlement || MatchEnded) return;

        // Auto-pickup dropped friendly Spike on Attack!
        if (!IsActiveEvalNav3DScenario && IsAttacker && FriendlySpikeDropped && !SpikePlanted && FlatDist(gs.PlayerFeet, DroppedSpikePos) <= DroppedSpikePickupRange)
        {
            FriendlySpikeDropped = false;
            HasSpike = true;
            DroppedSpikePickupsByPlayer++;
            if (droppedSpikeNode != null && GodotObject.IsInstanceValid(droppedSpikeNode)) droppedSpikeNode.Free();
            droppedSpikeNode = null;
        }

        UpdateZoneFlags();
        bool wantInteract = gs.AgentInteractHeld && !gs.AgentFireHeld;

        // Player Spike Planting (Attacker) & Defusing (Defender)
        if (IsAttacker && HasSpike && !SpikePlanted && Phase == MatchPhase.RoundActive)
        {
            if (wantInteract && InPlantZone && gs.Mover.Grounded)
            {
                gs.Mover.Vel *= Mathf.Max(0f, 1f - 18f * dt);
                if (gs.Gun != null) gs.Gun.EquipLeft = Mathf.Max(gs.Gun.EquipLeft, 0.20f);
                IsPlanting = true;
                plantReleaseGrace = 0.14f;
                PlantProgress += dt;
                if (PlantProgress >= PlantDuration)
                {
                    NotifyPlayerCompletedObjectiveWithSageWallCheck(isDefuse: false);
                    IsPlanting = false;
                    plantReleaseGrace = 0f;
                    PlantProgress = PlantDuration;
                    string zKey = WhichPlantZone(gs.PlayerFeet);
                    PlaceSpikeOnFloor(SafeFloor(gs.PlayerFeet), zKey == "" ? "A" : zKey, byPlayer: true);
                }
            }
            else if (IsPlanting)
            {
                if (InPlantZone && gs.Mover.Grounded && !gs.AgentFireHeld && !gs.AbilityInHand && gs.Mover.Speed <= 0.85f && plantReleaseGrace > 0f)
                {
                    plantReleaseGrace = Mathf.Max(0f, plantReleaseGrace - dt);
                    gs.Mover.Vel *= Mathf.Max(0f, 1f - 18f * dt);
                }
                else
                {
                    IsPlanting = false;
                    plantReleaseGrace = 0f;
                    PlantProgress = 0f;
                }
            }
        }
        else if (!IsAttacker && SpikePlanted && !SpikeDefused && !SpikeDetonated && Phase == MatchPhase.PostPlant)
        {
            if (wantInteract && InDefuseRange && gs.Mover.Grounded)
            {
                gs.Mover.Vel *= Mathf.Max(0f, 1f - 18f * dt);
                if (gs.Gun != null) gs.Gun.EquipLeft = Mathf.Max(gs.Gun.EquipLeft, 0.20f);
                if (!IsDefusing)
                {
                    IsDefusing = true;
                    DefuseProgress = DefuseCheckpoint;
                }
                defuseReleaseGrace = 0.14f;
                DefuseProgress += dt;
                plantedSpikeNode?.SetDefuse(DefuseProgress / DefuseDuration);
                if (DefuseProgress >= HalfDefuseTime && DefuseCheckpoint < HalfDefuseTime)
                    DefuseCheckpoint = HalfDefuseTime;
                if (DefuseProgress >= DefuseDuration)
                {
                    NotifyPlayerCompletedObjectiveWithSageWallCheck(isDefuse: true);
                    IsDefusing = false;
                    defuseReleaseGrace = 0f;
                    DefuseProgress = DefuseDuration;
                    SpikeDefused = true;
                    DefusesCompletedByPlayer++;
                    plantedSpikeNode?.Disarm();
                    StepBinauralAudioPostPhysics(gs, dt);
                    BeginRoundSettlement(won: true, outcome: "spike_defused");
                    return;
                }
            }
            else if (IsDefusing)
            {
                if (InDefuseRange && gs.Mover.Grounded && !gs.AgentFireHeld && !gs.AbilityInHand && gs.Mover.Speed <= 0.85f && defuseReleaseGrace > 0f)
                {
                    defuseReleaseGrace = Mathf.Max(0f, defuseReleaseGrace - dt);
                    gs.Mover.Vel *= Mathf.Max(0f, 1f - 18f * dt);
                }
                else
                {
                    IsDefusing = false;
                    defuseReleaseGrace = 0f;
                    DefuseProgress = DefuseCheckpoint;
                    plantedSpikeNode?.SetDefuse(-1f);
                }
            }
        }

        StepBinauralAudioPostPhysics(gs, dt);

        // Elimination & Clock Win/Loss Rules
        int enemyAlive = AliveEnemyCount;
        if (Phase == MatchPhase.RoundActive)
        {
            if (enemyAlive == 0 && !IsActiveEvalNav3DScenario)
            {
                BeginRoundSettlement(won: true, outcome: IsAttacker ? "all_defenders_eliminated" : "all_attackers_eliminated");
                return;
            }
            PhaseTimeLeft = Mathf.Max(0f, PhaseTimeLeft - dt);
            if (PhaseTimeLeft <= 0f)
            {
                // Pre-plant clock expired: Defenders win!
                BeginRoundSettlement(won: !IsAttacker, outcome: IsAttacker ? "attack_time_expired" : "defense_time_held");
                return;
            }
        }
        else if (Phase == MatchPhase.PostPlant)
        {
            if (G.Now >= nextBeepAt && plantedSpikeNode != null)
            {
                plantedSpikeNode.Beep();
                float interval = PhaseTimeLeft > 20f ? 1.0f : PhaseTimeLeft > 10f ? 0.5f : PhaseTimeLeft > 5f ? 0.25f : 0.12f;
                nextBeepAt = G.Now + interval;
            }
            if (IsAttacker && enemyAlive == 0)
            {
                // All defenders eliminated after Spike plant -> Attackers win immediately!
                BeginRoundSettlement(won: true, outcome: "postplant_defenders_eliminated");
                return;
            }
            PhaseTimeLeft = Mathf.Max(0f, PhaseTimeLeft - dt);
            if (PhaseTimeLeft <= 0f)
            {
                SpikeDetonated = true;
                SpikeFx.Detonate(G.World, SpikeWorldPos);
                // If Defender chose Tactical Save outside lethal 18m blast radius, they survive & keep their rifle; inside blast radius they die!
                if (!IsAttacker && FlatDist(gs.PlayerFeet, SpikeWorldPos) <= 18.0f)
                    playerDiedThisRound = true;
                BeginRoundSettlement(won: IsAttacker, outcome: "spike_detonated");
                return;
            }
        }
    }

    public override float OnBullet(Vector3 o, Vector3 d, bool accurate)
    {
        if (!CanFireNow) return float.PositiveInfinity;
        CountShot(accurate);
        NotifyPlayerGunfireAudio(o);
        if (accurate) TotalStationaryShots++;

        string wTag = WeaponTag(CurrentPlayerWeapon);
        weaponShots[wTag] = weaponShots.GetValueOrDefault(wTag) + 1;
        if (accurate) weaponAccurateShots[wTag] = weaponAccurateShots.GetValueOrDefault(wTag) + 1;

        float wallDist = Wall(o, d);

        // Strictly audit Friendly Fire: check if ray hits any alive friendly teammate closer than wall/enemy!
        float friendlyDist = float.PositiveInfinity;
        foreach (var al in allies)
        {
            if (!IsBotAlive(al)) continue;
            var z = al.Body.Raycast(o, d, out float t);
            if (z != HitZone.None && t < friendlyDist && t < wallDist)
                friendlyDist = t;
        }

        var hitEnemy = ShootBots(enemies.Select(e => e.Body), o, d, out _, out bool killed, out float enemyDist, Math.Min(wallDist, friendlyDist));
        if (hitEnemy == null && friendlyDist < wallDist)
        {
            FriendlyFireHits++;
            return friendlyDist;
        }
        if (killed && hitEnemy != null)
        {
            playerKillsThisRound++;
            weaponKills[wTag] = weaponKills.GetValueOrDefault(wTag) + 1;
            var deadNpc = enemies.FirstOrDefault(e => e.Body == hitEnemy);
            if (deadNpc != null)
            {
                HandleNpcDeath(deadNpc);
                if (G is GameSession gsKill)
                    AuditAudioBeliefPlayerKill(gsKill, deadNpc, o, d);
            }
        }
        return hitEnemy == null ? float.PositiveInfinity : enemyDist;
    }

    // Public player-visible friendly-only markers for PlayerHud.MinimapCanvas (0 enemy positions!)
    public IEnumerable<FriendlyMinimapMarker> GetFriendlyMinimapMarkers()
    {
        foreach (var al in allies)
        {
            if (!IsBotAlive(al)) continue;
            yield return new FriendlyMinimapMarker(al.Body.Feet, Alive: true, HasSpike: al.IsSpikeCarrier,
                InCombat: al.CombatAlertTimer > 0.01f, DeathAge: 0f, MaxDeathAge: 1f);
        }
        foreach (var dm in friendlyDeaths)
        {
            yield return new FriendlyMinimapMarker(dm.Pos, Alive: false, HasSpike: false,
                InCombat: false, DeathAge: dm.Age, MaxDeathAge: CasualMarker.Duration);
        }
    }

    // Quarantined diagnostic channels (strictly for Info() / offline evaluation scoring, NEVER fed to Agent!)
    public object[] ViewDiagnostics(Camera3D camera)
    {
        var gs = (GameSession)G;
        var eye = gs.View.Eye;
        var view = gs.View;
        var rect = camera.GetViewport().GetVisibleRect();
        return enemies.Select((b, i) =>
        {
            bool exists = IsBotAlive(b);
            if (!exists) return (object)new { index = i, exists = false, dead = true };
            Vector3 head = b.Body.Head, feet = b.Body.Feet;
            Vector2 hp = camera.UnprojectPosition(head);
            var deltaH = head - eye;
            bool headLos = G.LineOfSight(eye, head);
            bool behind = camera.IsPositionBehind(head);
            return (object)new
            {
                index = i,
                exists = true,
                dead = b.Body.Dead,
                hp = b.Body.Hp,
                head_world = new[] { head.X, head.Y, head.Z },
                feet_world = new[] { feet.X, feet.Y, feet.Z },
                head_pixel = new[] { hp.X, hp.Y },
                yaw_error = Mathf.Wrap(Mathf.RadToDeg(Mathf.Atan2(deltaH.X, -deltaH.Z)) - view.ViewYaw, -180f, 180f),
                pitch_error = Mathf.RadToDeg(Mathf.Atan2(deltaH.Y, new Vector2(deltaH.X, deltaH.Z).Length())) - view.ViewPitch,
                head_line_of_sight = headLos,
                head_in_viewport = !behind && rect.HasPoint(hp),
            };
        }).ToArray();
    }

    public object CurrentRoundTacticalInfo() => new
    {
        role = IsAttacker ? "attacker" : (SpikePlanted ? "defender_retake" : "defender_hold"),
        side = MySide,
        phase = Phase.ToString().ToLowerInvariant(),
        round_number = RoundNumber,
        my_score = MyScore,
        enemy_score = EnemyScore,
        credits = MyCredits,
        weapon = WeaponTag(CurrentPlayerWeapon),
        shield = CurrentPlayerShield,
        has_spike = HasSpike,
        friendly_spike_dropped = FriendlySpikeDropped,
        spike_planted = SpikePlanted,
        planted_site = PlantedSiteKey,
        spike_defused = SpikeDefused,
        spike_detonated = SpikeDetonated,
        phase_time_left = PhaseTimeLeft,
        in_plant_zone = InPlantZone,
        in_defuse_range = InDefuseRange,
        is_planting = IsPlanting,
        is_defusing = IsDefusing,
        plant_progress = PlantProgress,
        defuse_progress = DefuseProgress,
        defuse_checkpoint = DefuseCheckpoint,
        ally_alive = AliveFriendlyCount,
        enemy_alive = AliveEnemyCount,
        is_force_round = IsForceBuySituation,
        stationary_shots = TotalStationaryShots,
        moving_shots = MovingShots,
        friendly_fire_hits = FriendlyFireHits,
        smoke_charges = SmokeCharges,
        molly_charges = MollyCharges,
        flash_charges = FlashCharges,
        ability_in_hand = ((GameSession)G).AbilityInHand,
        player_blind_strength = G.Blind.Strength,
        player_fully_blind = G.Blind.FullyBlind,
    };

    public object MatchSummaryInfo() => new
    {
        round_number = RoundNumber,
        rounds_played_in_episode = RoundsPlayedInEpisode,
        my_score = MyScore,
        enemy_score = EnemyScore,
        initial_side = InitialSide,
        current_side = MySide,
        phase = Phase.ToString().ToLowerInvariant(),
        phase_time_left = PhaseTimeLeft,
        my_credits = MyCredits,
        enemy_credits = EnemyCredits,
        current_weapon = WeaponTag(CurrentPlayerWeapon),
        current_shield = CurrentPlayerShield,
        survived_last_round = SurvivedLastRound,
        has_spike = HasSpike,
        friendly_spike_dropped = FriendlySpikeDropped,
        spike_planted = SpikePlanted,
        planted_site = PlantedSiteKey,
        spike_defused = SpikeDefused,
        spike_detonated = SpikeDetonated,
        ally_alive = AliveFriendlyCount,
        enemy_alive = AliveEnemyCount,
        is_force_round = IsForceBuySituation,
        halftime_swapped_this_round = HalftimeSwappedThisRound,
        halftime_swap_count = HalftimeSwapCount,
        halftime_round13_observed = HalftimeRound13Observed,
        halftime_round13_side_behavior_valid = HalftimeRound13SideBehaviorValid,
        total_rounds_completed = TotalRoundsCompleted,
        total_rounds_won = TotalRoundsWon,
        attack_rounds_played = AttackRoundsPlayed,
        attack_rounds_won = AttackRoundsWon,
        defense_rounds_played = DefenseRoundsPlayed,
        defense_rounds_won = DefenseRoundsWon,
        econ_audited_rounds = EconAuditedRounds,
        econ_compliant_rounds = EconCompliantRounds,
        invalid_or_redundant_buy_attempts = InvalidOrRedundantBuyAttempts,
        valid_buys_executed = ValidBuysExecuted,
        kept_vandal_preserved_count = KeptVandalPreservedCount,
        kept_vandal_rebuy_violations = KeptVandalRebuyViolations,
        force_buy_audited = ForceBuyAudited,
        force_buy_compliant = ForceBuyCompliant,
        eco_save_audited = EcoSaveAudited,
        eco_save_compliant = EcoSaveCompliant,
        friendly_fire_hits = FriendlyFireHits,
        stationary_shots = TotalStationaryShots,
        moving_shots = MovingShots,
        total_shots = Shots,
        weapon_shots = weaponShots,
        weapon_accurate_shots = weaponAccurateShots,
        weapon_kills = weaponKills,
        plants_completed_by_player = PlantsCompletedByPlayer,
        plants_completed_by_team = PlantsCompletedByTeam,
        defuses_completed_by_player = DefusesCompletedByPlayer,
        dropped_spike_pickups_by_player = DroppedSpikePickupsByPlayer,
        cross_map_retakes_triggered = CrossMapRetakesTriggered,
        cross_map_retakes_won = CrossMapRetakesWon,
        last_round_won = LastRoundWon,
        last_round_outcome = LastRoundOutcome,
        match_ended = MatchEnded,
        match_won = MatchWon,
        match_outcome = MatchOutcome,
        utility_audit = BuildUtilityAuditSummary(),
        four_agent_audit = BuildFourAgentAuditSummary(),
        multimap_3d_audit = BuildMultiMap3DAuditSummary(),
        audio_belief_audit = BuildAudioBeliefAuditSummary(),
        round_history = roundHistory.ToArray(),
    };
}
