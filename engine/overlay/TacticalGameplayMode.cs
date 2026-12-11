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

public sealed class TacticalEnemySpec
{
    public float[] Pos { get; set; } = new float[] { 0f, 0f, 0f };
    public float Yaw { get; set; } = 0f;
    public bool AutoFaceStart { get; set; } = false;
    public string MoveMode { get; set; } = "hold"; // hold | jiggle | patrol | push_after_s | push_on_plant | push_on_defuse
    public float[]? PatrolTo { get; set; }
    public float[][]? Waypoints { get; set; }
    public float MoveSpeed { get; set; } = 3.2f;
    public float TriggerDelayS { get; set; } = 0f;
    public float TriggerProgressS { get; set; } = 0.8f;
    public int Tier { get; set; } = 1;
    public bool Fire { get; set; } = false;
    public bool Crouch { get; set; } = false;
    public int Hp { get; set; } = 150;
    public float HalfFovDeg { get; set; } = 75f;
}

public sealed class TacticalAllySpec
{
    public float[] Pos { get; set; } = new float[] { 0f, 0f, 0f };
    public float Yaw { get; set; } = 0f;
    public float[][]? Waypoints { get; set; }
    public float MoveSpeed { get; set; } = 4.6f;
    public float PauseAtEachS { get; set; } = 0.6f;
}

public sealed class TacticalEpisodeSpec
{
    public float[]? Start { get; set; }
    public float? Yaw { get; set; }
    public float? Pitch { get; set; }
    public string Role { get; set; } = "clear_route"; // clear_route | attacker | defender_hold | defender_retake
    public string Site { get; set; } = "A";           // A | B
    public float[]? Goal { get; set; }
    public float GoalRadius { get; set; } = 0.9f;
    public int InitialHp { get; set; } = 100;
    public int InitialShield { get; set; } = 50;
    public int InitialAmmo { get; set; } = 25;
    public float RoundTimeS { get; set; } = 55f;
    public float PostPlantTimeS { get; set; } = 45f;
    public float[]? SpikePlantedPos { get; set; }
    public TacticalEnemySpec[] Enemies { get; set; } = Array.Empty<TacticalEnemySpec>();
    public TacticalAllySpec? Ally { get; set; }
}

/// <summary>
/// Unified Stage N3 (tactical_combat, 8D) + Stage N4/N5 (tactical_round, 9D with Spike plant/defuse & live fire) mode.
/// Strict zero-privilege design: NO target markers, NO minimap enemy dots, NO privileged HUD counters.
/// All ground-truth combat/interaction diagnostics live strictly in Info() / ViewDiagnostics() for offline supervision & scoring.
/// </summary>
public sealed class TacticalGameplayMode : MovementMode
{
    public const float PlantDuration = 4.0f;
    public const float DefuseDuration = 7.0f;
    public const float HalfDefuseTime = 3.5f;
    public const float DefuseMaxRange = 1.80f;

    // Official Lotus ground-level Spike plant zones (verified walkable floor around Site A Default & Site B Pillar)
    public static readonly Rect2 LotusSiteA = new(-2.1f, -1.2f, 6.7f, 7.0f);  // x in [-2.1, 4.6], z in [-1.2, 5.8]
    public static readonly Rect2 LotusSiteB = new(-51.4f, 13.8f, 7.6f, 7.6f); // x in [-51.4, -43.8], z in [13.8, 21.4]

    sealed class ActiveBot
    {
        public required BotCharacter Body;
        public required BotBrain Brain;
        public required TacticalEnemySpec Spec;
        public Vector3 AnchorA;
        public Vector3 AnchorB;
        public Vector3[] Route = Array.Empty<Vector3>();
        public int RouteIdx;
        public bool Triggered;
        public float TriggerAt = -1f;
        public float Phase;
        public int LastHp;
        public bool CountedKill;
    }

    sealed class ActiveAlly
    {
        public required BotCharacter Body;
        public required TacticalAllySpec Spec;
        public Vector3[] Route = Array.Empty<Vector3>();
        public int RouteIdx;
        public float PauseLeft;
    }

    readonly AgentConfig config;
    readonly MapSpot spot;
    readonly List<ActiveBot> bots = new();
    ActiveAlly? ally;
    SpikeFx? spikeNode;
    readonly List<Node3D> floorMarkers = new();
    TacticalEpisodeSpec activeSpec = new();

    public TacticalEpisodeSpec Spec => activeSpec;
    public bool IsRoundMode => config.Mode == "tactical_round";
    public string Role => activeSpec.Role;
    public string SiteKey => activeSpec.Site;

    // Round & Spike state (visible on PlayerHud only via authentic player-visible cues)
    public bool HasSpike { get; private set; }
    public bool SpikePlanted { get; private set; }
    public bool SpikeDefused { get; private set; }
    public bool SpikeDetonated { get; private set; }
    public Vector3 SpikeWorldPos { get; private set; }
    public float RoundTimeLeft { get; private set; } = 55f;
    public float PostPlantTimeLeft { get; private set; } = 45f;
    public bool InPlantZone { get; private set; }
    public bool InDefuseRange { get; private set; }
    public bool IsPlanting { get; private set; }
    public bool IsDefusing { get; private set; }
    public float PlantProgress { get; private set; }
    public float DefuseProgress { get; private set; }
    public float DefuseCheckpoint { get; private set; }
    public float RecentDamageFlash { get; private set; }
    float nextBeepAt;
    float prevTotalHealth = 150f;

    // Factual audit counters (strictly Info-only, never shown on HUD)
    public int Spawned { get; private set; }
    public int AliveEnemies => bots.Count(b => GodotObject.IsInstanceValid(b.Body) && !b.Body.Dead);
    public int StationaryShots { get; private set; }
    public int MovingShotCount => MovingShots;
    public int ShotsWithVisibleEnemy { get; private set; }
    public int FalseFireEmptyShots { get; private set; }
    public float LastEnemyVisibleOrKilledAt { get; private set; } = -99f;
    public float DamageDealt { get; private set; }
    public float DamageTaken { get; private set; }
    public bool ReachedPlantSite { get; private set; }
    public int PlantStarts { get; private set; }
    public int PlantInterrupts { get; private set; }
    public bool PlantCompleted { get; private set; }
    public int DefuseStarts { get; private set; }
    public bool DefuseHalfReached { get; private set; }
    public int DefuseInterrupts { get; private set; }
    public bool DefuseResumedAfterKill { get; private set; }
    public bool DefuseCompleted { get; private set; }
    int killsAtLastDefuseInterrupt = -1;

    public bool RoundEnded { get; private set; }
    public bool RoundWon { get; private set; }
    public string RoundOutcome { get; private set; } = "";

    public TacticalGameplayMode(AgentConfig c)
    {
        config = c;
        spot = MapSpots.ByKey(c.Map);
        if (c.RequireRealMap && (!RealMap.IsComplete(spot.RealMapFolder)
            || MapAssets.Find(spot.RealMapFolder + "/collision.json") == null))
            throw new InvalidOperationException("Real map assets are required for tactical gameplay");

        if (c.Enemies.Length > 0)
        {
            activeSpec.Enemies = c.Enemies.Select(p => new TacticalEnemySpec
            {
                Pos = p,
                AutoFaceStart = true,
                Tier = c.EnemyTier,
                Fire = c.EnemyFire,
            }).ToArray();
        }
    }

    public override string Key => config.Mode == "tactical_round" ? "agent_tactical_round" : "agent_tactical_combat";
    public override string Name => config.Mode == "tactical_round" ? "Tactical Round" : "Tactical Combat";
    public override string Description => config.Task;
    public override bool Timed => false;
    public override bool SimulatesMatch => true;
    public override bool WeaponSlots => false;
    public override MapSpot? Map => spot;
    public override Vector3 StartFeet => config.StartPosition;
    public override float StartYaw => config.StartYaw;

    public void ConfigureEpisode(JsonElement specEl)
    {
        var parsed = JsonSerializer.Deserialize<TacticalEpisodeSpec>(specEl.GetRawText(), AgentConfig.Json)
            ?? throw new ArgumentException("Invalid tactical_spec");
        activeSpec = parsed;
        if (parsed.Start is { Length: 3 } st && st.All(float.IsFinite))
            config.Start = st;
        if (parsed.Yaw is { } y && float.IsFinite(y))
            config.StartYaw = y;
        if (parsed.Pitch is { } pt && float.IsFinite(pt))
            config.StartPitch = Mathf.Clamp(pt, -80f, 80f);
        else
            config.StartPitch = 0f;
        if (parsed.Goal is { Length: 3 } gl && gl.All(float.IsFinite))
            config.Goal = gl;
        config.GoalRadius = Mathf.Clamp(parsed.GoalRadius, 0.25f, 6.0f);
        config.YawJitter = 0f;
        config.StartJitter = 0f;
        config.InitialAmmo = Math.Clamp(parsed.InitialAmmo, 0, 25);
    }

    static Vector3 Vec(float[] p) => new(p[0], p[1], p[2]);
    public Rect2 ActivePlantRect => string.Equals(activeSpec.Site, "B", StringComparison.OrdinalIgnoreCase) ? LotusSiteB : LotusSiteA;

    public bool IsInsidePlantZone(Vector3 feet)
    {
        var r = ActivePlantRect;
        return feet.X >= r.Position.X && feet.X <= r.End.X && feet.Z >= r.Position.Y && feet.Z <= r.End.Y;
    }

    protected override void Setup() { }

    public void ResetEpisode()
    {
        foreach (var b in bots)
            if (GodotObject.IsInstanceValid(b.Body)) b.Body.Free();
        bots.Clear();
        if (ally != null && GodotObject.IsInstanceValid(ally.Body)) ally.Body.Free();
        ally = null;
        if (spikeNode != null && GodotObject.IsInstanceValid(spikeNode)) spikeNode.Free();
        spikeNode = null;
        foreach (var m in floorMarkers)
            if (GodotObject.IsInstanceValid(m)) m.Free();
        floorMarkers.Clear();

        Shots = Hits = Kills = HeadHits = Deaths = Score = MovingShots = 0;
        StationaryShots = ShotsWithVisibleEnemy = FalseFireEmptyShots = 0;
        LastEnemyVisibleOrKilledAt = -99f;
        DamageDealt = DamageTaken = 0f;
        ReachedPlantSite = PlantCompleted = DefuseHalfReached = DefuseResumedAfterKill = DefuseCompleted = false;
        PlantStarts = PlantInterrupts = DefuseStarts = DefuseInterrupts = 0;
        killsAtLastDefuseInterrupt = -1;
        RoundEnded = RoundWon = false;
        RoundOutcome = "";
        KillTimes.Clear();
        KillBanner = (0, 0);
        LastShotZone = HitZone.None;

        var gs = (GameSession)G;
        gs.Player.Hp = Math.Clamp(activeSpec.InitialHp, 1, 100);
        gs.Player.Shield = Math.Clamp(activeSpec.InitialShield, 0, 50);
        prevTotalHealth = gs.Player.Hp + gs.Player.Shield;
        RecentDamageFlash = 0f;

        RoundTimeLeft = Mathf.Clamp(activeSpec.RoundTimeS, 5f, 180f);
        PostPlantTimeLeft = Mathf.Clamp(activeSpec.PostPlantTimeS, 5f, 60f);
        IsPlanting = IsDefusing = false;
        PlantProgress = DefuseProgress = DefuseCheckpoint = 0f;
        SpikeDefused = SpikeDetonated = false;

        HasSpike = IsRoundMode && string.Equals(activeSpec.Role, "attacker", StringComparison.OrdinalIgnoreCase);
        SpikePlanted = false;

        if (IsRoundMode)
        {
            BuildSiteFloorBrackets(ActivePlantRect);
            if (string.Equals(activeSpec.Role, "defender_retake", StringComparison.OrdinalIgnoreCase)
                || activeSpec.SpikePlantedPos is { Length: 3 })
            {
                var rawPos = activeSpec.SpikePlantedPos is { Length: 3 } sp
                    ? Vec(sp)
                    : (string.Equals(activeSpec.Site, "B", StringComparison.OrdinalIgnoreCase)
                        ? new Vector3(-47.6f, 0f, 17.6f)
                        : new Vector3(1.8f, 0f, 2.2f));
                PlaceSpikeOnFloor(MapMode.StandOnFloor(rawPos, G.Solid));
            }
        }

        Spawned = 0;
        foreach (var es in activeSpec.Enemies)
        {
            var feet = MapMode.StandOnFloor(Vec(es.Pos), G.Solid);
            var body = BotCharacter.Create(G.Enemy, Main.I.Settings.Outlines, Rng.Next(BotAssets.Variants.Length));
            body.Hp = Math.Clamp(es.Hp, 1, 150);
            body.Crouched = es.Crouch;
            body.SpawnTime = G.Now;
            G.World.AddChild(body);
            body.Feet = feet;
            body.SetProcess(false);

            Vector3 held;
            if (es.AutoFaceStart)
            {
                held = (G.View.Eye - body.Head).Normalized();
                body.FacingYaw = Mathf.RadToDeg(Mathf.Atan2(held.X, -held.Z));
            }
            else
            {
                body.FacingYaw = es.Yaw;
                float rad = Mathf.DegToRad(es.Yaw);
                held = new Vector3(Mathf.Sin(rad), 0f, -Mathf.Cos(rad)).Normalized();
            }
            body._Process(1.0 / config.PhysicsHz);

            var skill = Difficulty.Get(Math.Clamp(es.Tier, 0, 4)).Bot;
            var brain = new BotBrain(body, skill, Rng)
            {
                HeldDir = held,
                HalfFovDeg = Mathf.Clamp(es.HalfFovDeg, 25f, 160f),
                Enabled = es.Fire,
            };

            var anchorB = es.PatrolTo is { Length: 3 } pt ? MapMode.StandOnFloor(Vec(pt), G.Solid) : feet;
            var route = es.Waypoints is { Length: > 0 } wps
                ? wps.Where(w => w.Length == 3).Select(w => MapMode.StandOnFloor(Vec(w), G.Solid)).ToArray()
                : (es.PatrolTo is { Length: 3 } ? new[] { anchorB } : Array.Empty<Vector3>());

            bool immediate = es.MoveMode is "hold" or "jiggle" or "patrol";
            float trigAt = es.MoveMode == "push_after_s" ? Mathf.Max(0f, es.TriggerDelayS) : -1f;

            bots.Add(new ActiveBot
            {
                Body = body,
                Brain = brain,
                Spec = es,
                AnchorA = feet,
                AnchorB = anchorB,
                Route = route,
                RouteIdx = 0,
                Triggered = immediate,
                TriggerAt = trigAt,
                Phase = 0f,
                LastHp = body.Hp,
            });
            Spawned++;
        }

        if (activeSpec.Ally is { } al && al.Pos is { Length: 3 })
        {
            var aFeet = MapMode.StandOnFloor(Vec(al.Pos), G.Solid);
            // Distinct cyan/green friendly color with outlines=false so ally never resembles red enemy highlight!
            var aBody = BotCharacter.Create(new Color(0.12f, 0.85f, 0.55f), false, 0);
            aBody.Hp = 150;
            aBody.QuietSteps = true;
            aBody.SpawnTime = G.Now;
            G.World.AddChild(aBody);
            aBody.Feet = aFeet;
            aBody.FacingYaw = al.Yaw;
            aBody.SetProcess(false);
            aBody._Process(1.0 / config.PhysicsHz);
            var aRoute = al.Waypoints is { Length: > 0 } aw
                ? aw.Where(w => w.Length == 3).Select(w => MapMode.StandOnFloor(Vec(w), G.Solid)).ToArray()
                : Array.Empty<Vector3>();
            ally = new ActiveAlly { Body = aBody, Spec = al, Route = aRoute, RouteIdx = 0, PauseLeft = 0.25f };
        }

        UpdateZoneFlags();
    }

    void BuildSiteFloorBrackets(Rect2 rect)
    {
        // Subtle Valorant-like floor perimeter strips on the plant zone so human/camera looking at site floor sees legal plant bounds
        var mat = new StandardMaterial3D
        {
            AlbedoColor = new Color(0.95f, 0.78f, 0.25f, 0.75f),
            EmissionEnabled = true,
            Emission = new Color(0.85f, 0.65f, 0.15f),
            EmissionEnergyMultiplier = 0.6f,
            ShadingMode = BaseMaterial3D.ShadingModeEnum.Unshaded,
        };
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

    void PlaceSpikeOnFloor(Vector3 floorPos)
    {
        SpikePlanted = true;
        HasSpike = false;
        SpikeWorldPos = floorPos;
        if (spikeNode != null && GodotObject.IsInstanceValid(spikeNode)) spikeNode.Free();
        spikeNode = SpikeFx.Create();
        G.World.AddChild(spikeNode);
        spikeNode.GlobalPosition = floorPos;
        spikeNode.Beep();
        nextBeepAt = G.Now + 1.0f;
    }

    void UpdateZoneFlags()
    {
        var feet = ((GameSession)G).PlayerFeet;
        InPlantZone = IsRoundMode && HasSpike && !SpikePlanted && IsInsidePlantZone(feet);
        if (InPlantZone) ReachedPlantSite = true;
        InDefuseRange = IsRoundMode && SpikePlanted && !SpikeDefused && !SpikeDetonated
            && !string.Equals(activeSpec.Role, "attacker", StringComparison.OrdinalIgnoreCase)
            && new Vector2(feet.X - SpikeWorldPos.X, feet.Z - SpikeWorldPos.Z).Length() <= DefuseMaxRange;
    }

    void UpdateBotMotion(ActiveBot b, float dt)
    {
        if (!GodotObject.IsInstanceValid(b.Body) || b.Body.Dead)
        {
            if (GodotObject.IsInstanceValid(b.Body)) b.Body.Velocity = Vector3.Zero;
            return;
        }

        if (!b.Triggered && b.TriggerAt >= 0f && G.Now >= b.TriggerAt)
            b.Triggered = true;

        string mm = b.Spec.MoveMode;
        if ((mm == "jiggle" || mm == "patrol") && b.AnchorA.DistanceTo(b.AnchorB) > 0.15f)
        {
            float segLen = b.AnchorA.DistanceTo(b.AnchorB);
            float spd = Mathf.Clamp(b.Spec.MoveSpeed, 1.0f, 5.4f);
            // Smooth triangle wave between AnchorA and AnchorB
            b.Phase = (b.Phase + dt * spd / Mathf.Max(0.25f, segLen)) % 2.0f;
            float t = b.Phase <= 1.0f ? b.Phase : 2.0f - b.Phase;
            var nextPos = MapMode.StandOnFloor(b.AnchorA.Lerp(b.AnchorB, t), G.Solid);
            var vel = (nextPos - b.Body.Feet) / Mathf.Max(dt, 1e-4f);
            b.Body.Feet = nextPos;
            b.Body.Velocity = new Vector3(vel.X, 0f, vel.Z);
            if (!b.Brain.SeesPlayer)
            {
                float rad = Mathf.DegToRad(b.Spec.Yaw);
                if (b.Spec.AutoFaceStart)
                {
                    var toP = (G.View.Eye - b.Body.Head).Normalized();
                    b.Body.FacingYaw = Mathf.RadToDeg(Mathf.Atan2(toP.X, -toP.Z));
                    b.Brain.HeldDir = toP;
                }
                else
                {
                    b.Body.FacingYaw = b.Spec.Yaw;
                    b.Brain.HeldDir = new Vector3(Mathf.Sin(rad), 0f, -Mathf.Cos(rad)).Normalized();
                }
            }
        }
        else if (b.Triggered && mm is "push_after_s" or "push_on_plant" or "push_on_defuse" && b.RouteIdx < b.Route.Length)
        {
            // Pause movement while actively shooting a visible player if skill doesn't run-and-gun
            if (b.Brain.SeesPlayer && b.Spec.Fire)
            {
                b.Body.Velocity = Vector3.Zero;
                return;
            }
            var target = b.Route[b.RouteIdx];
            var cur = b.Body.Feet;
            var diff = new Vector3(target.X - cur.X, 0f, target.Z - cur.Z);
            float d = diff.Length();
            float step = Mathf.Clamp(b.Spec.MoveSpeed, 1.2f, 5.4f) * dt;
            if (d <= Mathf.Max(0.25f, step))
            {
                b.Body.Feet = target;
                b.RouteIdx++;
                if (b.RouteIdx >= b.Route.Length) b.Body.Velocity = Vector3.Zero;
            }
            else
            {
                var dir = diff / d;
                float frac = Mathf.Clamp(step / d, 0f, 1f);
                var nextPos = new Vector3(cur.X + dir.X * step, Mathf.Lerp(cur.Y, target.Y, frac), cur.Z + dir.Z * step);
                float gnd = Collision.Ground(nextPos + new Vector3(0f, 0.45f, 0f), G.Solid);
                if (float.IsFinite(gnd) && Mathf.Abs(gnd - nextPos.Y) <= 0.60f)
                    nextPos.Y = gnd;
                b.Body.Feet = nextPos;
                b.Body.Velocity = dir * Mathf.Clamp(b.Spec.MoveSpeed, 1.2f, 5.4f);
                if (!b.Brain.SeesPlayer)
                {
                    b.Body.FacingYaw = Mathf.RadToDeg(Mathf.Atan2(dir.X, -dir.Z));
                    b.Brain.HeldDir = dir;
                }
            }
        }
        else
        {
            b.Body.Velocity = Vector3.Zero;
        }
    }

    void UpdateAllyMotion(float dt)
    {
        if (ally == null || !GodotObject.IsInstanceValid(ally.Body)) return;
        if (ally.RouteIdx >= ally.Route.Length)
        {
            ally.Body.Velocity = Vector3.Zero;
            ally.Body._Process(dt);
            return;
        }
        if (ally.PauseLeft > 0f)
        {
            ally.PauseLeft -= dt;
            ally.Body.Velocity = Vector3.Zero;
            ally.Body._Process(dt);
            return;
        }
        var target = ally.Route[ally.RouteIdx];
        var cur = ally.Body.Feet;
        var diff = new Vector3(target.X - cur.X, 0f, target.Z - cur.Z);
        float d = diff.Length();
        float spd = Mathf.Clamp(ally.Spec.MoveSpeed, 1.5f, 5.4f);
        if (d <= Mathf.Max(0.25f, spd * dt))
        {
            ally.Body.Feet = target;
            ally.RouteIdx++;
            ally.PauseLeft = Mathf.Max(0f, ally.Spec.PauseAtEachS);
            ally.Body.Velocity = Vector3.Zero;
        }
        else
        {
            var dir = diff / d;
            float step = spd * dt;
            float frac = Mathf.Clamp(step / d, 0f, 1f);
            var nextPos = new Vector3(cur.X + dir.X * step, Mathf.Lerp(cur.Y, target.Y, frac), cur.Z + dir.Z * step);
            float gnd = Collision.Ground(nextPos + new Vector3(0f, 0.45f, 0f), G.Solid);
            if (float.IsFinite(gnd) && Mathf.Abs(gnd - nextPos.Y) <= 0.60f)
                nextPos.Y = gnd;
            ally.Body.Feet = nextPos;
            ally.Body.Velocity = dir * spd;
            ally.Body.FacingYaw = Mathf.RadToDeg(Mathf.Atan2(dir.X, -dir.Z));
        }
        ally.Body._Process(dt);
    }

    public override void Update(float dt)
    {
        var gs = (GameSession)G;
        float curHealth = Mathf.Max(0f, gs.Player.Hp) + Mathf.Max(0f, gs.Player.Shield);
        if (curHealth < prevTotalHealth - 0.01f)
        {
            DamageTaken += prevTotalHealth - curHealth;
            RecentDamageFlash = 1.0f;
        }
        prevTotalHealth = curHealth;
        RecentDamageFlash = Mathf.Max(0f, RecentDamageFlash - dt / 0.22f);

        if (AnyEnemyCurrentlyVisibleToCamera())
            LastEnemyVisibleOrKilledAt = G.Now;

        foreach (var b in bots)
        {
            if (!GodotObject.IsInstanceValid(b.Body) || b.Body.IsQueuedForDeletion()) continue;
            UpdateBotMotion(b, dt);
            b.Brain.Update(G, dt);
            b.Body._Process(dt);
        }
        UpdateAllyMotion(dt);

        if (gs.Player.Dead)
        {
            if (IsRoundMode && !RoundEnded)
            {
                RoundEnded = true;
                RoundWon = false;
                RoundOutcome = "player_eliminated";
            }
            return;
        }

        if (!IsRoundMode || RoundEnded) return;

        UpdateZoneFlags();
        bool wantInteract = gs.AgentInteractHeld && !gs.AgentFireHeld;

        // 1. Spike Planting & Defusing State Machine
        if (HasSpike && !SpikePlanted)
        {
            if (wantInteract && InPlantZone && gs.Mover.Grounded)
            {
                // Braking & holstering rifle while planting
                gs.Mover.Vel *= Mathf.Max(0f, 1f - 18f * dt);
                if (gs.Gun != null) gs.Gun.EquipLeft = Mathf.Max(gs.Gun.EquipLeft, 0.20f);
                if (!IsPlanting)
                {
                    IsPlanting = true;
                    PlantProgress = 0f;
                    PlantStarts++;
                }
                PlantProgress += dt;
                if (PlantProgress >= PlantDuration)
                {
                    IsPlanting = false;
                    PlantProgress = PlantDuration;
                    PlantCompleted = true;
                    PlaceSpikeOnFloor(MapMode.StandOnFloor(gs.PlayerFeet, G.Solid));
                    // Trigger post-plant retake bots!
                    foreach (var b in bots)
                    {
                        if (b.Spec.MoveMode == "push_on_plant" && !b.Triggered)
                            b.TriggerAt = G.Now + Mathf.Max(0f, b.Spec.TriggerDelayS);
                    }
                }
            }
            else if (IsPlanting)
            {
                IsPlanting = false;
                PlantProgress = 0f;
                PlantInterrupts++;
            }
        }
        else if (SpikePlanted && !SpikeDefused && !SpikeDetonated)
        {
            if (!string.Equals(activeSpec.Role, "attacker", StringComparison.OrdinalIgnoreCase)
                && wantInteract && InDefuseRange && gs.Mover.Grounded)
            {
                gs.Mover.Vel *= Mathf.Max(0f, 1f - 18f * dt);
                if (gs.Gun != null) gs.Gun.EquipLeft = Mathf.Max(gs.Gun.EquipLeft, 0.20f);
                if (!IsDefusing)
                {
                    IsDefusing = true;
                    DefuseProgress = DefuseCheckpoint;
                    DefuseStarts++;
                    if (killsAtLastDefuseInterrupt >= 0 && Kills > killsAtLastDefuseInterrupt)
                        DefuseResumedAfterKill = true;
                }
                DefuseProgress += dt;
                spikeNode?.SetDefuse(DefuseProgress / DefuseDuration);
                if (DefuseProgress >= HalfDefuseTime && DefuseCheckpoint < HalfDefuseTime)
                {
                    DefuseCheckpoint = HalfDefuseTime;
                    DefuseHalfReached = true;
                }
                foreach (var b in bots)
                {
                    if (b.Spec.MoveMode == "push_on_defuse" && !b.Triggered && DefuseProgress >= b.Spec.TriggerProgressS)
                        b.TriggerAt = G.Now + Mathf.Max(0f, b.Spec.TriggerDelayS);
                }
                if (DefuseProgress >= DefuseDuration)
                {
                    IsDefusing = false;
                    DefuseProgress = DefuseDuration;
                    DefuseCompleted = true;
                    SpikeDefused = true;
                    spikeNode?.Disarm();
                    RoundEnded = true;
                    RoundWon = true;
                    RoundOutcome = "spike_defused";
                    return;
                }
            }
            else if (IsDefusing)
            {
                IsDefusing = false;
                DefuseProgress = DefuseCheckpoint;
                DefuseInterrupts++;
                killsAtLastDefuseInterrupt = Kills;
                spikeNode?.SetDefuse(-1f);
            }
        }

        // 2. Spike Beep & Round/Post-Plant Clocks
        if (!SpikePlanted)
        {
            RoundTimeLeft = Mathf.Max(0f, RoundTimeLeft - dt);
            // Defender hold: win immediately once all scheduled attackers have spawned/triggered and been eliminated
            if (string.Equals(activeSpec.Role, "defender_hold", StringComparison.OrdinalIgnoreCase)
                && Spawned > 0 && AliveEnemies == 0)
            {
                RoundEnded = true;
                RoundWon = true;
                RoundOutcome = "all_attackers_eliminated";
                return;
            }
            if (RoundTimeLeft <= 0f)
            {
                RoundEnded = true;
                bool isAtk = string.Equals(activeSpec.Role, "attacker", StringComparison.OrdinalIgnoreCase);
                RoundWon = !isAtk;
                RoundOutcome = isAtk ? "round_time_expired_no_plant" : "site_held_time_expired";
                return;
            }
        }
        else if (!SpikeDefused && !SpikeDetonated)
        {
            PostPlantTimeLeft = Mathf.Max(0f, PostPlantTimeLeft - dt);
            if (G.Now >= nextBeepAt && spikeNode != null)
            {
                spikeNode.Beep();
                float interval = PostPlantTimeLeft > 20f ? 1.0f : PostPlantTimeLeft > 10f ? 0.5f : PostPlantTimeLeft > 5f ? 0.25f : 0.12f;
                nextBeepAt = G.Now + interval;
            }
            // Attacker post-plant: once Spike is planted AND all defenders (including retake wave) are eliminated -> attacker wins!
            if (string.Equals(activeSpec.Role, "attacker", StringComparison.OrdinalIgnoreCase) && AliveEnemies == 0)
            {
                RoundEnded = true;
                RoundWon = true;
                RoundOutcome = "spike_planted_and_defenders_eliminated";
                return;
            }
            if (PostPlantTimeLeft <= 0f)
            {
                SpikeDetonated = true;
                SpikeFx.Detonate(G.World, SpikeWorldPos);
                RoundEnded = true;
                RoundWon = string.Equals(activeSpec.Role, "attacker", StringComparison.OrdinalIgnoreCase);
                RoundOutcome = "spike_detonated";
                return;
            }
        }
    }

    bool AnyEnemyCurrentlyVisibleToCamera()
    {
        var gs = (GameSession)G;
        var eye = gs.View.Eye;
        var fwd = gs.View.Forward;
        foreach (var b in bots)
        {
            if (!GodotObject.IsInstanceValid(b.Body) || b.Body.Dead) continue;
            var feet = b.Body.Feet;
            var head = b.Body.Head;
            var toCenter = (feet + new Vector3(0f, 0.95f, 0f)) - eye;
            float dist = toCenter.Length();
            if (dist < 0.15f || dist > 80f) continue;
            var dir = toCenter / dist;
            float ang = Mathf.RadToDeg(Mathf.Acos(Mathf.Clamp(fwd.Dot(dir), -1f, 1f)));
            if (ang <= 66f)
            {
                // Lateral vector perpendicular to sightline covering actual 0.68m BotCharacter shoulder/arm/leg silhouette
                var right = new Vector3(-dir.Z, 0f, dir.X).Normalized();
                Vector3[] checkPts =
                {
                    head,
                    head + new Vector3(0f, 0.12f, 0f),
                    feet + new Vector3(0f, 1.08f, 0f),
                    feet + new Vector3(0f, 0.58f, 0f),
                    feet + new Vector3(0f, 1.18f, 0f) + right * 0.34f,
                    feet + new Vector3(0f, 1.18f, 0f) - right * 0.34f,
                    feet + new Vector3(0f, 0.62f, 0f) + right * 0.28f,
                    feet + new Vector3(0f, 0.62f, 0f) - right * 0.28f,
                };
                foreach (var pt in checkPts)
                {
                    if (G.LineOfSight(eye, pt))
                        return true;
                }
            }
        }
        return false;
    }

    public override void OnPlayerDied() => Deaths++;

    public override float OnBullet(Vector3 o, Vector3 d, bool accurate)
    {
        CountShot(accurate);
        if (accurate) StationaryShots++;
        bool visibleNow = AnyEnemyCurrentlyVisibleToCamera();
        if (visibleNow)
        {
            ShotsWithVisibleEnemy++;
            LastEnemyVisibleOrKilledAt = G.Now;
        }
        else if (G.Now - LastEnemyVisibleOrKilledAt > 1.25f)
        {
            FalseFireEmptyShots++;
        }

        int hpBefore = bots.Where(b => GodotObject.IsInstanceValid(b.Body) && !b.Body.Dead).Sum(b => b.Body.Hp);
        var hit = ShootBots(bots.Select(b => b.Body), o, d, out _, out bool killed, out float dist, Wall(o, d));
        int hpAfter = bots.Where(b => GodotObject.IsInstanceValid(b.Body) && !b.Body.Dead).Sum(b => b.Body.Hp);
        if (hpBefore > hpAfter) DamageDealt += hpBefore - hpAfter;
        if (killed) LastEnemyVisibleOrKilledAt = G.Now;
        return hit == null ? float.PositiveInfinity : dist;
    }

    // Diagnostic-only channels (quarantined to Info() and AgentViewDiagnostics(), NEVER policy observations)
    public object[] ReplayEnemyStates => bots.Select((b, i) =>
    {
        bool exists = GodotObject.IsInstanceValid(b.Body) && !b.Body.IsQueuedForDeletion();
        return (object)new
        {
            index = i,
            exists,
            hp = exists ? b.Body.Hp : 0,
            dead = !exists || b.Body.Dead,
            move_mode = b.Spec.MoveMode,
            triggered = b.Triggered,
            firing_enabled = b.Spec.Fire,
            sees_player = exists && !b.Body.Dead && b.Brain.SeesPlayer,
            position = exists ? new[] { b.Body.Feet.X, b.Body.Feet.Y, b.Body.Feet.Z } : new float[3],
            yaw = exists ? b.Body.FacingYaw : 0f,
            velocity = exists ? new[] { b.Body.Velocity.X, b.Body.Velocity.Y, b.Body.Velocity.Z } : new float[3],
        };
    }).ToArray();

    public object? ReplayAllyState => ally == null || !GodotObject.IsInstanceValid(ally.Body)
        ? null
        : new
        {
            position = new[] { ally.Body.Feet.X, ally.Body.Feet.Y, ally.Body.Feet.Z },
            yaw = ally.Body.FacingYaw,
            velocity = new[] { ally.Body.Velocity.X, ally.Body.Velocity.Y, ally.Body.Velocity.Z },
            route_idx = ally.RouteIdx,
            route_len = ally.Route.Length,
        };

    public object[] ViewDiagnostics(Camera3D camera)
    {
        var gs = (GameSession)G;
        var eye = gs.View.Eye;
        var view = gs.View;
        var rect = camera.GetViewport().GetVisibleRect();
        return bots.Select((b, i) =>
        {
            bool exists = GodotObject.IsInstanceValid(b.Body) && !b.Body.IsQueuedForDeletion();
            if (!exists) return (object)new { index = i, exists = false, dead = true };
            Vector3 head = b.Body.Head, feet = b.Body.Feet, chest = feet + new Vector3(0f, 1.05f, 0f);
            Vector2 hp = camera.UnprojectPosition(head), fp = camera.UnprojectPosition(feet), cp = camera.UnprojectPosition(chest);
            var deltaH = head - eye;
            var deltaC = chest - eye;
            bool headLos = G.LineOfSight(eye, head);
            bool chestLos = G.LineOfSight(eye, chest);
            bool behind = camera.IsPositionBehind(head);
            return (object)new
            {
                index = i,
                exists = true,
                dead = b.Body.Dead,
                hp = b.Body.Hp,
                head_world = new[] { head.X, head.Y, head.Z },
                chest_world = new[] { chest.X, chest.Y, chest.Z },
                feet_world = new[] { feet.X, feet.Y, feet.Z },
                head_pixel = new[] { hp.X, hp.Y },
                chest_pixel = new[] { cp.X, cp.Y },
                feet_pixel = new[] { fp.X, fp.Y },
                angular_head_error = view.AngleTo(head),
                yaw_error = Mathf.Wrap(Mathf.RadToDeg(Mathf.Atan2(deltaH.X, -deltaH.Z)) - view.ViewYaw, -180f, 180f),
                pitch_error = Mathf.RadToDeg(Mathf.Atan2(deltaH.Y, new Vector2(deltaH.X, deltaH.Z).Length())) - view.ViewPitch,
                chest_yaw_error = Mathf.Wrap(Mathf.RadToDeg(Mathf.Atan2(deltaC.X, -deltaC.Z)) - view.ViewYaw, -180f, 180f),
                chest_pitch_error = Mathf.RadToDeg(Mathf.Atan2(deltaC.Y, new Vector2(deltaC.X, deltaC.Z).Length())) - view.ViewPitch,
                head_line_of_sight = headLos,
                chest_line_of_sight = chestLos,
                behind_camera = behind,
                head_in_viewport = !behind && rect.HasPoint(hp),
                chest_in_viewport = !camera.IsPositionBehind(chest) && rect.HasPoint(cp),
                horizontal_distance = new Vector2(feet.X - eye.X, feet.Z - eye.Z).Length(),
                sees_player = !b.Body.Dead && b.Brain.SeesPlayer,
            };
        }).ToArray();
    }

    public object TacticalSummaryInfo() => new
    {
        role = activeSpec.Role,
        site = activeSpec.Site,
        has_spike = HasSpike,
        spike_planted = SpikePlanted,
        spike_defused = SpikeDefused,
        spike_detonated = SpikeDetonated,
        spike_world_pos = SpikePlanted ? new[] { SpikeWorldPos.X, SpikeWorldPos.Y, SpikeWorldPos.Z } : null,
        round_time_left = RoundTimeLeft,
        post_plant_time_left = PostPlantTimeLeft,
        in_plant_zone = InPlantZone,
        in_defuse_range = InDefuseRange,
        is_planting = IsPlanting,
        is_defusing = IsDefusing,
        plant_progress = PlantProgress,
        defuse_progress = DefuseProgress,
        defuse_checkpoint = DefuseCheckpoint,
        reached_plant_site = ReachedPlantSite,
        plant_starts = PlantStarts,
        plant_interrupts = PlantInterrupts,
        plant_completed = PlantCompleted,
        defuse_starts = DefuseStarts,
        defuse_half_reached = DefuseHalfReached,
        defuse_interrupts = DefuseInterrupts,
        defuse_resumed_after_kill = DefuseResumedAfterKill,
        defuse_completed = DefuseCompleted,
        enemies_spawned = Spawned,
        enemies_alive = AliveEnemies,
        stationary_shots = StationaryShots,
        moving_shots = MovingShots,
        shots_with_visible_enemy = ShotsWithVisibleEnemy,
        false_fire_empty_shots = FalseFireEmptyShots,
        damage_dealt = DamageDealt,
        damage_taken = DamageTaken,
        ally_state = ReplayAllyState,
        round_ended = RoundEnded,
        round_won = RoundWon,
        round_outcome = RoundOutcome,
    };
}
