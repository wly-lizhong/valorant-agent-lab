using Godot;
using CaValAim.Core;
using CaValAim.Game;
using CaValAim.Game.Bots;
using CaValAim.Maps;
using CaValAim.Modes;
using CaValAim.World;

namespace CaValAim.AgentLab;

/// <summary>One episode, no upstream auto-respawn, previews, guides or omniscient focus.</summary>
public sealed class MovementCombatMode : MovementMode
{
    readonly AgentConfig config;
    readonly MapSpot spot;
    readonly List<(BotCharacter Body, BotBrain Brain)> bots = new();
    public int Spawned { get; private set; }
    // Diagnostic-only replay checks. Never rendered or passed into the policy observation.
    public object[] ReplayEnemyStates => bots.Select((b, i) => {
        bool exists = GodotObject.IsInstanceValid(b.Body) && !b.Body.IsQueuedForDeletion();
        return (object)new {
            index = i, exists,
            hp = exists ? b.Body.Hp : 0, dead = !exists || b.Body.Dead,
            position = exists ? new[] { b.Body.Feet.X, b.Body.Feet.Y, b.Body.Feet.Z } : new float[3],
            yaw = exists ? b.Body.FacingYaw : 0,
            velocity = exists ? new[] { b.Body.Velocity.X, b.Body.Velocity.Y, b.Body.Velocity.Z } : new float[3],
            variant = exists ? b.Body.Variant : -1
        };
    }).ToArray();
    public int MovingShotCount => MovingShots;
    public object[] ViewDiagnostics(Camera3D camera) => bots.Select((b, i) => {
        bool exists = GodotObject.IsInstanceValid(b.Body) && !b.Body.IsQueuedForDeletion();
        if (!exists) return (object)new { index = i, exists = false };
        Vector3 head = b.Body.Head, feet = b.Body.Feet;
        Vector2 hp = camera.UnprojectPosition(head), fp = camera.UnprojectPosition(feet);
        var eye = ((GameSession)G).View.Eye;
        var delta = head - eye;
        var view = ((GameSession)G).View;
        return (object)new {
            index = i, exists = true, dead = b.Body.Dead,
            head_world = new[] { head.X, head.Y, head.Z },
            head_pixel = new[] { hp.X, hp.Y }, feet_pixel = new[] { fp.X, fp.Y },
            // Geometric proxy, NOT segmentation or measured visible-pixel area.
            angular_head_error = view.AngleTo(head),
            yaw_error = Mathf.Wrap(Mathf.RadToDeg(Mathf.Atan2(delta.X, -delta.Z)) - view.ViewYaw, -180f, 180f),
            pitch_error = Mathf.RadToDeg(Mathf.Atan2(delta.Y, new Vector2(delta.X, delta.Z).Length())) - view.ViewPitch,
            head_line_of_sight = G.LineOfSight(eye, head),
            behind_camera = camera.IsPositionBehind(head),
            head_in_viewport = camera.GetViewport().GetVisibleRect().HasPoint(hp),
            horizontal_distance = new Vector2(feet.X - eye.X, feet.Z - eye.Z).Length()
        };
    }).ToArray();
    public int Waypoint { get; private set; }
    public bool RouteComplete => Waypoint >= config.Waypoints.Length;
    public float GoalDistance => ((GameSession)G).PlayerFeet.DistanceTo(config.GoalPosition);
    public bool Success => Kills == Spawned && (config.CompletionRule == "goal_and_targets"
        ? GoalDistance <= config.GoalRadius : RouteComplete && Distance <= config.GoalRadius);
    public float Distance => ((GameSession)G).PlayerFeet.DistanceTo(Target);
    public Vector3 Target => Point(config.Waypoints[Math.Min(Waypoint, config.Waypoints.Length - 1)]);
    static Vector3 Point(float[] p) => new(p[0], p[1], p[2]);
    public MovementCombatMode(AgentConfig c)
    {
        config = c;
        spot = MapSpots.ByKey(c.Map);
        if (c.RequireRealMap && (!RealMap.IsComplete(spot.RealMapFolder)
            || MapAssets.Find(spot.RealMapFolder + "/collision.json") == null))
            throw new InvalidOperationException("Real map assets are required for movement/combat");
    }
    public override string Key => "agent_move_combat";
    public override string Name => "Movement and combat";
    public override string Description => config.Task;
    public override bool Timed => false;
    public override bool SimulatesMatch => true;
    public override bool WeaponSlots => false;
    public override MapSpot? Map => spot;
    public override Vector3 StartFeet => config.StartPosition;
    public override float StartYaw => config.StartYaw;

    protected override void Setup()
    {
        // New continuous task only. The same depth-tested marker is visible in
        // human gameplay AND captured policy RGB; no through-wall direction cue.
        if (config.PublicGoal == null) return;
        var marker = new MeshInstance3D { Name = "PublicDestination",
            Mesh = new CylinderMesh { TopRadius = .25f, BottomRadius = .25f, Height = 1.8f },
            MaterialOverride = new StandardMaterial3D { AlbedoColor = new Color(.1f, .9f, .8f),
                ShadingMode = BaseMaterial3D.ShadingModeEnum.Unshaded },
            Position = config.GoalPosition + new Vector3(0, .9f, 0) };
        G.World.AddChild(marker);
    }

    // Setup deliberately does not start a round. AgentReset owns every new episode.
    public void ResetEpisode()
    {
        foreach (var b in bots) if (GodotObject.IsInstanceValid(b.Body)) b.Body.Free();
        bots.Clear();
        Shots = Hits = Kills = HeadHits = Deaths = Score = MovingShots = Spawned = Waypoint = 0;
        KillTimes.Clear();
        KillBanner = (0, 0);
        LastShotZone = HitZone.None;
        foreach (var p in config.Enemies)
        {
            if (Rng.NextDouble() >= config.EnemyProbability) continue;
            var feet = MapMode.StandOnFloor(Point(p), G.Solid);
            if (feet.DistanceTo(Point(p)) > 1f)
                throw new InvalidOperationException("Enemy spawn relocated by collision; fix the scenario");
            // Deterministic appearance; do not use SpawnBot's Random.Shared variant choice.
            var body = BotCharacter.Create(G.Enemy, Main.I.Settings.Outlines, Rng.Next(BotAssets.Variants.Length));
            body.SpawnTime = G.Now;
            G.World.AddChild(body);
            body.Feet = feet;
            body.SetProcess(false); // animation/hitboxes must follow the simulation clock too
            var held = (G.View.Eye - body.Head).Normalized();
            body.FacingYaw = Mathf.RadToDeg(Mathf.Atan2(held.X, -held.Z));
            body._Process(1.0 / config.PhysicsHz);
            var brain = new BotBrain(body, Difficulty.Get(config.EnemyTier).Bot, Rng)
            { HeldDir = held, Enabled = config.EnemyFire };
            bots.Add((body, brain));
            Spawned++;
        }
    }
    public override void Update(float dt)
    {
        foreach (var b in bots)
        {
            if (!GodotObject.IsInstanceValid(b.Body) || b.Body.IsQueuedForDeletion()) continue;
            b.Brain.Update(G, dt);
            b.Body._Process(dt);
        }
        if (G.Player.Dead || RouteComplete) return;
        if (config.CompletionRule == "goal_and_targets")
        {
            // These points guide/shape progress, not hidden gates. Natural corner cutting
            // may miss an earlier circle; reaching a later point must not send a human back.
            for (int i = config.Waypoints.Length - 1; i >= Waypoint; i--)
                if (((GameSession)G).PlayerFeet.DistanceTo(Point(config.Waypoints[i])) <= config.GoalRadius)
                { Waypoint = i + 1; break; }
        }
        else if (Distance <= config.GoalRadius) Waypoint++;
    }
    public override void OnPlayerDied() => Deaths++;
    public override float OnBullet(Vector3 o, Vector3 d, bool accurate)
    {
        CountShot(accurate);
        var hit = ShootBots(bots.Select(b => b.Body), o, d, out _, out _, out float dist, Wall(o, d));
        return hit == null ? float.PositiveInfinity : dist;
    }
}
