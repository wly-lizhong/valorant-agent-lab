using Godot;
using CaValAim.AgentLab;
using CaValAim.Valorant;

namespace CaValAim.Game;

public partial class GameSession
{
    public bool AgentControlled { get; init; }
    bool agentTicking;
    bool sourceControl, sourceReload;
    bool[] sourceKeys = new bool[7];
    double sourceYaw, sourcePitch;
    HashSet<ulong>? agentStaticNodes;
    PlayerHud? agentHud;
    int[] agentAction = new[] { 0, 0, 0, 2, 1, 0, 0, 0 };
    readonly RelativeLookWindow agentLookWindow = new();
    int[] agentLastTickAction = Array.Empty<int>();
    bool hasContinuousLook;
    float contWinDyaw, contWinDpitch;
    int contSubTick;
    bool agentDoorUseWasHeld;
    bool agentLotusThresholdReady;
    string agentLoadedMapKey = "";
    int agentBaseSolidCount = -1;
    public int CurrentEpisodeSeed { get; private set; }

    void EnsureLotusDoorThresholdFloor()
    {
        if (door == null || doorStart < 0 || agentLotusThresholdReady) return;
        // MapSpots.Lotus.Cuts subtracts Box3(0.30, -0.15, 20.35, 3.70, 3.40, 21.15), carving out the floor under the door.
        // Insert the 0.15m stone threshold slab before doorStart and re-warm Collision broadphase so walking through never falls to -20m!
        var slab = new Box(new Vector3(0.30f, -0.25f, 20.30f), new Vector3(3.70f, 0.15f, 21.20f));
        solid.Insert(doorStart, slab);
        doorStart++;
        for (int i = 0; i < door.BoxCount; i++) solid[doorStart + i] = door.SweptBounds;
        solid = new List<Box>(solid);
        Collision.Warm(solid);
        door.BuildBoxes(doorBoxes, new Vector3(0f, -100f, 0f));
        for (int i = 0; i < door.BoxCount; i++) solid[doorStart + i] = doorBoxes[i];
        agentLotusThresholdReady = true;
        agentBaseSolidCount = doorStart + door.BoxCount;
    }

    /// <summary>
    /// Rebuilds the session collision list with optional dynamic solid obstacles (e.g. Sage's 600 HP segmented Jade Barrier Wall)
    /// appended after the static map + Lotus revolving door boxes, re-warming Collision broadphase so movement, bullets, and LineOfSight
    /// all obey the dynamic barrier authentically.
    /// </summary>
    public void AgentSetDynamicSolidBoxes(IReadOnlyList<Box>? extraBoxes)
    {
        if (door != null && doorStart >= 0 && !agentLotusThresholdReady)
            EnsureLotusDoorThresholdFloor();
        if (agentBaseSolidCount < 0)
            agentBaseSolidCount = (door != null && doorStart >= 0) ? (doorStart + door.BoxCount) : solid.Count;
        agentBaseSolidCount = Math.Min(agentBaseSolidCount, solid.Count);

        int extraCount = extraBoxes?.Count ?? 0;
        if (extraCount == 0 && solid.Count == agentBaseSolidCount)
            return;

        var next = new List<Box>(agentBaseSolidCount + extraCount);
        for (int i = 0; i < agentBaseSolidCount; i++)
            next.Add(solid[i]);
        if (extraBoxes != null)
        {
            for (int i = 0; i < extraCount; i++)
                next.Add(extraBoxes[i]);
        }

        if (door != null && doorStart >= 0 && doorStart + door.BoxCount <= agentBaseSolidCount)
        {
            for (int i = 0; i < door.BoxCount; i++) next[doorStart + i] = door.SweptBounds;
            Collision.Warm(next);
            for (int i = 0; i < door.BoxCount; i++) next[doorStart + i] = solid[doorStart + i];
        }
        else
        {
            Collision.Warm(next);
        }

        solid = next;
        GeometryVersion++;
    }
    // Smooth minimum-jerk 60Hz sub-tick velocity weights (0.32 + 0.36 + 0.32 == 1.00; max single tick = 12.0 * 0.36 = 4.32 deg <= 4.50 deg)
    static readonly float[] SmoothSubTickWeights = { 0.32f, 0.36f, 0.32f };

    public bool IsRevolvingDoorTurning => door is { Turning: true };
    public float RevolvingDoorAngleRad => door?.Angle ?? 0f;

    public void AgentResetDoorToClosed()
    {
        agentDoorUseWasHeld = false;
        useWasHeld = false;
        if (door == null || doorStart < 0) return;
        EnsureLotusDoorThresholdFloor();
        if (door.Turning)
            door.Advance(100f); // Finishes current 180° turn cleanly to symmetric closed k*Pi rad
        door.BuildBoxes(doorBoxes, new Vector3(0f, -100f, 0f));
        for (int i = 0; i < door.BoxCount; i++) solid[doorStart + i] = doorBoxes[i];
        doorWasTurning = false;
        doorNoise = 0f;
        WorldPrompt = null;
        nearDoor = false;
    }

    public void AgentSwitchMapIfNeeded(string targetMapKey)
    {
        if (!AgentControlled || string.IsNullOrWhiteSpace(targetMapKey)) return;
        targetMapKey = targetMapKey.Trim().ToLowerInvariant();
        if (string.IsNullOrEmpty(agentLoadedMapKey))
            agentLoadedMapKey = Mode?.Map?.Key ?? Main.I.MapOverride ?? "lotus";
        if (agentLoadedMapKey == targetMapKey) return;

        var newSpot = CaValAim.Maps.MapSpots.ByKey(targetMapKey);
        if (CaValAim.UI.MapArt.Get(newSpot.Key) == null)
            throw new InvalidOperationException($"Normal minimap art missing for map '{newSpot.Key}'");

        if (agentStaticNodes != null)
        {
            foreach (var node in World.GetChildren())
                node.Free();
            agentStaticNodes = null;
        }
        if (envRoot != null && IsInstanceValid(envRoot))
            envRoot.Free();

        var built = CaValAim.World.Environments.BuildMap(newSpot, Main.I.Settings.Quality);
        envRoot = built.Root;
        AddChild(envRoot);
        MoveChild(envRoot, 0);
        solid = built.Solid;
        lastSafeFeet = null;
        safeCheckT = 0f;
        mapBottom = float.NaN;
        FallRescues = 0;
        door = built.Door;
        doorStart = -1;
        agentLotusThresholdReady = false;
        GeometryVersion++;
        navDoorStep = 0;
        WorldPrompt = null;
        if (door != null)
        {
            doorStart = solid.Count;
            for (int i = 0; i < door.BoxCount; i++) solid.Add(door.SweptBounds);
            Collision.Warm(solid);
            door.BuildBoxes(doorBoxes, new Vector3(0f, -100f, 0f));
            for (int i = 0; i < door.BoxCount; i++) solid[doorStart + i] = doorBoxes[i];
            doorWasTurning = false;
            doorNoise = 0f;
        }
        else
        {
            Collision.Warm(solid);
        }
        agentBaseSolidCount = solid.Count;
        CaValAim.Game.Fx.Effects.Root = World;
        CaValAim.Game.Fx.Effects.Prewarm();
        agentStaticNodes = World.GetChildren().Select(n => n.GetInstanceId()).ToHashSet();
        agentLoadedMapKey = newSpot.Key;
    }

    public int AgentLookTicksRemaining => agentLookWindow.Remaining;
    public int[] AgentLastTickAction => agentLastTickAction.ToArray();
    public bool AgentInteractHeld => agentAction.Length >= 9 && agentAction[8] == 1;
    public int AgentBuyCommand => agentAction.Length >= 10 ? agentAction[9] : 0;
    public int AgentUtilityCommand => agentAction.Length >= 11 ? agentAction[10] : 0;
    public bool AgentFireHeld => fireHeld;
    public float LastTickAppliedDyaw { get; private set; }
    public float LastTickAppliedDpitch { get; private set; }

    public void AgentReset(AgentConfig config, int seed)
    {
        if (!AgentControlled) throw new InvalidOperationException("Not an agent session");
        if (string.IsNullOrEmpty(agentLoadedMapKey))
            agentLoadedMapKey = Mode?.Map?.Key ?? config.Map;
        string desiredMapKey = (Mode as FullMatchGameplayMode)?.RequestedMapKey ?? config.Map;
        if (!string.IsNullOrWhiteSpace(desiredMapKey) && desiredMapKey != agentLoadedMapKey)
        {
            AgentSwitchMapIfNeeded(desiredMapKey);
            config.Map = agentLoadedMapKey;
        }
        if (Mode is FullMatchGameplayMode fmPre)
            fmPre.PrepareMapBeforeSessionReset();
        agentStaticNodes ??= World.GetChildren().Select(n => n.GetInstanceId()).ToHashSet();
        foreach (var node in World.GetChildren())
            if (!agentStaticNodes.Contains(node.GetInstanceId())) node.Free();
        AgentResetDoorToClosed();
        AgentSetDynamicSolidBoxes(null);
        if (agentBaseSolidCount < 0) agentBaseSolidCount = solid.Count;
        CurrentEpisodeSeed = seed;
        Rng = new Random(seed);
        Mover = new Mover();
        WireMover();
        Mover.Hold(weaponDef);
        Mover.KeyOverride = AgentKey;
        Player.Reset();
        Vector3 baseStart = (Mode as FullMatchGameplayMode)?.SafeMapDefaultStartFeet() ?? config.StartPosition;
        var start = baseStart + new Vector3(((float)Rng.NextDouble() * 2 - 1) * config.StartJitter,
            0, ((float)Rng.NextDouble() * 2 - 1) * config.StartJitter);
        TeleportPlayer(start);
        if (Mode is not FullMatchGameplayMode && PlayerFeet.DistanceTo(start) > 1.0f)
            throw new InvalidOperationException("Spawn was relocated by collision. Check scenario coordinates.");
        View.Yaw = config.StartYaw + ((float)Rng.NextDouble() * 2 - 1) * config.YawJitter;
        View.Pitch = View.RecoilPitch = View.RecoilYaw = 0;
        View.Pitch = config.StartPitch;
        View.Zoom = View.VisualZoom = 1;
        Now = 0;
        FallRescues = 0;
        lastSafeFeet = PlayerFeet;
        safeCheckT = 0;
        BannerTime = 0;
        wasReloading = false;
        AdsBlend = 0;
        SetAbilityInHand(false, 0f);
        Blind.SetProcess(false);
        Blind.Reset();
        ClearSmokes();
        Countdown = 0;
        State = St.Running;
        CoachSuspended = true;
        ResetTransientInput();
        sourceControl = sourceReload = false;
        sourceKeys = new bool[7]; sourceYaw = sourcePitch = 0;
        agentAction = config.Noop;
        agentLookWindow.Reset(); agentLastTickAction = config.Noop;
        hasContinuousLook = false;
        contWinDyaw = contWinDpitch = LastTickAppliedDyaw = LastTickAppliedDpitch = 0f;
        contSubTick = 0;
        if (Gun != null)
        {
            Gun.ResetRecoil();
            Gun.Ammo = config.InitialAmmo;
            Gun.Reserve = Gun.Def.Reserve;
            Gun.ReloadLeft = Gun.EquipLeft = 0;
            Gun.Scoped = false;
            Gun.SpreadNow = 0;
        }
        hud.Visible = false;
        if (config.PlayerHud && agentHud == null)
        {
            agentHud = new PlayerHud(this, config);
            hud.GetParent().AddChild(agentHud);
        }
        if (Mode is MovementCombatMode task) task.ResetEpisode();
        if (Mode is TacticalGameplayMode tac) tac.ResetEpisode();
        if (Mode is FullMatchGameplayMode fm) fm.ResetMatch();
        if (agentHud != null) { agentHud.Visible = config.PlayerHud; agentHud.Refresh(); }
        UpdateCamera();
        viewmodel?.AgentReset(seed ^ 0x51f15e);
        foreach (var fx in World.GetChildren().OfType<CaValAim.Game.Fx.FxWorld>())
            fx.AgentReset(seed ^ 0x137a21);
        UpdateAdsVisuals();
        crosshair.Profile = TrialCrosshair ?? CrosshairCode.Effective;
        crosshair.MovementErrorPx = crosshair.FiringErrorPx = 0;
        crosshair.MinErrorPx = weaponDef == null ? 0 : DegToPx(weaponDef.FirstShotHip);
        crosshair.QueueRedraw();
    }

    bool AgentKey(InputBinding key)
    {
        var p = Main.I.Valorant;
        if (sourceControl) return (key == p.KeyForward && sourceKeys[0])
            || (key == p.KeyLeft && sourceKeys[1]) || (key == p.KeyBack && sourceKeys[2])
            || (key == p.KeyRight && sourceKeys[3]) || (key == p.KeyJump && sourceKeys[4]);
        // While holding interact (plant/defuse), movement keys are suppressed just like Valorant's Spike hold
        if (AgentInteractHeld && !fireHeld && ((Mode is TacticalGameplayMode tm && (tm.IsPlanting || tm.IsDefusing))
            || (Mode is FullMatchGameplayMode fmHold && (fmHold.IsPlanting || fmHold.IsDefusing))))
            return false;
        return (key == p.KeyForward && agentAction[0] == 1)
            || (key == p.KeyBack && agentAction[0] == 2)
            || (key == p.KeyLeft && agentAction[1] == 1)
            || (key == p.KeyRight && agentAction[1] == 2)
            || (key == p.KeyWalk && agentAction[2] == 1)
            || (key == p.KeyCrouch && agentAction[2] == 2)
            || (key == p.KeyJump && agentAction[5] == 1);
    }

    public void AgentSetAction(AgentConfig config, int[] action, bool boundedLook = false, bool triggerReload = true,
        float[]? continuousLookDeg = null, int explicitSubTick = 0)
    {
        var sizes = config.ActionSizes;
        if (action.Length != sizes.Length || action.Where((a, i) => a < 0 || a >= sizes[i]).Any())
            throw new ArgumentException("Action must match the scenario's MultiDiscrete action sizes");
        bool oldFire = fireHeld;
        agentAction = action;
        agentLookWindow.Begin(config.ActionRepeat, boundedLook);
        if (continuousLookDeg is { Length: 2 } lk && float.IsFinite(lk[0]) && float.IsFinite(lk[1]))
        {
            hasContinuousLook = true;
            float maxWinYaw = config.IsUtilityMatch ? 38.0f : 12.0f;
            float maxWinPitch = config.IsUtilityMatch ? 18.0f : 12.0f;
            contWinDyaw = Mathf.Clamp(lk[0], -maxWinYaw, maxWinYaw);
            contWinDpitch = Mathf.Clamp(lk[1], -maxWinPitch, maxWinPitch);
            contSubTick = Math.Clamp(explicitSubTick, 0, Math.Max(0, config.ActionRepeat - 1));
        }
        else
        {
            hasContinuousLook = false;
            contWinDyaw = contWinDpitch = 0f;
            contSubTick = 0;
        }
        if (triggerReload && action[7] == 1) Gun?.StartReload(false);
        bool fireAllowed = Mode is not FullMatchGameplayMode fmFire || fmFire.CanFireNow;
        fireHeld = fireAllowed && action[6] == 1;
        firePressedEdge = fireHeld && !oldFire;
    }

    public void AgentScheduledTick(AgentConfig config, int[] action, bool first,
        float[]? continuousLookDeg = null, int subTick = 0)
    {
        if (sourceControl) throw new InvalidOperationException("Reset before changing control protocol");
        AgentSetAction(config, action, true, first, continuousLookDeg, subTick);
        AgentTick(config);
    }

    public void AgentSourceRelease()
    {
        sourceKeys = new bool[7]; sourceYaw = sourcePitch = 0; sourceReload = false;
        fireHeld = firePressedEdge = false;
    }
    public void AgentSourceTick(AgentConfig config, SourceActuator.Applied action)
    {
        sourceControl = true; sourceKeys = action.Keys;
        sourceYaw = action.Yaw; sourcePitch = action.Pitch;
        if (sourceKeys[5] && !sourceReload) Gun?.StartReload(false);
        sourceReload = sourceKeys[5];
        bool oldFire = fireHeld; fireHeld = sourceKeys[6]; firePressedEdge = fireHeld && !oldFire;
        AgentTick(config);
    }

    public void AgentTick(AgentConfig config)
    {
        try
        {
            agentTicking = true;
            if (sourceControl)
            {
                double angle = ((double)View.Yaw + sourceYaw + 180) % 360;
                View.Yaw = (float)((angle < 0 ? angle + 360 : angle) - 180);
                View.Pitch = (float)Math.Clamp((double)View.Pitch + sourcePitch, -89, 89);
                LastTickAppliedDyaw = (float)sourceYaw;
                LastTickAppliedDpitch = (float)sourcePitch;
            }
            else
            {
                agentLastTickAction = agentAction.ToArray();
                if (agentLookWindow.Consume())
                {
                    float dy, dp;
                    if (hasContinuousLook)
                    {
                        float w = (config.ActionRepeat == 3 && contSubTick >= 0 && contSubTick < 3)
                            ? SmoothSubTickWeights[contSubTick]
                            : (1f / Math.Max(1, config.ActionRepeat));
                        float maxTickYaw = config.IsUtilityMatch ? 13.80f : 4.40f;
                        float maxTickPitch = config.IsUtilityMatch ? 6.60f : 4.40f;
                        dy = Mathf.Clamp(contWinDyaw * w, -maxTickYaw, maxTickYaw);
                        dp = Mathf.Clamp(contWinDpitch * w, -maxTickPitch, maxTickPitch);
                        contSubTick = Math.Min(contSubTick + 1, Math.Max(0, config.ActionRepeat - 1));
                    }
                    else
                    {
                        dy = config.YawBins[agentAction[3]] / config.ActionRepeat;
                        dp = config.PitchBins[agentAction[4]] / config.ActionRepeat;
                    }
                    float prevPitch = View.Pitch;
                    View.Yaw = Mathf.Wrap(View.Yaw + dy, -180f, 180f);
                    View.Pitch = Mathf.Clamp(View.Pitch + dp, -89f, 89f);
                    LastTickAppliedDyaw = dy;
                    LastTickAppliedDpitch = View.Pitch - prevPitch;
                }
                else
                {
                    agentLastTickAction[3] = config.Noop[3];
                    agentLastTickAction[4] = config.Noop[4];
                    LastTickAppliedDyaw = 0f;
                    LastTickAppliedDpitch = 0f;
                }
            }
            bool busyWithSpike = (Mode is TacticalGameplayMode tmUse && (tmUse.IsPlanting || tmUse.IsDefusing))
                || (Mode is FullMatchGameplayMode fmUse && (fmUse.IsPlanting || fmUse.IsDefusing));
            bool wantDoorUse = !sourceControl && AgentInteractHeld && !fireHeld && !busyWithSpike && !Player.Dead;
            bool doorUseEdge = wantDoorUse && !agentDoorUseWasHeld;
            agentDoorUseWasHeld = wantDoorUse;
            if (doorUseEdge && door != null && doorStart >= 0 && !door.Turning)
            {
                var chest = new Vector3(View.Eye.X, feetY + 1.25f, View.Eye.Z);
                if (chest.DistanceTo(door.ButtonA) < 2.6f || chest.DistanceTo(door.ButtonB) < 2.6f)
                {
                    if (door.Toggle())
                    {
                        SoundAt("stone_start", door.Position + new Vector3(0f, 1.25f, 0f), 50f, 0.6f, 0.9f);
                        Banner("DOOR TURNING", CaValAim.UI.UiTheme.Teal);
                        if (Mode is FullMatchGameplayMode fmDoor) fmDoor.NotifyPlayerToggledDoor();
                    }
                }
            }
            _Process(1.0 / config.PhysicsHz);
            Blind._Process(1.0 / config.PhysicsHz);
            viewmodel?.AgentTick(1.0 / config.PhysicsHz);
            foreach (var fx in World.GetChildren().OfType<CaValAim.Game.Fx.FxWorld>())
                fx.AgentTick(1.0 / config.PhysicsHz);
            agentHud?.Refresh();
        }
        finally { agentTicking = false; }
    }

    public void AgentRender()
    {
        foreach (var fx in World.GetChildren().OfType<CaValAim.Game.Fx.FxWorld>())
            fx.AgentRender();
    }

    public object AgentViewDiagnostics() => new {
        horizontal_fov = View.HFov,
        viewport = new[] { GetViewport().GetVisibleRect().Size.X, GetViewport().GetVisibleRect().Size.Y },
        eye = new[] { View.Eye.X, View.Eye.Y, View.Eye.Z },
        targets = (Mode as TacticalGameplayMode)?.ViewDiagnostics(cam)
            ?? (Mode as FullMatchGameplayMode)?.ViewDiagnostics(cam)
            ?? (Mode as MovementCombatMode)?.ViewDiagnostics(cam)
            ?? Array.Empty<object>()
    };
}
