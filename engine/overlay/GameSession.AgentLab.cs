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
    // Smooth minimum-jerk 60Hz sub-tick velocity weights (0.32 + 0.36 + 0.32 == 1.00; max single tick = 12.0 * 0.36 = 4.32 deg <= 4.50 deg)
    static readonly float[] SmoothSubTickWeights = { 0.32f, 0.36f, 0.32f };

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
        agentStaticNodes ??= World.GetChildren().Select(n => n.GetInstanceId()).ToHashSet();
        foreach (var node in World.GetChildren())
            if (!agentStaticNodes.Contains(node.GetInstanceId())) node.Free();
        Rng = new Random(seed);
        Mover = new Mover();
        WireMover();
        Mover.Hold(weaponDef);
        Mover.KeyOverride = AgentKey;
        Player.Reset();
        var start = config.StartPosition + new Vector3(((float)Rng.NextDouble() * 2 - 1) * config.StartJitter,
            0, ((float)Rng.NextDouble() * 2 - 1) * config.StartJitter);
        TeleportPlayer(start);
        if (PlayerFeet.DistanceTo(start) > 1.0f)
            throw new InvalidOperationException("Spawn was relocated by collision. Check scenario coordinates.");
        View.Yaw = config.StartYaw + ((float)Rng.NextDouble() * 2 - 1) * config.YawJitter;
        View.Pitch = View.RecoilPitch = View.RecoilYaw = 0;
        View.Pitch = config.StartPitch;
        View.Zoom = View.VisualZoom = 1;
        Now = 0;
        FallRescues = 0;
        lastSafeFeet = config.StartPosition;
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
