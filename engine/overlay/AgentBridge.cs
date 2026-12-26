using Godot;
using CaValAim.Game;
using System.Collections.Concurrent;
using System.Diagnostics;
using System.Net;
using System.Net.Sockets;
using System.Text;
using System.Text.Json;

namespace CaValAim.AgentLab;

public partial class AgentBridge : Node
{
    const string EngineIdentity = "ca-val-aim-v2.15.0-lab-v5-tactical-smooth60";
    const string VisualRevision = "fixed-step-visuals-v4";
    record Request(JsonElement Data, TaskCompletionSource<string> Completion, double ReceivedWall, long Connection)
    {
        public byte[]? BinaryFrame { get; set; }
    }
    readonly GameSession session;
    readonly AgentConfig config;
    readonly TcpListener listener;
    readonly string readyPath;
    readonly bool realtime;
    readonly bool boundedRealtimeLook;
    readonly bool earlyRealtimeRequests;
    readonly bool sequenceRealtimeEnabled;
    long connectionSerial;
    readonly ConcurrentQueue<long> disconnectedConnections = new();
    readonly ConcurrentQueue<Request> requests = new();
    readonly CancellationTokenSource cancel = new();
    bool busy, resetRequired = true, running, terminated, truncated, success;
    int steps, ticks, frameId, seed, lastKills, lastHits, lastShots, lastMovingShots, lastWaypoint, watchdogReleases;
    float previousDistance, bestDistance, rewardPending;
    string reason = "";
    double lastTickWall, lastInputWall, startedWall, accumulator, droppedSeconds;
    int[] appliedAction;
    string navigationEpisode = "";
    readonly Dictionary<string, float> rewards = new();
    static double Clock => (double)Stopwatch.GetTimestamp() / Stopwatch.Frequency;
    MovementCombatMode? TaskMode => session.Mode as MovementCombatMode;
    TacticalGameplayMode? TacMode => session.Mode as TacticalGameplayMode;
    FullMatchGameplayMode? MatchMode => session.Mode as FullMatchGameplayMode;
    float Distance => TaskMode?.Distance ?? session.PlayerFeet.DistanceTo(config.GoalPosition);

    public AgentBridge(GameSession s, AgentConfig c, int port, string ready, bool real = false, string? human = null)
    {
        session = s; config = c; readyPath = ready; realtime = real; appliedAction = c.Noop;
        boundedRealtimeLook = real && System.Environment.GetEnvironmentVariable("VALORANT_LAB_BOUNDED_REALTIME_LOOK") == "1";
        earlyRealtimeRequests = real && System.Environment.GetEnvironmentVariable("VALORANT_LAB_REALTIME_PRETICK_INPUT") == "1";
        sequenceRealtimeEnabled = real && System.Environment.GetEnvironmentVariable("VALORANT_LAB_SEQUENCE_PIPELINE") == "1";
        humanDirectory = human;
        listener = new TcpListener(IPAddress.Loopback, port);
    }
    public override void _Ready()
    {
        if (humanDirectory != null) { if (SourceHuman) SourceHumanSetup(); else HumanSetup(); return; }
        listener.Start(1);
        File.WriteAllText(readyPath, JsonSerializer.Serialize(new {
            protocol = 1, revision = 4, port = ((IPEndPoint)listener.LocalEndpoint).Port,
            pid = System.Environment.ProcessId, scenario = config.Id, map = config.Map,
            mode = config.Mode,
            action_sizes = config.ActionSizes, clock = realtime ? "realtime" : "lockstep",
            completion_rule = config.CompletionRule,
            visual_revision = VisualRevision,
            source_protocol = "csgo-full-v1",
            source_rgb_transport = "raw-bytes-v1",
            sequence_realtime_protocol = sequenceRealtimeEnabled ? "sequence-realtime-v1" : null,
            continuous_look_protocol = "smooth-subtick-look-v1",
            relative_look_execution = boundedRealtimeLook ? "bounded-action-window-v1" : "legacy-held-action-v1",
            realtime_input_order = earlyRealtimeRequests ? "before-physics-v1" : "legacy-after-physics-v1",
            render_device = RenderingServer.GetVideoAdapterName(),
            render_vendor = RenderingServer.GetVideoAdapterVendor()
        }));
        _ = System.Threading.Tasks.Task.Run(Serve);
    }
    async Task Serve()
    {
        try
        {
            while (!cancel.IsCancellationRequested)
            {
                using var client = await listener.AcceptTcpClientAsync(cancel.Token);
                client.NoDelay = true;
                long connection = Interlocked.Increment(ref connectionSerial);
                try
                {
                    using var stream = client.GetStream();
                    using var reader = new StreamReader(stream, Encoding.UTF8);
                    using var writer = new StreamWriter(stream, new UTF8Encoding(false)) { AutoFlush = true };
                    while (!cancel.IsCancellationRequested)
                    {
                        var line = await reader.ReadLineAsync(cancel.Token);
                        if (line == null || line.Length > 262144) break;
                        try
                        {
                            using var parsed = JsonDocument.Parse(line);
                            var completion = new TaskCompletionSource<string>(TaskCreationOptions.RunContinuationsAsynchronously);
                            var request = new Request(parsed.RootElement.Clone(), completion, Clock, connection);
                            requests.Enqueue(request);
                            await writer.WriteLineAsync(await completion.Task.WaitAsync(cancel.Token));
                            if (request.BinaryFrame is { } pixels)
                                await stream.WriteAsync(pixels, cancel.Token);
                        }
                        catch (JsonException) { await writer.WriteLineAsync("{\"ok\":false,\"error\":\"Invalid JSON\"}"); }
                    }
                }
                catch (Exception error) when (error is IOException or SocketException)
                { GD.PrintErr("[agent-lab] client disconnected: " + error.Message); }
                finally { sourceDisconnected = true; disconnectedConnections.Enqueue(connection); }
            }
        }
        catch (Exception error) when (error is OperationCanceledException or ObjectDisposedException or SocketException)
        { if (!cancel.IsCancellationRequested) GD.PrintErr("[agent-lab] RPC stopped: " + error.Message); }
    }
    void AddReward(string name, float value)
    {
        rewards[name] = rewards.GetValueOrDefault(name) + value;
        rewardPending += value;
    }
    void ScoreStep()
    {
        steps++;
        float distance = Distance;
        bool fell = session.FallRescues > 0 || session.PlayerFeet.Y < -20;

        if (TacMode is { } tac)
        {
            if (tac.IsRoundMode)
            {
                success = tac.RoundEnded && tac.RoundWon && !session.Player.Dead && !fell;
                terminated = tac.RoundEnded || session.Player.Dead || fell;
                truncated = !terminated && steps >= config.MaxSteps;
                reason = tac.RoundEnded ? tac.RoundOutcome : session.Player.Dead ? "death" : fell ? "fall" : truncated ? "timeout" : "";
            }
            else
            {
                success = false;
                terminated = session.Player.Dead || fell;
                truncated = !terminated && steps >= config.MaxSteps;
                reason = session.Player.Dead ? "death" : fell ? "fall" : truncated ? "timeout" : "";
            }
            AddReward("hit", .1f * (tac.Hits - lastHits));
            AddReward("kill", 2f * (tac.Kills - lastKills));
            AddReward("shot_cost", -.005f * (tac.Shots - lastShots));
            AddReward("moving_shot", -.02f * (tac.MovingShotCount - lastMovingShots));
            AddReward("time", -.002f);
            lastKills = tac.Kills; lastHits = tac.Hits; lastShots = tac.Shots; lastMovingShots = tac.MovingShotCount;
        }
        else if (MatchMode is { } fm)
        {
            success = fm.MatchEnded && fm.MatchWon;
            terminated = fm.MatchEnded;
            truncated = !terminated && steps >= config.MaxSteps;
            reason = fm.MatchEnded ? fm.MatchOutcome : truncated ? "timeout" : "";
            AddReward("hit", .1f * (fm.Hits - lastHits));
            AddReward("kill", 2f * (fm.Kills - lastKills));
            AddReward("shot_cost", -.005f * (fm.Shots - lastShots));
            AddReward("moving_shot", -.02f * (fm.TotalMovingShots - lastMovingShots));
            AddReward("time", -.001f);
            lastKills = fm.Kills; lastHits = fm.Hits; lastShots = fm.Shots; lastMovingShots = fm.TotalMovingShots;
        }
        else
        {
            success = !config.NavigationMinimap && (TaskMode?.Success ?? distance <= config.GoalRadius) && !session.Player.Dead && !fell;
            terminated = success || session.Player.Dead || fell;
            truncated = !terminated && steps >= config.MaxSteps;
            reason = success ? "success" : session.Player.Dead ? "death" : fell ? "fall" : truncated ? "timeout" : "";
            if (TaskMode is { } task)
            {
                if (task.Waypoint == lastWaypoint)
                    AddReward("progress", .05f * Math.Max(0, bestDistance - distance));
                else AddReward("waypoint", .3f * (task.Waypoint - lastWaypoint));
                bestDistance = task.Waypoint == lastWaypoint ? Math.Min(bestDistance, distance) : distance;
                lastWaypoint = task.Waypoint;
                AddReward("hit", .1f * (task.Hits - lastHits));
                AddReward("kill", 2f * (task.Kills - lastKills));
                AddReward("shot_cost", -.005f * (task.Shots - lastShots));
                AddReward("moving_shot", -.01f * (task.MovingShotCount - lastMovingShots));
                AddReward("time", -.002f);
                lastKills = task.Kills; lastHits = task.Hits; lastShots = task.Shots; lastMovingShots = task.MovingShotCount;
            }
            else AddReward("navigation", .5f * (previousDistance - distance) - .01f);
        }

        if (success) AddReward("completion", 5);
        else if (terminated) AddReward("failure", -2);
        previousDistance = distance;
        resetRequired = terminated || truncated;
        if (resetRequired) { running = false; session.AgentSetAction(config, config.Noop); }
    }
    void Tick()
    {
        double began = Clock;
        session.AgentTick(config);
        NavigationExecutedTick(ticks, began, Clock);
        ticks++;
        if (ticks % config.ActionRepeat == 0) ScoreStep();
    }
    public override void _Process(double delta)
    {
        if (humanDirectory != null)
        {
            if (SourceHuman) { SourceHumanProcess(); session.AgentRender(); return; }
            double processStart = Clock;
            HumanProcess();
            HumanProfile("process", processStart);
            double renderStart = Clock;
            session.AgentRender();
            HumanProfile("render", renderStart);
            return;
        }
        RtTimingMark(1);
        DrainRealtimeDisconnects();
        if ((sequenceRealtimeEnabled || sourceMode || earlyRealtimeRequests) && !busy && requests.TryDequeue(out var sourceRequest))
        {
            busy = true;
            Handle(sourceRequest);
        }
        RtTimingMark(2);
        if (sourceMode) SourceProcess(delta);
        if (rtMode) RealtimeProcess();
        RtTimingMark(3);
        if (!sourceMode && !rtMode && realtime && running && !resetRequired)
        {
            double now = Clock;
            double elapsed = now - lastTickWall;
            lastTickWall = now;
            droppedSeconds += Math.Max(0, elapsed - .5);
            accumulator += Math.Min(elapsed, .5);
            if (now - lastInputWall > .25 && !appliedAction.SequenceEqual(config.Noop))
            {
                appliedAction = config.Noop;
                session.AgentSetAction(config, appliedAction);
                watchdogReleases++;
            }
            while (accumulator >= 1.0 / config.PhysicsHz && !resetRequired)
            {
                Tick();
                accumulator -= 1.0 / config.PhysicsHz;
            }
        }
        session.AgentRender();
        RtTimingMark(4);
        if (busy || !requests.TryDequeue(out var request)) { RtTimingMark(5); return; }
        busy = true;
        Handle(request);
        RtTimingMark(5);
    }
    async void Handle(Request request)
    {
        int id = 0;
        double handlingStarted = Clock, actionStarted = handlingStarted, physicsReady;
        Image? preCapturedFinalViewport = null;
        object? diagnostic60HzPayload = null;
        double preRenderedClock = 0;
        try
        {
            var data = request.Data;
            id = data.GetProperty("id").GetInt32();
            string command = data.GetProperty("command").GetString() ?? "";
            if (command.StartsWith("realtime_"))
            {
                await HandleRealtime(request, id, command, data).ConfigureAwait(false);
                return;
            }
            if (rtMode && command != "close")
                throw new InvalidOperationException("Reset using the current realtime protocol; mixed protocols forbidden");
            if (command.StartsWith("source_"))
            {
                await HandleSource(request, id, command, data).ConfigureAwait(false);
                return;
            }
            if (command == "close")
            {
                SourceRelease();
                RealtimeRelease();
                running = false;
                request.Completion.TrySetResult(JsonSerializer.Serialize(new { id, ok = true }));
                GetTree().CreateTimer(.1).Timeout += () => GetTree().Quit();
                return;
            }
            if (command == "reset")
            {
                navigationExecutedTicks.Clear();
                NavigationScenarioReset(data);
                if (sourceMode) Engine.MaxFps = 120;
                sourceMode = false; source.Reset();
                ResetEpisode(data.TryGetProperty("seed", out var value) ? value.GetInt32() : 0);
            }
            else if (command == "step")
            {
                navigationExecutedTicks.Clear();
                if (sourceMode) throw new InvalidOperationException("Legacy step is forbidden in source control mode");
                if (resetRequired && !realtime) throw new InvalidOperationException("Call reset before step / after episode end");
                if (!resetRequired)
                {
                    var action = data.GetProperty("action").EnumerateArray().Select(x => x.GetInt32()).ToArray();
                    ValidateNavigationAction(action);
                    float[]? lookDeg = null;
                    if (data.TryGetProperty("look_deg", out var lkProp) && lkProp.ValueKind == JsonValueKind.Array)
                    {
                        lookDeg = lkProp.EnumerateArray().Select(x => x.GetSingle()).ToArray();
                        if (lookDeg.Length != 2 || !lookDeg.All(float.IsFinite))
                            throw new ArgumentException("look_deg must contain two finite floats [dyaw_deg, dpitch_deg]");
                    }
                    bool record60Hz = !realtime && data.TryGetProperty("record_60hz", out var r60) && r60.GetBoolean();
                    int recW = data.TryGetProperty("record_60hz_width", out var rw) ? Math.Clamp(rw.GetInt32(), 160, 960) : 640;
                    int recH = data.TryGetProperty("record_60hz_height", out var rh) ? Math.Clamp(rh.GetInt32(), 90, 540) : 360;

                    session.AgentSetAction(config, action, boundedRealtimeLook, true, lookDeg, 0);
                    appliedAction = action;
                    lastInputWall = Clock;
                    actionStarted = lastInputWall;
                    if (realtime)
                    {
                        if (!running) { startedWall = lastTickWall = Clock; running = true; }
                        int before = steps;
                        while (!resetRequired && steps == before) await ToSignal(GetTree(), SceneTree.SignalName.ProcessFrame);
                    }
                    else if (record60Hz)
                    {
                        // Genuine 60.0 FPS (16.67ms per physical tick) bypass rendering: renders every single 60Hz tick 1:1 without post-hoc interpolation!
                        var frames60 = new List<object>(config.ActionRepeat);
                        for (int i = 0; i < config.ActionRepeat && !resetRequired; i++)
                        {
                            Tick();
                            session.AgentRender();
                            await ToSignal(RenderingServer.Singleton, RenderingServer.SignalName.FramePostDraw);
                            preRenderedClock = Clock;
                            using var tickImg = GetViewport().GetTexture().GetImage();
                            if (tickImg == null || tickImg.IsEmpty())
                                throw new InvalidOperationException("Renderer returned no pixels during 60Hz tick capture");
                            tickImg.Convert(Image.Format.Rgb8);
                            preCapturedFinalViewport?.Dispose();
                            preCapturedFinalViewport = (Image)tickImg.Duplicate();
                            if (tickImg.GetWidth() != recW || tickImg.GetHeight() != recH)
                            {
                                tickImg.Resize(recW, recH, Image.Interpolation.Bilinear);
                                tickImg.Convert(Image.Format.Rgb8);
                            }
                            frames60.Add(new {
                                tick = ticks - 1,
                                width = recW,
                                height = recH,
                                rgb = Convert.ToBase64String(tickImg.GetData()),
                                yaw = session.View.Yaw,
                                pitch = session.View.Pitch,
                                eye_y = session.View.Eye.Y,
                                speed = session.Mover.Speed,
                                crouching = session.Mover.Crouching,
                                dyaw = session.LastTickAppliedDyaw,
                                dpitch = session.LastTickAppliedDpitch,
                                audio = MatchMode?.GetPublicBinauralPayload()
                            });
                        }
                        diagnostic60HzPayload = frames60.ToArray();
                    }
                    else
                    {
                        for (int i = 0; i < config.ActionRepeat && !resetRequired; i++) Tick();
                    }
                }
                else if (steps == 0) throw new InvalidOperationException("Call reset before step");
            }
            else throw new ArgumentException("Unknown command");
            physicsReady = Clock;
            Image? ownedImage = null;
            double rendered;
            if (preCapturedFinalViewport != null)
            {
                ownedImage = preCapturedFinalViewport;
                preCapturedFinalViewport = null;
                rendered = preRenderedClock;
            }
            else
            {
                session.AgentRender();
                await ToSignal(RenderingServer.Singleton, RenderingServer.SignalName.FramePostDraw);
                rendered = Clock;
                ownedImage = GetViewport().GetTexture().GetImage();
                if (ownedImage == null || ownedImage.IsEmpty()) throw new InvalidOperationException("Renderer returned no pixels");
                ownedImage.Convert(Image.Format.Rgb8);
            }
            using (ownedImage)
            {
                bool diagnostic = data.TryGetProperty("diagnostic", out var diag) && diag.GetBoolean();
                object? nav = NavigationPixels(ownedImage, navigationEpisode, frameId, rendered);
                object? diagnosticFrame = diagnostic ? new {
                    width = ownedImage.GetWidth(), height = ownedImage.GetHeight(),
                    rgb = Convert.ToBase64String(ownedImage.GetData()), view = session.AgentViewDiagnostics()
                } : null;
                ownedImage.Resize(config.Width, config.Height, Image.Interpolation.Bilinear);
                ownedImage.Convert(Image.Format.Rgb8);
                double imageReady = Clock;
                var info = Info();
                request.Completion.TrySetResult(JsonSerializer.Serialize(new {
                    id, ok = true, protocol = 1, revision = 4, rgb = Convert.ToBase64String(ownedImage.GetData()),
                    width = config.Width, height = config.Height, reward = rewardPending, terminated, truncated, info,
                    timing = new {
                        request_queue_ms = (handlingStarted - request.ReceivedWall) * 1000,
                        physics_wait_ms = (physicsReady - actionStarted) * 1000,
                        render_wait_ms = Math.Max(0, (rendered - physicsReady) * 1000),
                        readback_resize_ms = (imageReady - rendered) * 1000,
                        input_order = earlyRealtimeRequests ? "before-physics-v1" : "legacy-after-physics-v1"
                    },
                    nav, audio = MatchMode?.GetPublicBinauralPayload(), nav_execution = NavigationExecution(), diagnostic = diagnosticFrame,
                    diagnostic_60hz = diagnostic60HzPayload,
                    view = diagnostic ? null : session.AgentViewDiagnostics()
                }));
            }
            rewardPending = 0; rewards.Clear();
        }
        catch (Exception error)
        {
            preCapturedFinalViewport?.Dispose();
            SourceRelease();
            RealtimeRelease();
            resetRequired = true; running = false;
            session.AgentSetAction(config, config.Noop);
            request.Completion.TrySetResult(JsonSerializer.Serialize(new { id, ok = false, error = error.Message }));
        }
        finally { busy = false; }
    }
    void ResetEpisode(int newSeed)
    {
        running = false; seed = newSeed;
        navigationEpisode = Guid.NewGuid().ToString("N");
        session.AgentReset(config, seed);
        steps = ticks = frameId = lastKills = lastHits = lastShots = lastMovingShots = lastWaypoint = watchdogReleases = 0;
        resetRequired = terminated = truncated = success = false;
        reason = ""; rewardPending = 0; rewards.Clear();
        accumulator = droppedSeconds = 0;
        startedWall = lastTickWall = lastInputWall = Clock;
        appliedAction = config.Noop;
        bestDistance = previousDistance = Distance;
    }
    object Info()
    {
        double wall = Clock - startedWall;
        return new {
            scenario = config.Id, family = config.Family, map = config.Map, mode = config.Mode,
            visual_revision = VisualRevision,
            seed, step = steps, frame_id = frameId++, simulation_time = session.Now,
            is_success = success, termination_reason = reason, distance_to_goal = previousDistance,
            position = new[] { session.PlayerFeet.X, session.PlayerFeet.Y, session.PlayerFeet.Z },
            yaw = session.View.Yaw, pitch = session.View.Pitch,
            view_yaw = session.View.ViewYaw, view_pitch = session.View.ViewPitch,
            speed = session.Mover.Speed, accurate = session.Mover.Accurate,
            ammo = session.Gun?.Ammo ?? 0, hp = session.Player.Hp, shield = session.Player.Shield,
            reserve = session.Gun?.Reserve ?? 0,
            reload_left = session.Gun?.ReloadLeft ?? 0, equip_left = session.Gun?.EquipLeft ?? 0,
            velocity = new[] { session.Mover.Vel.X, session.Mover.VelY, session.Mover.Vel.Z },
            grounded = session.Mover.Grounded, crouching = session.Mover.Crouching,
            eye_height = session.Mover.EyeHeight,
            reloading = session.Gun?.Reloading ?? false,
            shots = session.Mode.Shots, hits = session.Mode.Hits, kills = session.Mode.Kills,
            moving_shots = TacMode?.MovingShotCount ?? MatchMode?.TotalMovingShots ?? TaskMode?.MovingShotCount ?? 0,
            waypoint = TaskMode?.Waypoint ?? 0,
            enemies_spawned = TacMode?.Spawned ?? TaskMode?.Spawned ?? 0,
            enemy_states = TacMode?.ReplayEnemyStates ?? TaskMode?.ReplayEnemyStates ?? Array.Empty<object>(),
            tactical = TacMode?.TacticalSummaryInfo() ?? MatchMode?.CurrentRoundTacticalInfo(),
            match = MatchMode?.MatchSummaryInfo(),
            reward_terms = new Dictionary<string, float>(rewards), action_applied = appliedAction.ToArray(),
            last_tick_action = sourceMode ? null : session.AgentLastTickAction,
            relative_look_ticks_remaining = sourceMode ? (int?)null : session.AgentLookTicksRemaining,
            relative_look_execution = rtMode ? "sequence-realtime-v1" : sourceMode ? "source-owned-v1" : boundedRealtimeLook ? "bounded-action-window-v1" : "legacy-held-action-v1",
            clock = humanDirectory != null ? "native_fixed_step" : realtime ? "realtime" : "lockstep", wall_seconds = wall,
            realtime_factor = wall > 0 ? session.Now / wall : 0,
            dropped_seconds = droppedSeconds, watchdog_releases = watchdogReleases
        };
    }
    public override void _ExitTree()
    {
        rtGc?.End("engine_exit");
        sourceTrace?.Dispose();
        rtTrace?.Dispose();
        if (SourceHuman) SourceHumanClose(); else HumanClose();
        cancel.Cancel(); listener.Stop(); Mover.KeyOverride = null;
    }
}
