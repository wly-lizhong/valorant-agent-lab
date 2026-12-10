using Godot;
using System.Text.Json;

namespace CaValAim.AgentLab;

// Experimental, explicitly opted in. Does not change legacy/source protocol semantics.
public partial class AgentBridge
{
    RealtimeActionSchedule? rtSchedule;
    bool rtMode, rtCapturing;
    long rtOwner;
    int rtObservation = -1, rtCaptureToken, rtLastBoundary, rtMissedBoundaries, rtDiscardedCaptures;
    string rtError = "";
    readonly List<RtTick> rtHistory = new();
    readonly Dictionary<int, double> rtSampleTimes = new();
    StreamWriter? rtTrace;
    TaskCompletionSource<bool>? rtSignal;
    RtFrame? rtFrame;
    bool rtPrimed;
    object? rtPreparation;
    bool rtSerializationPrepared;
    double rtSerializationPrepareMs;
    readonly List<RtEncodingSample> rtEncodingSamples = new();
    record RtEncodingSample(int observation, int tick, long action_id, double begin_wall, double end_wall);
    record RtReceipt(long action_id, int epoch, string episode, string disposition, long replaced,
        double received_wall, double handle_wall, int received_tick, int wall_tick,
        int target_start, int target_end, double? observation_sample_wall,
        int late_commands, int dropped_slots, int rejected);
    record RtTick(int tick, int epoch, string episode, long action_id, int[] action,
        int target_start, int target_end, string disposition, bool first, bool reload_triggered,
        double requested_yaw, double requested_pitch, double actual_yaw, double actual_pitch,
        double begin_wall, double end_wall, int shots, int hits, int kills,
        long cancelled_action_id = 0, string cancellation = "");
    record RtFrame(int Epoch, string Episode, int Observation, int Tick,
        double Sample, double Draw, double Capture, double Encode, byte[] Pixels,
        object Info, object View, RtTick[] History, bool Terminated, bool Truncated,
        int Missed, int Discarded, double DroppedSeconds, object? Navigation);
    int RtWallTick => running ? (int)Math.Floor(Math.Max(0, Clock - startedWall) * 60) : ticks;

    async Task PrimeRealtimeOnce()
    {
        if (rtPrimed) return;
        double began = Clock;
        try
        {
            // Warm first-use movement, gun/effects, rendering and factual-event
            // serialization BEFORE the episode clock. This sequence never reaches
            // the policy or a training recorder. Reset the same seed afterwards.
            for (int i = 0; i < 45; i++)
            {
                if (Clock - began > 15) throw new TimeoutException("Realtime preparation exceeded 15 seconds");
                int[] action = config.Noop;
                action[0] = i < 9 ? 1 : 0;
                action[6] = i < 6 ? 1 : 0;
                action[7] = i == 18 ? 1 : 0;
                session.AgentScheduledTick(config, action, i % 3 == 0);
                _ = JsonSerializer.Serialize(new RtTick(i, 0, "warmup-only", 0, action, 0, 3,
                    "not_recorded", i % 3 == 0, false, 0, 0, 0, 0, Clock, Clock, 0, 0, 0));
                session.AgentRender();
                await ToSignal(RenderingServer.Singleton, RenderingServer.SignalName.FramePostDraw);
                using var image = GetViewport().GetTexture().GetImage();
                if (image == null || image.IsEmpty()) throw new IOException("Empty realtime preparation viewport");
                image.Convert(Image.Format.Rgb8);
                image.Resize(config.Width, config.Height, Image.Interpolation.Bilinear);
                _ = image.GetData();
            }
            int shots = session.Mode.Shots;
            ResetEpisode(seed);
            rtPreparation = new { kind = "unrecorded_first_use_warmup_then_seed_reset", ticks = 45,
                wall_seconds = Clock - began, shots_before_reset = shots,
                reset_simulation_time = session.Now, reset_shots = session.Mode.Shots };
            rtPrimed = true;
        }
        finally { session.AgentSetAction(config, config.Noop, true, false); }
    }

    void RtWake()
    {
        var signal = rtSignal; rtSignal = null; signal?.TrySetResult(true);
    }
    void RealtimeRelease()
    {
        if (!rtMode) return;
        rtSchedule?.Release();
        appliedAction = config.Noop;
        session.AgentSetAction(config, appliedAction, true, false);
        rtTrace?.Flush();
        rtGc?.End("release");
    }
    void DrainRealtimeDisconnects()
    {
        while (disconnectedConnections.TryDequeue(out long owner))
        {
            if (!rtMode || owner != rtOwner) continue;
            RealtimeRelease(); running = false; resetRequired = true;
            rtError = "controller_disconnected"; rtFrame = null;
            rtCaptureToken++; rtCapturing = false;
            RtWake();
        }
    }
    void RealtimeTick()
    {
        RtTimingMark(10);
        var a = rtSchedule!.Next(ticks, RtWallTick);
        double begin = Clock, yaw = session.View.Yaw, pitch = session.View.Pitch;
        session.AgentScheduledTick(config, a.Action, a.First);
        appliedAction = a.Action;
        var fact = new RtTick(ticks, rtSchedule.Epoch, rtSchedule.Episode, a.Id, a.Action,
            a.Start, a.End, a.Disposition, a.First, a.First && a.Action[7] == 1,
            config.YawBins[a.Action[3]] / config.ActionRepeat,
            config.PitchBins[a.Action[4]] / config.ActionRepeat,
            Mathf.Wrap(session.View.Yaw - (float)yaw, -180, 180), session.View.Pitch - pitch,
            begin, Clock, session.Mode.Shots, session.Mode.Hits, session.Mode.Kills,
            a.CancelledActionId, a.Cancellation);
        rtHistory.Add(fact);
        if (rtHistory.Count > 512) rtHistory.RemoveAt(0);
        rtTrace?.WriteLine(JsonSerializer.Serialize(fact));
        ticks++;
        if (ticks % config.ActionRepeat == 0) ScoreStep();
        if (resetRequired) RealtimeRelease();
        RtTimingMark(11);
    }
    void RealtimeProcess()
    {
        if (!running || resetRequired || rtError != "") return;
        if (!RtGcCheck()) return;
        double now = Clock, elapsed = now - lastTickWall; lastTickWall = now;
        accumulator += elapsed;
        // Do not silently lose physical time and then apply old inputs forever.
        // A stalled clock is an explicit failed diagnostic run, never valid BC.
        if (accumulator > .5)
        {
            droppedSeconds += accumulator;
            rtError = "physical_clock_lag_exceeded_500ms";
            RealtimeRelease(); running = false; resetRequired = true; RtWake(); return;
        }
        while (accumulator >= 1.0 / 60 && !resetRequired)
        {
            RealtimeTick(); accumulator -= 1.0 / 60;
        }
        int boundary = ticks / RealtimeActionSchedule.Repeat;
        if (boundary <= rtLastBoundary) return;
        int crossed = boundary - rtLastBoundary;
        rtLastBoundary = boundary;
        // Physics NEVER waits for the previous capture. A crossed window whose
        // state was not rendered at its exact boundary is explicitly missing.
        bool capture = !rtCapturing && ticks % RealtimeActionSchedule.Repeat == 0;
        rtMissedBoundaries += crossed - (capture ? 1 : 0);
        if (capture) _ = CaptureRealtime();
    }
    async Task CaptureRealtime()
    {
        int cookie = ++rtCaptureToken;
        rtCapturing = true;
        int generation = rtSchedule!.Epoch, sampleTick = ticks;
        string episode = rtSchedule.Episode;
        double sample = Clock;
        object info = Info(), view = session.AgentViewDiagnostics();
        RtTick[] history = rtHistory.ToArray();
        bool ended = terminated, timedOut = truncated;
        RtTimingMark(20);
        session.AgentRender();
        try
        {
            await ToSignal(RenderingServer.Singleton, RenderingServer.SignalName.FramePostDraw);
            if (cookie != rtCaptureToken || generation != rtSchedule.Epoch) return;
            if (sampleTick != ticks) { rtDiscardedCaptures++; return; }
            double draw = Clock;
            RtTimingMark(21);
            using var image = GetViewport().GetTexture().GetImage();
            double capture = Clock;
            RtTimingMark(22);
            if (image == null || image.IsEmpty()) throw new IOException("Empty realtime viewport");
            image.Convert(Image.Format.Rgb8);
            int observation = ++rtObservation;
            object? navigation = NavigationPixels(image, episode, observation, capture);
            image.Resize(config.Width, config.Height, Image.Interpolation.Bilinear);
            byte[] pixels = image.GetData();
            RtTimingMark(23);
            if (!ended && !timedOut) rtSchedule.RegisterObservation(observation, sampleTick);
            rtFrame = new RtFrame(generation, episode, observation, sampleTick,
                sample, draw, capture, Clock, pixels, info, view, history, ended, timedOut,
                rtMissedBoundaries, rtDiscardedCaptures, droppedSeconds, navigation);
            rtSampleTimes[observation] = sample;
            foreach (int old in rtSampleTimes.Keys.Where(x => x < observation - 256).ToArray()) rtSampleTimes.Remove(old);
            rtTrace?.Flush();
            RtTimingMark(24);
        }
        catch (Exception e)
        {
            if (cookie == rtCaptureToken)
            { rtError = e.Message; RealtimeRelease(); running = false; resetRequired = true; }
        }
        finally
        {
            if (cookie == rtCaptureToken) { rtCapturing = false; RtWake(); RtTimingMark(25); }
        }
    }
    async Task WaitRealtime(int after)
    {
        while ((rtFrame == null || rtFrame.Observation <= after) && (running || rtCapturing) && rtError == "")
        {
            rtSignal ??= new TaskCompletionSource<bool>();
            await rtSignal.Task.ConfigureAwait(false);
        }
        if (rtError != "") throw new InvalidOperationException(rtError);
    }
    void NewRealtimeGeneration(bool newEpisode)
    {
        rtCaptureToken++; rtCapturing = false;
        rtSchedule!.Reset(ticks, newEpisode);
        RtTimingReset();
        rtFrame = null; rtHistory.Clear(); rtSampleTimes.Clear(); rtObservation = -1;
        rtEncodingSamples.Clear();
        rtLastBoundary = ticks / RealtimeActionSchedule.Repeat;
        rtMissedBoundaries = rtDiscardedCaptures = 0; rtError = "";
        rtTrace?.Dispose();
        rtTrace = new StreamWriter(Path.Combine(Path.GetDirectoryName(readyPath)!,
            $"realtime-ticks-{rtSchedule.Episode}-epoch-{rtSchedule.Epoch}.jsonl"), false);
    }
    object? RealtimeFramePayload(RtFrame? f, int sinceTick)
    {
        int oldest = f?.History.FirstOrDefault()?.tick ?? f?.Tick ?? ticks;
        var history = f?.History.Where(x => x.tick >= sinceTick).ToArray();
        return f == null ? null : new {
            protocol = "sequence-realtime-v1", episode = f.Episode, epoch = f.Epoch,
            observation = f.Observation, tick = f.Tick, policy_window = f.Tick / 3,
            sample_wall = f.Sample, draw_wall = f.Draw, capture_wall = f.Capture, encode_wall = f.Encode,
            width = config.Width, height = config.Height, rgb_transport = "raw-bytes-v1",
            info = f.Info, view = f.View, nav = f.Navigation, history, history_from_tick = Math.Max(oldest, sinceTick),
            history_to_tick = f.Tick, history_complete = sinceTick >= oldest && sinceTick <= f.Tick,
            terminated = f.Terminated, truncated = f.Truncated,
            missed_boundaries = f.Missed, discarded_captures = f.Discarded, dropped_seconds = f.DroppedSeconds,
            preparation = rtPreparation,
            serialization_prepared = rtSerializationPrepared,
            serialization_prepare_ms = rtSerializationPrepareMs,
            train_eligible = false
        };
    }
    string EncodeRealtimeReply(int id, object? receipt, object? frame, int pixelBytes, object? closure = null)
    {
        return JsonSerializer.Serialize(new {
            id, ok = true, receipt, frame, current_tick = ticks, wall_tick = RtWallTick,
            reply_wall = Clock, running, error = rtError, binary_rgb_bytes = pixelBytes, closure
        });
    }
    void PrepareRealtimeReplySerialization()
    {
        if (rtSerializationPrepared || System.Environment.GetEnvironmentVariable("VALORANT_LAB_REALTIME_SERIALIZATION_PREP") != "1") return;
        if (running || ticks != 0 || rtFrame == null)
            throw new InvalidOperationException("Reply serialization preparation requires reset, before physics start");
        double began = Clock;
        var f = rtFrame;
        // Discarded serialization sample only. Never register/submit this action,
        // advance physics, append history, send a frame, or expose it to the actor.
        // Use the same concrete receipt and nonempty history element types as
        // the first real exchange, rather than replaying fake NOOP game windows.
        var sample = new RtTick(0, f.Epoch, f.Episode, 0, config.Noop, 0, 3,
            "serialization_sample_only", true, false, 0, 0, 0, 0, began, began, 0, 0, 0);
        var receipt = new RtReceipt(0, f.Epoch, f.Episode, "serialization_sample_only", 0,
            began, began, 0, 0, 3, 6, began, 0, 0, 0);
        _ = EncodeRealtimeReply(0, receipt, RealtimeFramePayload(f with { History = new[] { sample } }, 0), f.Pixels.Length);
        rtSerializationPrepareMs = (Clock - began) * 1000;
        rtSerializationPrepared = true;
    }
    void CompleteRealtime(Request request, int id, int sinceTick, object? receipt = null, bool includeFrame = true, object? closure = null)
    {
        var f = includeFrame ? rtFrame : null;
        if (f != null && !f.Terminated && !f.Truncated) rtSchedule!.IssueObservation(f.Observation);
        double began = Clock;
        RtTimingMark(30);
        object? frame = RealtimeFramePayload(f, sinceTick);
        request.BinaryFrame = f?.Pixels;
        string encoded = EncodeRealtimeReply(id, receipt, frame, request.BinaryFrame?.Length ?? 0, closure);
        double ended = Clock;
        RtTimingMark(31);
        request.Completion.TrySetResult(encoded);
        // Audit after the run through realtime_status; no per-frame JSON/file IO.
        if (rtEncodingSamples.Count < 4096)
            rtEncodingSamples.Add(new RtEncodingSample(f?.Observation ?? -1, f?.Tick ?? -1,
                (receipt as RtReceipt)?.action_id ?? 0, began, ended));
    }
    async Task HandleRealtime(Request request, int id, string command, JsonElement data)
    {
        if (!sequenceRealtimeEnabled) throw new InvalidOperationException("Sequence realtime pipeline is explicitly disabled");
        if (config.PhysicsHz != 60 || config.ActionRepeat != 3 || config.ActionSizes[3] != 9 || config.ActionSizes[4] != 9)
            throw new InvalidOperationException("sequence-realtime-v1 requires the existing 60/20Hz eight-head/nine-bin profile");
        // Read-only audit also works after reconnect, before a new controller
        // owns the episode. It neither issues a frame nor authorizes an action.
        if (command == "realtime_status")
        {
            request.Completion.TrySetResult(JsonSerializer.Serialize(new {
                id, ok = true, protocol = "sequence-realtime-v1", running, reset_required = resetRequired,
                error = rtError, epoch = rtSchedule?.Epoch, episode = rtSchedule?.Episode,
                tick = ticks, held_action = appliedAction.ToArray(), audit_only = true,
                serialization_prepared = rtSerializationPrepared, serialization_prepare_ms = rtSerializationPrepareMs,
                reply_encoding_samples = rtEncodingSamples.ToArray(),
                timing_probe = rtTiming?.Snapshot(),
                bounded_gc_window = rtGc?.Snapshot()
            }));
            return;
        }
        int since = data.TryGetProperty("after_tick", out var cursor) ? cursor.GetInt32() : 0;
        if (since < 0) throw new ArgumentException("Negative history cursor");
        object? receipt = null, closure = null;
        if (command == "realtime_reset")
        {
            RealtimeRelease(); SourceRelease(); sourceMode = false; sourceDisconnected = false;
            rtMode = true; rtOwner = request.Connection;
            rtSchedule ??= new RealtimeActionSchedule(config.ActionSizes, config.Noop);
            NavigationScenarioReset(data);
            ResetEpisode(data.GetProperty("seed").GetInt32());
            await PrimeRealtimeOnce();
            NewRealtimeGeneration(true);
            Engine.MaxFps = 120;
            await CaptureRealtime(); since = 0;
        }
        else
        {
            if (!rtMode || rtSchedule == null || request.Connection != rtOwner)
                throw new InvalidOperationException("Reset this connection before realtime control");
            if (command == "realtime_start")
            {
                if (running || ticks != 0 || resetRequired) throw new InvalidOperationException("Start exactly once after reset");
                PrepareRealtimeReplySerialization();
                RtGcBegin();
                // Reset the recurrent state at this fresh generation. The reset
                // frame can be used for warmup but cannot authorize actions here.
                NewRealtimeGeneration(false);
                await CaptureRealtime();
                if (rtError != "") throw new InvalidOperationException(rtError);
                startedWall = lastTickWall = Clock; accumulator = 0; running = true; since = 0;
            }
            else if (command == "realtime_submit" || command == "realtime_exchange")
            {
                var a = data.GetProperty("action");
                if (a.GetProperty("schema").GetString() != "sequence-realtime-v1") throw new ArgumentException("Wrong runtime schema");
                var c = new RealtimeActionSchedule.Command(a.GetProperty("epoch").GetInt32(), a.GetProperty("episode").GetString() ?? "",
                    a.GetProperty("action_id").GetInt64(), a.GetProperty("observation").GetInt32(), a.GetProperty("observation_tick").GetInt32(),
                    a.GetProperty("start").GetInt32(), a.GetProperty("end").GetInt32(),
                    a.GetProperty("values").EnumerateArray().Select(x => x.GetInt32()).ToArray());
                ValidateNavigationAction(c.Action);
                var result = !running || resetRequired ? new RealtimeActionSchedule.Receipt("episode_not_running")
                    : rtSchedule.Submit(c, ticks, RtWallTick);
                receipt = new RtReceipt(c.Id, rtSchedule.Epoch, rtSchedule.Episode,
                    result.Disposition, result.Replaced, request.ReceivedWall, Clock, ticks,
                    RtWallTick, c.Start, c.End,
                    rtSampleTimes.TryGetValue(c.Observation, out var sample) ? (double?)sample : null,
                    rtSchedule.Late, rtSchedule.DroppedTicks, rtSchedule.Rejected);
                if (command == "realtime_submit") { CompleteRealtime(request, id, since, receipt, false); return; }
                await WaitRealtime(c.Observation).ConfigureAwait(false);
            }
            else if (command == "realtime_observe")
            {
                int after = data.TryGetProperty("after", out var value) ? value.GetInt32() : -1;
                await WaitRealtime(after).ConfigureAwait(false);
            }
            else if (command == "realtime_cancel")
            {
                int stoppedTick = ticks;
                int oldestTick = rtHistory.FirstOrDefault()?.tick ?? ticks;
                var unfinished = rtSchedule.Unfinished(stoppedTick).Select(c => new {
                    action_id = c.Id, target_start = c.Start, target_end = c.End, reason = "controller_cancel"
                }).ToArray();
                RealtimeRelease();
                closure = new {
                    schema = "realtime-closure-v1", epoch = rtSchedule.Epoch, episode = rtSchedule.Episode,
                    final_tick = stoppedTick, history_from_tick = Math.Max(oldestTick, since),
                    history_to_tick = stoppedTick, history_complete = since >= oldestTick && since <= stoppedTick,
                    history = rtHistory.Where(x => x.tick >= since).ToArray(), unfinished,
                    held_action = appliedAction.ToArray(), running, reset_required = resetRequired,
                    stopped_wall = Clock, reason = "controller_cancel", train_eligible = false
                };
                NewRealtimeGeneration(false);
                if (ticks % 3 == 0) await CaptureRealtime();
                // Continuous physics can invalidate that first capture before
                // readback completes. Never acknowledge a new generation with
                // a null RGB (the client would otherwise retain the old frame).
                if (rtFrame == null) await WaitRealtime(-1).ConfigureAwait(false);
                since = rtHistory.FirstOrDefault()?.tick ?? ticks;
            }
            else if (command == "realtime_pause")
            {
                // This handler and physics run on the engine thread. Freeze the
                // final tick and unfinished intervals before releasing anything.
                int stoppedTick = ticks;
                int oldestTick = rtHistory.FirstOrDefault()?.tick ?? ticks;
                var unfinished = rtSchedule.Unfinished(stoppedTick).Select(c => new {
                    action_id = c.Id, target_start = c.Start, target_end = c.End,
                    reason = "controller_pause"
                }).ToArray();
                RealtimeRelease(); running = false; resetRequired = true;
                rtCaptureToken++; rtCapturing = false; rtFrame = null; RtWake();
                var stopClosure = new {
                    schema = "realtime-closure-v1", epoch = rtSchedule.Epoch, episode = rtSchedule.Episode,
                    final_tick = stoppedTick, history_from_tick = Math.Max(oldestTick, since),
                    history_to_tick = stoppedTick, history_complete = since >= oldestTick && since <= stoppedTick,
                    history = rtHistory.Where(x => x.tick >= since).ToArray(), unfinished,
                    held_action = appliedAction.ToArray(), running, reset_required = resetRequired,
                    stopped_wall = Clock, reason = "controller_pause", train_eligible = false
                };
                request.Completion.TrySetResult(EncodeRealtimeReply(id, null, null, 0, stopClosure)); return;
            }
            else throw new ArgumentException("Unknown realtime command");
        }
        if (rtError != "") throw new InvalidOperationException(rtError);
        CompleteRealtime(request, id, since, receipt, closure: closure);
    }
}
