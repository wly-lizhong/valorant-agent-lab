using Godot;
using System.Text.Json;

namespace CaValAim.AgentLab;

public partial class AgentBridge
{
    readonly SourceActuator source = new();
    readonly SourcePlanActuator sourcePlan = new();
    bool sourcePlanMode;
    bool sourcePrimed;
    object? sourcePreparation;
    bool sourceMode, sourceCapturing;
    volatile bool sourceDisconnected;
    int sourceObservation = -1, sourceIssued = -1;
    object? sourceFrame;
    byte[]? sourcePixels;
    bool sourceBinaryRgb, sourceVerifyRgb;
    readonly List<object> sourceEvents = new();
    string sourceError = "";
    double sourceSampleWall;
    StreamWriter? sourceTrace;
    readonly Dictionary<int, double> sourceSampleTimes = new();
    TaskCompletionSource<bool>? sourceFrameSignal;
    int? SourceWallTick => realtime && running ? (int)Math.Floor(Math.Max(0, Clock - startedWall) * 60) : null;
    // Formal v2 capture scores at each completed 16 Hz observation window.
    // Keep legacy v1's configured cadence; do not reinterpret its checkpoints.
    bool SourceScoreBoundary => sourcePlanMode
        ? ticks == SourceActuator.Boundary(SourceActuator.Window(ticks))
        : ticks % config.ActionRepeat == 0;

    async Task WaitForSource(int after)
    {
        while ((sourceObservation <= after || sourceCapturing) && running && !resetRequired && sourceError == "")
        {
            sourceFrameSignal ??= new TaskCompletionSource<bool>();
            // CaptureSource completes on the rendering/main thread. Avoid a
            // second ProcessFrame round trip before releasing the already drawn frame.
            await sourceFrameSignal.Task.ConfigureAwait(false);
        }
    }

    void SourceRelease()
    {
        source.Release(); sourcePlan.Release(); session.AgentSourceRelease();
    }

    async Task PrimeSourceOnce()
    {
        // Same first-use weapon/render preparation as native capture. This is
        // outside the episode clock; no expert labels or policy actions exist yet.
        if (sourcePrimed || !sourcePlanMode || !realtime) return;
        double began = Clock;
        try
        {
            for (int i = 0; i < 45; i++)
            {
                if (Clock - began > 15) throw new TimeoutException("Source preparation exceeded 15 seconds");
                var keys = new bool[7]; keys[6] = i < 6; keys[5] = i == 18;
                session.AgentSourceTick(config, new SourceActuator.Applied(i, 0, keys, 0, 0));
                session.AgentRender();
                await ToSignal(RenderingServer.Singleton, RenderingServer.SignalName.FramePostDraw);
                using var image = GetViewport().GetTexture().GetImage();
                if (image == null || image.IsEmpty()) throw new IOException("Empty source preparation viewport");
                _ = image.GetData();
            }
            int shots = session.Mode.Shots;
            ResetEpisode(seed);
            sourcePreparation = new { kind = "unrecorded_weapon_warmup_then_seed_reset", ticks = 45,
                wall_seconds = Clock - began, shots_before_reset = shots,
                reset_simulation_time = session.Now, reset_shots = session.Mode.Shots };
            sourcePrimed = true;
        }
        finally { SourceRelease(); }
    }
    void SourceTick()
    {
        int droppedBefore = sourcePlan.DroppedSlots;
        var a = sourcePlanMode ? sourcePlan.Next(SourceWallTick) : source.Next(SourceWallTick);
        if (sourcePlanMode) source.Next(); // identity/legacy clock stays in step, never drives controls
        double beforeYaw = session.View.Yaw, beforePitch = session.View.Pitch;
        session.AgentSourceTick(config, a); ticks++;
        // Bounded drain per observation; receipt is an execution fact, not a label.
        var record = new { tick = a.Tick, decision = a.Decision, keys = a.Keys,
            epoch = source.Epoch, episode = source.Episode,
            expired_slot = sourcePlanMode && sourcePlan.DroppedSlots > droppedBefore,
            requested_yaw = a.Yaw, requested_pitch = a.Pitch,
            actual_yaw = Mathf.Wrap(session.View.Yaw - (float)beforeYaw, -180, 180),
            actual_pitch = session.View.Pitch - beforePitch, wall = Clock };
        sourceEvents.Add(record);
        sourceTrace?.WriteLine(JsonSerializer.Serialize(record));
        if (sourceEvents.Count > 256) sourceEvents.RemoveAt(0);
        if (SourceScoreBoundary) ScoreStep();
        if (resetRequired) SourceRelease();
    }
    void SourceProcess(double delta)
    {
        if (sourceDisconnected)
        {
            sourceDisconnected = false; SourceRelease(); source.Reset(); running = false;
            sourceFrame = null; sourcePixels = null; sourceObservation = sourceIssued = -1; resetRequired = true;
        }
        if (!realtime || !running || resetRequired) return;
        double now = Clock, elapsed = now - lastTickWall; lastTickWall = now;
        droppedSeconds += Math.Max(0, elapsed - .5); accumulator += Math.Min(elapsed, .5);
        if (sourceCapturing) return;
        while (accumulator >= 1.0 / 60 && !resetRequired)
        {
            SourceTick(); accumulator -= 1.0 / 60;
            int window = SourceActuator.Window(ticks);
            if (ticks == SourceActuator.Boundary(window) || resetRequired)
            {
                // Stop this frame at the sampling boundary. Wall accumulator is retained.
                // No physics state may advance between this snapshot and FramePostDraw.
                _ = CaptureSource(window);
                break;
            }
        }
    }
    async Task CaptureSource(int observation)
    {
        sourceCapturing = true;
        int generation = source.Epoch, sampledTick = ticks;
        double sampledWall = Clock;
        var info = Info(); var view = session.AgentViewDiagnostics();
        var events = sourceEvents.ToArray(); sourceEvents.Clear();
        session.AgentRender();
        try
        {
            await ToSignal(RenderingServer.Singleton, RenderingServer.SignalName.FramePostDraw);
            if (generation != source.Epoch) return;
            double drawWall = Clock;
            using var image = GetViewport().GetTexture().GetImage();
            double readbackWall = Clock;
            if (image == null || image.IsEmpty() || image.GetWidth() != config.Width || image.GetHeight() != config.Height)
                throw new InvalidOperationException("Source requires actual viewport == raw observation dimensions");
            image.Convert(Image.Format.Rgb8);
            byte[] pixels = image.GetData();
            string? rgb = sourceBinaryRgb ? null : Convert.ToBase64String(pixels);
            string? digest = sourceVerifyRgb && observation == 0
                ? Convert.ToHexString(System.Security.Cryptography.SHA256.HashData(pixels)).ToLowerInvariant() : null;
            double encodedWall = Clock;
            sourcePixels = sourceBinaryRgb ? pixels : null;
            sourceFrame = new { protocol = sourcePlanMode ? "source-plan-v2" : "csgo-full-v1", episode = source.Episode, epoch = generation, observation,
                decision = observation, tick = sampledTick, sample_wall = sampledWall,
                capture_wall = readbackWall, draw_wall = drawWall, encode_wall = encodedWall, rgb,
                rgb_transport = sourceBinaryRgb ? "raw-bytes-v1" : "base64-json-v1", rgb_sha256 = digest,
                width = image.GetWidth(), height = image.GetHeight(), info, view, events,
                render_fps_limit = Engine.MaxFps, preparation = sourcePreparation,
                terminated, truncated, dropped_seconds = droppedSeconds };
            sourceSampleWall = sampledWall; sourceObservation = observation;
            sourceSampleTimes[observation] = sampledWall;
            foreach (int old in sourceSampleTimes.Keys.Where(x=>x<observation-128).ToArray()) sourceSampleTimes.Remove(old);
            sourceTrace?.Flush();
        }
        catch (Exception e) { sourceError = e.Message; SourceRelease(); running = false; }
        finally
        {
            sourceCapturing = false;
            var ready = sourceFrameSignal; sourceFrameSignal = null; ready?.TrySetResult(true);
        }
    }
    async Task HandleSource(Request request, int id, string command, JsonElement data)
    {
        double handleWall = Clock;
        if (command == "source_reset" || command == "source_plan_reset")
        {
            if (config.Width != config.RenderWidth || config.Height != config.RenderHeight || config.Width < 640 || config.Height < 360)
                throw new InvalidOperationException("Source profile must use full viewport >=640x360");
            string transport = data.TryGetProperty("rgb_transport", out var format) ? format.GetString() ?? "" : "base64-json-v1";
            if (transport != "raw-bytes-v1" && transport != "base64-json-v1") throw new ArgumentException("Unknown source RGB transport");
            sourceBinaryRgb = transport == "raw-bytes-v1";
            sourceVerifyRgb = data.TryGetProperty("verify_rgb", out var verify) && verify.GetBoolean();
            // This isolated source renderer services 60 Hz physics/16 Hz decisions.
            // More render opportunities reduce dispatch wait, not game speed.
            if (realtime) Engine.MaxFps = 240;
            sourceMode = true; source.Reset(); sourceDisconnected = false;
            sourcePlanMode = command == "source_plan_reset";
            sourcePlan.Reset(source.Epoch, source.Episode);
            sourceTrace?.Dispose();
            sourceTrace = new StreamWriter(Path.Combine(Path.GetDirectoryName(readyPath)!, $"source-ticks-epoch-{source.Epoch}.jsonl"), false);
            sourceSampleTimes.Clear();
            sourceObservation = sourceIssued = -1; sourceFrame = null; sourcePixels = null; sourceError = ""; sourceEvents.Clear();
            ResetEpisode(data.GetProperty("seed").GetInt32());
            await PrimeSourceOnce();
            await CaptureSource(0);
        }
        else
        {
            if (!sourceMode || sourceFrame == null) throw new InvalidOperationException("Call source_reset first");
            if (command == "source_start")
            {
                if (!realtime) throw new InvalidOperationException("source_start is realtime only");
                if (!running)
                {
                    if (ticks != 0) throw new InvalidOperationException("Reset before restarting realtime");
                    await CaptureSource(0); // refresh an observation used to warm up inference
                    startedWall = lastTickWall = Clock; accumulator = 0; running = true;
                }
            }
            else if (command == "source_plan_cancel")
            {
                if (!sourcePlanMode) throw new ArgumentException("Plan session required");
                SourceRelease(); source.ResetAt(ticks); sourcePlan.Reset(source.Epoch,source.Episode,ticks);
                sourceEvents.Clear();
                int currentWindow=SourceActuator.Window(ticks);
                if (realtime && running && ticks!=SourceActuator.Boundary(currentWindow))
                {
                    // Release immediately, but only issue a new-generation observation
                    // at a full sampling boundary. Never give the model a partial window.
                    sourceFrame=null;sourcePixels=null;
                    await WaitForSource(currentWindow).ConfigureAwait(false);
                }
                else await CaptureSource(currentWindow);
            }
            else if (command == "source_plan_submit" || command == "source_plan_step" || command == "source_plan_exchange")
            {
                if (!sourcePlanMode) throw new ArgumentException("Plan session required");
                var c=data.GetProperty("action");
                if(c.GetProperty("schema").GetString()!="source-plan-v2")throw new ArgumentException("Wrong plan schema");
                var action=new SourcePlanActuator.Command(c.GetProperty("epoch").GetInt32(),c.GetProperty("decision").GetInt32(),
                    c.GetProperty("observation").GetInt32(),c.GetProperty("start").GetInt32(),c.GetProperty("end").GetInt32(),
                    c.GetProperty("valid").EnumerateArray().Select(x=>x.GetBoolean()).ToArray(),
                    c.GetProperty("keys").EnumerateArray().Select(x=>x.EnumerateArray().Select(v=>v.GetBoolean()).ToArray()).ToArray(),
                    c.GetProperty("yaw").GetDouble(),c.GetProperty("pitch").GetDouble(),c.GetProperty("episode").GetString()??"");
                if(command=="source_plan_step" && realtime)throw new ArgumentException("Realtime physics never waits");
                if(command=="source_plan_exchange" && !realtime)throw new ArgumentException("Exchange requires realtime");
                string disposition=resetRequired ? "episode_ended" : sourcePlan.Submit(action,sourceIssued,SourceWallTick);
                var receipt=new {disposition,epoch=source.Epoch,decision=action.Decision,tick=ticks,
                    target_start=action.Start,target_end=action.End,submit_wall=Clock,received_wall=request.ReceivedWall,
                    observation_sample_wall=sourceSampleTimes.TryGetValue(action.Observation,out double planSampleTime) ? (double?)planSampleTime : null,
                    started_wall=startedWall,
                    handle_wall=handleWall,late=sourcePlan.Late,duplicates=sourcePlan.Duplicates,stale=sourcePlan.Stale,
                    dropped_slots=sourcePlan.DroppedSlots};
                if(command=="source_plan_step")
                {
                    while(!resetRequired && ticks<action.Start)SourceTick();
                    await CaptureSource(SourceActuator.Window(ticks));
                }
                if(command=="source_plan_exchange")await WaitForSource(action.Observation).ConfigureAwait(false);
                if(sourceError!="")throw new InvalidOperationException(sourceError);
                if(command!="source_plan_submit")sourceIssued=sourceObservation;
                CompleteSource(request,new {id,ok=true,receipt,frame=command!="source_plan_submit"?sourceFrame:null},command!="source_plan_submit");return;
            }
            else if (command == "source_submit" || command == "source_step" || command == "source_exchange")
            {
                if (sourcePlanMode) throw new ArgumentException("Legacy command cannot drive plan session");
                var c = data.GetProperty("action");
                if (c.GetProperty("schema").GetString() != "csgo-full-v1") throw new ArgumentException("Wrong source schema");
                var action = new SourceActuator.Command(c.GetProperty("epoch").GetInt32(),c.GetProperty("decision").GetInt32(),
                    c.GetProperty("observation").GetInt32(),c.GetProperty("start").GetInt32(),c.GetProperty("end").GetInt32(),
                    c.GetProperty("keys").EnumerateArray().Select(x=>x.GetBoolean()).ToArray(),
                    c.GetProperty("yaw").GetDouble(),c.GetProperty("pitch").GetDouble(),c.GetProperty("episode").GetString() ?? "");
                if (command == "source_step" && realtime) throw new ArgumentException("Realtime physics never waits for step");
                if (command == "source_exchange" && !realtime) throw new ArgumentException("Exchange is realtime only");
                string disposition = resetRequired ? "episode_ended" : source.Submit(action, sourceIssued, SourceWallTick);
                var receipt = new { disposition, epoch = source.Epoch, decision = action.Decision, tick = ticks,
                    remaining_ticks = Math.Max(0, action.End - ticks), submit_wall = Clock,
                    received_wall = request.ReceivedWall, handle_wall = handleWall,
                    observation_sample_wall = sourceSampleTimes.TryGetValue(action.Observation, out double sampleTime) ? (double?)sampleTime : null,
                    duplicates = source.Duplicates, late = source.Late, stale = source.Stale };
                if (command == "source_step")
                {
                    while (!resetRequired && ticks < action.End) SourceTick();
                    await CaptureSource(SourceActuator.Window(ticks));
                }
                if (command == "source_exchange") await WaitForSource(action.Observation).ConfigureAwait(false);
                if (sourceError != "") throw new InvalidOperationException(sourceError);
                if (command != "source_submit") sourceIssued = sourceObservation;
                CompleteSource(request, new { id, ok = true, receipt,
                    frame = command != "source_submit" ? sourceFrame : null }, command != "source_submit"); return;
            }
            else if (command == "source_observe")
            {
                int after = data.TryGetProperty("after",out var a) ? a.GetInt32() : -1;
                await WaitForSource(after).ConfigureAwait(false);
            }
            else if (command == "source_replay_ticks")
            {
                if (realtime || data.GetProperty("purpose").GetString() != "technical_replay")
                    throw new ArgumentException("Native fact replay is isolated lockstep QA only");
                int window = SourceActuator.Window(ticks);
                var facts = data.GetProperty("facts").EnumerateArray().ToArray();
                if (ticks != SourceActuator.Boundary(window) || facts.Length != SourceActuator.Boundary(window+1)-ticks)
                    throw new ArgumentException("Replay needs a complete aligned 16Hz window");
                // Validate the WHOLE request before moving the world.
                var actions = facts.Select((f,i) => new SourceActuator.Applied(ticks+i,window,
                    f.GetProperty("keys").EnumerateArray().Select(v=>v.GetBoolean()).ToArray(),
                    f.GetProperty("requested_yaw").GetDouble(),f.GetProperty("requested_pitch").GetDouble())).ToArray();
                if (actions.Any(a=>a.Keys.Length!=7 || !double.IsFinite(a.Yaw) || !double.IsFinite(a.Pitch)
                    || Math.Abs(a.Yaw)>360 || Math.Abs(a.Pitch)>180)) throw new ArgumentException("Invalid native replay input");
                source.Release();
                foreach (var action in actions)
                {
                    if (resetRequired) throw new InvalidOperationException("Replay episode ended early");
                    source.Next(); session.AgentSourceTick(config,action); ticks++;
                    if (SourceScoreBoundary) ScoreStep();
                }
                if(sourcePlanMode)sourcePlan.Reset(source.Epoch,source.Episode,ticks);
                await CaptureSource(SourceActuator.Window(ticks));
            }
            else if (command == "source_advance")
            {
                if (realtime) throw new ArgumentException("Cannot manually advance realtime");
                int count=data.GetProperty("ticks").GetInt32();
                if (count<1 || count>120) throw new ArgumentException("Bounded control probe required");
                for (int i=0;i<count && !resetRequired;i++) SourceTick();
                await CaptureSource(SourceActuator.Window(ticks));
            }
            else if (command == "source_pause")
            {
                running = false; SourceRelease(); source.Reset(); sourceFrame = null; sourcePixels = null;
                sourceObservation = sourceIssued = -1; resetRequired = true;
            }
            else throw new ArgumentException("Unknown source command");
        }
        if (sourceError != "") throw new InvalidOperationException(sourceError);
        sourceIssued = sourceObservation;
        CompleteSource(request, new { id, ok = true, frame = sourceFrame });
    }
    void CompleteSource(Request request, object response, bool includeFrame = true)
    {
        double start = Clock;
        string body = JsonSerializer.Serialize(response);
        double end = Clock;
        byte[]? pixels = includeFrame && sourceFrame != null ? sourcePixels : null;
        request.BinaryFrame = pixels;
        // Timing is diagnostic-only and never becomes a policy input. Append a
        // tiny field after serialization so measuring does not serialize RGB twice.
        string timing = JsonSerializer.Serialize(new { serialize_start_wall = start, serialize_end_wall = end });
        request.Completion.TrySetResult(body[..^1] + ",\"source_transport\":" + timing
            + ",\"binary_rgb_bytes\":" + (pixels?.Length ?? 0).ToString(System.Globalization.CultureInfo.InvariantCulture) + "}");
    }
}
