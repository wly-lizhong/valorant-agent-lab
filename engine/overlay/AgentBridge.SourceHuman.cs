using Godot;
using CaValAim.Core;
using System.Text.Json;
using System.IO.Compression;
using System.Security.Cryptography;

namespace CaValAim.AgentLab;

// Separate native fact recorder. No old action bins, policy inference or RPC.
public partial class AgentBridge
{
    bool SourceHuman => humanDirectory != null && CmdLine.Has("--agent-source-human");
    bool ShTest => CmdLine.Has("--agent-source-test");
    bool ShFormal => CmdLine.After("--source-capture-request") != null;
    string? shRequestSha, shScenarioSha, shPurpose;
    string shState = "ready", shEpisode = Guid.NewGuid().ToString("N");
    NativeWriter? shWriter;
    int shIndex, shLimit = 320, shGeneration = 1, shPrefixCount, shReadbacks;
    bool shCapturing, shComplete, shClosed, shWarmReading, shPrimed;
    object? shPreparation;
    bool[] shKeys = new bool[7];
    Vector2 shMouse;
    readonly List<object> shInputs = new(), shTicks = new(), shTransitions = new();
    byte[]? shPixels;
    object? shBefore;
    double shSampleWall, shDrawWall, shCaptureWall, shArmStart, shArmLast, shStableSince, shLastPoll;
    JsonElement? shPrefix;
    const double ShSensitivity = .028;

    void SourceHumanSetup()
    {
        if (Directory.Exists(humanDirectory)) throw new ArgumentException("Capture directory exists");
        if (config.Width != config.RenderWidth || config.Height != config.RenderHeight || config.Width < 640 || config.Height < 360)
            throw new ArgumentException("Source capture requires actual viewport >=640x360");
        if (int.TryParse(CmdLine.After("--source-capture-windows"), out int length)) shLimit = length;
        if (shLimit < 16 || shLimit > 480 || (!ShTest && shLimit < 240)) throw new ArgumentException("Bounded 15-30 second technical clip required");
        ResetEpisode(int.Parse(CmdLine.After("--agent-seed") ?? "26001"));
        byte[]? requestBytes = null;
        if (ShFormal)
        {
            // Freeze the declaration before any recorded input. Old QA clips
            // have no such native binding and cannot be relabelled afterwards.
            requestBytes = File.ReadAllBytes(CmdLine.After("--source-capture-request")!);
            using var requestDoc = JsonDocument.Parse(requestBytes);
            var request = requestDoc.RootElement;
            string? split = request.GetProperty("split").GetString();
            shPurpose = request.GetProperty("purpose").GetString();
            shScenarioSha = Convert.ToHexString(SHA256.HashData(File.ReadAllBytes(CmdLine.After("--agent-config")!))).ToLowerInvariant();
            if (request.GetProperty("schema").GetString() != "valorant-source-plan-request-v2"
                || request.GetProperty("protocol").GetString() != "source-plan-v2"
                || request.GetProperty("label_version").GetString() != "source-plan-labels-v2"
                || request.GetProperty("engine_seed").GetInt32() != seed
                || request.GetProperty("capture_windows").GetInt32() != shLimit
                || request.GetProperty("scenario_file_sha256").GetString() != shScenarioSha
                || !(split == "train" && seed >= 0 && seed < 100000 && shPurpose == "supervised_demonstration"
                     || split == "validation" && seed >= 100000 && seed < 200000 && shPurpose == "independent_validation"))
                throw new ArgumentException("Invalid formal recording declaration/partition");
            shRequestSha = Convert.ToHexString(SHA256.HashData(requestBytes)).ToLowerInvariant();
        }
        else if (seed < 0 || seed >= 100000) throw new ArgumentException("Source technical clips are train only");
        if (CmdLine.After("--source-capture-prefix") is { } prefixPath)
        {
            using var doc = JsonDocument.Parse(File.ReadAllText(prefixPath)); shPrefix = doc.RootElement.Clone();
            var p = shPrefix.Value;
            shPrefixCount = p.GetProperty("windows").GetInt32();
            if (p.GetProperty("schema").GetString() != "valorant-source-prefix-v1" || p.GetProperty("split").GetString() != "train"
                || p.GetProperty("engine_seed").GetInt32() != seed || p.GetProperty("engine").GetString() != EngineIdentity
                || p.GetProperty("visual_revision").GetString() != VisualRevision
                || shPrefixCount < 1 || shPrefixCount >= shLimit || p.GetProperty("rows").GetArrayLength() != shPrefixCount)
                throw new ArgumentException("Invalid source prefix identity");
        }
        shWriter = new NativeWriter(humanDirectory!);
        if (requestBytes != null) File.WriteAllBytes(Path.Combine(humanDirectory!, "request.json"), requestBytes);
        if (shPrefix is { } saved) File.WriteAllText(Path.Combine(humanDirectory!, "prefix.json"), saved.GetRawText());
        string introduction = ShFormal
            ? "连续操作正式示范\n\n按 Enter 开始，准备结束后先停半秒再操作\nWASD 移动，鼠标瞄准，左键开枪，R 换弹\n完成指定路线后 Enter 确认保存；Esc 放弃\n训练/独立验证分区已锁定，步骤见外部中文窗口。"
            : "源策略技术试录（不是正式训练示范）\n\n按 Enter 开始，先松开所有按键\nWASD 移动，鼠标瞄准，左键开枪，R 换弹\n本关约20秒，结束后 Enter 确认保存\nEsc 放弃。具体步骤见外部中文选关窗口。";
        humanMenu = new Label { Text = introduction,
            HorizontalAlignment = HorizontalAlignment.Center, VerticalAlignment = VerticalAlignment.Center,
            MouseFilter = Control.MouseFilterEnum.Ignore };
        humanMenu.AddThemeFontOverride("font", new SystemFont { FontNames = new[] { "Microsoft YaHei", "Noto Sans CJK SC", "sans-serif" } });
        humanMenu.AddThemeFontSizeOverride("font_size", 20);
        var layer = new CanvasLayer(); AddChild(layer); layer.AddChild(humanMenu);
        humanMenu.SetAnchorsAndOffsetsPreset(Control.LayoutPreset.FullRect);
        Input.MouseMode = Input.MouseModeEnum.Visible;
        GetWindow().Title = ShFormal ? "连续操作正式示范 · 按 Enter 开始" : "源策略技术试录 · 按 Enter 开始";
        GetWindow().FocusExited += () => { if (!ShTest && shState is "active" or "arming") ShStop("window_lost_focus"); };
        if (ShTest) CallDeferred(nameof(ShArm));
    }

    void SourceHumanInput(InputEvent e)
    {
        if (e is InputEventKey { Pressed: true, Echo: false } command)
        {
            if (command.Keycode == Key.Escape) { ShStop("user_aborted"); ShFinish(false); return; }
            if (command.Keycode == Key.Enter && shState is "ready" or "handoff") { ShArm(); return; }
            if (command.Keycode == Key.Enter && shState == "review") { ShFinish(shComplete); return; }
        }
        if (shState != "active") return;
        if (!ShTest && Input.MouseMode != Input.MouseModeEnum.Captured) { ShStop("mouse_control_lost"); return; }
        if (e is InputEventMouseMotion m)
        {
            shMouse += m.ScreenRelative;
            shInputs.Add(new { kind = "mouse", dx = m.ScreenRelative.X, dy = m.ScreenRelative.Y, received_wall = Clock });
        }
        else if (e is InputEventKey { Echo: false } k)
        {
            var keys = new[] { Key.W, Key.A, Key.S, Key.D, Key.Space, Key.R };
            int i = Array.IndexOf(keys, k.PhysicalKeycode);
            if (i >= 0) { shKeys[i] = k.Pressed; shInputs.Add(new { kind = "key", key = i, pressed = k.Pressed, received_wall = Clock }); }
        }
        else if (e is InputEventMouseButton b && b.ButtonIndex == MouseButton.Left)
        {
            shKeys[6] = b.Pressed;
            shInputs.Add(new { kind = "key", key = 6, pressed = b.Pressed, received_wall = Clock });
        }
    }

    void ShClear()
    {
        shKeys = new bool[7]; shMouse = Vector2.Zero; shInputs.Clear();
        session.AgentSourceRelease();
    }
    void ShArm()
    {
        if (shState is not ("ready" or "handoff")) return;
        if (!shPrimed) { ShPrime(); return; }
        if (shState == "handoff") shGeneration++;
        shState = "arming"; ShClear(); shReadbacks = 0;
        shArmStart = shArmLast = shStableSince = Clock;
        if (!ShTest) Input.MouseMode = Input.MouseModeEnum.Captured;
        humanMenu!.Text = "正在准备画面和鼠标\n请松开所有按键，约1秒后开始\n准备期间的输入不会成为标签"; humanMenu.Show();
    }
    async void ShPrime()
    {
        // Warm first-use weapon effects/JIT before the recorded episode. Never
        // run this at handoff: resetting there would destroy the actual state.
        shState = "priming"; double began = Clock; ShClear();
        humanMenu!.Text = "正在预热枪火和画面\n随后会重新载入起点\n此阶段不录制，请等待"; humanMenu.Show();
        try
        {
            for (int i=0;i<45;i++)
            {
                if (shClosed || shState != "priming") return;
                if (Clock-began>15) throw new TimeoutException("Weapon preparation exceeded 15 seconds");
                var keys = new bool[7]; keys[6] = i<6; keys[5] = i==18;
                session.AgentSourceTick(config,new SourceActuator.Applied(i,0,keys,0,0));
                session.AgentRender();
                await ToSignal(RenderingServer.Singleton,RenderingServer.SignalName.FramePostDraw);
                using var image=GetViewport().GetTexture().GetImage();
                if (image==null || image.IsEmpty()) throw new IOException("Empty preparation viewport");
                _=image.GetData();
            }
            if (shClosed || shState != "priming") return;
            int shots=session.Mode.Shots;
            ResetEpisode(seed); ShClear();
            shPreparation = new { kind="unrecorded_weapon_warmup_then_seed_reset", wall_seconds=Clock-began,
                ticks=45, shots_before_reset=shots, reset_simulation_time=session.Now, reset_shots=session.Mode.Shots };
            shPrimed=true; shState="ready"; ShArm();
        }
        catch (Exception e) { GD.PrintErr(e.Message); ShStop("preparation_failed"); }
    }
    async void ShWarm()
    {
        shWarmReading = true;
        try
        {
            await ToSignal(RenderingServer.Singleton, RenderingServer.SignalName.FramePostDraw);
            if (shState != "arming") return;
            using var image = GetViewport().GetTexture().GetImage();
            if (image == null || image.IsEmpty()) throw new IOException("Empty warmup viewport");
            _ = image.GetData(); shReadbacks++;
        }
        catch (Exception e) { GD.PrintErr(e.Message); ShStop("capture_failed"); }
        finally { shWarmReading = false; }
    }
    async void ShCapture()
    {
        shCapturing = true; shSampleWall = Clock; shBefore = Info();
        // Menus are never part of policy RGB. Physics remains stopped until readback.
        humanMenu!.Hide(); session.AgentRender();
        try
        {
            await ToSignal(RenderingServer.Singleton, RenderingServer.SignalName.FramePostDraw);
            if (shState is not ("active" or "replay")) return;
            shDrawWall = Clock;
            using var image = GetViewport().GetTexture().GetImage();
            if (image == null || image.IsEmpty() || image.GetWidth() != config.Width || image.GetHeight() != config.Height)
                throw new IOException("Source capture viewport mismatch");
            image.Convert(Image.Format.Rgb8); shPixels = image.GetData(); shCaptureWall = Clock;
            if (shPrefixCount > 0 && shIndex == shPrefixCount && shState == "replay")
            {
                ShClear(); shState = "verify"; accumulator = 0;
                using (var file = File.Create(Path.Combine(humanDirectory!, "handoff.rgb.gz")))
                using (var gz = new GZipStream(file, CompressionLevel.Fastest)) gz.Write(shPixels);
                File.WriteAllText(Path.Combine(humanDirectory!, "handoff.json"), JsonSerializer.Serialize(new {
                    episode = shEpisode, index = shIndex, tick = ticks, state = shBefore, capture_wall = shCaptureWall,
                    released_keys = shKeys, pending_mouse = new[] { shMouse.X, shMouse.Y } }));
                Input.MouseMode = Input.MouseModeEnum.Visible;
                humanMenu.Text = "已到接管位置，正在核对状态和最近画面\n请等待，不要移动鼠标"; humanMenu.Show();
            }
        }
        catch (Exception e) { GD.PrintErr(e.Message); ShStop("capture_failed"); }
        finally { shCapturing = false; }
    }

    void SourceHumanProcess()
    {
        double now = Clock;
        if (shState == "arming")
        {
            if (now-shArmLast > .1) shStableSince = now;
            shArmLast = now;
            if (now-shArmStart > 15) { ShStop("startup_not_ready"); return; }
            if (!shWarmReading && shReadbacks < 3) ShWarm();
            if (now-shArmStart < 1 || now-shStableSince < .3 || shWarmReading || shReadbacks < 3 || (!ShTest && !TakeoverControlsReleased())) return;
            Input.FlushBufferedEvents(); ShClear(); humanMenu!.Hide();
            shState = shPrefixCount > 0 && shIndex == 0 ? "replay" : "active";
            startedWall = lastTickWall = now; accumulator = 0; ShCapture(); return;
        }
        if (shState == "verify")
        {
            if (now-shLastPoll < .1) return; shLastPoll = now;
            string path = Path.Combine(humanDirectory!, "handoff-verification.json");
            if (!File.Exists(path)) return;
            using var doc = JsonDocument.Parse(File.ReadAllText(path));
            if (!doc.RootElement.GetProperty("usable").GetBoolean()) { ShStop("prefix_not_reproduced"); return; }
            shState = "handoff"; shTransitions.Add(new { phase = "handoff", tick = ticks, wall = now, released = true });
            humanMenu!.Text = "重放核对通过，现在由你接管\n先松开按键，按 Enter 开始纠正\n此前操作只作上下文，不是专家标签"; humanMenu.Show();
            if (ShTest) ShArm();
            return;
        }
        if (shState is not ("active" or "replay")) return;
        double elapsed = now-lastTickWall; lastTickWall = now; accumulator += elapsed;
        if (accumulator > .15)
        {
            shTransitions.Add(new {phase="lag",tick=ticks,wall=now,backlog=accumulator,frame_gap=elapsed});
            ShStop("sustained_render_lag"); return;
        }
        if (shCapturing || shPixels == null) return;
        while (accumulator >= 1.0/60 && shState is "active" or "replay")
        {
            double yaw, pitch; Vector2 mouse = shMouse; bool[] keys; object[] events;
            if (shState == "replay")
            {
                var fact = shPrefix!.Value.GetProperty("rows")[shIndex].GetProperty("ticks")[ticks-SourceActuator.Boundary(shIndex)];
                if (fact.GetProperty("tick").GetInt32() != ticks) throw new InvalidOperationException("Prefix tick mismatch");
                keys = fact.GetProperty("keys").EnumerateArray().Select(v=>v.GetBoolean()).ToArray();
                yaw = fact.GetProperty("requested_yaw").GetDouble(); pitch = fact.GetProperty("requested_pitch").GetDouble();
                events = Array.Empty<object>(); mouse = Vector2.Zero;
            }
            else
            {
                if (ShTest) ShTestInput();
                mouse = shMouse; keys = shKeys.ToArray(); events = shInputs.ToArray();
                yaw = mouse.X*ShSensitivity; pitch = -mouse.Y*ShSensitivity;
            }
            double consumed = Clock, beforeYaw = session.View.Yaw, beforePitch = session.View.Pitch;
            double beforeRecoilYaw = session.View.RecoilYaw, beforeRecoilPitch = session.View.RecoilPitch;
            session.AgentSourceTick(config, new SourceActuator.Applied(ticks, shIndex, keys, yaw, pitch));
            shTicks.Add(new { tick = ticks, keys, requested_yaw = yaw, requested_pitch = pitch,
                mouse_pixels = new[] { mouse.X, mouse.Y }, input_events = events, consume_wall = consumed,
                applied_yaw = ((session.View.Yaw-beforeYaw+540)%360)-180, applied_pitch = session.View.Pitch-beforePitch,
                recoil_yaw_delta = session.View.RecoilYaw-beforeRecoilYaw, recoil_pitch_delta = session.View.RecoilPitch-beforeRecoilPitch });
            shMouse = Vector2.Zero; shInputs.Clear(); ticks++; accumulator -= 1.0/60;
            if (ticks == SourceActuator.Boundary(shIndex+1))
            {
                ScoreStep();
                var row = new { index = shIndex, episode = shEpisode, control_generation = shGeneration,
                    start_tick = SourceActuator.Boundary(shIndex), end_tick = ticks,
                    role = shState == "replay" ? "replay_context" : shPrefixCount > 0 ? "human_correction" : "human",
                    before = shBefore, after = Info(), ticks = shTicks.ToArray(),
                    timing = new { sample_wall = shSampleWall, draw_wall = shDrawWall, capture_wall = shCaptureWall } };
                if (!shWriter!.Append(shPixels, row)) { ShStop("writer_queue_full"); return; }
                shTicks.Clear(); shIndex++; shPixels = null;
                GetWindow().Title = $"{(ShFormal ? "连续操作正式示范" : "源策略技术试录")} · {shIndex/16.0:F1}/{shLimit/16.0:F1}秒 · Esc放弃";
                if (shIndex >= shLimit || resetRequired)
                {
                    if (session.Player.Dead || session.FallRescues > 0) { ShStop("unrecoverable"); return; }
                    shComplete = true; shState = "review"; ShClear(); Input.MouseMode = Input.MouseModeEnum.Visible;
                    humanMenu!.Text = ShFormal
                        ? (success ? "任务完成\n按 Enter 确认保存，Esc 放弃\n保存后仍会校验输入、分区和操作顺序" : "达到录制时限，但任务尚未完成\n按 Enter 仅保留检查证据，Esc 放弃\n此片不会作为有效学习示范")
                        : "技术片录制结束（不是任务通关判定）\n按 Enter 确认保存，Esc 放弃\n仅供协议验收，不自动用于训练"; humanMenu.Show();
                    if (ShTest) ShFinish(false);
                    return;
                }
                ShCapture(); return;
            }
        }
    }

    void ShTestInput()
    {
        // Exercise the exact native event handler; these clips are script_test forever.
        int t = ticks-(shPrefixCount > 0 ? SourceActuator.Boundary(shPrefixCount) : 0);
        string recipe = CmdLine.After("--source-test-recipe") ?? "micro_yaw";
        void KeyEvent(Key key, bool pressed) => SourceHumanInput(new InputEventKey { PhysicalKeycode = key, Pressed = pressed });
        void Motion(float x, float y) => SourceHumanInput(new InputEventMouseMotion { ScreenRelative = new Vector2(x,y), Relative = new Vector2(x,y) });
        if (recipe == "micro_yaw" && t%15 == 0) Motion(t%60 < 30 ? 4 : -4,0);
        if (recipe == "micro_pitch" && t%15 == 0) Motion(0,t%60 < 30 ? 4 : -4);
        if (recipe is "keys" or "walk" or "handoff")
        {
            if (t == 15) KeyEvent(Key.W,true);
            if (t == 45) KeyEvent(Key.W,false);
            if (t == 75) KeyEvent(Key.A,true);
            if (t == 90) KeyEvent(Key.A,false);
        }
        if (recipe is "walk" or "handoff" && t%12 == 0) Motion(t%60 < 30 ? 4 : -4,0);
        if (recipe == "keys")
        {
            if (t is 120 or 135) KeyEvent(Key.D,t==120);
            if (t is 160 or 164) KeyEvent(Key.Space,t==160);
        }
        if (recipe == "shoot")
        {
            if (t is 15 or 18 or 30 or 33 or 60 or 90) SourceHumanInput(new InputEventMouseButton { ButtonIndex = MouseButton.Left, Pressed = t is 15 or 30 or 60 });
            if (t == 110)
            {
                SourceHumanInput(new InputEventMouseButton {ButtonIndex=MouseButton.Left,Pressed=true});
                SourceHumanInput(new InputEventMouseButton {ButtonIndex=MouseButton.Left,Pressed=false});
            }
            if (t is 120 or 126) KeyEvent(Key.R,t==120);
        }
    }
    void ShStop(string issue)
    {
        if (shClosed) return;
        shWriter?.Issues.Add(issue); shComplete = false; shState = "review"; ShClear(); Input.MouseMode = Input.MouseModeEnum.Visible;
        if (humanMenu != null) { humanMenu.Text = "录制已停止，此片不可用于训练\n请按 Esc 返回，保留日志供检查\n" + issue; humanMenu.Show(); }
        if (ShTest) ShFinish(false);
    }
    void ShFinish(bool accepted)
    {
        if (shClosed || shWriter == null) return;
        shClosed = true; ShClear();
        shWriter.Finish(new { schema = "valorant-source-native-v1", engine = EngineIdentity, visual_revision = VisualRevision,
            source = ShTest ? "script_test" : "human", engine_seed = seed, episode = shEpisode,
            recording_purpose = ShFormal ? shPurpose : "technical_qa", request_sha256 = shRequestSha,
            scenario_file_sha256 = shScenarioSha,
            horizontal_fov = session.View.HFov,
            steps = shWriter.Count, prefix_windows = shPrefixCount, sensitivity_degrees_per_pixel = ShSensitivity,
            physics_hz = 60, decision_hz_average = 16, width = config.Width, height = config.Height,
            complete = shComplete, accepted = accepted && shComplete && shWriter.Issues.Count == 0 && !ShTest,
            final = Info(), preparation = shPreparation, transitions = shTransitions.ToArray(), quality_issues = shWriter.Issues.ToArray() });
        GetTree().Quit();
    }
    void SourceHumanClose()
    {
        if (!shClosed && shWriter != null) { shWriter.Issues.Add("window_closed"); ShFinish(false); }
    }
}
