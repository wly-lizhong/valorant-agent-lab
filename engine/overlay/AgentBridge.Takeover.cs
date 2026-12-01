using Godot;
using CaValAim.Core;
using System.Text.Json;

namespace CaValAim.AgentLab;

// Replays actual discrete actions locally, then pauses without ticking the world.
// Python checks state/history before allowing a human to acquire control; no policy runs here.
public partial class AgentBridge
{
    int[][]? takeoverActions;
    int takeoverStep, takeoverHistoryStep = -1;
    bool takeoverVerified, takeoverResumed, takeoverCaptureTransition;
    double takeoverCheckStarted, takeoverPauseStarted;
    object? takeoverBoundaryState, takeoverResumeState;
    JsonElement? takeoverVerdict;
    readonly Queue<byte[]> takeoverHistory = new();
    bool IsTakeover => takeoverActions != null;
    bool HumanAdvancing => humanState is "active" or "replaying";

    void TakeoverSetup()
    {
        string? prefixPath = CmdLine.After("--agent-takeover-prefix");
        if (prefixPath == null) return;
        using var doc = JsonDocument.Parse(File.ReadAllText(prefixPath));
        var p = doc.RootElement;
        if (p.GetProperty("schema").GetString() != "valorant-action-prefix-v1"
            || p.GetProperty("clock").GetString() != "lockstep"
            || p.GetProperty("physics_hz").GetInt32() != config.PhysicsHz
            || p.GetProperty("action_repeat").GetInt32() != config.ActionRepeat)
            throw new ArgumentException("Takeover prefix timing/version mismatch");
        var actions = new List<int[]>();
        foreach (var row in p.GetProperty("actions").EnumerateArray())
        {
            int[] a = row.GetProperty("action").EnumerateArray().Select(x => x.GetInt32()).ToArray();
            if (row.GetProperty("step").GetInt32() != actions.Count
                || row.GetProperty("repeat").GetInt32() != config.ActionRepeat
                || a.Length != config.ActionSizes.Length
                || a.Where((x, i) => x < 0 || x >= config.ActionSizes[i]).Any())
                throw new ArgumentException("Invalid takeover action prefix");
            actions.Add(a);
        }
        if (actions.Count < 3 || actions.Count >= config.MaxSteps)
            throw new ArgumentException("Takeover point must have real history and remaining time");
        takeoverActions = actions.ToArray(); takeoverStep = actions.Count;
    }

    void TakeoverReleaseInput()
    {
        session.AgentSetAction(config, config.Noop);
        humanMouse = Vector2.Zero; humanReload = false; humanJumpReady = false;
        humanPixels = null;
        // Do not synthesize key-up into global input or advance physics. Real held keys
        // must be released before Enter can hand control to the player.
        Input.MouseMode = Input.MouseModeEnum.Visible;
        accumulator = 0; lastTickWall = Clock;
    }

    bool TakeoverObserve(byte[] pixels, object state)
    {
        if (!IsTakeover) return true;
        if (takeoverHistoryStep != steps)
        {
            takeoverHistory.Enqueue(pixels.ToArray());
            while (takeoverHistory.Count > 4) takeoverHistory.Dequeue();
            takeoverHistoryStep = steps;
        }
        if (humanState != "replaying" || steps != takeoverStep) return true;
        if (resetRequired || takeoverHistory.Count != 4)
        { HumanStop("takeover_unrecoverable"); return false; }
        takeoverBoundaryState = state;
        TakeoverReleaseInput();
        humanState = "checking"; takeoverPauseStarted = takeoverCheckStarted = Clock;
        // The menu is shown only after policy RGB was captured. It is hidden again
        // before the first human pre-action observation. It never enters the dataset.
        humanMenu!.Text = "自动重放已到接管点\n正在核对位置、敌人状态和最近四帧画面…\n请先松开所有游戏按键和鼠标按钮";
        humanMenu.Show(); HumanGuideRefresh(true);
        var names = new List<string>(); int index = 0;
        foreach (var frame in takeoverHistory)
        {
            string name = $"takeover-history-{index++}.png";
            using var image = Image.CreateFromData(config.Width, config.Height, false, Image.Format.Rgb8, frame);
            if (image.SavePng(Path.Combine(humanDirectory!, name)) != Error.Ok)
                throw new IOException("Cannot save takeover history");
            names.Add(name);
        }
        TakeoverWrite("takeover-observed.json", new {
            schema = "valorant-native-takeover-observed-v1", takeover_step = takeoverStep,
            state, history = names, wall_seconds = takeoverPauseStarted,
            simulation_paused = true, pending_action_released = true
        });
        return false;
    }

    void TakeoverWrite(string name, object value)
    {
        string path = Path.Combine(humanDirectory!, name);
        File.WriteAllText(path + ".tmp", JsonSerializer.Serialize(value));
        File.Move(path + ".tmp", path, true);
    }

    void TakeoverPoll()
    {
        if (humanState != "checking") return;
        if (Clock - takeoverCheckStarted > 30)
        { HumanStop("takeover_validation_timeout"); return; }
        string path = Path.Combine(humanDirectory!, "takeover-verdict.json");
        if (!File.Exists(path)) return;
        try
        {
            using var doc = JsonDocument.Parse(File.ReadAllText(path));
            var verdict = doc.RootElement;
            takeoverVerdict = verdict.Clone();
            if (verdict.GetProperty("schema").GetString() != "valorant-takeover-verification-v1"
                || !verdict.GetProperty("usable").GetBoolean()
                || verdict.GetProperty("takeover_step").GetInt32() != takeoverStep)
            { HumanStop("takeover_not_reproduced"); return; }
            takeoverVerified = true; humanState = "handoff";
            humanMenu!.Text = "接管位置已核对\n松开 WASD、Shift、Ctrl、Space、R 和鼠标按钮\n准备好后，在游戏窗口按 Enter 接管\n从当前状态纠正，再继续完成原任务\nEsc 放弃";
            humanMenu.Show(); HumanGuideRefresh(true);
            GetWindow().Title = "纠错接管 · 松开按键后 Enter 接管";
            if (HumanTest) CallDeferred(nameof(TakeoverBeginHuman));
        }
        // Windows antivirus/indexers can briefly hold a just-renamed receipt.
        // Retry only IO availability while the world remains paused, bounded above.
        catch (IOException) { return; }
        catch (Exception e) { GD.PrintErr("[takeover] " + e.Message); HumanStop("takeover_invalid_verdict"); }
    }

    bool TakeoverControlsReleased() => !new[] { Key.W, Key.A, Key.S, Key.D, Key.Shift, Key.Ctrl, Key.Space, Key.R }
        .Any(Input.IsPhysicalKeyPressed) && Input.GetMouseButtonMask() == (MouseButtonMask)0;

    void TakeoverBeginHuman()
    {
        if (humanState != "handoff" || !takeoverVerified) return;
        if (!HumanTest && !TakeoverControlsReleased())
        { humanMenu!.Text = "请先松开所有游戏按键和鼠标按钮\n再按 Enter 接管；当前世界仍暂停，没有多走一步。"; return; }
        TakeoverReleaseInput();
        takeoverResumed = true; takeoverResumeState = Info();
        TakeoverWrite("takeover-handoff.json", new {
            schema = "valorant-native-handoff-v1", takeover_step = takeoverStep,
            before = takeoverBoundaryState, after = takeoverResumeState,
            simulation_steps = 0, paused_seconds = Clock - takeoverPauseStarted,
            input_released = true, physical_controls_released = HumanTest || TakeoverControlsReleased(),
            source = HumanTest ? "script_test" : "human"
        });
        humanState = "active"; humanMenu!.Hide();
        takeoverCaptureTransition = true;
        if (!HumanTest) Input.MouseMode = Input.MouseModeEnum.Captured;
        humanMouse = Vector2.Zero; humanReload = false; humanJumpReady = false;
        lastTickWall = Clock; accumulator = 0;
        // No ResetEpisode, no synthetic repeated history, no Tick during the handoff.
        HumanCapture(); HumanGuideRefresh(true);
    }

    object? TakeoverManifest() => IsTakeover ? new {
        schema = "valorant-native-takeover-v1", takeover_step = takeoverStep,
        verified = takeoverVerified, resumed = takeoverResumed,
        prefix_steps = Math.Min(steps, takeoverStep), expert_steps = Math.Max(0, steps - takeoverStep),
        handoff_simulation_steps = 0
    } : null;
}
