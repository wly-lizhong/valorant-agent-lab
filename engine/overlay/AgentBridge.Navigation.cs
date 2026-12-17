using Godot;

namespace CaValAim.AgentLab;

public partial class AgentBridge
{
    readonly List<object> navigationExecutedTicks = new();

    void NavigationExecutedTick(int tick, double began, double ended)
    {
        if (config.NavigationMinimap && !rtMode && !realtime)
            navigationExecutedTicks.Add(new {
                tick,
                begin_wall = began,
                end_wall = ended,
                action = session.AgentLastTickAction,
                dyaw = session.LastTickAppliedDyaw,
                dpitch = session.LastTickAppliedDpitch,
                yaw = session.View.Yaw,
                pitch = session.View.Pitch,
                eye_y = session.View.Eye.Y,
                crouching = session.Mover.Crouching,
                speed = session.Mover.Speed
            });
    }

    object? NavigationExecution() => config.NavigationMinimap && !rtMode && !realtime
        ? new { schema = "navigation-lockstep-execution-v1", episode_id = navigationEpisode,
            from_tick = ticks - navigationExecutedTicks.Count, to_tick = ticks,
            physics_hz = config.PhysicsHz, ticks = navigationExecutedTicks.ToArray() } : null;

    void NavigationScenarioReset(System.Text.Json.JsonElement data)
    {
        if (data.TryGetProperty("tactical_spec", out var tspec) && session.Mode is TacticalGameplayMode tac)
        {
            tac.ConfigureEpisode(tspec);
        }
        if (data.TryGetProperty("match_spec", out var mspec) && session.Mode is FullMatchGameplayMode fm)
        {
            fm.ConfigureMatch(mspec);
        }
        if (!data.TryGetProperty("nav_spawn", out var spawn)) return;
        if (!config.NavigationMinimap) throw new ArgumentException("Navigation reset not enabled");
        var p = spawn.EnumerateArray().Select(x => x.GetSingle()).ToArray();
        float yaw = data.GetProperty("nav_yaw").GetSingle();
        if (p.Length != 3 || !p.All(float.IsFinite) || !float.IsFinite(yaw)
            || p.Any(x => Math.Abs(x) > 200)) throw new ArgumentException("Invalid scenario spawn");
        config.Start = p; config.StartYaw = yaw; config.YawJitter = config.StartJitter = 0;
    }

    void ValidateNavigationAction(int[] action)
    {
        if (config.Mode == "navigation" && config.NavigationMinimap && (action.Length != 8 || action[4] != config.Noop[4]
            || action[5] != 0 || action[6] != 0 || action[7] != 0))
            throw new ArgumentException("Navigation forbids pitch, jump, fire and reload");
        if (config.Mode == "tactical_combat" && action.Length != 8)
            throw new ArgumentException("tactical_combat requires 8D action");
        if (config.Mode == "tactical_round" && action.Length != 9)
            throw new ArgumentException("tactical_round requires 9D action including interact");
        if (config.Mode == "tactical_match" && action.Length != 10)
            throw new ArgumentException("tactical_match requires 10D action including interact and buy_slot");
        if (config.Mode == "tactical_utility_match" && action.Length != 11)
            throw new ArgumentException("tactical_utility_match requires 11D action including interact, buy_slot and utility_slot");
    }

    object? NavigationPixels(Image viewport, string episode, int observation, double captured)
    {
        if (!config.NavigationMinimap) return null;
        if (viewport.GetWidth() != 960 || viewport.GetHeight() != 540)
            throw new InvalidOperationException("Navigation HUD viewport mismatch");
        using var roi = viewport.GetRegion(PlayerHud.NavigationRoi);
        return new { version = "nav-observation-v1", hud = "lotus-northup-centred-52m-224-v2",
            episode_id = episode, frame_id = observation, capture_time = captured,
            roi = new[] {12,12,224,224}, width = 224, height = 224,
            rgb = Convert.ToBase64String(roi.GetData()) };
    }
}
