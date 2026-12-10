using Godot;
using CaValAim.Game;
using CaValAim.UI;
using CaValAim.Maps;

namespace CaValAim.AgentLab;

/// <summary>Only information a player can see. No target, distance, bot count or reward.</summary>
public partial class PlayerHud : Control
{
    readonly GameSession session;
    readonly AgentConfig config;
    MinimapCanvas? minimap;
    public static readonly Rect2I NavigationRoi = new(12, 12, 224, 224);
    public PlayerHud(GameSession s, AgentConfig c) { session = s; config = c; MouseFilter = MouseFilterEnum.Ignore; }
    public override void _Ready()
    {
        if (!config.NavigationMinimap) return;
        if (MapArt.Get(config.Map) == null) throw new InvalidOperationException("Normal minimap art missing");
        minimap = new MinimapCanvas(session, config.Map) {
            Position = new Vector2(NavigationRoi.Position.X, NavigationRoi.Position.Y),
            Size = new Vector2(NavigationRoi.Size.X, NavigationRoi.Size.Y),
            ClipContents = true, MouseFilter = MouseFilterEnum.Ignore };
        AddChild(minimap);
    }
    public void Refresh() { QueueRedraw(); minimap?.QueueRedraw(); }
    public partial class MinimapCanvas : Control
    {
        readonly GameSession session;
        readonly MapSpot map;
        public MinimapCanvas(GameSession s, string key) { session = s; map = MapSpots.All.First(x => x.Key == key); }
        // PlayerView.Dir uses +sin(yaw) for east; upstream MapArt's north-up
        // arrow uses -sin. Convert its drawing convention, not the game controls.
        public override void _Draw() => MapArt.Minimap(this, new Rect2(Vector2.Zero, Size), map, 1,
            session.View.Eye, -session.View.ViewYaw, 1, spotted: null, rotate: false, viewMetres: 52);
    }
    public override void _Draw()
    {
        var size = GetViewportRect().Size;
        float scale = size.X / 640f;
        int fontSize = Math.Max(18, (int)(20 * scale));
        DrawRect(new Rect2(0, size.Y - 40 * scale, size.X, 40 * scale), new Color(0, 0, 0, 0.65f));
        DrawString(ThemeDB.FallbackFont, new Vector2(12 * scale, size.Y - 12 * scale),
            $"HP {Math.Max(0, (int)session.Player.Hp)}   SHIELD {Math.Max(0, (int)session.Player.Shield)}",
            fontSize: fontSize, modulate: Colors.White);
        string ammo = session.Gun == null ? "" : $"{session.Gun.Ammo} / {session.Gun.Reserve}";
        if (session.Gun?.Reloading == true) ammo = "RELOADING  " + ammo;
        DrawString(ThemeDB.FallbackFont, new Vector2(size.X - 240 * scale, size.Y - 12 * scale),
            ammo, fontSize: fontSize, modulate: Colors.White);
    }
}
