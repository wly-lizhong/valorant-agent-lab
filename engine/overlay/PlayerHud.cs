using Godot;
using CaValAim.Game;
using CaValAim.UI;
using CaValAim.Maps;

namespace CaValAim.AgentLab;

/// <summary>
/// Strictly player-visible HUD. Never displays enemy positions, enemy counts, distances, or hidden rewards.
/// In tactical_round mode, displays authentic Valorant player-own cues: round timer / armed Spike banner,
/// legal plant-zone / defuse-range prompt, and active planting/defusing progress bar.
/// </summary>
public partial class PlayerHud : Control
{
    readonly GameSession session;
    readonly AgentConfig config;
    MinimapCanvas? minimap;
    public static readonly Rect2I NavigationRoi = new(12, 12, 224, 224);

    public PlayerHud(GameSession s, AgentConfig c)
    {
        session = s;
        config = c;
        MouseFilter = MouseFilterEnum.Ignore;
    }

    public override void _Ready()
    {
        if (!config.NavigationMinimap) return;
        if (MapArt.Get(config.Map) == null) throw new InvalidOperationException("Normal minimap art missing");
        minimap = new MinimapCanvas(session, config.Map)
        {
            Position = new Vector2(NavigationRoi.Position.X, NavigationRoi.Position.Y),
            Size = new Vector2(NavigationRoi.Size.X, NavigationRoi.Size.Y),
            ClipContents = true,
            MouseFilter = MouseFilterEnum.Ignore,
        };
        AddChild(minimap);
    }

    public void Refresh()
    {
        QueueRedraw();
        minimap?.QueueRedraw();
    }

    public partial class MinimapCanvas : Control
    {
        readonly GameSession session;
        readonly MapSpot map;
        public MinimapCanvas(GameSession s, string key)
        {
            session = s;
            map = MapSpots.All.First(x => x.Key == key);
        }
        // Strictly spotted: null so hidden/live enemies NEVER appear on the minimap.
        public override void _Draw() => MapArt.Minimap(this, new Rect2(Vector2.Zero, Size), map, 1,
            session.View.Eye, -session.View.ViewYaw, 1, spotted: null, rotate: false, viewMetres: 52);
    }

    public override void _Draw()
    {
        var size = GetViewportRect().Size;
        float scale = size.X / 640f;
        int fontSize = Math.Max(18, (int)(20 * scale));
        var font = ThemeDB.FallbackFont;

        // Subtle red screen-edge damage vignette when hit by enemy fire (player's own health feedback)
        if (session.Mode is TacticalGameplayMode tacHit && tacHit.RecentDamageFlash > 0.01f)
        {
            float a = 0.32f * tacHit.RecentDamageFlash;
            float bw = 10f * scale;
            var hitCol = new Color(0.95f, 0.12f, 0.12f, a);
            DrawRect(new Rect2(0, 0, size.X, bw), hitCol);
            DrawRect(new Rect2(0, size.Y - bw, size.X, bw), hitCol);
            DrawRect(new Rect2(0, 0, bw, size.Y), hitCol);
            DrawRect(new Rect2(size.X - bw, 0, bw, size.Y), hitCol);
        }

        // Bottom HUD bar (HP, Shield, Ammo, Reloading)
        DrawRect(new Rect2(0, size.Y - 40 * scale, size.X, 40 * scale), new Color(0, 0, 0, 0.65f));
        int hpInt = Math.Max(0, (int)session.Player.Hp);
        int shInt = Math.Max(0, (int)session.Player.Shield);
        var hpColor = hpInt <= 35 ? new Color(1f, 0.35f, 0.35f) : Colors.White;
        DrawString(font, new Vector2(12 * scale, size.Y - 12 * scale),
            $"HP {hpInt}   SHIELD {shInt}", fontSize: fontSize, modulate: hpColor);

        string ammo = session.Gun == null ? "" : $"{session.Gun.Ammo} / {session.Gun.Reserve}";
        if (session.Gun?.Reloading == true) ammo = "RELOADING  " + ammo;
        DrawString(font, new Vector2(size.X - 240 * scale, size.Y - 12 * scale),
            ammo, fontSize: fontSize, modulate: Colors.White);

        // Stage N4/N5 Tactical Round visible HUD (disjoint from 12..236 minimap ROI!)
        if (session.Mode is TacticalGameplayMode tac && tac.IsRoundMode)
        {
            float topW = 128f * scale, topH = 30f * scale;
            float topX = 0.5f * (size.X - topW), topY = 8f * scale;
            if (!tac.SpikePlanted)
            {
                DrawRect(new Rect2(topX, topY, topW, topH), new Color(0.05f, 0.08f, 0.12f, 0.80f));
                int sec = Math.Max(0, (int)Math.Ceiling(tac.RoundTimeLeft));
                string clk = $"{sec / 60}:{sec % 60:D2}";
                var clkCol = sec <= 10 ? new Color(1f, 0.45f, 0.25f) : Colors.White;
                DrawString(font, new Vector2(topX + 34f * scale, topY + 22f * scale), clk, fontSize: fontSize, modulate: clkCol);
            }
            else if (!tac.SpikeDefused)
            {
                // Pulsing red armed Spike banner at top-center (exact seconds hidden, matching Valorant!)
                float pulse = 0.65f + 0.35f * Mathf.Sin((float)session.Now * (tac.PostPlantTimeLeft < 10f ? 18f : 8f));
                DrawRect(new Rect2(topX, topY, topW, topH), new Color(0.75f * pulse, 0.08f, 0.08f, 0.90f));
                DrawString(font, new Vector2(topX + 18f * scale, topY + 22f * scale), "SPIKE", fontSize: fontSize, modulate: Colors.White);
            }
            else
            {
                DrawRect(new Rect2(topX, topY, topW, topH), new Color(0.08f, 0.65f, 0.78f, 0.90f));
                DrawString(font, new Vector2(topX + 10f * scale, topY + 22f * scale), "DEFUSED", fontSize: fontSize, modulate: Colors.White);
            }

            // Carrier / Site / Defuse status & active hold progress bar (center-lower screen, crisp in 280x150 RGB!)
            float barW = 190f * scale, barH = 16f * scale;
            float barX = 0.5f * (size.X - barW), barY = size.Y - 76f * scale;

            if (tac.IsPlanting)
            {
                float p01 = Mathf.Clamp(tac.PlantProgress / TacticalGameplayMode.PlantDuration, 0f, 1f);
                DrawRect(new Rect2(barX - 3f, barY - 3f, barW + 6f, barH + 6f), new Color(0f, 0f, 0f, 0.88f));
                DrawRect(new Rect2(barX, barY, barW * p01, barH), new Color(1.0f, 0.62f, 0.10f, 0.98f));
            }
            else if (tac.IsDefusing)
            {
                float p01 = Mathf.Clamp(tac.DefuseProgress / TacticalGameplayMode.DefuseDuration, 0f, 1f);
                DrawRect(new Rect2(barX - 3f, barY - 3f, barW + 6f, barH + 6f), new Color(0f, 0f, 0f, 0.88f));
                DrawRect(new Rect2(barX, barY, barW * p01, barH), new Color(0.18f, 0.88f, 1.0f, 0.98f));
                // White 50% half-defuse checkpoint divider
                DrawRect(new Rect2(barX + 0.5f * barW - 1.5f, barY - 2f, 3f, barH + 4f), Colors.White);
            }
            else if (tac.InPlantZone)
            {
                // Crisp amber prompt frame indicating player is standing inside legal plant zone with Spike
                DrawRect(new Rect2(barX, barY + 4f, barW, 8f * scale), new Color(0.95f, 0.72f, 0.15f, 0.85f));
            }
            else if (tac.InDefuseRange)
            {
                // Crisp cyan prompt frame indicating player is within 1.8m defuse reach of visible planted Spike
                DrawRect(new Rect2(barX, barY + 4f, barW, 8f * scale), new Color(0.15f, 0.82f, 0.95f, 0.85f));
                if (tac.DefuseCheckpoint >= TacticalGameplayMode.HalfDefuseTime)
                    DrawRect(new Rect2(barX, barY + 4f, 0.5f * barW, 8f * scale), Colors.White);
            }

            if (tac.HasSpike)
            {
                // Bottom-center Spike carrier badge
                DrawRect(new Rect2(0.5f * size.X - 24f * scale, size.Y - 34f * scale, 48f * scale, 22f * scale),
                    tac.InPlantZone ? new Color(0.95f, 0.65f, 0.10f, 0.95f) : new Color(0.45f, 0.35f, 0.12f, 0.85f));
            }
        }
    }
}
