using Godot;
using CaValAim.Core;
using CaValAim.Game;
using CaValAim.Game.Bots;
using CaValAim.Game.Fx;
using CaValAim.Maps;
using CaValAim.Modes;
using CaValAim.World;

namespace CaValAim.AgentLab;

public sealed partial class FullMatchGameplayMode
{
    public sealed record SiteDefenseSpot(Vector3 Pos, float Yaw, bool Crouch = false);

    public sealed class MapTacticalLayout
    {
        public required string MapKey { get; init; }
        public required string[] Sites { get; init; }
        public required Dictionary<string, Rect2> SiteRects { get; init; }
        public required Vector3[] AtkSpawns { get; init; }
        public required Vector3[] DefSpawns { get; init; }
        public required float AtkSpawnYaw { get; init; }
        public required float DefSpawnYaw { get; init; }
        public required Dictionary<string, Vector3[]> AtkSiteLobbySpawns { get; init; }
        public required Dictionary<string, Vector3> AtkBarrierStage { get; init; }
        public required Dictionary<string, float> AtkStageYaw { get; init; }
        public required Dictionary<string, Vector3[]> DefSiteSpawns { get; init; }
        public required Dictionary<string, Vector3[]> DefAllyAnchors { get; init; }
        public required Dictionary<string, float> DefAllyHoldYaw { get; init; }
        public required Dictionary<string, SiteDefenseSpot[]> EnemyDefSpots { get; init; }
        public required Dictionary<string, Vector3[]> PlantSpots { get; init; }
        public required Dictionary<string, Vector3> AllyFlankSpots { get; init; }
        public required Dictionary<string, Vector3> AllyPostPlantCover { get; init; }
        public required Dictionary<string, (Vector3 Pos, float Yaw)[]> EnemyPostPlantHolds { get; init; }
        public required (Vector3 Pos, Vector3 Size)[] AtkBarrierMeshes { get; init; }
        public required (Vector3 Pos, Vector3 Size)[] DefBarrierMeshes { get; init; }
        public required Vector3 DefaultDroppedSpikePos { get; init; }
        public required Vector3[] HalftimeAtkObjectives { get; init; }
        public required Vector3[] HalftimeDefObjectives { get; init; }
    }

    static readonly Dictionary<string, MapTacticalLayout> MultiMapLayouts = BuildMultiMapLayouts();

    static Dictionary<string, MapTacticalLayout> BuildMultiMapLayouts()
    {
        var dict = new Dictionary<string, MapTacticalLayout>(StringComparer.OrdinalIgnoreCase);

        // 1. ASCENT (2-Site A/B + Mid: +4.25m A Heaven vs +1.20m A Site/Hell vs +0.20m A Main, -2.85m B Stairs vs -4.75m B Pit/BoatHouse)
        dict["ascent"] = new MapTacticalLayout
        {
            MapKey = "ascent",
            Sites = new[] { "A", "B" },
            SiteRects = new()
            {
                ["A"] = new Rect2(-27.6f, -9.0f, 11.5f, 17.5f),
                ["B"] = new Rect2(-35.6f, 84.1f, 16.0f, 16.5f),
            },
            AtkSpawns = new Vector3[]
            {
                new(23.9f, 0.20f, 20.05f),
                new(26.4f, 0.20f, 22.05f),
                new(25.4f, 0.20f, 18.05f),
                new(49.9f, -1.85f, 52.05f),
                new(46.9f, -1.85f, 50.05f),
            },
            DefSpawns = new Vector3[]
            {
                new(-46.1f, -0.80f, 36.05f),
                new(-31.6f, 4.25f, 0.05f),
                new(-39.1f, -2.85f, 67.05f),
                new(-18.1f, 0.50f, 20.55f),
                new(-20.1f, -0.80f, 62.05f),
            },
            AtkSpawnYaw = -90f,
            DefSpawnYaw = 90f,
            AtkSiteLobbySpawns = new()
            {
                ["A"] = new Vector3[] { new(16.9f, 0.20f, 14.05f), new(18.9f, 0.20f, 16.05f), new(19.9f, 0.20f, 13.05f), new(22.9f, 0.20f, 18.05f) },
                ["B"] = new Vector3[] { new(14.9f, -2.85f, 80.05f), new(16.9f, -2.85f, 82.05f), new(18.4f, -2.85f, 79.05f), new(19.9f, -2.85f, 78.05f) },
            },
            AtkBarrierStage = new()
            {
                ["A"] = new Vector3(10.4f, 0.20f, 13.20f),
                ["B"] = new Vector3(6.9f, -2.85f, 82.05f),
            },
            AtkStageYaw = new() { ["A"] = -65f, ["B"] = -90f },
            DefSiteSpawns = new()
            {
                ["A"] = new Vector3[] { new(-21.6f, 1.20f, 0.05f), new(-18.1f, 0.50f, 20.55f) },
                ["B"] = new Vector3[] { new(-39.1f, -2.85f, 67.05f), new(-20.1f, -0.80f, 62.05f) },
            },
            DefAllyAnchors = new()
            {
                ["A"] = new Vector3[] { new(-23.6f, 1.20f, -6.45f), new(-16.6f, 1.20f, 5.05f) },
                ["B"] = new Vector3[] { new(-23.1f, -2.85f, 82.55f), new(-31.95f, -4.75f, 97.35f) },
            },
            DefAllyHoldYaw = new() { ["A"] = 90f, ["B"] = 85f },
            EnemyDefSpots = new()
            {
                ["A"] = new SiteDefenseSpot[]
                {
                    new(new(-31.6f, 4.25f, 0.05f), 88f, false),   // A Heaven (+4.25m high ground!)
                    new(new(-16.6f, 1.20f, 5.05f), 62f, true),    // Generator (+1.20m)
                    new(new(-24.6f, 1.20f, -8.45f), 96f, false),  // Back Site (+1.20m)
                    new(new(-25.6f, 1.20f, 0.40f), 88f, false),   // Hell / Under Heaven (+1.20m walkable floor)
                },
                ["B"] = new SiteDefenseSpot[]
                {
                    new(new(-23.1f, -2.85f, 82.55f), 88f, false), // B Stairs Upper (-2.85m overlooking -4.75m Pit!)
                    new(new(-28.1f, -4.75f, 103.05f), 12f, true), // Boat House Back (-4.75m)
                    new(new(-29.1f, -4.75f, 92.55f), 86f, false), // B Site Pit (-4.75m)
                    new(new(-20.1f, -0.80f, 62.05f), 172f, false),// Market (-0.80m, +3.95m above Pit!)
                },
            },
            PlantSpots = new()
            {
                ["A"] = new Vector3[] { new(-19.6f, 1.20f, -3.95f), new(-21.6f, 1.20f, 0.05f), new(-24.6f, 1.20f, -7.45f) },
                ["B"] = new Vector3[] { new(-29.1f, -4.75f, 92.55f), new(-27.6f, -4.75f, 89.55f), new(-28.1f, -4.75f, 96.05f) },
            },
            AllyFlankSpots = new()
            {
                ["A"] = new Vector3(-17.6f, 1.20f, 2.55f),
                ["B"] = new Vector3(-25.1f, -4.75f, 88.55f),
            },
            AllyPostPlantCover = new()
            {
                ["A"] = new Vector3(-16.6f, 1.20f, 4.05f),
                ["B"] = new Vector3(-31.95f, -4.75f, 97.35f),
            },
            EnemyPostPlantHolds = new()
            {
                ["A"] = new[] { (new Vector3(-31.6f, 4.25f, 0.05f), 88f), (new Vector3(-16.6f, 1.20f, 5.05f), -135f), (new Vector3(-24.6f, 1.20f, -8.45f), 115f) },
                ["B"] = new[] { (new Vector3(-28.1f, -4.75f, 103.05f), 8f), (new Vector3(-23.1f, -2.85f, 82.55f), 165f), (new Vector3(-29.1f, -4.75f, 92.55f), 45f) },
            },
            AtkBarrierMeshes = new[]
            {
                (new Vector3(6.5f, 0.20f, 8.0f), new Vector3(0.08f, 2.7f, 8.5f)),
                (new Vector3(4.5f, -2.85f, 82.0f), new Vector3(0.08f, 2.7f, 8.5f)),
            },
            DefBarrierMeshes = new[]
            {
                (new Vector3(-1.5f, 0.20f, 0.5f), new Vector3(0.08f, 2.7f, 7.5f)),
                (new Vector3(-12.5f, -2.85f, 83.0f), new Vector3(0.08f, 2.7f, 7.5f)),
            },
            DefaultDroppedSpikePos = new Vector3(12.9f, 0.20f, 12.05f),
            HalftimeAtkObjectives = new Vector3[] { new(-0.1f, 0.20f, 0.55f), new(-11.1f, -2.85f, 83.05f), new(-19.6f, 1.20f, -3.95f), new(-29.1f, -4.75f, 92.55f) },
            HalftimeDefObjectives = new Vector3[] { new(-19.6f, 1.20f, -3.95f), new(-29.1f, -4.75f, 92.55f), new(-31.6f, 4.25f, 0.05f), new(-20.1f, -0.80f, 62.05f) },
        };

        // 2. BIND (2-Site A/B: B Hookah +2.40m -> 3.05m Window Sill Jump -> +0.85/+0.40m B Site, +0.85m A Tower vs -1.60m A Site)
        dict["bind"] = new MapTacticalLayout
        {
            MapKey = "bind",
            Sites = new[] { "A", "B" },
            SiteRects = new()
            {
                ["A"] = new Rect2(66.6f, 2.8f, 15.5f, 15.5f),
                ["B"] = new Rect2(-6.0f, -3.2f, 13.5f, 10.5f),
            },
            AtkSpawns = new Vector3[]
            {
                new(58.05f, -0.40f, 41.85f),
                new(60.05f, -0.40f, 43.85f),
                new(56.05f, -0.40f, 43.85f),
                new(44.55f, -3.75f, 97.85f),
                new(46.25f, -4.25f, 103.05f),
            },
            DefSpawns = new Vector3[]
            {
                new(36.05f, -1.60f, -28.15f),
                new(74.05f, -1.60f, 1.85f),
                new(-0.45f, 0.40f, -11.15f),
                new(56.05f, -0.40f, 15.85f),
                new(-18.95f, 0.40f, 7.85f),
            },
            AtkSpawnYaw = 0f,
            DefSpawnYaw = 180f,
            AtkSiteLobbySpawns = new()
            {
                ["A"] = new Vector3[] { new(58.05f, -0.40f, 41.85f), new(57.05f, -0.40f, 41.85f), new(56.05f, -0.40f, 42.85f), new(57.05f, -0.40f, 40.05f) },
                ["B"] = new Vector3[] { new(7.05f, 2.40f, 29.85f), new(8.55f, 2.40f, 31.35f), new(5.55f, 2.40f, 30.85f), new(12.05f, 1.80f, 43.85f) },
            },
            AtkBarrierStage = new()
            {
                ["A"] = new Vector3(57.05f, -0.40f, 36.85f),
                ["B"] = new Vector3(6.55f, 2.40f, 26.35f),
            },
            AtkStageYaw = new() { ["A"] = 8f, ["B"] = -4f },
            DefSiteSpawns = new()
            {
                ["A"] = new Vector3[] { new(74.05f, -1.60f, 1.85f), new(56.05f, -0.40f, 15.85f) },
                ["B"] = new Vector3[] { new(-0.45f, 0.40f, -11.15f), new(-18.95f, 0.40f, 7.85f) },
            },
            DefAllyAnchors = new()
            {
                ["A"] = new Vector3[] { new(74.05f, -1.60f, 3.85f), new(56.05f, -0.40f, 15.85f) },
                ["B"] = new Vector3[] { new(1.05f, 0.40f, 0.85f), new(2.05f, 0.40f, -4.65f) },
            },
            DefAllyHoldYaw = new() { ["A"] = 178f, ["B"] = 175f },
            EnemyDefSpots = new()
            {
                ["A"] = new SiteDefenseSpot[]
                {
                    new(new(69.05f, 0.85f, -10.15f), 174f, false), // A Tower (+0.85m overlooking -1.60m Site!)
                    new(new(56.05f, -0.40f, 15.85f), 112f, true),  // A Lamps corner
                    new(new(74.05f, -1.60f, 1.85f), 180f, false),  // A Back Site
                    new(new(88.05f, -0.40f, 16.35f), -108f, false),// A Showers Exit
                },
                ["B"] = new SiteDefenseSpot[]
                {
                    new(new(5.05f, 0.85f, 14.35f), 180f, true),    // Under Hookah Window ambush!
                    new(new(1.05f, 0.40f, 0.85f), 165f, false),    // B Default
                    new(new(-18.95f, 0.40f, 7.85f), 108f, false),  // B Elbow
                    new(new(2.05f, 0.40f, -4.65f), 176f, false),   // B Back Site / Hall
                },
            },
            PlantSpots = new()
            {
                ["A"] = new Vector3[] { new(74.05f, -1.60f, 10.85f), new(72.05f, -1.60f, 7.85f), new(75.55f, -1.60f, 5.85f) },
                ["B"] = new Vector3[] { new(1.05f, 0.40f, 0.85f), new(-1.45f, 0.40f, 0.45f), new(2.05f, 0.40f, -2.65f) },
            },
            AllyFlankSpots = new()
            {
                ["A"] = new Vector3(73.25f, -1.60f, 16.65f),
                ["B"] = new Vector3(3.05f, 0.40f, 3.35f),
            },
            AllyPostPlantCover = new()
            {
                ["A"] = new Vector3(70.05f, -1.60f, 17.35f),
                ["B"] = new Vector3(2.05f, 0.40f, -4.65f),
            },
            EnemyPostPlantHolds = new()
            {
                ["A"] = new[] { (new Vector3(56.05f, -0.40f, 15.85f), 95f), (new Vector3(74.05f, -1.60f, 1.85f), 0f), (new Vector3(76.05f, -1.60f, 11.85f), -35f) },
                ["B"] = new[] { (new Vector3(-18.95f, 0.40f, 7.85f), 78f), (new Vector3(2.05f, 0.40f, -4.65f), 5f), (new Vector3(1.05f, 0.40f, 0.85f), -45f) },
            },
            AtkBarrierMeshes = new[]
            {
                (new Vector3(61.0f, -0.40f, 32.0f), new Vector3(8.5f, 2.7f, 0.08f)),
                (new Vector3(6.5f, 2.40f, 24.5f), new Vector3(6.8f, 2.7f, 0.08f)),
            },
            DefBarrierMeshes = new[]
            {
                (new Vector3(64.0f, -1.60f, 23.5f), new Vector3(8.5f, 2.7f, 0.08f)),
                (new Vector3(5.25f, 2.40f, 17.0f), new Vector3(4.2f, 2.7f, 0.08f)),
            },
            DefaultDroppedSpikePos = new Vector3(59.05f, -0.40f, 37.85f),
            HalftimeAtkObjectives = new Vector3[] { new(64.05f, -1.60f, 25.85f), new(5.05f, 2.40f, 18.35f), new(74.05f, -1.60f, 10.85f), new(1.05f, 0.40f, 0.85f) },
            HalftimeDefObjectives = new Vector3[] { new(74.05f, -1.60f, 10.85f), new(1.05f, 0.40f, 0.85f), new(69.05f, 0.85f, -10.15f), new(-0.45f, 0.40f, -11.15f) },
        };

        // 3. HAVEN (Classic 3-Site A / B / C! Tests 1-1-1 3-site anti-stack defense & cross-3-site casualty/plant retake!)
        dict["haven"] = new MapTacticalLayout
        {
            MapKey = "haven",
            Sites = new[] { "A", "B", "C" },
            SiteRects = new()
            {
                ["A"] = new Rect2(-11.5f, -96.8f, 12.0f, 13.5f),
                ["B"] = new Rect2(-9.0f, -49.3f, 12.0f, 13.0f),
                ["C"] = new Rect2(-12.5f, -6.3f, 12.0f, 18.5f),
            },
            AtkSpawns = new Vector3[]
            {
                new(32.05f, 1.00f, -67.85f),
                new(29.85f, 1.00f, -68.65f),
                new(56.05f, 1.00f, -43.85f),
                new(53.10f, 1.00f, -43.85f),
                new(36.05f, -1.00f, -3.35f),
            },
            DefSpawns = new Vector3[]
            {
                new(-25.60f, 1.00f, -43.15f),
                new(-11.95f, 1.00f, -81.35f),
                new(-13.95f, 1.00f, -64.85f),
                new(-13.95f, 1.00f, -23.35f),
                new(-33.95f, 1.00f, -47.85f),
            },
            AtkSpawnYaw = -90f,
            DefSpawnYaw = 90f,
            AtkSiteLobbySpawns = new()
            {
                ["A"] = new Vector3[] { new(28.05f, 1.00f, -69.85f), new(30.55f, 1.00f, -67.85f), new(32.05f, 1.00f, -71.35f), new(26.05f, 1.00f, -72.85f) },
                ["B"] = new Vector3[] { new(22.05f, 0.00f, -42.85f), new(24.05f, 0.00f, -44.35f), new(24.05f, 0.00f, -41.35f), new(26.55f, 0.00f, -42.85f) },
                ["C"] = new Vector3[] { new(36.60f, -1.00f, -0.40f), new(37.35f, -1.00f, -0.40f), new(34.40f, -1.00f, 3.35f), new(36.05f, -1.00f, -3.35f) },
            },
            AtkBarrierStage = new()
            {
                ["A"] = new Vector3(26.10f, 1.00f, -75.35f),
                ["B"] = new Vector3(17.05f, 0.00f, -42.85f),
                ["C"] = new Vector3(25.05f, -1.00f, -0.85f),
            },
            AtkStageYaw = new() { ["A"] = -65f, ["B"] = -90f, ["C"] = -96f },
            DefSiteSpawns = new()
            {
                ["A"] = new Vector3[] { new(-11.95f, 1.00f, -81.35f), new(-13.95f, 1.00f, -64.85f) },
                ["B"] = new Vector3[] { new(-13.95f, 1.00f, -44.85f), new(-15.85f, 1.00f, -67.10f) },
                ["C"] = new Vector3[] { new(-13.95f, 1.00f, -23.35f), new(-10.45f, 0.00f, 4.15f) },
            },
            DefAllyAnchors = new()
            {
                ["A"] = new Vector3[] { new(-5.95f, 1.00f, -90.85f), new(-9.45f, 1.00f, -92.85f) },
                ["B"] = new Vector3[] { new(-6.95f, 1.00f, -42.85f), new(-6.95f, 1.00f, -46.85f) },
                ["C"] = new Vector3[] { new(-3.95f, 0.00f, 2.65f), new(-10.45f, 0.00f, 4.15f) },
            },
            DefAllyHoldYaw = new() { ["A"] = 92f, ["B"] = 90f, ["C"] = 88f },
            EnemyDefSpots = new()
            {
                ["A"] = new SiteDefenseSpot[]
                {
                    new(new(-9.45f, 1.00f, -92.85f), 94f, false),  // A Back Site
                    new(new(-11.95f, 1.00f, -81.35f), 55f, true),  // A Link / Under Tower corner
                    new(new(-5.95f, 1.00f, -90.85f), 88f, false),  // A Default
                    new(new(-1.95f, 1.00f, -86.85f), 115f, false), // A Short angle
                },
                ["B"] = new SiteDefenseSpot[]
                {
                    new(new(-6.95f, 1.00f, -46.85f), 82f, true),   // B Left Corner
                    new(new(-6.95f, 1.00f, -42.85f), 90f, false),  // B Center Default
                    new(new(-8.50f, 1.00f, -38.60f), 102f, false), // B Right Gong
                    new(new(-15.85f, 1.00f, -67.10f), 155f, false),// A-B Link
                },
                ["C"] = new SiteDefenseSpot[]
                {
                    new(new(-10.45f, 0.00f, 4.15f), 86f, false),   // C Back Site
                    new(new(6.05f, -0.35f, -13.85f), 165f, true),  // C Garage Window (+elevation step!)
                    new(new(-13.95f, 1.00f, -18.35f), 125f, false),// C Link (+1.00m elevated!)
                    new(new(-3.95f, 0.00f, 2.65f), 90f, false),    // C Default Plat
                },
            },
            PlantSpots = new()
            {
                ["A"] = new Vector3[] { new(-5.95f, 1.00f, -90.85f), new(-7.95f, 1.00f, -91.85f), new(-6.85f, 1.00f, -93.35f) },
                ["B"] = new Vector3[] { new(-6.95f, 1.00f, -42.85f), new(-7.95f, 1.00f, -43.85f), new(-6.95f, 1.00f, -45.85f) },
                ["C"] = new Vector3[] { new(-3.95f, 0.00f, 2.65f), new(-6.45f, 0.00f, 3.65f), new(-1.45f, 0.00f, 2.65f) },
            },
            AllyFlankSpots = new()
            {
                ["A"] = new Vector3(-1.95f, 1.00f, -90.85f),
                ["B"] = new Vector3(-8.25f, 1.00f, -40.85f),
                ["C"] = new Vector3(-2.45f, 0.00f, 5.15f),
            },
            AllyPostPlantCover = new()
            {
                ["A"] = new Vector3(0.05f, 1.00f, -92.85f),
                ["B"] = new Vector3(-8.95f, 1.00f, -47.85f),
                ["C"] = new Vector3(-10.45f, 0.00f, 4.15f),
            },
            EnemyPostPlantHolds = new()
            {
                ["A"] = new[] { (new Vector3(-9.45f, 1.00f, -92.85f), 145f), (new Vector3(-1.95f, 1.00f, -86.85f), -135f), (new Vector3(-5.95f, 1.00f, -90.85f), 180f) },
                ["B"] = new[] { (new Vector3(-6.95f, 1.00f, -46.85f), 0f), (new Vector3(-8.50f, 1.00f, -38.60f), 180f), (new Vector3(4.05f, 1.00f, -42.85f), -90f) },
                ["C"] = new[] { (new Vector3(-10.45f, 0.00f, 4.15f), 25f), (new Vector3(6.05f, -0.35f, -13.85f), -110f), (new Vector3(-2.45f, 0.00f, 5.15f), -45f) },
            },
            AtkBarrierMeshes = new[]
            {
                (new Vector3(20.0f, 0.50f, -77.0f), new Vector3(0.08f, 2.7f, 8.0f)),
                (new Vector3(15.0f, 0.00f, -42.85f), new Vector3(0.08f, 2.7f, 8.0f)),
                (new Vector3(22.5f, -1.00f, -0.5f), new Vector3(0.08f, 2.7f, 8.0f)),
            },
            DefBarrierMeshes = new[]
            {
                (new Vector3(8.0f, 0.00f, -88.0f), new Vector3(0.08f, 2.7f, 7.5f)),
                (new Vector3(6.5f, 1.00f, -42.85f), new Vector3(0.08f, 2.7f, 7.5f)),
                (new Vector3(13.5f, -0.35f, 1.15f), new Vector3(0.08f, 2.7f, 7.5f)),
            },
            DefaultDroppedSpikePos = new Vector3(24.05f, 0.50f, -74.85f),
            HalftimeAtkObjectives = new Vector3[]
            {
                new(12.05f, -0.35f, -89.85f),
                new(16.05f, 0.50f, -75.35f),
                new(8.05f, 0.50f, -72.85f),
                new(-5.95f, 1.00f, -90.85f),
                new(8.05f, 1.00f, -42.85f),
                new(-6.95f, 1.00f, -42.85f),
                new(14.05f, -0.35f, -18.35f),
                new(6.05f, -0.35f, -13.85f),
                new(15.55f, -0.35f, 1.15f),
                new(-3.95f, 0.00f, 2.65f),
            },
            HalftimeDefObjectives = new Vector3[]
            {
                new(-5.95f, 1.00f, -90.85f),
                new(-11.95f, 1.00f, -81.35f),
                new(-13.95f, 1.00f, -64.85f),
                new(-6.95f, 1.00f, -42.85f),
                new(-13.95f, 1.00f, -23.35f),
                new(-3.95f, 0.00f, 2.65f),
            },
        };

        return dict;
    }

    // Quarantined Multi-Map & 3D Audit State (Strictly for Info(), NEVER exposed to Agent!)
    public string ActiveMapKey => spot.Key;
    public string RequestedMapKey => !string.IsNullOrWhiteSpace(spec.MapKey) ? spec.MapKey!.Trim().ToLowerInvariant() : config.Map;
    public bool IsLegacyLotusLayout => ActiveMapKey == "lotus";
    MapTacticalLayout? CurrentLayout => MultiMapLayouts.TryGetValue(ActiveMapKey, out var lay) ? lay : null;

    public int DoorsToggledByPlayer { get; private set; }
    public int DoorPassThroughsByPlayer { get; private set; }
    public int HookahWindowVaultsByPlayer { get; private set; }
    public int PlayerJumpEvents { get; private set; }
    bool playerWasSouthOfLotusDoor;
    bool playerWasNorthOfLotusDoor;
    bool playerWasInBindHookahUpper;
    bool prevPlayerGrounded = true;

    // Gate V31-2 Quarantined 3D Navigation & Elevation Pitch Pre-Aim Audit
    Vector3? nav3DTargetWorld;
    public bool IsActiveEvalNav3DScenario => nav3DTargetWorld.HasValue;
    float nav3DMinHorizDist = 999f;
    float nav3DMinVertDist = 999f;
    int nav3DArrivedHoldTicks;
    int multiMapRoundLiveTicks;
    public bool Nav3DStrictArrived { get; private set; }
    readonly List<float> firstContact3DPitchErrors = new();
    readonly HashSet<int> firstContactRecordedEnemySlots = new();

    public void NotifyPlayerToggledDoor() => DoorsToggledByPlayer++;

    public Vector3 SafeMapDefaultStartFeet()
    {
        if (CurrentLayout is { } lay)
            return SafeFloor(lay.AtkSpawns[0]);
        return new Vector3(-17.6f, 0f, 35.6f);
    }

    public void PrepareMapBeforeSessionReset()
    {
        string targetKey = RequestedMapKey;
        if (spot.Key != targetKey)
        {
            spot = MapSpots.ByKey(targetKey);
            if (config.RequireRealMap && (!RealMap.IsComplete(spot.RealMapFolder)
                || MapAssets.Find(spot.RealMapFolder + "/collision.json") == null))
                throw new InvalidOperationException($"Real map assets are required for map '{spot.Key}'");
            navGrid = null;
        }
    }

    void SyncActiveSpotWithSession()
    {
        PrepareMapBeforeSessionReset();
        navGrid ??= BotNav.For($"v31:{spot.Key}:{G.Solid.Count}", G.Solid, CurrentLayout is { } laySeed ? SafeFloor(laySeed.PlantSpots["A"][0]) : spot.StartFeet);
    }

    void ResetMultiMapMatchCounters()
    {
        DoorsToggledByPlayer = DoorPassThroughsByPlayer = HookahWindowVaultsByPlayer = PlayerJumpEvents = 0;
        playerWasSouthOfLotusDoor = playerWasNorthOfLotusDoor = playerWasInBindHookahUpper = false;
        prevPlayerGrounded = true;
        nav3DTargetWorld = null;
        nav3DMinHorizDist = nav3DMinVertDist = 999f;
        nav3DArrivedHoldTicks = 0;
        Nav3DStrictArrived = false;
        firstContact3DPitchErrors.Clear();
        firstContactRecordedEnemySlots.Clear();
        multiMapRoundLiveTicks = 0;
    }

    void ResetMultiMapRoundTrackers()
    {
        playerWasSouthOfLotusDoor = false;
        playerWasNorthOfLotusDoor = false;
        playerWasInBindHookahUpper = false;
        prevPlayerGrounded = true;
        firstContactRecordedEnemySlots.Clear();
        multiMapRoundLiveTicks = 0;
        if (G is GameSession gs)
            gs.AgentResetDoorToClosed();
    }

    string[] ActiveMapSites() => CurrentLayout?.Sites ?? new[] { "A", "B" };

    IEnumerable<Rect2> ActiveSiteRectangles()
    {
        if (CurrentLayout is { } lay) return lay.SiteRects.Values;
        return new[] { LotusSiteA, LotusSiteB };
    }

    string WhichMultiMapPlantZone(Vector3 feet)
    {
        if (CurrentLayout is { } lay)
        {
            foreach (var (sKey, rect) in lay.SiteRects)
                if (IsInsideRect(feet, rect)) return sKey;
            return "";
        }
        if (IsInsideRect(feet, LotusSiteA)) return "A";
        if (IsInsideRect(feet, LotusSiteB)) return "B";
        return "";
    }

    bool TryBuildMultiMapBuyBarriers(StandardMaterial3D mat)
    {
        if (CurrentLayout is not { } lay) return false;
        var specs = IsAttacker ? lay.AtkBarrierMeshes : lay.DefBarrierMeshes;
        foreach (var (pos, sz) in specs)
        {
            float gnd = Collision.Ground(new Vector3(pos.X, pos.Y + 2.0f, pos.Z), G.Solid);
            float baseY = float.IsFinite(gnd) ? gnd : pos.Y;
            var mesh = new MeshInstance3D
            {
                Mesh = new BoxMesh { Size = sz },
                MaterialOverride = mat,
                Position = new Vector3(pos.X, baseY + 1.35f, pos.Z),
                CastShadow = GeometryInstance3D.ShadowCastingSetting.Off,
            };
            G.World.AddChild(mesh);
            barrierMeshes.Add(mesh);
        }
        return true;
    }

    bool TryEnforceMultiMapBuyBarrier(GameSession gs)
    {
        if (CurrentLayout is not { } lay) return false;
        var f = gs.PlayerFeet;
        bool clamped = false;
        if (ActiveMapKey == "ascent")
        {
            if (IsAttacker && f.X < 6.8f) { f.X = 6.8f; clamped = true; }
            else if (!IsAttacker && f.Z < 45f && f.X > -1.8f) { f.X = -1.8f; clamped = true; }
            else if (!IsAttacker && f.Z >= 45f && f.X > -12.8f) { f.X = -12.8f; clamped = true; }
        }
        else if (ActiveMapKey == "bind")
        {
            if (IsAttacker && f.X > 35f && f.Z < 32.3f) { f.Z = 32.3f; clamped = true; }
            else if (IsAttacker && f.X <= 35f && f.Z < 24.8f) { f.Z = 24.8f; clamped = true; }
            else if (!IsAttacker && f.X > 35f && f.Z > 23.2f) { f.Z = 23.2f; clamped = true; }
            else if (!IsAttacker && f.X <= 35f && f.Z > 16.6f) { f.Z = 16.6f; clamped = true; }
        }
        else if (ActiveMapKey == "haven")
        {
            if (IsAttacker && f.Z < -58f && f.X < 20.3f) { f.X = 20.3f; clamped = true; }
            else if (IsAttacker && f.Z >= -58f && f.Z < -20f && f.X < 15.3f) { f.X = 15.3f; clamped = true; }
            else if (IsAttacker && f.Z >= -20f && f.X < 22.8f) { f.X = 22.8f; clamped = true; }
            else if (!IsAttacker && f.Z < -65f && f.X > 7.7f) { f.X = 7.7f; clamped = true; }
            else if (!IsAttacker && f.Z >= -65f && f.Z < -20f && f.X > 6.2f) { f.X = 6.2f; clamped = true; }
            else if (!IsAttacker && f.Z >= -20f && f.X > 13.2f) { f.X = 13.2f; clamped = true; }
        }
        if (clamped) gs.TeleportPlayer(SafeFloor(f));
        return true;
    }

    bool TryStartMultiMapRound(GameSession gs, WeaponKind startGun, int startSh)
    {
        if (CurrentLayout is not { } lay) return false;

        var sites = lay.Sites;
        npcAttackTargetSite = !string.IsNullOrWhiteSpace(spec.ForceNpcTargetSite)
            && sites.Contains(spec.ForceNpcTargetSite!.Trim().ToUpperInvariant())
            ? spec.ForceNpcTargetSite!.Trim().ToUpperInvariant()
            : sites[Rng.Next(sites.Length)];

        if (!string.IsNullOrWhiteSpace(spec.ForceDefenseAllyStackSite))
            npcDefenseAllyStack = spec.ForceDefenseAllyStackSite!.Trim().ToLowerInvariant();
        else if (sites.Length == 3)
        {
            // Haven 3-site defense: 2 allies cover a pair (ab / ac / bc) so Player reads minimap & anchors the 3rd site (1-1-1)!
            int roll = Rng.Next(3);
            npcDefenseAllyStack = roll == 0 ? "ab" : roll == 1 ? "ac" : "bc";
        }
        else
        {
            int roll = Rng.Next(3);
            npcDefenseAllyStack = roll == 0 ? "a" : roll == 1 ? "b" : "split";
        }

        var mySpawns = IsAttacker ? lay.AtkSpawns : lay.DefSpawns;
        var enSpawns = IsAttacker ? lay.DefSpawns : lay.AtkSpawns;
        float myYaw = IsAttacker ? lay.AtkStageYaw.GetValueOrDefault(npcAttackTargetSite, lay.AtkSpawnYaw) : lay.DefSpawnYaw;

        Vector3 rawPlayerSpawn;
        if (IsAttacker)
        {
            var lobbyPool = lay.AtkSiteLobbySpawns[npcAttackTargetSite];
            rawPlayerSpawn = lobbyPool[0];
        }
        else if (sites.Length == 3)
        {
            // Haven 3-site CT hub: central defender spawn so Player reads the 2 friendly minimap dots & rotates to the open site!
            rawPlayerSpawn = lay.DefSpawns[0];
        }
        else
        {
            rawPlayerSpawn = npcDefenseAllyStack == "a"
                ? lay.DefSiteSpawns["B"][0]
                : npcDefenseAllyStack == "b"
                    ? lay.DefSiteSpawns["A"][0]
                    : lay.DefSpawns[0];
        }

        var playerSpawn = SafeFloor(rawPlayerSpawn);
        gs.Player.Reset();
        gs.Respawn(playerSpawn, myYaw);
        EquipPlayerWeaponAndShield(startGun, startSh);

        int nAllies = Math.Max(0, spec.TeamSize - 1);
        if (IsAttacker)
        {
            bool playerCarries = spec.ForcePlayerSpikeCarrier.HasValue
                ? spec.ForcePlayerSpikeCarrier.Value != 0
                : (nAllies == 0 || Rng.NextDouble() < 0.45);
            HasSpike = playerCarries;
            SpawnMultiMapFriendlySquad(lay, nAllies, attackerSide: true, allyCarriesSpike: !playerCarries);
            SpawnMultiMapEnemySquad(lay, enSpawns, spec.TeamSize, attackerSide: false);
        }
        else
        {
            HasSpike = false;
            SpawnMultiMapFriendlySquad(lay, nAllies, attackerSide: false, allyCarriesSpike: false);
            SpawnMultiMapEnemySquad(lay, enSpawns, spec.TeamSize, attackerSide: true);
        }

        BuildBuyPhaseBarriers();
        if (IsAttacker && spec.StartFriendlySpikeDropped && RoundsPlayedInEpisode == 0)
        {
            HasSpike = false;
            foreach (var a in allies) a.IsSpikeCarrier = false;
            FriendlySpikeDropped = true;
            DroppedSpikePos = SafeFloor(lay.DefaultDroppedSpikePos);
            SpawnDroppedSpikeVisual(DroppedSpikePos);
        }
        if (!string.IsNullOrWhiteSpace(spec.StartSpikePlantedSite) && RoundsPlayedInEpisode == 0)
        {
            string reqSite = spec.StartSpikePlantedSite!.Trim().ToUpperInvariant();
            string pSite = lay.PlantSpots.ContainsKey(reqSite) ? reqSite : lay.Sites[0];
            RemoveBuyPhaseBarriers();
            AuditRoundEconomyAtBarrierDrop();
            Vector3 pPos = SafeFloor(lay.PlantSpots[pSite][0]);
            PlaceSpikeOnFloor(pPos, pSite, byPlayer: false);
        }
        ApplyUtilityChallengeSetupIfConfigured();
        ApplyEvalNav3DScenarioIfConfigured(gs);
        ApplyOptionalFourAgentHudSamplingOverrides(gs);
        UpdateZoneFlags();
        return true;
    }

    void SpawnMultiMapFriendlySquad(MapTacticalLayout lay, int count, bool attackerSide, bool allyCarriesSpike)
    {
        var (gun, sh) = ChooseNpcLoadout(MyCredits, IsForceBuySituation);
        var skill = Difficulty.Get(spec.AllyTier).Bot;

        for (int i = 0; i < count; i++)
        {
            string site;
            Vector3 rawSpawn;
            Vector3 stageGoal;
            float holdYaw;

            if (attackerSide)
            {
                site = npcAttackTargetSite;
                var pool = lay.AtkSiteLobbySpawns[site];
                rawSpawn = pool[Math.Min(i + 1, pool.Length - 1)];
                var stg = lay.AtkBarrierStage[site];
                stageGoal = SafeFloor(stg + new Vector3((i % 2 == 0 ? 1.1f : -1.1f), 0f, (i * 0.9f)));
                holdYaw = lay.AtkStageYaw.GetValueOrDefault(site, lay.AtkSpawnYaw);
            }
            else
            {
                if (lay.Sites.Length == 3)
                {
                    string[] pair = npcDefenseAllyStack switch
                    {
                        "ab" => new[] { "A", "B" },
                        "ac" => new[] { "A", "C" },
                        "bc" => new[] { "B", "C" },
                        "a" => new[] { "A", "A" },
                        "b" => new[] { "B", "B" },
                        "c" => new[] { "C", "C" },
                        _ => new[] { "A", "C" },
                    };
                    site = pair[i % pair.Length];
                }
                else
                {
                    if (npcDefenseAllyStack == "a") site = "A";
                    else if (npcDefenseAllyStack == "b") site = "B";
                    else site = (i % 2 == 0) ? "B" : "A";
                }
                var spPool = lay.DefSiteSpawns[site];
                var anPool = lay.DefAllyAnchors[site];
                rawSpawn = spPool[i % spPool.Length];
                stageGoal = SafeFloor(anPool[i % anPool.Length]);
                holdYaw = lay.DefAllyHoldYaw[site];
            }

            var sp = SafeFloor(rawSpawn);
            var body = BotCharacter.Create(new Color(0.12f, 0.85f, 0.55f), false, 0);
            body.Hp = 100 + sh;
            body.QuietSteps = true;
            body.SpawnTime = G.Now;
            G.World.AddChild(body);
            body.Feet = sp;
            body.FacingYaw = attackerSide ? lay.AtkSpawnYaw : holdYaw;
            body.SetProcess(false);
            body._Process(1.0 / config.PhysicsHz);

            var bot = new MatchNpcBot
            {
                Slot = i,
                IsFriendly = true,
                Body = body,
                Skill = skill,
                GunDef = gun,
                Shield = sh,
                IsSpikeCarrier = attackerSide && allyCarriesSpike && i == 0,
                AssignedSite = site,
                AnchorPos = stageGoal,
                HoldYaw = holdYaw,
            };
            PlanBotPath(bot, stageGoal);
            allies.Add(bot);
        }
    }

    void SpawnMultiMapEnemySquad(MapTacticalLayout lay, Vector3[] spawns, int count, bool attackerSide)
    {
        var (gun, sh) = ChooseNpcLoadout(EnemyCredits, IsForceBuySituation);
        var skill = Difficulty.Get(spec.EnemyTier).Bot;
        var sites = lay.Sites;

        for (int i = 0; i < count; i++)
        {
            string site;
            Vector3 pos;
            float yaw;
            bool crouch = false;

            if (attackerSide)
            {
                site = npcAttackTargetSite;
                var pool = lay.AtkSiteLobbySpawns[site];
                pos = SafeFloor(pool[i % pool.Length]);
                yaw = lay.AtkStageYaw.GetValueOrDefault(site, lay.AtkSpawnYaw);
            }
            else
            {
                if (spec.ForceEntryAllyEarlyAmbush && i < 2)
                    site = npcAttackTargetSite;
                else if (sites.Length == 3)
                    site = sites[i % 3]; // 1-1-1 3-site spread on Haven!
                else
                    site = (i == 0) ? "A" : (i == 1) ? "B" : sites[Rng.Next(sites.Length)];

                var pool = lay.EnemyDefSpots[site];
                int idx = (i + RoundNumber) % pool.Length;
                var spotDef = pool[idx];
                pos = SafeFloor(spotDef.Pos);
                yaw = spotDef.Yaw;
                crouch = spotDef.Crouch && Rng.NextDouble() < 0.70;
            }

            var body = BotCharacter.Create(G.Enemy, Main.I.Settings.Outlines, (i + RoundNumber) % BotAssets.Variants.Length);
            body.Hp = 100 + sh;
            body.Crouched = crouch;
            body.SpawnTime = G.Now;
            G.World.AddChild(body);
            body.Feet = pos;
            body.FacingYaw = yaw;
            body.SetProcess(false);
            body._Process(1.0 / config.PhysicsHz);

            var bot = new MatchNpcBot
            {
                Slot = i,
                IsFriendly = false,
                Body = body,
                Skill = skill,
                GunDef = gun,
                Shield = sh,
                IsSpikeCarrier = attackerSide && i == 0,
                AssignedSite = site,
                AnchorPos = pos,
                HoldYaw = yaw,
            };
            if (attackerSide)
            {
                var stg = lay.AtkBarrierStage[site];
                var barrierStage = SafeFloor(stg + new Vector3((i % 2 == 0 ? 1.0f : -1.0f), 0f, i * 0.8f));
                bot.AnchorPos = barrierStage;
                PlanBotPath(bot, barrierStage);
            }
            enemies.Add(bot);
        }
    }

    bool TryHandleMultiMapSpikePlanted(Vector3 floorPos, string siteKey)
    {
        if (CurrentLayout is not { } lay) return false;
        string sKey = lay.PlantSpots.ContainsKey(siteKey) ? siteKey : lay.Sites[0];

        if (IsAttacker)
        {
            Vector3 sitePt = SafeFloor(lay.PlantSpots[sKey][0]);
            foreach (var e in enemies)
            {
                if (!IsBotAlive(e)) continue;
                e.KneelingAction = false;
                PlanBotPath(e, sitePt);
            }
            Vector3 coverPt = SafeFloor(lay.AllyPostPlantCover[sKey]);
            foreach (var a in allies)
                if (IsBotAlive(a)) PlanBotPath(a, coverPt);
        }
        else
        {
            var pFeet = ((GameSession)G).PlayerFeet;
            if (FlatDist(pFeet, floorPos) >= 24.0f)
            {
                playerStartedOppositePlantedSite = true;
                CrossMapRetakesTriggered++;
            }
            foreach (var a in allies)
                if (IsBotAlive(a)) PlanBotPath(a, SafeFloor(floorPos));

            var holds = lay.EnemyPostPlantHolds[sKey];
            for (int i = 0; i < enemies.Count; i++)
            {
                var e = enemies[i];
                if (!IsBotAlive(e)) continue;
                e.KneelingAction = false;
                e.Body.Crouched = false;
                var (hPos, hYaw) = holds[i % holds.Length];
                var holdPt = SafeFloor(hPos);
                e.AnchorPos = holdPt;
                e.HoldYaw = hYaw;
                PlanBotPath(e, holdPt);
            }
        }
        return true;
    }

    bool TryHandleMultiMapRoundActiveStarted()
    {
        if (CurrentLayout is not { } lay) return false;
        string sKey = lay.PlantSpots.ContainsKey(npcAttackTargetSite) ? npcAttackTargetSite : lay.Sites[0];

        if (IsAttacker)
        {
            Vector3 plantTarget = SafeFloor(lay.PlantSpots[sKey][0]);
            Vector3 flankTarget = SafeFloor(lay.AllyFlankSpots[sKey]);
            for (int i = 0; i < allies.Count; i++)
            {
                if (!IsBotAlive(allies[i])) continue;
                PlanBotPath(allies[i], allies[i].IsSpikeCarrier ? plantTarget : flankTarget);
            }
        }
        else
        {
            var pool = lay.PlantSpots[sKey];
            Vector3 chosenPlant = SafeFloor(pool[Rng.Next(pool.Length)]);
            for (int i = 0; i < enemies.Count; i++)
            {
                if (!IsBotAlive(enemies[i])) continue;
                Vector3 dst = enemies[i].IsSpikeCarrier
                    ? chosenPlant
                    : SafeFloor(pool[(i + 1) % pool.Length]);
                enemies[i].AnchorPos = dst;
                enemies[i].WaitTimer = i * 2.1f;
                PlanBotPath(enemies[i], dst);
            }
        }
        return true;
    }

    void MaybeAssistBindHookahNpcDrop(MatchNpcBot b)
    {
        // One-way NPC window drop assist on Bind B Hookah -> B Site so NPC bots also drop through Hookah window cleanly
        if (ActiveMapKey != "bind" || !IsBotAlive(b) || b.HadLos) return;
        var f = b.Body.Feet;
        if (f.Y >= 1.85f && f.X >= 2.5f && f.X <= 8.5f && f.Z >= 16.5f && f.Z <= 19.2f && b.PathGoal.Z < 14.0f)
        {
            b.Body.Feet = SafeFloor(new Vector3(5.05f, 0.85f, 14.35f));
            PlanBotPath(b, b.PathGoal);
        }
    }

    void AuditMultiMap3DTelemetryAndHalftime(GameSession gs)
    {
        var feet = gs.PlayerFeet;

        // 1. Track Player Jump Events, Lotus RevolvingDoor Pass-Throughs, and Bind Hookah Window Vaults
        bool groundedNow = gs.Mover.Grounded;
        if (prevPlayerGrounded && !groundedNow && gs.Mover.VelY > 1.0f)
            PlayerJumpEvents++;
        prevPlayerGrounded = groundedNow;

        if (ActiveMapKey == "lotus" && feet.X >= -0.2f && feet.X <= 4.2f)
        {
            if (feet.Z >= 21.18f && feet.Z <= 24.8f)
            {
                if (playerWasNorthOfLotusDoor)
                {
                    DoorPassThroughsByPlayer++;
                    playerWasNorthOfLotusDoor = false;
                }
                playerWasSouthOfLotusDoor = true;
            }
            else if (feet.Z >= 16.5f && feet.Z <= 20.25f)
            {
                if (playerWasSouthOfLotusDoor)
                {
                    DoorPassThroughsByPlayer++;
                    playerWasSouthOfLotusDoor = false;
                }
                playerWasNorthOfLotusDoor = true;
            }
        }
        else if (ActiveMapKey == "bind")
        {
            if (feet.Y >= 1.95f && feet.X >= 2.5f && feet.X <= 9.0f && feet.Z >= 17.0f && feet.Z <= 29.0f)
                playerWasInBindHookahUpper = true;
            else if (playerWasInBindHookahUpper && feet.Y <= 1.25f && feet.X >= 1.5f && feet.X <= 8.8f && feet.Z >= 9.0f && feet.Z <= 16.8f)
            {
                HookahWindowVaultsByPlayer++;
                playerWasInBindHookahUpper = false;
            }
        }

        // 2. Quarantined Gate V31-2 3D Target Arrival & 3D Elevation Pitch Pre-Aim Error Audit
        if (nav3DTargetWorld is { } tgt)
        {
            float hd = FlatDist(feet, tgt);
            float vd = Mathf.Abs(feet.Y - tgt.Y);
            nav3DMinHorizDist = Mathf.Min(nav3DMinHorizDist, hd);
            nav3DMinVertDist = Mathf.Min(nav3DMinVertDist, vd);
            bool blockedByLotusDoor = ActiveMapKey == "lotus"
                && ((tgt.Z >= 21.10f && feet.Z < 21.18f) || (tgt.Z <= 20.30f && feet.Z > 20.25f && playerWasSouthOfLotusDoor));
            if (!blockedByLotusDoor && hd <= 1.75f && vd <= 1.25f)
            {
                Nav3DStrictArrived = true;
                nav3DArrivedHoldTicks++;
                if (nav3DArrivedHoldTicks >= 12 && Phase != MatchPhase.Settlement)
                    BeginRoundSettlement(won: true, outcome: "nav3d_target_reached");
            }
            else
            {
                nav3DArrivedHoldTicks = 0;
            }
        }

        if (CanFireNow) multiMapRoundLiveTicks++;
        if (CanFireNow && multiMapRoundLiveTicks >= 24 && !playerDiedThisRound && !gs.AbilityInHand && !G.Blind.FullyBlind)
        {
            var eye = gs.View.Eye;
            for (int i = 0; i < enemies.Count; i++)
            {
                if (firstContactRecordedEnemySlots.Contains(i) || !IsBotAlive(enemies[i])) continue;
                var head = enemies[i].Body.Head;
                var delta = head - eye;
                float hDist = new Vector2(delta.X, delta.Z).Length();
                if (hDist < 2.0f || hDist > 42.0f) continue;
                float idealYaw = Mathf.RadToDeg(Mathf.Atan2(delta.X, -delta.Z));
                float yawDiff = Mathf.Abs(Mathf.Wrap(idealYaw - gs.View.ViewYaw, -180f, 180f));
                if (yawDiff <= 28.0f && G.LineOfSight(eye, head))
                {
                    float idealPitch = Mathf.RadToDeg(Mathf.Atan2(delta.Y, hDist));
                    float pitchErr = Mathf.Abs(idealPitch - gs.View.ViewPitch);
                    firstContact3DPitchErrors.Add(pitchErr);
                    firstContactRecordedEnemySlots.Add(i);
                }
            }
        }

        // 3. Multi-Map Round 13 Halftime Side-Swap Spatial Audit
        if (CurrentLayout is { } lay && RoundNumber == spec.HalftimeAfter + 1
            && Phase is MatchPhase.BuyPhase or MatchPhase.RoundActive or MatchPhase.PostPlant)
        {
            var objs = IsAttacker ? lay.HalftimeAtkObjectives : lay.HalftimeDefObjectives;
            float dCorrect = objs.Min(o => FlatDist(feet, o));
            round13MinDistToCorrectObjective = Math.Min(round13MinDistToCorrectObjective, dCorrect);
            Vector3 wrongSpawn = IsAttacker ? lay.DefSpawns[0] : lay.AtkSpawns[3];
            round13MinDistToWrongSpawn = Math.Min(round13MinDistToWrongSpawn, FlatDist(feet, wrongSpawn));
        }
    }

    // Gate V31-3 Multi-Map 3D Live-Fire + High-Elevation Utility + Anti-Flash Challenges
    bool TryApplyMultiMapUtilityChallenge(GameSession gs, string kind)
    {
        if (CurrentLayout is not { } lay)
        {
            // Also support optional Lotus RevolvingDoor tactical flank challenge!
            if (ActiveMapKey == "lotus" && kind == "revolving_door_flank")
            {
                SetupLotusRevolvingDoorFlankChallenge(gs);
                return true;
            }
            return false;
        }

        foreach (var al in allies)
        {
            if (IsBotAlive(al))
            {
                al.CountedDeath = true;
                al.Body.Hp = 0;
                al.Body.Visible = false;
                al.Body.Free();
            }
        }
        allies.Clear();
        while (enemies.Count > 2)
        {
            var extra = enemies[^1];
            if (GodotObject.IsInstanceValid(extra.Body)) extra.Body.Free();
            enemies.RemoveAt(enemies.Count - 1);
        }

        EquipPlayerWeaponAndShield(WeaponKind.Vandal, 50);
        if (RoundStartCredits >= 3900) MyCredits = Math.Max(0, RoundStartCredits - 3900);
        RemoveBuyPhaseBarriers();
        AuditRoundEconomyAtBarrierDrop();
        Phase = MatchPhase.RoundActive;
        PhaseTimeLeft = 44.0f;

        string site = lay.Sites.Contains(npcAttackTargetSite) ? npcAttackTargetSite : lay.Sites[0];

        if (ActiveMapKey == "ascent")
        {
            if (kind == "crossfire_heavy")
            {
                // Ascent 3D High-Elevation Crossfire: A Heaven (+4.25m) + Generator/BackSite (+1.20m), or B Market (-0.80m) + BoatHouse (-4.75m)!
                Vector3 pPos = site == "B" ? SafeFloor(new Vector3(-4.6f, -2.85f, 82.55f)) : SafeFloor(new Vector3(4.4f, 0.20f, 6.05f));
                float pYaw = site == "B" ? -88f : -58f;
                gs.Respawn(pPos, pYaw);
                EquipPlayerWeaponAndShield(WeaponKind.Vandal, 50);
                if (enemies.Count >= 2)
                {
                    if (site == "A")
                    {
                        PlaceChallengeBot(enemies[0], new Vector3(-31.6f, 4.25f, 0.05f), 88f, crouched: false, boosted: true, site: "A");
                        PlaceChallengeBot(enemies[1], new Vector3(-24.6f, 1.20f, -8.45f), 96f, crouched: false, boosted: true, site: "A");
                    }
                    else
                    {
                        PlaceChallengeBot(enemies[0], new Vector3(-20.1f, -0.80f, 68.05f), 170f, crouched: false, boosted: true, site: "B");
                        PlaceChallengeBot(enemies[1], new Vector3(-28.1f, -4.75f, 102.05f), 10f, crouched: false, boosted: true, site: "B");
                    }
                }
            }
            else if (kind == "deep_corner_heavy")
            {
                Vector3 pPos = site == "B" ? SafeFloor(new Vector3(-5.6f, -2.85f, 82.55f)) : SafeFloor(new Vector3(3.9f, 0.20f, 5.55f));
                float pYaw = site == "B" ? -88f : -55f;
                gs.Respawn(pPos, pYaw);
                EquipPlayerWeaponAndShield(WeaponKind.Vandal, 50);
                if (enemies.Count >= 2)
                {
                    if (site == "A")
                    {
                        PlaceChallengeBot(enemies[0], new Vector3(-6.1f, 0.20f, 6.55f), 45f, crouched: true, boosted: true, site: "A");
                        PlaceChallengeBot(enemies[1], new Vector3(-31.6f, 4.25f, 0.05f), 88f, crouched: false, boosted: true, site: "A");
                    }
                    else
                    {
                        PlaceChallengeBot(enemies[0], new Vector3(-23.1f, -2.85f, 82.55f), 88f, crouched: true, boosted: true, site: "B");
                        PlaceChallengeBot(enemies[1], new Vector3(-29.1f, -4.75f, 95.55f), 25f, crouched: false, boosted: true, site: "B");
                    }
                }
            }
            else if (kind == "postplant_rush_defuse")
            {
                SetupMultiMapPostPlantChallenge(gs, lay, site,
                    atkCoverA: new Vector3(-16.6f, 1.20f, 4.05f), atkYawA: -145f,
                    atkCoverB: new Vector3(-23.1f, -2.85f, 83.55f), atkYawB: -155f,
                    defStartA: new Vector3(1.9f, 0.20f, 2.55f), defYawA: -78f,
                    defStartB: new Vector3(-8.6f, -2.85f, 82.55f), defYawB: -88f);
            }
            else if (kind == "enemy_flash_push")
            {
                Vector3 pPos = site == "B" ? SafeFloor(new Vector3(-7.6f, -2.85f, 82.55f)) : SafeFloor(new Vector3(2.4f, 0.20f, 3.05f));
                float pYaw = site == "B" ? -88f : -75f;
                gs.Respawn(pPos, pYaw);
                EquipPlayerWeaponAndShield(WeaponKind.Vandal, 50);
                Vector3 e0 = site == "B" ? new Vector3(-18.6f, -2.85f, 82.55f) : new Vector3(-5.6f, 0.20f, 3.55f);
                Vector3 e1 = site == "B" ? new Vector3(-29.1f, -4.75f, 92.55f) : new Vector3(-21.6f, 1.20f, -1.95f);
                if (enemies.Count >= 1)
                {
                    PlaceChallengeBot(enemies[0], e0, 88f, crouched: false, boosted: true, site: site);
                    enemies[0].EnemyFlashCharges = 1;
                    enemies[0].EnemyFlashCooldown = 0.12f;
                }
                if (enemies.Count >= 2)
                    PlaceChallengeBot(enemies[1], e1, 88f, crouched: false, boosted: false, site: site);
            }
            return true;
        }

        if (ActiveMapKey == "bind")
        {
            if (kind == "crossfire_heavy")
            {
                Vector3 pPos = site == "B" ? SafeFloor(new Vector3(6.55f, 2.40f, 23.35f)) : SafeFloor(new Vector3(62.05f, -0.40f, 30.85f));
                float pYaw = site == "B" ? -4f : 12f;
                gs.Respawn(pPos, pYaw);
                EquipPlayerWeaponAndShield(WeaponKind.Vandal, 50);
                if (enemies.Count >= 2)
                {
                    if (site == "B")
                    {
                        PlaceChallengeBot(enemies[0], new Vector3(-18.95f, 0.40f, 7.85f), 98f, crouched: false, boosted: true, site: "B");
                        PlaceChallengeBot(enemies[1], new Vector3(1.05f, 0.40f, 0.85f), 168f, crouched: false, boosted: true, site: "B");
                    }
                    else
                    {
                        PlaceChallengeBot(enemies[0], new Vector3(69.05f, 0.85f, -10.15f), 174f, crouched: false, boosted: true, site: "A");
                        PlaceChallengeBot(enemies[1], new Vector3(56.05f, -0.40f, 15.85f), 108f, crouched: false, boosted: true, site: "A");
                    }
                }
            }
            else if (kind == "deep_corner_heavy")
            {
                // Bind Hookah Window Curveball + Sill Jump-Vault & Drop Clear!
                Vector3 pPos = site == "B" ? SafeFloor(new Vector3(6.05f, 2.40f, 22.35f)) : SafeFloor(new Vector3(63.05f, -1.60f, 28.85f));
                float pYaw = site == "B" ? -5f : 10f;
                gs.Respawn(pPos, pYaw);
                EquipPlayerWeaponAndShield(WeaponKind.Vandal, 50);
                if (enemies.Count >= 2)
                {
                    if (site == "B")
                    {
                        PlaceChallengeBot(enemies[0], new Vector3(5.05f, 0.85f, 13.85f), 178f, crouched: true, boosted: true, site: "B");
                        PlaceChallengeBot(enemies[1], new Vector3(1.05f, 0.40f, 0.85f), 165f, crouched: false, boosted: true, site: "B");
                    }
                    else
                    {
                        PlaceChallengeBot(enemies[0], new Vector3(58.05f, -0.40f, 16.85f), 130f, crouched: true, boosted: true, site: "A");
                        PlaceChallengeBot(enemies[1], new Vector3(69.05f, 0.85f, -10.15f), 174f, crouched: false, boosted: true, site: "A");
                    }
                }
            }
            else if (kind == "postplant_rush_defuse")
            {
                SetupMultiMapPostPlantChallenge(gs, lay, site,
                    atkCoverA: new Vector3(70.05f, -1.60f, 17.35f), atkYawA: 32f,
                    atkCoverB: new Vector3(4.55f, 0.40f, 5.85f), atkYawB: -35f,
                    defStartA: new Vector3(63.05f, -1.60f, 25.85f), defYawA: 18f,
                    defStartB: new Vector3(5.55f, 2.40f, 21.85f), defYawB: -6f);
            }
            else if (kind == "enemy_flash_push")
            {
                Vector3 pPos = site == "B" ? SafeFloor(new Vector3(5.55f, 2.40f, 21.85f)) : SafeFloor(new Vector3(64.05f, -1.60f, 24.85f));
                float pYaw = site == "B" ? -4f : 15f;
                gs.Respawn(pPos, pYaw);
                EquipPlayerWeaponAndShield(WeaponKind.Vandal, 50);
                Vector3 e0 = site == "B" ? new Vector3(4.55f, 0.85f, 12.85f) : new Vector3(67.05f, -1.60f, 15.85f);
                Vector3 e1 = site == "B" ? new Vector3(1.05f, 0.40f, 0.85f) : new Vector3(74.05f, -1.60f, 4.85f);
                if (enemies.Count >= 1)
                {
                    PlaceChallengeBot(enemies[0], e0, 178f, crouched: false, boosted: true, site: site);
                    enemies[0].EnemyFlashCharges = 1;
                    enemies[0].EnemyFlashCooldown = 0.12f;
                }
                if (enemies.Count >= 2)
                    PlaceChallengeBot(enemies[1], e1, 175f, crouched: false, boosted: false, site: site);
            }
            return true;
        }

        if (ActiveMapKey == "haven")
        {
            if (kind == "crossfire_heavy")
            {
                Vector3 pPos = site == "A" ? SafeFloor(new Vector3(14.05f, -0.35f, -89.85f))
                    : site == "B" ? SafeFloor(new Vector3(12.05f, 0.50f, -42.85f))
                    : SafeFloor(new Vector3(24.55f, -1.00f, -1.35f));
                float pYaw = site == "C" ? -96f : -90f;
                gs.Respawn(pPos, pYaw);
                EquipPlayerWeaponAndShield(WeaponKind.Vandal, 50);
                var spots = lay.EnemyDefSpots[site];
                if (enemies.Count >= 1) PlaceChallengeBot(enemies[0], spots[0].Pos, spots[0].Yaw, false, true, site);
                if (enemies.Count >= 2) PlaceChallengeBot(enemies[1], spots[2].Pos, spots[2].Yaw, false, true, site);
            }
            else if (kind == "deep_corner_heavy")
            {
                Vector3 pPos = site == "A" ? SafeFloor(new Vector3(13.05f, -0.35f, -89.85f))
                    : site == "B" ? SafeFloor(new Vector3(9.55f, 1.00f, -42.85f))
                    : SafeFloor(new Vector3(17.05f, -0.35f, 1.15f));
                gs.Respawn(pPos, -90f);
                EquipPlayerWeaponAndShield(WeaponKind.Vandal, 50);
                var spots = lay.EnemyDefSpots[site];
                if (site == "B")
                {
                    // On Haven B, spots[0] is B Left Corner (-6.95,-46.85) and spots[2] is B Right Gong (-8.50,-38.60) (spots[1] is open doorway!)
                    if (enemies.Count >= 1) PlaceChallengeBot(enemies[0], spots[0].Pos, spots[0].Yaw, true, true, site);
                    if (enemies.Count >= 2) PlaceChallengeBot(enemies[1], spots[2].Pos, spots[2].Yaw, false, true, site);
                }
                else
                {
                    if (enemies.Count >= 1) PlaceChallengeBot(enemies[0], spots[1].Pos, spots[1].Yaw, true, true, site);
                    if (enemies.Count >= 2) PlaceChallengeBot(enemies[1], spots[0].Pos, spots[0].Yaw, false, true, site);
                }
            }
            else if (kind == "postplant_rush_defuse")
            {
                Vector3 spkPos = SafeFloor(lay.PlantSpots[site][0]);
                PlaceSpikeOnFloor(spkPos, site, byPlayer: IsAttacker);
                PhaseTimeLeft = IsAttacker ? 25.0f : 34.0f;
                if (IsAttacker)
                {
                    Vector3 pCov = site == "A" ? SafeFloor(new Vector3(1.05f, 1.00f, -89.85f))
                        : site == "B" ? SafeFloor(new Vector3(1.05f, 1.00f, -42.85f))
                        : SafeFloor(new Vector3(3.05f, 0.00f, 1.65f));
                    gs.Respawn(pCov, -90f);
                    EquipPlayerWeaponAndShield(WeaponKind.Vandal, 50);
                    SpawnChallengeRetakeSmokeOnSpike(spkPos);
                    enemyDefuseProgress = 1.90f;
                    enemyDefuseCheckpoint = 0f;
                    if (enemies.Count >= 1)
                    {
                        PlaceChallengeBot(enemies[0], spkPos + new Vector3(-0.45f, 0f, 0f), 90f, true, true, site);
                        PlanBotPath(enemies[0], spkPos);
                    }
                    if (enemies.Count >= 2)
                    {
                        PlaceChallengeBot(enemies[1], lay.DefSiteSpawns[site][0], 90f, false, false, site);
                        enemies[1].WaitTimer = 5.20f;
                        PlanBotPath(enemies[1], spkPos);
                    }
                }
                else
                {
                    Vector3 pStart = site == "A" ? SafeFloor(new Vector3(-13.95f, 1.00f, -76.85f))
                        : site == "B" ? SafeFloor(new Vector3(-13.95f, 1.00f, -54.85f))
                        : SafeFloor(new Vector3(-13.95f, 1.00f, -15.35f));
                    float pYaw = site == "C" ? 145f : 25f;
                    gs.Respawn(pStart, pYaw);
                    EquipPlayerWeaponAndShield(WeaponKind.Vandal, 50);
                    var holds = lay.EnemyPostPlantHolds[site];
                    if (enemies.Count >= 1) PlaceChallengeBot(enemies[0], holds[0].Pos, holds[0].Yaw, false, true, site);
                    if (enemies.Count >= 2) PlaceChallengeBot(enemies[1], holds[1].Pos, holds[1].Yaw, false, true, site);
                }
            }
            else if (kind == "enemy_flash_push")
            {
                Vector3 pPos = site == "A" ? SafeFloor(new Vector3(11.05f, -0.35f, -89.85f))
                    : site == "B" ? SafeFloor(new Vector3(10.05f, 1.00f, -42.85f))
                    : SafeFloor(new Vector3(14.55f, -0.35f, 1.15f));
                gs.Respawn(pPos, -90f);
                EquipPlayerWeaponAndShield(WeaponKind.Vandal, 50);
                Vector3 e0 = site == "A" ? new Vector3(1.05f, 1.00f, -89.85f)
                    : site == "B" ? new Vector3(0.05f, 1.00f, -42.85f)
                    : new Vector3(4.55f, 0.00f, 1.65f);
                if (enemies.Count >= 1)
                {
                    PlaceChallengeBot(enemies[0], e0, 90f, false, true, site);
                    enemies[0].EnemyFlashCharges = 1;
                    enemies[0].EnemyFlashCooldown = 0.12f;
                }
                if (enemies.Count >= 2)
                {
                    var spots = lay.EnemyDefSpots[site];
                    PlaceChallengeBot(enemies[1], spots[0].Pos, spots[0].Yaw, false, false, site);
                }
            }
            return true;
        }
        return false;
    }

    void SetupMultiMapPostPlantChallenge(
        GameSession gs, MapTacticalLayout lay, string site,
        Vector3 atkCoverA, float atkYawA, Vector3 atkCoverB, float atkYawB,
        Vector3 defStartA, float defYawA, Vector3 defStartB, float defYawB)
    {
        Vector3 spkPos = SafeFloor(lay.PlantSpots[site][0]);
        PlaceSpikeOnFloor(spkPos, site, byPlayer: IsAttacker);
        PhaseTimeLeft = IsAttacker ? 25.0f : 34.0f;

        if (IsAttacker)
        {
            Vector3 pCov = SafeFloor(site == "B" ? atkCoverB : atkCoverA);
            gs.Respawn(pCov, site == "B" ? atkYawB : atkYawA);
            EquipPlayerWeaponAndShield(WeaponKind.Vandal, 50);
            SpawnChallengeRetakeSmokeOnSpike(spkPos);
            enemyDefuseProgress = 1.90f;
            enemyDefuseCheckpoint = 0f;
            if (enemies.Count >= 1)
            {
                PlaceChallengeBot(enemies[0], spkPos + new Vector3(0.35f, 0f, -0.35f), 90f, true, true, site);
                PlanBotPath(enemies[0], spkPos);
            }
            if (enemies.Count >= 2)
            {
                PlaceChallengeBot(enemies[1], lay.DefSiteSpawns[site][0], 90f, false, false, site);
                enemies[1].WaitTimer = 5.20f;
                PlanBotPath(enemies[1], spkPos);
            }
        }
        else
        {
            Vector3 pStart = SafeFloor(site == "B" ? defStartB : defStartA);
            gs.Respawn(pStart, site == "B" ? defYawB : defYawA);
            EquipPlayerWeaponAndShield(WeaponKind.Vandal, 50);
            var holds = lay.EnemyPostPlantHolds[site];
            if (enemies.Count >= 1) PlaceChallengeBot(enemies[0], holds[0].Pos, holds[0].Yaw, false, true, site);
            if (enemies.Count >= 2) PlaceChallengeBot(enemies[1], holds[1].Pos, holds[1].Yaw, false, true, site);
        }
    }

    void SpawnChallengeRetakeSmokeOnSpike(Vector3 spkPos)
    {
        var enemyDefuseSmoke = SmokeVolume.Sphere(spkPos + new Vector3(0f, 1.45f, 0f), radius: 3.55f,
            start: G.Now - 0.35f, duration: 6.10f, form: 0.35f, fade: 0.45f, label: "Enemy · Retake Defuse Smoke");
        G.AddSmoke(enemyDefuseSmoke);
        if (smokeFog != null)
            smokeFog.Tints[enemyDefuseSmoke] = new Color(0.40f, 0.42f, 0.54f);
        var defSmokeFx = SmokeFx.Sphere(G, enemyDefuseSmoke, TacticalSmokeLook, quality: 1).WithRing(spkPos, 3.55f);
        defSmokeFx.SetProcess(false);
        G.World.AddChild(defSmokeFx);
        defSmokeFx.Tick(G.Now);
        activeSmokeFxs.Add(defSmokeFx);
    }

    Vector3 SafeDirectFloor(Vector3 raw)
    {
        float gnd = Collision.Ground(new Vector3(raw.X, raw.Y + 1.85f, raw.Z), G.Solid);
        if (float.IsFinite(gnd) && Mathf.Abs(gnd - raw.Y) <= 1.65f)
        {
            var cand = new Vector3(raw.X, gnd, raw.Z);
            if (!Collision.Blocked(cand + new Vector3(0f, 0.25f, 0f), cand + new Vector3(0f, 1.65f, 0f), G.Solid)
                && !Collision.Blocked(cand + new Vector3(-0.26f, 0.85f, 0f), cand + new Vector3(0.26f, 0.85f, 0f), G.Solid)
                && !Collision.Blocked(cand + new Vector3(0f, 0.85f, -0.26f), cand + new Vector3(0f, 0.85f, 0.26f), G.Solid))
                return cand;
        }
        return SafeFloor(raw);
    }

    void SetupLotusRevolvingDoorFlankChallenge(GameSession gs)
    {
        foreach (var al in allies)
        {
            if (IsBotAlive(al)) { al.CountedDeath = true; al.Body.Hp = 0; al.Body.Visible = false; al.Body.Free(); }
        }
        allies.Clear();
        while (enemies.Count > 2)
        {
            var extra = enemies[^1];
            if (GodotObject.IsInstanceValid(extra.Body)) extra.Body.Free();
            enemies.RemoveAt(enemies.Count - 1);
        }
        gs.AgentResetDoorToClosed();
        RemoveBuyPhaseBarriers();
        AuditRoundEconomyAtBarrierDrop();
        Phase = MatchPhase.RoundActive;
        PhaseTimeLeft = 45.0f;

        // Player starts in A Tree (1.35, 0.0, 17.80) north of closed RevolvingDoor (2.00, 0.00, 20.75) with friendly Dropped Spike sealed behind the door at (2.25, 0.15, 21.65)!
        gs.Respawn(SafeFloor(new Vector3(1.35f, 0f, 17.80f)), 180f);
        EquipPlayerWeaponAndShield(WeaponKind.Vandal, 50);
        HasSpike = false;
        FriendlySpikeDropped = true;
        DroppedSpikePos = SafeDirectFloor(new Vector3(2.25f, 0.15f, 21.65f));
        SpawnDroppedSpikeVisual(DroppedSpikePos);
        if (enemies.Count >= 1) PlaceChallengeBot(enemies[0], new Vector3(4.2f, 0f, 4.6f), 175f, false, true, "A");
        if (enemies.Count >= 2) PlaceChallengeBot(enemies[1], new Vector3(1.8f, 0f, -2.5f), 175f, false, false, "A");
    }

    // Quarantined Gate V31-2 Unseen 4-Map 3D Navigation + Elevation Pitch Pre-Aim + Sill Jump + RevolvingDoor Setup
    // Uses authentic in-game Dropped Friendly Spike on Attack so Agent receives ZERO external GoalSpec or TaskIntent!
    void ApplyEvalNav3DScenarioIfConfigured(GameSession gs)
    {
        if (string.IsNullOrWhiteSpace(spec.EvalNav3DScenario) || RoundsPlayedInEpisode > 0) return;

        foreach (var al in allies)
        {
            if (IsBotAlive(al)) { al.CountedDeath = true; al.Body.Hp = 0; al.Body.Visible = false; al.Body.Free(); }
        }
        allies.Clear();

        RemoveBuyPhaseBarriers();
        AuditRoundEconomyAtBarrierDrop();
        Phase = MatchPhase.RoundActive;
        PhaseTimeLeft = 52.0f;
        spec.MaxRoundsToPlay = 1;
        spec.SettlementS = 0.35f;
        gs.AgentResetDoorToClosed();

        // Parse compact internal eval spec: "sx,sy,sz,syaw|gx,gy,gz|ex,ey,ez" (quarantined to C# setup only, NEVER exposed to Agent!)
        var parts = spec.EvalNav3DScenario!.Split('|');
        if (parts.Length >= 2)
        {
            var sVals = parts[0].Split(',').Select(v => float.Parse(v, System.Globalization.CultureInfo.InvariantCulture)).ToArray();
            var gVals = parts[1].Split(',').Select(v => float.Parse(v, System.Globalization.CultureInfo.InvariantCulture)).ToArray();
            var sPos = SafeDirectFloor(new Vector3(sVals[0], sVals[1], sVals[2]));
            var gPos = SafeDirectFloor(new Vector3(gVals[0], gVals[1], gVals[2]));
            float sYaw = sVals.Length >= 4 ? sVals[3] : 0f;

            gs.Respawn(sPos, sYaw);
            EquipPlayerWeaponAndShield(WeaponKind.Vandal, 50);

            // Render authentic player-visible friendly Dropped Spike at gPos so Agent navigates purely from screen/minimap!
            HasSpike = false;
            FriendlySpikeDropped = true;
            DroppedSpikePos = gPos;
            SpawnDroppedSpikeVisual(DroppedSpikePos);
            nav3DTargetWorld = gPos;
            nav3DMinHorizDist = FlatDist(sPos, gPos);
            nav3DMinVertDist = Mathf.Abs(sPos.Y - gPos.Y);
            Nav3DStrictArrived = false;

            // Place passive sentinel enemy bots at 3D elevated/depressed angles to audit 3D headshot-line pitch pre-aim error (<= 4.0°)!
            while (enemies.Count > 1)
            {
                var extra = enemies[^1];
                if (GodotObject.IsInstanceValid(extra.Body)) extra.Body.Free();
                enemies.RemoveAt(enemies.Count - 1);
            }
            if (enemies.Count >= 1)
            {
                if (parts.Length >= 3)
                {
                    var eVals = parts[2].Split(',').Select(v => float.Parse(v, System.Globalization.CultureInfo.InvariantCulture)).ToArray();
                    var ePos = SafeDirectFloor(new Vector3(eVals[0], eVals[1], eVals[2]));
                    PlaceChallengeBot(enemies[0], ePos, 0f, crouched: false, boosted: false, site: "A");
                }
                else
                {
                    var farPos = CurrentLayout is { } layDef ? layDef.DefSpawns[0] : new Vector3(-53.8f, -0.95f, 7.8f);
                    PlaceChallengeBot(enemies[0], SafeFloor(farPos), 0f, crouched: false, boosted: false, site: "B");
                }
                enemies[0].Path = null;
                enemies[0].WaitTimer = 999f; // Non-firing passive sentinel for pure Gate V31-2 navigation + 3D pitch pre-aim evaluation!
            }
        }
    }

    object BuildMultiMap3DAuditSummary() => new
    {
        active_map_key = ActiveMapKey,
        active_sites = ActiveMapSites(),
        doors_toggled_by_player = DoorsToggledByPlayer,
        door_pass_throughs_by_player = DoorPassThroughsByPlayer,
        hookah_window_vaults_by_player = HookahWindowVaultsByPlayer,
        player_jump_events = PlayerJumpEvents,
        nav3d_strict_arrived = Nav3DStrictArrived,
        nav3d_min_horiz_dist = Math.Round(nav3DMinHorizDist, 3),
        nav3d_min_vert_dist = Math.Round(nav3DMinVertDist, 3),
        first_contact_3d_pitch_errors_deg = firstContact3DPitchErrors.Select(x => Math.Round(x, 3)).ToArray(),
        mean_3d_pitch_error_deg = firstContact3DPitchErrors.Count > 0
            ? Math.Round(firstContact3DPitchErrors.Average(), 3)
            : (double?)null,
    };
}
