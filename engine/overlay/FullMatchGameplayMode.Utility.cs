using Godot;
using CaValAim.Core;
using CaValAim.Game;
using CaValAim.Game.Bots;
using CaValAim.Game.Fx;
using CaValAim.Modes;

namespace CaValAim.AgentLab;

public sealed partial class FullMatchGameplayMode
{
    // Fixed-Hero Tactical Utility Look (Soft Violet-Slate Smoke so its projectile/rim never mimics electric-cyan Enemy FlashOrb!)
    static readonly SmokeLook TacticalSmokeLook = new(
        Color.Color8(146, 138, 192),
        Color.Color8(28, 24, 52),
        Color.Color8(172, 136, 255),
        Color.Color8(182, 144, 255),
        Density: 3.55f,
        Swirl: 0.09f
    );

    sealed class ActivePlayerCurveball
    {
        public required Curveball Flash;
        public FlashOrb? VisualOrb;
    }

    sealed class ActiveMollyProjectile
    {
        public Vector3 Pos;
        public Vector3 Vel;
        public float Age;
        public DuelistVisual? Vis;
    }

    sealed class ActiveMollyZone
    {
        public Vector3 Center;
        public float Radius = 3.40f;
        public float Age;
        public float Duration = 4.50f;
        public MeshInstance3D? Disc;
        public MeshInstance3D? Ring;
        public ShaderMaterial? RingMat;
        public DuelistVisual? CoreVis;
    }

    sealed class ActiveEnemyFlash
    {
        public required MatchNpcBot Thrower;
        public Vector3 StartPos;
        public Vector3 ApexPos;
        public Vector3 PopPos;
        public Vector3 SwingTarget;
        public float Age;
        public float Fuse = 0.65f;
        public FlashOrb? Orb;
        public DuelistVisual? ExtraGlow;
        public bool Popped;
    }

    // Player Utility Charges (C = Smoke max 1 [$150], Q = Molly max 1 [$200], E = Curveball max 2 [1 free signature + 1 $250])
    public int SmokeCharges { get; private set; }
    public int MollyCharges { get; private set; }
    public int FlashCharges { get; private set; }

    int keptSmokeCharges;
    int keptMollyCharges;
    int keptExtraFlashCharges;
    int roundStartInvalidBuySnapshot;

    int lastUtilityCmdApplied;
    int pendingUtilityCastKind; // 1=Smoke C, 2=Curveball Left E, 3=Curveball Right E, 4=Molly Q
    float abilityWindupLeft;
    float gunReequipAnimLeft;
    float utilityCooldownLeft;
    Vector3 latchedCastAimDir = Vector3.Forward;

    SmokeScreenFog? smokeFog;
    readonly List<SmokeFx> activeSmokeFxs = new();
    readonly List<ActivePlayerCurveball> activeCurveballs = new();
    readonly List<FlashOrb> activeDetonatingOrbs = new();
    readonly List<ActiveMollyProjectile> activeMollyProjectiles = new();
    readonly List<ActiveMollyZone> activeMollyZones = new();
    readonly List<ActiveEnemyFlash> activeEnemyFlashes = new();

    // Quarantined Factual Gate V30-2 / V30-3 / V30-4 Audit Counters
    public int PlayerSmokesCast { get; private set; }
    public int PlayerFlashesCast { get; private set; }
    public int PlayerMolliesCast { get; private set; }
    public int AttackUtilitiesCast { get; private set; }
    public int DefenseUtilitiesCast { get; private set; }
    public int EnemiesFlashedCount { get; private set; }
    public int EnemiesFlushedByMolly { get; private set; }
    public int MollyKills { get; private set; }
    public float MollyEnemyDamageDealt { get; private set; }

    public float TeamMollyDamage { get; private set; }
    public float SelfMollyDamage { get; private set; }
    public int TeamFullFlashes { get; private set; }
    public int SelfFullFlashes { get; private set; }
    public int OpenSightlineUtilityDeaths { get; private set; }

    public int EnemyFlashesThrown { get; private set; }
    public int EnemyFlashesThreateningPlayer { get; private set; }
    public int EnemyFlashesDodgedByPlayer { get; private set; }
    public int EnemyFlashesPartialPlayer { get; private set; }
    public int EnemyFlashesFullBlindedPlayer { get; private set; }

    bool ChallengeOrUtilityActive => config.IsUtilityMatch || !string.IsNullOrWhiteSpace(spec.UtilityChallengeKind);

    void ResetUtilityMatchCounters()
    {
        PlayerSmokesCast = PlayerFlashesCast = PlayerMolliesCast = 0;
        AttackUtilitiesCast = DefenseUtilitiesCast = 0;
        EnemiesFlashedCount = EnemiesFlushedByMolly = MollyKills = 0;
        MollyEnemyDamageDealt = 0f;
        TeamMollyDamage = SelfMollyDamage = 0f;
        TeamFullFlashes = SelfFullFlashes = OpenSightlineUtilityDeaths = 0;
        EnemyFlashesThrown = EnemyFlashesThreateningPlayer = 0;
        EnemyFlashesDodgedByPlayer = EnemyFlashesPartialPlayer = EnemyFlashesFullBlindedPlayer = 0;

        keptSmokeCharges = 0;
        keptMollyCharges = 0;
        keptExtraFlashCharges = 0;
    }

    void WipeUtilityChargesOnSideReset(bool isOvertime = false)
    {
        keptSmokeCharges = 0;
        keptMollyCharges = 0;
        keptExtraFlashCharges = 0;
        SmokeCharges = 0;
        MollyCharges = 0;
        FlashCharges = config.IsUtilityMatch ? 1 : 0;
    }

    void ClearUtilityRoundEntities()
    {
        G.ClearSmokes();
        if (G is GameSession gs)
        {
            gs.SetAbilityInHand(false, 0f);
            gs.Blind.Reset();
        }
        smokeFog?.Tints.Clear();

        foreach (var fx in activeSmokeFxs)
            if (GodotObject.IsInstanceValid(fx)) fx.Free();
        activeSmokeFxs.Clear();

        foreach (var cb in activeCurveballs)
        {
            cb.Flash.FreeVisual();
            if (cb.VisualOrb != null && GodotObject.IsInstanceValid(cb.VisualOrb)) cb.VisualOrb.Free();
        }
        activeCurveballs.Clear();

        foreach (var orb in activeDetonatingOrbs)
            if (GodotObject.IsInstanceValid(orb)) orb.Free();
        activeDetonatingOrbs.Clear();

        foreach (var mp in activeMollyProjectiles)
            if (mp.Vis != null && GodotObject.IsInstanceValid(mp.Vis)) mp.Vis.Free();
        activeMollyProjectiles.Clear();

        foreach (var mz in activeMollyZones)
            FreeMollyZoneVisuals(mz);
        activeMollyZones.Clear();

        foreach (var ef in activeEnemyFlashes)
        {
            if (ef.Orb != null && GodotObject.IsInstanceValid(ef.Orb)) ef.Orb.Free();
            if (ef.ExtraGlow != null && GodotObject.IsInstanceValid(ef.ExtraGlow)) ef.ExtraGlow.Free();
        }
        activeEnemyFlashes.Clear();

        pendingUtilityCastKind = 0;
        abilityWindupLeft = 0f;
        gunReequipAnimLeft = 0f;
        utilityCooldownLeft = 0f;
        lastUtilityCmdApplied = 0;
    }

    static void FreeMollyZoneVisuals(ActiveMollyZone mz)
    {
        if (mz.Disc != null && GodotObject.IsInstanceValid(mz.Disc)) mz.Disc.Free();
        if (mz.Ring != null && GodotObject.IsInstanceValid(mz.Ring)) mz.Ring.Free();
        if (mz.CoreVis != null && GodotObject.IsInstanceValid(mz.CoreVis)) mz.CoreVis.Free();
        mz.Disc = null;
        mz.Ring = null;
        mz.CoreVis = null;
    }

    void EnsureSmokeFogNode()
    {
        if (!ChallengeOrUtilityActive) return;
        if (smokeFog == null || !GodotObject.IsInstanceValid(smokeFog))
        {
            SmokeAssets.ReadLighting(G.World);
            smokeFog = SmokeScreenFog.Create(G);
            smokeFog.SetProcess(false);
            G.World.AddChild(smokeFog);
        }
    }

    void InitRoundUtilityState()
    {
        roundStartInvalidBuySnapshot = InvalidOrRedundantBuyAttempts;
        EnsureSmokeFogNode();

        if (!config.IsUtilityMatch)
        {
            SmokeCharges = 0;
            MollyCharges = 0;
            FlashCharges = 0;
            return;
        }

        // Persist unused purchased utility across rounds + grant 1 free signature Phoenix Curveball charge every round!
        SmokeCharges = Math.Clamp(spec.StartSmokeCharges ?? keptSmokeCharges, 0, 1);
        MollyCharges = Math.Clamp(spec.StartMollyCharges ?? keptMollyCharges, 0, 1);
        FlashCharges = Math.Clamp(spec.StartFlashCharges ?? (1 + keptExtraFlashCharges), 0, 2);
    }

    void ApplyUtilityBuyCommand(int buySlot)
    {
        if (!config.IsUtilityMatch)
        {
            InvalidOrRedundantBuyAttempts++;
            return;
        }
        switch (buySlot)
        {
            case 6: // Smoke C ($150, max 1)
                if (SmokeCharges >= 1 || MyCredits < 150) { InvalidOrRedundantBuyAttempts++; return; }
                MyCredits -= 150;
                SmokeCharges = 1;
                keptSmokeCharges = 1;
                ValidBuysExecuted++;
                break;
            case 7: // HotHands Molly Q ($200, max 1)
                if (MollyCharges >= 1 || MyCredits < 200) { InvalidOrRedundantBuyAttempts++; return; }
                MyCredits -= 200;
                MollyCharges = 1;
                keptMollyCharges = 1;
                ValidBuysExecuted++;
                break;
            case 8: // 2nd Curveball E ($250, max 2)
                if (FlashCharges >= 2 || MyCredits < 250) { InvalidOrRedundantBuyAttempts++; return; }
                MyCredits -= 250;
                FlashCharges++;
                keptExtraFlashCharges = Math.Clamp(FlashCharges - 1, 0, 1);
                ValidBuysExecuted++;
                break;
            default:
                InvalidOrRedundantBuyAttempts++;
                break;
        }
    }

    void ApplyUtilityChallengeSetupIfConfigured()
    {
        if (!ChallengeOrUtilityActive) return;
        string kind = (spec.UtilityChallengeKind ?? "").Trim().ToLowerInvariant();

        if (kind == "")
        {
            // Standard BO24 Utility Match: 1 lead enemy defender/retaker carries 1 tactical corner FlashOrb in ~40% of rounds
            if (config.IsUtilityMatch && enemies.Count > 0 && ((RoundNumber + MyScore + EnemyScore) % 5 is 1 or 3))
            {
                enemies[0].EnemyFlashCharges = 1;
                enemies[0].EnemyFlashCooldown = 1.2f;
            }
            return;
        }

        // In targeted single-round Gate V30-3 A/B challenge episodes, equip v30 with full kit if credits were default/custom
        if (config.IsUtilityMatch && RoundsPlayedInEpisode == 0)
        {
            if (!spec.StartSmokeCharges.HasValue) { SmokeCharges = 1; keptSmokeCharges = 1; }
            if (!spec.StartMollyCharges.HasValue) { MollyCharges = 1; keptMollyCharges = 1; }
            if (!spec.StartFlashCharges.HasValue) { FlashCharges = 2; keptExtraFlashCharges = 1; }
        }

        var gs = (GameSession)G;
        if (TryApplyMultiMapUtilityChallenge(gs, kind)) return;
        string site = npcAttackTargetSite == "B" ? "B" : "A";

        if (kind is "crossfire_heavy" or "deep_corner_heavy")
        {
            // Focused 1v2 pre-choke tactical utility isolation challenges (eliminates 3v2 NPC meat-shield variance across paired v29 vs v30 seeds)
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

            EquipPlayerWeaponAndShield(RoundStartCredits >= 3900 ? WeaponKind.Vandal : (RoundStartWeapon == WeaponKind.Classic ? WeaponKind.Vandal : RoundStartWeapon), 50);
            if (RoundStartCredits >= 3900) MyCredits = Math.Max(0, RoundStartCredits - 3900);
            RemoveBuyPhaseBarriers();
            AuditRoundEconomyAtBarrierDrop();
            Phase = MatchPhase.RoundActive;
            PhaseTimeLeft = 42.0f;

            if (kind == "crossfire_heavy")
            {
                // Entrenched dual orthogonal crossfire rifles inside target site (neither visible from outer corridor; smoking East crossfire isolates clean 1v1!)
                Vector3 pPos = site == "B" ? SafeFloor(new Vector3(-56.2f, -0.95f, 26.2f)) : SafeFloor(new Vector3(-14.4f, 0f, 18.2f));
                float pYaw = site == "B" ? 6f : 8f;
                gs.Respawn(pPos, pYaw);
                EquipPlayerWeaponAndShield(WeaponKind.Vandal, 50);

                if (enemies.Count >= 2)
                {
                    if (site == "A")
                    {
                        PlaceChallengeBot(enemies[0], new Vector3(6.6f, 0f, -2.0f), -158f, crouched: false, boosted: true, site: "A");
                        PlaceChallengeBot(enemies[1], new Vector3(-4.8f, 0f, 5.8f), -95f, crouched: false, boosted: true, site: "A");
                    }
                    else
                    {
                        PlaceChallengeBot(enemies[0], new Vector3(-38.0f, -0.95f, 18.2f), -90f, crouched: false, boosted: true, site: "B");
                        PlaceChallengeBot(enemies[1], new Vector3(-50.6f, -0.95f, 18.2f), -135f, crouched: false, boosted: true, site: "B");
                    }
                }
            }
            else
            {
                // Deep 90-degree blind-corner crouched rifle/ambusher + site backup (Curveball corner-flash blinds camper for 1.5s!)
                Vector3 pPos = site == "B" ? SafeFloor(new Vector3(-56.4f, -0.95f, 25.4f)) : SafeFloor(new Vector3(-14.4f, 0f, 16.5f));
                float pYaw = site == "B" ? 8f : 10f;
                gs.Respawn(pPos, pYaw);
                EquipPlayerWeaponAndShield(WeaponKind.Vandal, 50);

                if (enemies.Count >= 2)
                {
                    if (site == "A")
                    {
                        PlaceChallengeBot(enemies[0], new Vector3(-8.4f, 0f, 6.8f), -96f, crouched: true, boosted: true, site: "A");
                        PlaceChallengeBot(enemies[1], new Vector3(6.6f, 0f, -2.0f), -158f, crouched: false, boosted: true, site: "A");
                    }
                    else
                    {
                        PlaceChallengeBot(enemies[0], new Vector3(-52.4f, -0.95f, 19.0f), -92f, crouched: true, boosted: true, site: "B");
                        PlaceChallengeBot(enemies[1], new Vector3(-38.4f, -0.95f, 18.2f), -92f, crouched: false, boosted: true, site: "B");
                    }
                }
            }
        }
        else if (kind == "postplant_rush_defuse")
        {
            // Post-plant high-pressure clutch (1v2):
            // - Attacker: Retaker smokes planted Spike (half-defused at 3.25s) and sticks defuse inside smoke -> pure gunplay cannot see inside smoke, whereas HotHands Molly Q burns & flushes defuser out of smoke!
            // - Defender: Spike planted on site, player approaching choke in 1v2 retake vs dual post-plant crossfire (Smoke C + Flash E enables defuse!)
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

            EquipPlayerWeaponAndShield(RoundStartCredits >= 3900 ? WeaponKind.Vandal : (RoundStartWeapon == WeaponKind.Classic ? WeaponKind.Vandal : RoundStartWeapon), 50);
            if (RoundStartCredits >= 3900) MyCredits = Math.Max(0, RoundStartCredits - 3900);
            RemoveBuyPhaseBarriers();
            AuditRoundEconomyAtBarrierDrop();
            Vector3 spkPos = site == "B"
                ? SafeFloor(new Vector3(-47.4f, -0.95f, 19.0f))
                : SafeFloor(IsAttacker ? new Vector3(-1.4f, 0f, 5.4f) : new Vector3(-1.2f, 0f, 5.0f));
            PlaceSpikeOnFloor(spkPos, site, byPlayer: IsAttacker);
            PhaseTimeLeft = IsAttacker ? 24.0f : 32.0f;

            // Keep 2 live enemies for crisp 1v2 tactical utility test
            while (enemies.Count > 2)
            {
                var extra = enemies[^1];
                if (GodotObject.IsInstanceValid(extra.Body)) extra.Body.Free();
                enemies.RemoveAt(enemies.Count - 1);
            }

            if (IsAttacker)
            {
                Vector3 pCov = site == "B" ? SafeFloor(new Vector3(-42.4f, -0.95f, 18.8f)) : SafeFloor(new Vector3(3.85f, 0f, 4.65f));
                float pYaw = site == "B" ? -88f : -96f;
                gs.Respawn(pCov, pYaw);
                EquipPlayerWeaponAndShield(WeaponKind.Vandal, 50);

                // Enemy retaker drops a 5.75s retake defuse SmokeVolume over the planted Spike (1.90s into 7.0s defuse -> 5.10s left):
                // pure gunplay cannot see inside the smoke before defuse finishes, whereas HotHands Molly Q burns & flushes defuser out into sight!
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

                enemyDefuseProgress = 1.90f;
                enemyDefuseCheckpoint = 0f;

                Vector3 ret0 = site == "B" ? new Vector3(-46.95f, -0.95f, 19.0f) : new Vector3(-1.00f, 0f, 5.40f);
                Vector3 ret1 = site == "B" ? new Vector3(-55.0f, -0.95f, 19.0f) : new Vector3(-9.8f, 0f, 6.6f);
                if (enemies.Count >= 1)
                {
                    PlaceChallengeBot(enemies[0], ret0, site == "B" ? 88f : 90f, crouched: true, boosted: true, site: site);
                    PlanBotPath(enemies[0], spkPos);
                }
                if (enemies.Count >= 2)
                {
                    PlaceChallengeBot(enemies[1], ret1, site == "B" ? 88f : 92f, crouched: false, boosted: false, site: site);
                    enemies[1].WaitTimer = 5.20f;
                    PlanBotPath(enemies[1], spkPos);
                }
            }
            else
            {
                Vector3 pStart = site == "B" ? SafeFloor(new Vector3(-56.4f, -0.95f, 22.8f)) : SafeFloor(new Vector3(-14.2f, 0f, 12.2f));
                float pYaw = site == "B" ? 6f : 12f;
                gs.Respawn(pStart, pYaw);
                EquipPlayerWeaponAndShield(WeaponKind.Vandal, 50);

                if (site == "A")
                {
                    if (enemies.Count >= 1) PlaceChallengeBot(enemies[0], new Vector3(6.6f, 0f, -2.0f), -158f, crouched: false, boosted: true, site: "A");
                    if (enemies.Count >= 2) PlaceChallengeBot(enemies[1], new Vector3(2.6f, 0f, 3.4f), -110f, crouched: false, boosted: true, site: "A");
                }
                else
                {
                    if (enemies.Count >= 1) PlaceChallengeBot(enemies[0], new Vector3(-38.2f, -0.95f, 18.2f), -90f, crouched: false, boosted: true, site: "B");
                    if (enemies.Count >= 2) PlaceChallengeBot(enemies[1], new Vector3(-49.2f, -0.95f, 18.8f), -92f, crouched: false, boosted: true, site: "B");
                }
            }
        }
        else if (kind == "enemy_flash_push")
        {
            // Focused 1v2 Anti-Flash Reflex Duel:
            // Enemy duelist stages behind choke corner with 1 electric-cyan FlashOrb, pops it into player's active sightline, and wide-swings!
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

            EquipPlayerWeaponAndShield(RoundStartCredits >= 3900 ? WeaponKind.Vandal : (RoundStartWeapon == WeaponKind.Classic ? WeaponKind.Vandal : RoundStartWeapon), 50);
            if (RoundStartCredits >= 3900) MyCredits = Math.Max(0, RoundStartCredits - 3900);
            RemoveBuyPhaseBarriers();
            AuditRoundEconomyAtBarrierDrop();
            Phase = MatchPhase.RoundActive;
            PhaseTimeLeft = 36.0f;

            if (site == "A")
            {
                Vector3 pPos = IsAttacker ? SafeFloor(new Vector3(-13.8f, 0f, 11.2f)) : SafeFloor(new Vector3(-1.6f, 0f, 4.8f));
                float pYaw = IsAttacker ? 22f : -94f;
                gs.Respawn(pPos, pYaw);
                EquipPlayerWeaponAndShield(WeaponKind.Vandal, 50);

                Vector3 e0Pos = IsAttacker ? new Vector3(-8.4f, 0f, 6.8f) : new Vector3(-14.2f, 0f, 11.6f);
                PlaceChallengeBot(enemies[0], e0Pos, IsAttacker ? -135f : 22f, crouched: false, boosted: true, site: "A");
                enemies[0].EnemyFlashCharges = 1;
                enemies[0].EnemyFlashCooldown = 0.12f;
                if (enemies.Count >= 2)
                {
                    PlaceChallengeBot(enemies[1], IsAttacker ? new Vector3(4.2f, 0f, 4.6f) : new Vector3(-14.4f, 0f, 16.5f), IsAttacker ? -95f : 12f, crouched: false, boosted: false, site: "A");
                    if (!IsAttacker)
                    {
                        enemies[1].WaitTimer = 2.40f;
                        PlanBotPath(enemies[1], SafeFloor(new Vector3(0.6f, 0f, 4.8f)));
                    }
                }
            }
            else
            {
                Vector3 pPos = IsAttacker ? SafeFloor(new Vector3(-56.6f, -0.95f, 23.4f)) : SafeFloor(new Vector3(-46.2f, -0.95f, 18.4f));
                float pYaw = IsAttacker ? 8f : -92f;
                gs.Respawn(pPos, pYaw);
                EquipPlayerWeaponAndShield(WeaponKind.Vandal, 50);

                Vector3 e0Pos = IsAttacker ? new Vector3(-52.4f, -0.95f, 19.0f) : new Vector3(-56.6f, -0.95f, 22.0f);
                PlaceChallengeBot(enemies[0], e0Pos, IsAttacker ? -115f : 12f, crouched: false, boosted: true, site: "B");
                enemies[0].EnemyFlashCharges = 1;
                enemies[0].EnemyFlashCooldown = 0.12f;
                if (enemies.Count >= 2)
                {
                    PlaceChallengeBot(enemies[1], IsAttacker ? new Vector3(-44.8f, -0.95f, 18.0f) : new Vector3(-55.8f, -0.95f, 26.0f), IsAttacker ? -92f : 12f, crouched: false, boosted: false, site: "B");
                    if (!IsAttacker)
                    {
                        enemies[1].WaitTimer = 2.40f;
                        PlanBotPath(enemies[1], SafeFloor(new Vector3(-47.4f, -0.95f, 18.8f)));
                    }
                }
            }
        }
    }

    void PlaceChallengeBot(MatchNpcBot bot, Vector3 rawPos, float yaw, bool crouched, bool boosted, string site)
    {
        var sf = SafeFloor(rawPos);
        bot.AssignedSite = site;
        bot.AnchorPos = sf;
        bot.HoldYaw = yaw;
        bot.Path = null;
        bot.PathIdx = 0;
        bot.WaitTimer = 0f;
        bot.HadLos = false;
        bot.BoostedChallengeReaction = boosted;
        bot.Body.Feet = sf;
        bot.Body.FacingYaw = yaw;
        bot.Body.Crouched = crouched;
        bot.Body.Velocity = Vector3.Zero;
        bot.Body._Process(1.0 / config.PhysicsHz);
    }

    bool IsPositionInActiveMolly(Vector3 feetPos)
    {
        foreach (var mz in activeMollyZones)
        {
            if (FlatDist(feetPos, mz.Center) <= mz.Radius + 0.15f && Mathf.Abs(feetPos.Y - mz.Center.Y) <= 2.25f)
                return true;
        }
        return false;
    }

    void AuditOpenSightlineUtilityDeath()
    {
        var gs = (GameSession)G;
        if (gs.AbilityInHand || abilityWindupLeft > 0f || pendingUtilityCastKind > 0)
            OpenSightlineUtilityDeaths++;
    }

    void TickVisualEffectsOnly(float dt)
    {
        if (!ChallengeOrUtilityActive) return;
        smokeFog?._Process(dt);
        for (int i = activeSmokeFxs.Count - 1; i >= 0; i--)
        {
            var fx = activeSmokeFxs[i];
            if (!GodotObject.IsInstanceValid(fx) || fx.IsQueuedForDeletion()) { activeSmokeFxs.RemoveAt(i); continue; }
            fx.Tick(G.Now);
        }
        for (int i = activeDetonatingOrbs.Count - 1; i >= 0; i--)
        {
            var orb = activeDetonatingOrbs[i];
            if (!GodotObject.IsInstanceValid(orb) || orb.IsQueuedForDeletion()) { activeDetonatingOrbs.RemoveAt(i); continue; }
            orb._Process(dt);
        }
    }

    void StepUtilitySystem(float dt)
    {
        if (!ChallengeOrUtilityActive) return;
        var gs = (GameSession)G;

        // 1. Decay bot flash-blind timers & clean up expired blind halos
        foreach (var b in allies.Concat(enemies))
        {
            if (b.BlindLeft > 0f)
            {
                b.BlindLeft = Mathf.Max(0f, b.BlindLeft - dt);
                if (IsBotAlive(b) && b.BlindHalo != null && GodotObject.IsInstanceValid(b.BlindHalo))
                {
                    b.BlindHalo.GlobalPosition = b.Body.Head + new Vector3(0f, 0.34f, 0f);
                    b.BlindHalo._Process(dt);
                }
                if (b.BlindLeft <= 0f || !IsBotAlive(b))
                {
                    b.BlindHalo?.Remove();
                    b.BlindHalo = null;
                }
            }
            else if (b.BlindHalo != null)
            {
                b.BlindHalo.Remove();
                b.BlindHalo = null;
            }
        }

        // 2. Player 11D Utility Activation & Fast Gun Re-Equip State Machine
        if (config.IsUtilityMatch)
            StepPlayerUtilityThrowAndReequip(gs, dt);

        // 3. Step active SmokeFx, Curveball FlashOrbs, HotHands Molly projectiles/zones, and Enemy FlashOrbs
        smokeFog?._Process(dt);

        for (int i = activeSmokeFxs.Count - 1; i >= 0; i--)
        {
            var fx = activeSmokeFxs[i];
            if (!GodotObject.IsInstanceValid(fx) || fx.IsQueuedForDeletion()) { activeSmokeFxs.RemoveAt(i); continue; }
            fx.Tick(G.Now);
        }

        StepPlayerCurveballs(gs, dt);
        StepMollyProjectilesAndZones(gs, dt);
        StepEnemyTacticalFlashes(gs, dt);

        for (int i = activeDetonatingOrbs.Count - 1; i >= 0; i--)
        {
            var orb = activeDetonatingOrbs[i];
            if (!GodotObject.IsInstanceValid(orb) || orb.IsQueuedForDeletion()) { activeDetonatingOrbs.RemoveAt(i); continue; }
            orb._Process(dt);
        }
    }

    void StepPlayerUtilityThrowAndReequip(GameSession gs, float dt)
    {
        utilityCooldownLeft = Mathf.Max(0f, utilityCooldownLeft - dt);

        if (abilityWindupLeft > 0f)
        {
            // Continuously track player's smooth 60Hz View.Forward right up to release!
            latchedCastAimDir = gs.View.Forward;
            abilityWindupLeft -= dt;
            if (abilityWindupLeft <= 0f && pendingUtilityCastKind > 0)
            {
                ExecuteUtilityRelease(gs, pendingUtilityCastKind, latchedCastAimDir);
                pendingUtilityCastKind = 0;
                // Immediately re-draw primary gun (0.28-0.34s crisp draw so rifle is ready BEFORE 0.60s Curveball pop!)
                gs.SetAbilityInHand(false, drawSeconds: 0.30f);
                gunReequipAnimLeft = 0.30f;
            }
        }
        else if (gunReequipAnimLeft > 0f)
        {
            gunReequipAnimLeft = Mathf.Max(0f, gunReequipAnimLeft - dt);
        }

        int uCmd = gs.AgentUtilityCommand;
        if (uCmd <= 0)
        {
            lastUtilityCmdApplied = 0;
            return;
        }
        if (uCmd == lastUtilityCmdApplied || !CanFireNow || IsPlanting || IsDefusing || gs.AbilityInHand || utilityCooldownLeft > 0f)
            return;

        lastUtilityCmdApplied = uCmd;
        bool hasCharge = uCmd switch
        {
            1 => SmokeCharges > 0,
            2 or 3 => FlashCharges > 0,
            4 => MollyCharges > 0,
            _ => false,
        };
        if (!hasCharge) return;

        // Consume charge & begin brief authentic ability equip/throw gesture
        switch (uCmd)
        {
            case 1:
                SmokeCharges--;
                keptSmokeCharges = SmokeCharges;
                PlayerSmokesCast++;
                abilityWindupLeft = 0.22f;
                break;
            case 2:
            case 3:
                FlashCharges--;
                keptExtraFlashCharges = Math.Clamp(FlashCharges - 1, 0, 1);
                PlayerFlashesCast++;
                abilityWindupLeft = 0.18f;
                break;
            case 4:
                MollyCharges--;
                keptMollyCharges = MollyCharges;
                PlayerMolliesCast++;
                abilityWindupLeft = 0.22f;
                break;
        }

        if (IsAttacker) AttackUtilitiesCast++;
        else DefenseUtilitiesCast++;

        pendingUtilityCastKind = uCmd;
        latchedCastAimDir = gs.View.Forward;
        utilityCooldownLeft = 0.72f;
        gs.SetAbilityInHand(true);
    }

    void ExecuteUtilityRelease(GameSession gs, int kind, Vector3 aimDir)
    {
        var dir = aimDir.LengthSquared() > 1e-4f ? aimDir.Normalized() : gs.View.Forward;
        var hand = PlayerUtility.HandPoint(G, dir);

        if (kind == 1) // C: Vision-Blocking Tactical Smoke (4.1m sphere, 15.0s, SeeThrough=1.5m)
        {
            var landFloor = SimulateSmokeLanding(hand, dir, out float flightSec);
            var vol = SmokeVolume.Sphere(landFloor + new Vector3(0f, 1.55f, 0f), radius: 4.1f,
                start: G.Now + flightSec, duration: 15.0f, form: 0.25f, fade: 0.50f, label: "Phoenix · Tactical Smoke");
            G.AddSmoke(vol);
            if (smokeFog != null)
                smokeFog.Tints[vol] = new Color(0.46f, 0.44f, 0.62f);

            var fx = SmokeFx.Sphere(G, vol, TacticalSmokeLook, quality: 1)
                .WithLead(hand, landFloor + new Vector3(0f, 0.35f, 0f), G.Now, G.Now + flightSec, drop: true, size: 0.17f)
                .WithRing(landFloor, 4.1f);
            fx.SetProcess(false);
            G.World.AddChild(fx);
            fx.Tick(G.Now);
            activeSmokeFxs.Add(fx);
        }
        else if (kind is 2 or 3) // E: Phoenix Curveball Left (2) / Right (3) (Fuse=0.60s, BlindMax=1.50s, ~80° bend)
        {
            int beforeCount = G.World.GetChildCount();
            var cb = new Curveball(G, hand, dir, right: (kind == 3), visual: true);
            FlashOrb? spawnedOrb = null;
            if (G.World.GetChildCount() > beforeCount)
            {
                spawnedOrb = G.World.GetChild(G.World.GetChildCount() - 1) as FlashOrb;
                spawnedOrb?.SetProcess(false);
            }
            activeCurveballs.Add(new ActivePlayerCurveball { Flash = cb, VisualOrb = spawnedOrb });
        }
        else if (kind == 4) // Q: HotHands Incendiary Fireball (overhand lob clears waist-high site cover -> 3.40m, 4.50s, 48 HP/s ground burn zone)
        {
            var launchDir = dir.Normalized();
            var overhand = hand + new Vector3(0f, 0.34f, 0f);
            var vis = DuelistVisual.Make(G, overhand, new Color(1.0f, 0.38f, 0.06f), 0.72f, core: true, ring: false, pulseHz: 8f, light: 1.8f);
            vis.SetProcess(false);
            activeMollyProjectiles.Add(new ActiveMollyProjectile
            {
                Pos = overhand,
                Vel = launchDir * 12.2f + new Vector3(0f, 1.45f, 0f),
                Age = 0f,
                Vis = vis,
            });
        }
    }

    Vector3 SimulateSmokeLanding(Vector3 from, Vector3 dir, out float flightSec)
    {
        var gs = (GameSession)G;
        var hDir = new Vector3(dir.X, 0f, dir.Z);
        float hLen = Mathf.Max(0.20f, new Vector2(dir.X, dir.Z).Length());
        hDir = hDir.LengthSquared() > 1e-5f ? hDir.Normalized() : new Vector3(0f, 0f, -1f);
        float pitchDeg = Mathf.RadToDeg(Mathf.Asin(Mathf.Clamp(dir.Y, -0.95f, 0.95f)));
        // Omen/Controller 3D phased smoke deployment: preserves exact Lotus horizontal range while reaching elevated 3D Heaven/Tower platforms!
        float maxR = IsLegacyLotusLayout ? 26.0f : 42.0f;
        float slope = IsLegacyLotusLayout ? 1.25f : 1.45f;
        float range = Mathf.Clamp(11.0f + slope * pitchDeg, 3.5f, maxR);
        float estY = (IsLegacyLotusLayout && Mathf.Abs(pitchDeg) < 9.5f)
            ? gs.PlayerFeet.Y
            : Mathf.Clamp(from.Y + dir.Y * (range / hLen) - 1.05f, gs.PlayerFeet.Y - 6.5f, gs.PlayerFeet.Y + 6.5f);
        var rawTarget = new Vector3(from.X + hDir.X * range, estY, from.Z + hDir.Z * range);
        flightSec = Mathf.Clamp(range / 36.0f, 0.16f, 0.48f);
        return SafeFloor(rawTarget);
    }

    void StepPlayerCurveballs(GameSession gs, float dt)
    {
        var utilIn = new UtilInput(gs.AgentFireHeld, gs.View.Forward);
        for (int i = activeCurveballs.Count - 1; i >= 0; i--)
        {
            var item = activeCurveballs[i];
            item.Flash.Update(dt, utilIn);
            if (item.VisualOrb != null && GodotObject.IsInstanceValid(item.VisualOrb))
                item.VisualOrb._Process(dt);

            foreach (var ev in item.Flash.Events)
            {
                if (ev.Kind == UtilEventKind.Pop)
                {
                    ApplyPlayerFlashDetonation(gs, ev.At, ev.Value);
                    if (item.VisualOrb != null && GodotObject.IsInstanceValid(item.VisualOrb))
                        activeDetonatingOrbs.Add(item.VisualOrb);
                }
            }
            item.Flash.Events.Clear();

            if (item.Flash.Done)
                activeCurveballs.RemoveAt(i);
        }
    }

    void ApplyPlayerFlashDetonation(GameSession gs, Vector3 popPos, float blindMax)
    {
        // 1. Enemy Bots: blind any alive enemy with unobstructed LOS facing within 110° of popPos
        foreach (var en in enemies)
        {
            if (!IsBotAlive(en)) continue;
            var eHead = en.Body.Head;
            float dist = eHead.DistanceTo(popPos);
            if (dist > 28.0f || !G.LineOfSight(eHead, popPos)) continue;

            float yawRad = Mathf.DegToRad(en.Body.FacingYaw);
            var fwd = new Vector3(Mathf.Sin(yawRad), 0f, -Mathf.Cos(yawRad)).Normalized();
            var toPop = (popPos - eHead) / Math.Max(0.1f, dist);
            float ang = Mathf.RadToDeg(Mathf.Acos(Mathf.Clamp(fwd.Dot(toPop), -1f, 1f)));
            if (ang <= 112f)
            {
                float effMax = Math.Max(blindMax, 1.78f);
                float dur = dist <= 16f ? effMax : effMax * Mathf.Clamp(1.35f - dist / 32f, 0.55f, 1.0f);
                en.BlindLeft = Math.Max(en.BlindLeft, dur);
                en.HadLos = false;
                en.FireCooldown = Math.Max(en.FireCooldown, dur * 0.85f);
                EnemiesFlashedCount++;
                if (en.BlindHalo == null || !GodotObject.IsInstanceValid(en.BlindHalo))
                {
                    en.BlindHalo = DuelistVisual.Make(G, eHead + new Vector3(0f, 0.34f, 0f),
                        new Color(1.0f, 0.85f, 0.18f), 0.62f, core: true, ring: true, pulseHz: 6f, light: 0.9f);
                    en.BlindHalo.SetProcess(false);
                }
            }
        }

        // 2. Friendly Teammates: audit Gate V30-2 TeamFullFlashes!
        foreach (var al in allies)
        {
            if (!IsBotAlive(al)) continue;
            var aHead = al.Body.Head;
            float dist = aHead.DistanceTo(popPos);
            if (dist > 22.0f || !G.LineOfSight(aHead, popPos)) continue;
            float yawRad = Mathf.DegToRad(al.Body.FacingYaw);
            var fwd = new Vector3(Mathf.Sin(yawRad), 0f, -Mathf.Cos(yawRad)).Normalized();
            var toPop = (popPos - aHead) / Math.Max(0.1f, dist);
            float ang = Mathf.RadToDeg(Mathf.Acos(Mathf.Clamp(fwd.Dot(toPop), -1f, 1f)));
            if (ang <= 86f)
            {
                al.BlindLeft = Math.Max(al.BlindLeft, 1.15f);
                TeamFullFlashes++;
            }
        }

        // 3. Player Self-Blind: authentic BlindModel.Evaluate + BlindOverlay + Gate V30-2 SelfFullFlashes!
        bool playerLos = G.LineOfSight(gs.View.Eye, popPos);
        var (secP, gradeP) = BlindModel.Evaluate(blindMax, gs.View, popPos, playerLos, 16f / 9f);
        if (secP > 0f && gradeP != BlindGrade.Dodged)
        {
            gs.Blind.Apply(secP, BlindLook.Phoenix, BlindModel.ScreenUv(gs.View, popPos, 16f / 9f));
            if (gradeP == BlindGrade.Flashed)
                SelfFullFlashes++;
        }
    }

    void StepMollyProjectilesAndZones(GameSession gs, float dt)
    {
        for (int i = activeMollyProjectiles.Count - 1; i >= 0; i--)
        {
            var mp = activeMollyProjectiles[i];
            mp.Age += dt;
            // Phoenix HotHands drops straight to the floor after 1.35s max horizontal flight
            if (mp.Age >= 1.35f)
            {
                mp.Vel = new Vector3(mp.Vel.X * 0.15f, Math.Min(mp.Vel.Y, -14.0f), mp.Vel.Z * 0.15f);
            }
            bool landedOnFloor = false;
            if (PlayerUtility.Step(ref mp.Pos, ref mp.Vel, PlayerUtility.WorldGravity, dt, G.Solid, out var n))
            {
                if (n.Y > 0.55f || mp.Age >= 0.38f)
                    landedOnFloor = true;
                else
                    mp.Vel = PlayerUtility.Bounce(mp.Vel, n, 0.36f, 0.76f);
            }
            if (mp.Vis != null && GodotObject.IsInstanceValid(mp.Vis))
            {
                mp.Vis.GlobalPosition = mp.Pos;
                mp.Vis._Process(dt);
            }
            if (landedOnFloor || mp.Age >= 2.0f)
            {
                mp.Vis?.Remove();
                float refY = IsLegacyLotusLayout ? (SpikePlanted ? SpikeWorldPos.Y : gs.PlayerFeet.Y) : mp.Pos.Y;
                SpawnMollyBurnZone(SafeFloor(new Vector3(mp.Pos.X, refY, mp.Pos.Z)));
                activeMollyProjectiles.RemoveAt(i);
            }
        }

        for (int i = activeMollyZones.Count - 1; i >= 0; i--)
        {
            var mz = activeMollyZones[i];
            mz.Age += dt;
            if (mz.Age >= mz.Duration)
            {
                FreeMollyZoneVisuals(mz);
                activeMollyZones.RemoveAt(i);
                continue;
            }

            // Animate pulsing blazing fire ring
            if (mz.RingMat != null)
            {
                float pulse = 1.9f + 0.6f * Mathf.Sin(mz.Age * 14f);
                mz.RingMat.SetShaderParameter("energy", pulse);
                mz.RingMat.SetShaderParameter("progress", Mathf.Clamp(1f - mz.Age / mz.Duration, 0.12f, 1f));
            }
            mz.CoreVis?._Process(dt);

            // Apply 48.0 HP/s incendiary burn & flush logic
            const float dps = 48.0f;
            foreach (var en in enemies)
            {
                if (!IsBotAlive(en)) continue;
                if (FlatDist(en.Body.Feet, mz.Center) <= mz.Radius && Mathf.Abs(en.Body.Feet.Y - mz.Center.Y) <= 2.25f)
                {
                    en.TimeInMolly += dt;
                    en.MollyBurnAcc += dps * dt;
                    int tickDmg = (int)Mathf.Floor(en.MollyBurnAcc);
                    if (tickDmg >= 1)
                    {
                        en.MollyBurnAcc -= tickDmg;
                        MollyEnemyDamageDealt += tickDmg;
                        en.Body.Hp -= tickDmg;
                        en.Body.OnHit(HitZone.Body);
                        if (en.Body.Dead)
                        {
                            en.Body.Die(Vector3.Up);
                            Kills++;
                            playerKillsThisRound++;
                            MollyKills++;
                            HandleNpcDeath(en);
                            continue;
                        }
                    }

                    // Force defusing or camped enemy to abort defuse & retreat toward West choke cover!
                    if (en.KneelingAction && en.TimeInMolly >= 0.72f)
                    {
                        en.KneelingAction = false;
                        en.Body.Crouched = false;
                        en.InteractProgress = 0f;
                        if (IsAttacker)
                        {
                            enemyDefuseProgress = enemyDefuseCheckpoint;
                            plantedSpikeNode?.SetDefuse(-1f);
                        }
                    }
                    if (!en.FlushedFromMolly && en.TimeInMolly >= 0.72f)
                    {
                        en.FlushedFromMolly = true;
                        EnemiesFlushedByMolly++;
                        Vector3 escapePt;
                        if (IsLegacyLotusLayout && IsAttacker && SpikePlanted)
                        {
                            escapePt = SafeFloor(en.AssignedSite == "B"
                                ? new Vector3(-44.4f, -0.95f, 16.8f)
                                : new Vector3(2.2f, 0f, 4.4f));
                        }
                        else
                        {
                            var away = en.Body.Feet - mz.Center;
                            away.Y = 0f;
                            away = away.LengthSquared() > 0.04f ? away.Normalized() : new Vector3(-1f, 0f, 0f);
                            escapePt = SafeFloor(mz.Center + away * (mz.Radius + 1.8f));
                        }
                        en.Body.Crouched = false;
                        PlanBotPath(en, escapePt);
                    }
                }
            }

            // Strictly audit Friendly Teammate & Self Molly Burn (Gate V30-2 requires TeamMollyDamage == 0!)
            foreach (var al in allies)
            {
                if (!IsBotAlive(al)) continue;
                if (FlatDist(al.Body.Feet, mz.Center) <= mz.Radius - 0.15f && Mathf.Abs(al.Body.Feet.Y - mz.Center.Y) <= 1.65f)
                {
                    float dmg = dps * dt;
                    TeamMollyDamage += dmg;
                    al.MollyBurnAcc += dmg;
                    int tickDmg = (int)Mathf.Floor(al.MollyBurnAcc);
                    if (tickDmg >= 1)
                    {
                        al.MollyBurnAcc -= tickDmg;
                        al.Body.Hp -= tickDmg;
                        if (al.Body.Dead)
                        {
                            al.Body.Die(Vector3.Up);
                            HandleNpcDeath(al);
                        }
                    }
                }
            }

            if (!playerDiedThisRound && mz.Age >= 0.45f && FlatDist(gs.PlayerFeet, mz.Center) <= mz.Radius - 0.25f
                && Mathf.Abs(gs.PlayerFeet.Y - mz.Center.Y) <= 1.65f)
            {
                float sDmg = dps * dt;
                SelfMollyDamage += sDmg;
                G.DamagePlayer(sDmg, mz.Center);
            }
        }
    }

    void SpawnMollyBurnZone(Vector3 floorCenter)
    {
        var disc = SentinelFx.Disc(G.World, floorCenter, 3.40f, new Color(1.0f, 0.26f, 0.04f), alpha: 0.46f);
        var ringMat = new ShaderMaterial { Shader = SmokeAssets.RingShader };
        ringMat.SetShaderParameter("kind", 1);
        ringMat.SetShaderParameter("color", new Color(1.0f, 0.60f, 0.08f));
        ringMat.SetShaderParameter("energy", 2.3f);
        ringMat.SetShaderParameter("progress", 1.0f);
        var ring = new MeshInstance3D
        {
            Mesh = SmokeAssets.Quad,
            MaterialOverride = ringMat,
            CastShadow = GeometryInstance3D.ShadowCastingSetting.Off,
            Position = floorCenter + new Vector3(0f, 0.06f, 0f),
            RotationDegrees = new Vector3(-90f, 0f, 0f),
            Scale = new Vector3(6.80f, 6.80f, 1f),
        };
        G.World.AddChild(ring);
        var coreVis = DuelistVisual.Make(G, floorCenter + new Vector3(0f, 0.32f, 0f),
            new Color(1.0f, 0.44f, 0.08f), 1.85f, core: true, ring: true, pulseHz: 6f, light: 2.2f);
        coreVis.SetProcess(false);

        activeMollyZones.Add(new ActiveMollyZone
        {
            Center = floorCenter,
            Radius = 3.40f,
            Age = 0f,
            Duration = 4.50f,
            Disc = disc,
            Ring = ring,
            RingMat = ringMat,
            CoreVis = coreVis,
        });
    }

    void StepEnemyTacticalFlashes(GameSession gs, float dt)
    {
        // 1. Check if any flash-carrying enemy bot should initiate a corner flash-peek!
        if (!playerDiedThisRound && CanFireNow && activeEnemyFlashes.Count == 0)
        {
            foreach (var en in enemies)
            {
                if (!IsBotAlive(en) || en.EnemyFlashCharges <= 0 || en.BlindLeft > 0f || en.KneelingAction) continue;
                en.EnemyFlashCooldown -= dt;
                if (en.EnemyFlashCooldown > 0f) continue;

                float distToPlayer = FlatDist(en.Body.Feet, gs.PlayerFeet);
                if (distToPlayer < 4.8f || distToPlayer > 17.5f) continue;

                // Find an unobstructed corridor corner apex between enemy and player where the FlashOrb emerges cleanly into corridor air!
                if (TryComputeEnemyCornerFlashArc(en, gs, out var startOrb, out var apexOrb, out var popOrb, out var swingFloor))
                {
                    en.EnemyFlashCharges--;
                    en.EnemyFlashCooldown = 8.0f;
                    EnemyFlashesThrown++;

                    // Electric ice-cyan KAY/O FlashOrb + supplemental additive cyan halo so 280x150 RGB & 60FPS WebP render it crystal-clear!
                    var orb = G.SpawnOrb(Color.Color8(90, 220, 255));
                    orb.SetProcess(false);
                    orb.GlobalPosition = startOrb;
                    var extraGlow = DuelistVisual.Make(G, startOrb, new Color(0.18f, 0.90f, 1.00f), 1.55f,
                        core: true, ring: true, pulseHz: 9f, light: 2.6f);
                    extraGlow.SetProcess(false);

                    activeEnemyFlashes.Add(new ActiveEnemyFlash
                    {
                        Thrower = en,
                        StartPos = startOrb,
                        ApexPos = apexOrb,
                        PopPos = popOrb,
                        SwingTarget = swingFloor,
                        Age = 0f,
                        Fuse = 0.65f,
                        Orb = orb,
                        ExtraGlow = extraGlow,
                    });
                    break;
                }
                else
                {
                    en.EnemyFlashCooldown = 0.35f;
                }
            }
        }

        // 2. Advance active enemy FlashOrbs along smooth quadratic corner Bezier curve & detonate at 0.65s!
        for (int i = activeEnemyFlashes.Count - 1; i >= 0; i--)
        {
            var ef = activeEnemyFlashes[i];
            ef.Age += dt;
            float u = Mathf.Clamp(ef.Age / ef.Fuse, 0f, 1f);
            float om = 1f - u;
            Vector3 curPos = om * om * ef.StartPos + 2f * om * u * ef.ApexPos + u * u * ef.PopPos;

            if (ef.Orb != null && GodotObject.IsInstanceValid(ef.Orb))
            {
                ef.Orb.GlobalPosition = curPos;
                if (ef.Age >= ef.Fuse - 0.32f)
                    ef.Orb.Windup(ef.Age - (ef.Fuse - 0.32f));
                ef.Orb._Process(dt);
            }
            if (ef.ExtraGlow != null && GodotObject.IsInstanceValid(ef.ExtraGlow))
            {
                ef.ExtraGlow.GlobalPosition = curPos;
                ef.ExtraGlow._Process(dt);
            }

            if (!ef.Popped && ef.Age >= ef.Fuse)
            {
                ef.Popped = true;
                ef.ExtraGlow?.Remove();
                ef.ExtraGlow = null;

                if (ef.Orb != null && GodotObject.IsInstanceValid(ef.Orb))
                {
                    ef.Orb.GlobalPosition = ef.PopPos;
                    ef.Orb.Pop();
                    activeDetonatingOrbs.Add(ef.Orb);
                }

                // Evaluate physical BlindModel against Player's current View (rewards 150-250ms Visual Anti-Flash Dodge Reflex!)
                bool hasLos = G.LineOfSight(gs.View.Eye, ef.PopPos);
                float distP = gs.View.Eye.DistanceTo(ef.PopPos);
                if (hasLos && distP <= 28.0f && !playerDiedThisRound)
                {
                    EnemyFlashesThreateningPlayer++;
                    var (sec, grade) = BlindModel.Evaluate(1.65f, gs.View, ef.PopPos, lineOfSight: true, aspect: 16f / 9f);
                    if (grade == BlindGrade.Dodged)
                    {
                        EnemyFlashesDodgedByPlayer++;
                    }
                    else if (grade == BlindGrade.Partial)
                    {
                        EnemyFlashesPartialPlayer++;
                        gs.Blind.Apply(sec, BlindLook.KayO, BlindModel.ScreenUv(gs.View, ef.PopPos, 16f / 9f));
                    }
                    else if (grade == BlindGrade.Flashed)
                    {
                        EnemyFlashesFullBlindedPlayer++;
                        gs.Blind.Apply(sec, BlindLook.KayO, BlindModel.ScreenUv(gs.View, ef.PopPos, 16f / 9f));
                    }
                }

                // Thrower immediately wide-swings out of cover right after flash pops!
                if (IsBotAlive(ef.Thrower))
                {
                    ef.Thrower.WaitTimer = 0f;
                    ef.Thrower.Body.Crouched = false;
                    PlanBotPath(ef.Thrower, ef.SwingTarget);
                }
                activeEnemyFlashes.RemoveAt(i);
            }
        }
    }

    bool TryComputeEnemyCornerFlashArc(
        MatchNpcBot en,
        GameSession gs,
        out Vector3 startPos,
        out Vector3 apexPos,
        out Vector3 popPos,
        out Vector3 swingFloor)
    {
        startPos = apexPos = popPos = swingFloor = Vector3.Zero;
        if (navGrid == null) return false;

        var eHead = en.Body.Head;
        var pEye = gs.View.Eye;
        var path = navGrid.FindPath(en.Body.Feet, gs.PlayerFeet);
        if (path != null && path.Count >= 2)
        {
            // Pick the first waypoint along the topological path that already has clear LOS to the player's corridor!
            for (int idx = 0; idx < path.Count; idx++)
            {
                var wpFloor = SafeFloor(path[idx]);
                var candPop = wpFloor + new Vector3(0f, 1.58f, 0f);
                if (candPop.DistanceTo(pEye) >= 2.8f && candPop.DistanceTo(pEye) <= 15.0f && gs.View.AngleTo(candPop) <= 44f && G.LineOfSight(candPop, pEye))
                {
                    var prevPt = idx > 0 ? SafeFloor(path[idx - 1]) + new Vector3(0f, 1.55f, 0f) : eHead;
                    startPos = prevPt.Lerp(candPop, 0.35f);
                    if (!G.LineOfSight(startPos, candPop))
                        startPos = candPop.Lerp(pEye, 0.08f);
                    apexPos = startPos.Lerp(candPop, 0.55f) + new Vector3(0f, 0.18f, 0f);
                    popPos = candPop;
                    swingFloor = wpFloor;
                    return true;
                }
            }
        }

        // Direct corridor fallback if enemy and player already share corridor sightline
        if (G.LineOfSight(eHead, pEye) && gs.View.AngleTo(eHead.Lerp(pEye, 0.48f)) <= 44f)
        {
            startPos = eHead.Lerp(pEye, 0.18f);
            popPos = eHead.Lerp(pEye, 0.48f) + new Vector3(0f, 0.12f, 0f);
            apexPos = startPos.Lerp(popPos, 0.5f) + new Vector3(0f, 0.22f, 0f);
            swingFloor = SafeFloor(en.Body.Feet.Lerp(gs.PlayerFeet, 0.35f));
            return true;
        }
        return false;
    }

    object BuildUtilityAuditSummary() => new
    {
        utility_mode_enabled = config.IsUtilityMatch,
        challenge_kind = spec.UtilityChallengeKind ?? "",
        smoke_charges = SmokeCharges,
        molly_charges = MollyCharges,
        flash_charges = FlashCharges,
        player_smokes_cast = PlayerSmokesCast,
        player_flashes_cast = PlayerFlashesCast,
        player_mollies_cast = PlayerMolliesCast,
        attack_utilities_cast = AttackUtilitiesCast,
        defense_utilities_cast = DefenseUtilitiesCast,
        enemies_flashed_count = EnemiesFlashedCount,
        enemies_flushed_by_molly = EnemiesFlushedByMolly,
        molly_kills = MollyKills,
        molly_enemy_damage_dealt = Math.Round(MollyEnemyDamageDealt, 2),
        team_molly_damage = Math.Round(TeamMollyDamage, 3),
        self_molly_damage = Math.Round(SelfMollyDamage, 3),
        team_full_flashes = TeamFullFlashes,
        self_full_flashes = SelfFullFlashes,
        open_sightline_utility_deaths = OpenSightlineUtilityDeaths,
        enemy_flashes_thrown = EnemyFlashesThrown,
        enemy_flashes_threatening_player = EnemyFlashesThreateningPlayer,
        enemy_flashes_dodged_by_player = EnemyFlashesDodgedByPlayer,
        enemy_flashes_partial_player = EnemyFlashesPartialPlayer,
        enemy_flashes_full_blinded_player = EnemyFlashesFullBlindedPlayer,
    };
}
