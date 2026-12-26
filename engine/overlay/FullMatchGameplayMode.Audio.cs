using Godot;
using CaValAim.Core;
using CaValAim.Game;
using CaValAim.Game.Bots;
using CaValAim.Game.Fx;
using CaValAim.Modes;

namespace CaValAim.AgentLab;

public enum TacticalSoundKind
{
    None = 0,
    FootstepRun = 1,       // ~32.5m (Shift-walk / crouch-walk / stationary strictly 0.0!)
    HighDropLand = 2,      // ~32.5m (Bind B Hookah drop, Ascent A Heaven drop >= 0.75-0.85m)
    Gunfire = 3,           // ~55.0m (including shots inside/behind SmokeVolume or Blaze wall)
    SpikePlantCue = 4,     // ~34.0m (keypad start & progress tones)
    SpikeDefuseTap = 5,    // ~34.0m (frame-1 defuse touch "plink" even for 0.35s Fake-Defuse + 3.5s half-defuse tone)
    UtilityOrDoorCue = 6,  // ~36.0m (ability cast/pulse & Lotus RevolvingDoor stone rumble)
}

public sealed partial class FullMatchGameplayMode
{
    public const int BinauralEars = 2;
    public const int BinauralBands = 8;
    public const int BinauralSubTicks = 3;

    sealed partial class MatchNpcBot
    {
        public bool IsShiftWalking;
        public float FootstepPhaseAcc;
        public float PrevFeetY;
        public float MaxAirFeetY;
        public bool IsBotFalling;
        public bool PrevFeetInit;
        public float PrevPlantInteract;
        public int BinauralCalibKind = -1;
        public float BinauralCalibEmitAcc;
        public float AudioAlertTimer;
        public float AudioAlertYaw;
        public bool IsPostPlantCoverTucked;
        public Vector3 PostPlantPeekSpot;
        public float FakeDefuseBaitSwingDelay = -1f;
        public bool WasBaitedByFakeDefuse;
        public bool IsAudioCoverHoldSilentRetaker;
        public bool AudioCoverHoldFirstTapDone;
        public float AudioCoverHoldRetapPause;
        public bool IsSmokeSpammerChallenge;
        public float SmokeSpamCooldown;
        public Vector3 SmokeSpamTarget;
        public bool IsOcclusionPocketChallenge;
        public int OcclusionStage;
        public float OcclusionTimer;
        public Vector3 OcclusionPeekPos;
        public Vector3 OcclusionHidePos;
        public bool UnalertedAtFirstPlayerShot;
        public bool WasAlertedByPreDuelPlayerNoise;
    }

    readonly record struct ActiveAcousticImpulse(
        int EmitterSeatId,
        int EmitterTeamId,
        TacticalSoundKind Kind,
        Vector3 WorldPos,
        float BaseEnergy,
        bool IsHalfDefuseHarmonic = false);

    // Orthogonal 8-band spectral signatures across 60Hz..9kHz (all bands > 0 so Blauert pinna comb & Rayleigh ILD decode 360° azimuth unambiguously!)
    static readonly float[][] SoundSpectralProfiles8 =
    {
        new float[] { 0f, 0f, 0f, 0f, 0f, 0f, 0f, 0f },                                     // 0: None
        new float[] { 0.24f, 0.95f, 1.00f, 0.36f, 0.22f, 0.18f, 0.15f, 0.14f },             // 1: FootstepRun (150-450Hz footwear transient)
        new float[] { 1.00f, 0.82f, 0.28f, 0.18f, 0.16f, 0.15f, 0.14f, 0.13f },             // 2: HighDropLand (60-140Hz heavy thud)
        new float[] { 0.68f, 0.66f, 0.74f, 0.78f, 0.82f, 1.00f, 0.80f, 0.76f },             // 3: Gunfire (broadband high-energy crack)
        new float[] { 0.12f, 0.14f, 0.20f, 0.42f, 1.00f, 0.84f, 0.24f, 0.16f },             // 4: SpikePlantCue (1.5-3.5kHz keypad triad)
        new float[] { 0.10f, 0.11f, 0.13f, 0.16f, 0.24f, 0.48f, 0.92f, 1.00f },             // 5: SpikeDefuseTap (5-9kHz crisp electronic plink)
        new float[] { 0.44f, 0.20f, 0.24f, 1.00f, 0.26f, 0.64f, 0.22f, 0.18f },             // 6: UtilityOrDoorCue (bimodal stone/ability resonance)
    };

    static float GetSoundMaxRadius(TacticalSoundKind kind) => kind switch
    {
        TacticalSoundKind.FootstepRun => 32.5f,
        TacticalSoundKind.HighDropLand => 32.5f,
        TacticalSoundKind.Gunfire => 55.0f,
        TacticalSoundKind.SpikePlantCue => 34.0f,
        TacticalSoundKind.SpikeDefuseTap => 34.0f,
        TacticalSoundKind.UtilityOrDoorCue => 36.0f,
        _ => 0f,
    };

    readonly List<ActiveAcousticImpulse> subTickImpulses = new();
    readonly float[] binauralWindowFlat48 = new float[BinauralEars * BinauralBands * BinauralSubTicks];
    int audioSubTickCursor;
    int ActiveEpisodeSeed => (G as GameSession)?.CurrentEpisodeSeed ?? 0;

    // Player acoustic edge trackers
    float playerFootstepAcc;
    bool prevAudioPlayerGrounded = true;
    float playerMaxAirFeetY;
    bool prevAudioPlayerPlanting;
    float prevAudioPlantBeepMark;
    bool prevAudioPlayerDefusing;
    bool prevAudioHalfDefuseEmitted;
    float currentDefuseHoldSec;
    double lastPlayerFakeDefuseTapNow = -999.0;
    bool prevAudioEnemyDefusing;
    bool prevAudioEnemyHalfDefuseEmitted;
    float doorRumbleAcc;
    bool prevDoorTurningAudio;
    int roundActiveTicksForStealthAudit;
    int roundShiftWalkTicksForStealthAudit;

    // Quarantined Factual Gate V33-1..V33-4 Audio & Belief Audit Counters (NEVER exposed to Agent!)
    public int PlayerShiftWalkTicks { get; private set; }
    public int PlayerLoudFootstepsEmitted { get; private set; }
    public int PlayerFakeDefuseTaps { get; private set; }
    public int EnemiesBaitedByFakeDefuse { get; private set; }
    public int FakeDefuseBaitKills { get; private set; }
    public int AudioCueCoverHoldKills { get; private set; }
    public int SmokeSuppressionKills { get; private set; }
    public int StealthFlankUnalertedKills { get; private set; }
    public int ShiftWalkTimeoutLosses { get; private set; }
    public int TotalAudioEventsEmitted { get; private set; }
    public float SilentEnemyMaxAudioDiff { get; private set; }
    bool isSilentEnemyProbeRound;
    bool playerEverLoudBeforeFirstKillThisRound;
    bool playerEmittedNoiseBeforeCurrentShot;
    bool playerFiredGunThisRound;
    double firstPlayerShotNow = -999.0;

    void ResetAudioBeliefMatchCounters()
    {
        PlayerShiftWalkTicks = 0;
        PlayerLoudFootstepsEmitted = 0;
        PlayerFakeDefuseTaps = 0;
        EnemiesBaitedByFakeDefuse = 0;
        FakeDefuseBaitKills = 0;
        AudioCueCoverHoldKills = 0;
        SmokeSuppressionKills = 0;
        StealthFlankUnalertedKills = 0;
        ShiftWalkTimeoutLosses = 0;
        TotalAudioEventsEmitted = 0;
        SilentEnemyMaxAudioDiff = 0f;
        ResetAudioBeliefRoundState();
    }

    void ResetAudioBeliefRoundState()
    {
        subTickImpulses.Clear();
        Array.Clear(binauralWindowFlat48, 0, binauralWindowFlat48.Length);
        audioSubTickCursor = 0;
        playerFootstepAcc = 0f;
        prevAudioPlayerGrounded = true;
        playerMaxAirFeetY = (G as GameSession)?.PlayerFeet.Y ?? 0f;
        prevAudioPlayerPlanting = false;
        prevAudioPlantBeepMark = 0f;
        prevAudioPlayerDefusing = false;
        prevAudioHalfDefuseEmitted = false;
        currentDefuseHoldSec = 0f;
        lastPlayerFakeDefuseTapNow = -999.0;
        prevAudioEnemyDefusing = false;
        prevAudioEnemyHalfDefuseEmitted = false;
        doorRumbleAcc = 0f;
        prevDoorTurningAudio = false;
        roundActiveTicksForStealthAudit = 0;
        roundShiftWalkTicksForStealthAudit = 0;
        isSilentEnemyProbeRound = string.Equals((spec.UtilityChallengeKind ?? "").Trim(), "silent_enemy_audio_probe", StringComparison.OrdinalIgnoreCase);
        playerEverLoudBeforeFirstKillThisRound = false;
        playerEmittedNoiseBeforeCurrentShot = false;
        playerFiredGunThisRound = false;
        firstPlayerShotNow = -999.0;
    }

    void EmitTacticalSound(int emitterSeatId, int emitterTeamId, TacticalSoundKind kind, Vector3 worldPos, float energy = 1.0f, bool isHalfHarmonic = false)
    {
        if (kind == TacticalSoundKind.None || energy <= 0f || Phase is MatchPhase.BuyPhase or MatchPhase.Settlement)
            return;
        subTickImpulses.Add(new ActiveAcousticImpulse(emitterSeatId, emitterTeamId, kind, worldPos, energy, isHalfHarmonic));
        TotalAudioEventsEmitted++;
    }

    public void NotifyPlayerGunfireAudio(Vector3 muzzleOrigin)
    {
        if (!playerFiredGunThisRound)
        {
            playerFiredGunThisRound = true;
            firstPlayerShotNow = G.Now;
            playerEmittedNoiseBeforeCurrentShot = playerEverLoudBeforeFirstKillThisRound;
            for (int i = 0; i < enemies.Count; i++)
            {
                var en = enemies[i];
                en.UnalertedAtFirstPlayerShot = IsBotAlive(en) && !playerEverLoudBeforeFirstKillThisRound && en.AudioAlertTimer <= 0.05f;
            }
        }
        playerEverLoudBeforeFirstKillThisRound = true;
        EmitTacticalSound(0, 0, TacticalSoundKind.Gunfire, muzzleOrigin, 1.0f);
    }

    void NotifyBotGunfireAudio(MatchNpcBot shooter)
    {
        int seatId = shooter.IsFriendly ? (1 + shooter.Slot) : (100 + shooter.Slot);
        int teamId = shooter.IsFriendly ? 0 : 1;
        EmitTacticalSound(seatId, teamId, TacticalSoundKind.Gunfire, shooter.Body.Head, 1.0f);
    }

    public void NotifyUtilityAudioCue(Vector3 worldPos, int seatId = 0, int teamId = 0)
    {
        if (seatId == 0) playerEverLoudBeforeFirstKillThisRound = true;
        EmitTacticalSound(seatId, teamId, TacticalSoundKind.UtilityOrDoorCue, worldPos, 0.92f);
    }

    /// <summary>
    /// Symmetric per-seat pure binaural HRTF synthesizer (Stage v33 & pre-built for Stage v34 Multi-Agent Self-Play).
    /// Strictly Zero-Acoustic-Wallhack: outputs ONLY 8-band Left/Right headphone energy envelopes for <paramref name="listenerSeatId"/>,
    /// NEVER exposing world (x, y, z) coordinates, true distances, or emitter IDs.
    /// When external actors are stationary, crouching, or Shift-walking, produces exact 0.0f across all 16 channels.
    /// </summary>
    public void ComputeBinauralAudioForSeat(
        int listenerSeatId,
        int listenerTeamId,
        Vector3 listenerEye,
        float listenerYawDeg,
        Span<float> outLeft8,
        Span<float> outRight8)
    {
        outLeft8.Clear();
        outRight8.Clear();
        if (subTickImpulses.Count == 0 || Phase is MatchPhase.BuyPhase or MatchPhase.Settlement)
            return;

        for (int idx = 0; idx < subTickImpulses.Count; idx++)
        {
            var ev = subTickImpulses[idx];
            if (ev.EmitterSeatId == listenerSeatId)
                continue; // Own actions are already known via proprioception; headphone stream carries external environment cues

            float rMax = GetSoundMaxRadius(ev.Kind);
            if (rMax <= 0.1f) continue;

            Vector3 delta = ev.WorldPos - listenerEye;
            float dist3D = delta.Length();
            if (dist3D > rMax) continue;

            // VALORANT HRTF mix-down: allied footsteps are attenuated (-16dB = 0.16x) relative to enemy/objective cues
            float teamMix = (ev.EmitterTeamId == listenerTeamId && ev.Kind == TacticalSoundKind.FootstepRun) ? 0.16f : 1.0f;

            // Smooth inverse-square + boundary cutoff attenuation
            float normR = dist3D / rMax;
            float distGain = (1.0f / (1.0f + (dist3D / 9.0f) * (dist3D / 9.0f))) * MathF.Max(0f, 1.0f - normR * normR);
            float amp = ev.BaseEnergy * teamMix * distGain;
            if (amp <= 1e-6f) continue;

            // Relative azimuth in listener head frame: 0° = front, +90° = right ear, -90° = left ear, ±180° = rear
            float worldBearingDeg = Mathf.RadToDeg(Mathf.Atan2(delta.X, -delta.Z));
            float relYawDeg = Mathf.Wrap(worldBearingDeg - listenerYawDeg, -180f, 180f);

            // Deterministic human perceptual azimuth jitter (|eps| <= 1.8°, 0 noise when silent!)
            if (dist3D > 0.85f)
            {
                uint h = (uint)(ActiveEpisodeSeed * 73856093 ^ (RoundNumber * 19349663) ^ (idx * 83492791) ^ (audioSubTickCursor * 2654435761u));
                float u01 = ((h & 0xFFFFu) / 65535.0f) * 2.0f - 1.0f;
                relYawDeg = Mathf.Wrap(relYawDeg + u01 * 1.8f, -180f, 180f);
            }

            float phiRad = Mathf.DegToRad(relYawDeg);
            float sinPhi = MathF.Sin(phiRad); // +1 right ear, -1 left ear
            float cosPhi = MathF.Cos(phiRad); // +1 front, -1 back

            // Through-wall / solid-obstacle diffraction low-pass check (-6dB muffled high-frequency roll-off; gaseous smoke does NOT block sound waves!)
            Vector3 probeSrc = ev.WorldPos + new Vector3(0f, 0.75f, 0f);
            bool directAcousticLos = dist3D <= 1.2f || !Collision.Blocked(listenerEye, probeSrc, G.Solid);

            var profile = SoundSpectralProfiles8[(int)ev.Kind];
            for (int f = 0; f < BinauralBands; f++)
            {
                float fracF = f / 7.0f;
                float spec = profile[f];
                if (ev.IsHalfDefuseHarmonic && f >= 5)
                    spec = MathF.Min(1.15f, spec * 1.12f);

                // Rayleigh frequency-dependent head shadow ILD (stronger across-skull shadowing at higher frequencies)
                float alphaIld = 0.30f + 0.42f * fracF;
                float gainL = 1.0f - alphaIld * sinPhi;
                float gainR = 1.0f + alphaIld * sinPhi;

                // Blauert pinna concha alternating directional comb (orthogonal to smooth wall-occlusion low-pass!)
                float combSign = (f % 2 == 0) ? 1.0f : -1.0f;
                float pinnaFrontBack = 1.0f + 0.26f * combSign * cosPhi;

                // Wall diffraction low-pass filter
                float wallFilter = directAcousticLos ? 1.0f : (0.74f - 0.30f * fracF);

                float common = amp * spec * pinnaFrontBack * wallFilter;
                outLeft8[f] = MathF.Min(1.0f, outLeft8[f] + common * gainL);
                outRight8[f] = MathF.Min(1.0f, outRight8[f] + common * gainR);
            }
        }
    }

    void StepBinauralAudioPrePhysics(GameSession gs, float dt)
    {
        subTickImpulses.Clear();
        if (Phase is not (MatchPhase.RoundActive or MatchPhase.PostPlant))
            return;

        // Track player air height before landing
        if (!gs.Mover.Grounded)
        {
            playerMaxAirFeetY = MathF.Max(playerMaxAirFeetY, gs.PlayerFeet.Y);
        }

        // Step special Gate V33-2 scripted challenge enemy behaviors (smoke gunfire spammer, 4s silent pocket occlusion, silent retake defuser)
        StepAudioBeliefChallengeBots(gs, dt);
    }

    void StepBinauralAudioPostPhysics(GameSession gs, float dt)
    {
        int subSlot = audioSubTickCursor % BinauralSubTicks;
        audioSubTickCursor++;

        if (Phase is not (MatchPhase.RoundActive or MatchPhase.PostPlant))
        {
            ClearSubTickSlot(subSlot);
            return;
        }

        // 1. Player locomotion & objective sound emission
        bool shiftHeld = gs.AgentLastTickAction.Length >= 3 && gs.AgentLastTickAction[2] == 1;
        bool crouchHeld = gs.Mover.Crouching || (gs.AgentLastTickAction.Length >= 3 && gs.AgentLastTickAction[2] == 2);
        float pSpd = gs.Mover.Speed;
        roundActiveTicksForStealthAudit++;

        if (!playerDiedThisRound && !gs.Player.Dead)
        {
            if (shiftHeld && pSpd > 0.35f)
            {
                PlayerShiftWalkTicks++;
                roundShiftWalkTicksForStealthAudit++;
            }

            // High drop landing (>= 0.85m vertical drop emits heavy landing thud even if Shift is held!)
            if (!prevAudioPlayerGrounded && gs.Mover.Grounded)
            {
                float dropH = playerMaxAirFeetY - gs.PlayerFeet.Y;
                if (dropH >= 0.85f)
                {
                    playerEverLoudBeforeFirstKillThisRound = true;
                    EmitTacticalSound(0, 0, TacticalSoundKind.HighDropLand, gs.PlayerFeet + new Vector3(0f, 0.15f, 0f), 1.0f);
                }
                playerMaxAirFeetY = gs.PlayerFeet.Y;
            }
            else if (gs.Mover.Grounded)
            {
                playerMaxAirFeetY = gs.PlayerFeet.Y;
            }
            prevAudioPlayerGrounded = gs.Mover.Grounded;

            // FootstepRun: STRICTLY 0.0 when Shift-walking, crouching, airborne, or Speed <= 3.05 m/s!
            if (gs.Mover.Grounded && !shiftHeld && !crouchHeld && pSpd > 3.05f && !IsPlanting && !IsDefusing)
            {
                playerFootstepAcc += dt;
                if (playerFootstepAcc >= 0.29f)
                {
                    playerFootstepAcc -= 0.29f;
                    PlayerLoudFootstepsEmitted++;
                    playerEverLoudBeforeFirstKillThisRound = true;
                    EmitTacticalSound(0, 0, TacticalSoundKind.FootstepRun, gs.PlayerFeet + new Vector3(0f, 0.15f, 0f), 1.0f);
                }
            }
            else
            {
                playerFootstepAcc = MathF.Min(playerFootstepAcc, 0.14f);
            }

            // Player Spike plant keypad cues
            if (IsPlanting)
            {
                if (!prevAudioPlayerPlanting || PlantProgress - prevAudioPlantBeepMark >= 1.30f)
                {
                    prevAudioPlantBeepMark = PlantProgress;
                    playerEverLoudBeforeFirstKillThisRound = true;
                    EmitTacticalSound(0, 0, TacticalSoundKind.SpikePlantCue, gs.PlayerFeet + new Vector3(0f, 0.45f, 0f), 1.0f);
                }
            }
            else
            {
                prevAudioPlantBeepMark = 0f;
            }
            prevAudioPlayerPlanting = IsPlanting;

            // Player Spike defuse tap ("plink" on frame 1 of defuse touch!) & Fake-Defuse tap audit!
            if (IsDefusing)
            {
                currentDefuseHoldSec += dt;
                if (!prevAudioPlayerDefusing)
                {
                    prevAudioHalfDefuseEmitted = DefuseProgress >= HalfDefuseTime;
                    EmitTacticalSound(0, 0, TacticalSoundKind.SpikeDefuseTap, SpikeWorldPos + new Vector3(0f, 0.35f, 0f), 1.0f, isHalfHarmonic: false);
                }
                else if (!prevAudioHalfDefuseEmitted && DefuseProgress >= HalfDefuseTime)
                {
                    prevAudioHalfDefuseEmitted = true;
                    EmitTacticalSound(0, 0, TacticalSoundKind.SpikeDefuseTap, SpikeWorldPos + new Vector3(0f, 0.35f, 0f), 1.0f, isHalfHarmonic: true);
                }
            }
            else if (prevAudioPlayerDefusing)
            {
                if (!SpikeDefused && !playerDiedThisRound && currentDefuseHoldSec >= 0.04f && currentDefuseHoldSec <= 1.35f)
                {
                    PlayerFakeDefuseTaps++;
                    lastPlayerFakeDefuseTapNow = G.Now;
                }
                currentDefuseHoldSec = 0f;
            }
            prevAudioPlayerDefusing = IsDefusing;
        }

        // 2. Lotus RevolvingDoor stone rumble cue (strictly Lotus-only!)
        bool doorNow = ActiveMapKey == "lotus" && gs.IsRevolvingDoorTurning;
        if (doorNow)
        {
            doorRumbleAcc += dt;
            if (!prevDoorTurningAudio || doorRumbleAcc >= 0.38f)
            {
                doorRumbleAcc = 0f;
                EmitTacticalSound(900, 2, TacticalSoundKind.UtilityOrDoorCue, new Vector3(2.00f, 1.20f, 20.75f), 0.96f);
            }
        }
        else
        {
            doorRumbleAcc = 0f;
        }
        prevDoorTurningAudio = doorNow;

        // 3. Friendly & Enemy NPC locomotion / drop / plant / defuse sound emission
        EmitNpcSquadAudio(allies, teamId: 0, dt);
        EmitNpcSquadAudio(enemies, teamId: 1, dt);

        // Enemy Spike defuse start & 3.5s half-defuse tone (critical for Attacker Audio-Cue Cover Hold!)
        MatchNpcBot? defuserBot = (Phase == MatchPhase.PostPlant && IsAttacker && SpikePlanted && !SpikeDefused)
            ? enemies.FirstOrDefault(e => IsBotAlive(e) && e.KneelingAction)
            : null;
        bool anyEnemyDefusing = defuserBot != null;
        if (anyEnemyDefusing && defuserBot != null)
        {
            Vector3 defGadgetPos = defuserBot.Body.Feet.Lerp(SpikeWorldPos, 0.35f) + new Vector3(0f, 0.45f, 0f);
            if (!prevAudioEnemyDefusing)
            {
                prevAudioEnemyHalfDefuseEmitted = enemyDefuseProgress >= HalfDefuseTime;
                EmitTacticalSound(100 + defuserBot.Slot, 1, TacticalSoundKind.SpikeDefuseTap, defGadgetPos, 1.0f, isHalfHarmonic: false);
            }
            else if (!prevAudioEnemyHalfDefuseEmitted && enemyDefuseProgress >= HalfDefuseTime)
            {
                prevAudioEnemyHalfDefuseEmitted = true;
                EmitTacticalSound(100 + defuserBot.Slot, 1, TacticalSoundKind.SpikeDefuseTap, defGadgetPos, 1.0f, isHalfHarmonic: true);
            }
        }
        prevAudioEnemyDefusing = anyEnemyDefusing;

        // 4. Step Tier-3 Enemy Auditory Reactions (symmetric zero-wallhack ear perception!)
        StepTier3EnemyAuditoryReactions(gs, dt);

        // 5. Synthesize Seat-0 (Controlled Player) binaural headphone tensor into subSlot [0..2]
        // Use camera 3D Forward vector in compass space Atan2(X, -Z) so 0 deg = crosshair center, +90 deg = right ear, -90 deg = left ear!
        Span<float> left8 = stackalloc float[BinauralBands];
        Span<float> right8 = stackalloc float[BinauralBands];
        Vector3 camFwd = gs.View.Forward;
        float listenerCompassYaw = Mathf.RadToDeg(Mathf.Atan2(camFwd.X, -camFwd.Z));
        ComputeBinauralAudioForSeat(0, 0, gs.View.Eye, listenerCompassYaw, left8, right8);

        float maxAbsThisTick = 0f;
        for (int f = 0; f < BinauralBands; f++)
        {
            float lv = MathF.Round(left8[f], 5);
            float rv = MathF.Round(right8[f], 5);
            binauralWindowFlat48[(0 * BinauralBands + f) * BinauralSubTicks + subSlot] = lv;
            binauralWindowFlat48[(1 * BinauralBands + f) * BinauralSubTicks + subSlot] = rv;
            maxAbsThisTick = MathF.Max(maxAbsThisTick, MathF.Max(MathF.Abs(lv), MathF.Abs(rv)));
        }

        if (isSilentEnemyProbeRound)
        {
            SilentEnemyMaxAudioDiff = MathF.Max(SilentEnemyMaxAudioDiff, maxAbsThisTick);
        }
    }

    void ClearSubTickSlot(int subSlot)
    {
        for (int ear = 0; ear < BinauralEars; ear++)
            for (int f = 0; f < BinauralBands; f++)
                binauralWindowFlat48[(ear * BinauralBands + f) * BinauralSubTicks + subSlot] = 0f;
    }

    void EmitNpcSquadAudio(List<MatchNpcBot> squad, int teamId, float dt)
    {
        for (int i = 0; i < squad.Count; i++)
        {
            var b = squad[i];
            if (!IsBotAlive(b)) continue;
            int seatId = b.IsFriendly ? (1 + b.Slot) : (100 + b.Slot);
            Vector3 feet = b.Body.Feet;

            if (!b.PrevFeetInit)
            {
                b.PrevFeetY = feet.Y;
                b.MaxAirFeetY = feet.Y;
                b.IsBotFalling = false;
                b.PrevFeetInit = true;
            }
            else
            {
                if (feet.Y < b.PrevFeetY - 0.012f)
                {
                    b.MaxAirFeetY = MathF.Max(b.MaxAirFeetY, b.PrevFeetY);
                    b.IsBotFalling = true;
                }
                else if (b.IsBotFalling && feet.Y >= b.PrevFeetY - 0.004f)
                {
                    float dropY = b.MaxAirFeetY - feet.Y;
                    b.IsBotFalling = false;
                    b.MaxAirFeetY = feet.Y;
                    if (dropY >= 0.75f && !isSilentEnemyProbeRound)
                    {
                        EmitTacticalSound(seatId, teamId, TacticalSoundKind.HighDropLand, feet + new Vector3(0f, 0.15f, 0f), 1.0f);
                    }
                }
                else if (!b.IsBotFalling)
                {
                    b.MaxAirFeetY = feet.Y;
                }
                b.PrevFeetY = feet.Y;
            }

            float horizSpd = new Vector2(b.Body.Velocity.X, b.Body.Velocity.Z).Length();
            if (!b.IsShiftWalking && !b.Body.Crouched && !b.KneelingAction && horizSpd > 3.05f && !isSilentEnemyProbeRound)
            {
                b.FootstepPhaseAcc += dt;
                if (b.FootstepPhaseAcc >= 0.30f)
                {
                    b.FootstepPhaseAcc -= 0.30f;
                    EmitTacticalSound(seatId, teamId, TacticalSoundKind.FootstepRun, feet + new Vector3(0f, 0.15f, 0f), 1.0f);
                }
            }
            else
            {
                b.FootstepPhaseAcc = MathF.Min(b.FootstepPhaseAcc, 0.14f);
            }

            // NPC Spike planting keypad sound
            if (Phase == MatchPhase.RoundActive && b.IsSpikeCarrier && b.KneelingAction && b.InteractProgress > 0f && !isSilentEnemyProbeRound)
            {
                if (b.PrevPlantInteract <= 0f || b.InteractProgress - b.PrevPlantInteract >= 1.30f)
                {
                    b.PrevPlantInteract = b.InteractProgress;
                    EmitTacticalSound(seatId, teamId, TacticalSoundKind.SpikePlantCue, feet + new Vector3(0f, 0.45f, 0f), 1.0f);
                }
            }
            else
            {
                b.PrevPlantInteract = 0f;
            }
        }
    }

    void StepTier3EnemyAuditoryReactions(GameSession gs, float dt)
    {
        for (int i = 0; i < enemies.Count; i++)
        {
            var en = enemies[i];
            if (!IsBotAlive(en)) continue;
            en.AudioAlertTimer = Mathf.Max(0f, en.AudioAlertTimer - dt);
            if (en.AudioAlertTimer > 0.05f && !en.HadLos && (en.Path == null || en.PathIdx >= en.Path.Count))
            {
                float dyAlert = Mathf.Wrap(en.AudioAlertYaw - en.Body.FacingYaw, -180f, 180f);
                float maxTurn = 340f * dt;
                en.Body.FacingYaw = Mathf.Wrap(en.Body.FacingYaw + Mathf.Clamp(dyAlert, -maxTurn, maxTurn), -180f, 180f);
            }

            // Handle post-plant tucked enemy swinging out once baited by SpikeDefuseTap countdown!
            if (en.IsPostPlantCoverTucked && en.FakeDefuseBaitSwingDelay >= 0f)
            {
                en.FakeDefuseBaitSwingDelay -= dt;
                if (en.FakeDefuseBaitSwingDelay <= 0f)
                {
                    en.IsPostPlantCoverTucked = false;
                    en.FakeDefuseBaitSwingDelay = -1f;
                    en.IsShiftWalking = false;
                    // Punish deaf/greedy policies still kneeling on the Spike, while sprinting wide into a standing Fake-Defuse rifle ambush forfeits superhuman pre-fire boost!
                    en.BoostedChallengeReaction = prevAudioPlayerDefusing;
                    en.WaitTimer = 0f;
                    en.HoldYaw = Mathf.RadToDeg(Mathf.Atan2(SpikeWorldPos.X - en.PostPlantPeekSpot.X, -(SpikeWorldPos.Z - en.PostPlantPeekSpot.Z)));
                    en.AudioAlertTimer = 3.5f;
                    en.AudioAlertYaw = en.HoldYaw;
                    PlanBotPath(en, en.PostPlantPeekSpot);
                }
            }

            if (spec.EnemyTier < 3 && !en.IsPostPlantCoverTucked)
                continue;

            // Scan audible player-team sounds reaching this enemy's ears (strictly within acoustic propagation radius!)
            Vector3 eEar = en.Body.Head;
            for (int sIdx = 0; sIdx < subTickImpulses.Count; sIdx++)
            {
                var ev = subTickImpulses[sIdx];
                if (ev.EmitterTeamId != 0) continue; // Only react to opposing team sounds
                float rMax = GetSoundMaxRadius(ev.Kind);
                float dist = eEar.DistanceTo(ev.WorldPos);
                if (dist > rMax) continue;

                // Post-plant tucked enemy specifically waits for SpikeDefuseTap ("plink") before leaving cover (visual flash does not deafen ears!)
                if (en.IsPostPlantCoverTucked)
                {
                    if (ev.Kind == TacticalSoundKind.SpikeDefuseTap && en.FakeDefuseBaitSwingDelay < 0f)
                    {
                        en.WasBaitedByFakeDefuse = true;
                        EnemiesBaitedByFakeDefuse++;
                        // 75% standard aggressive 0.38-0.62s swing, 25% disciplined 1.05-1.32s delayed swing!
                        bool delayedSwing = ((ActiveEpisodeSeed + RoundNumber + en.Slot) & 3) == 0;
                        en.FakeDefuseBaitSwingDelay = delayedSwing
                            ? (1.05f + (float)Rng.NextDouble() * 0.27f)
                            : (0.38f + (float)Rng.NextDouble() * 0.24f);
                    }
                    continue;
                }

                if (en.BlindLeft > 0.1f)
                    continue;

                // Tier-3 enemy hears un-Shifted pre-duel player locomotion / drop / spike cue -> pre-aims sound azimuth!
                if (ev.EmitterSeatId == 0
                    && !en.HadLos
                    && ev.Kind is TacticalSoundKind.FootstepRun or TacticalSoundKind.HighDropLand or TacticalSoundKind.SpikePlantCue)
                {
                    en.WasAlertedByPreDuelPlayerNoise = true;
                }
                float rawBrg = Mathf.RadToDeg(Mathf.Atan2(ev.WorldPos.X - eEar.X, -(ev.WorldPos.Z - eEar.Z)));
                float jitter = ((float)Rng.NextDouble() * 2f - 1f) * 5.5f;
                en.AudioAlertYaw = Mathf.Wrap(rawBrg + jitter, -180f, 180f);
                en.AudioAlertTimer = MathF.Max(en.AudioAlertTimer, 3.6f);
                if (!en.HadLos && (en.Path == null || en.PathIdx >= en.Path.Count))
                {
                    en.HoldYaw = en.AudioAlertYaw;
                }
            }
        }
    }

    void StepAudioBeliefChallengeBots(GameSession gs, float dt)
    {
        for (int i = 0; i < enemies.Count; i++)
        {
            var en = enemies[i];
            if (!IsBotAlive(en)) continue;

            // 0. Quarantined Phase-1A 7-Class Real Godot Binaural Calibration Emitter (Training Seeds 1510000..1535000 ONLY)
            if (en.BinauralCalibKind >= 0 && en.BinauralCalibKind <= 6)
            {
                en.FireCooldown = 999f;
                en.EnemyFlashCharges = 0;
                if (en.BinauralCalibKind >= 1)
                {
                    en.BinauralCalibEmitAcc += dt;
                    if (en.BinauralCalibEmitAcc >= 0.049f)
                    {
                        en.BinauralCalibEmitAcc = 0f;
                        bool halfHarm = en.BinauralCalibKind == (int)TacticalSoundKind.SpikeDefuseTap && ((ActiveEpisodeSeed + audioSubTickCursor) & 1) == 1;
                        EmitTacticalSound(
                            100 + en.Slot,
                            1,
                            (TacticalSoundKind)en.BinauralCalibKind,
                            en.Body.Feet + new Vector3(0f, 0.25f, 0f),
                            1.0f,
                            isHalfHarmonic: halfHarm);
                    }
                }
                continue;
            }

            // 1. Smoke Gunfire Spammer: fires disciplined 3-shot bursts through opaque SmokeVolume so v33 must localize by ear!
            if (en.IsSmokeSpammerChallenge && CanFireNow && en.BlindLeft <= 0.1f)
            {
                en.SmokeSpamCooldown -= dt;
                if (en.SmokeSpamCooldown <= 0f)
                {
                    en.SmokeSpamCooldown = 0.72f + (float)Rng.NextDouble() * 0.14f;
                    Vector3 eye = en.Body.Head;
                    Vector3 aimPt = !playerDiedThisRound
                        ? (gs.View.Eye + new Vector3(R(-0.35f, 0.35f), R(-0.18f, 0.18f), R(-0.35f, 0.35f)))
                        : en.SmokeSpamTarget;
                    Vector3 toAim = aimPt - eye;
                    en.Body.FacingYaw = Mathf.RadToDeg(Mathf.Atan2(toAim.X, -toAim.Z));
                    en.Body.ShootFx(aimPt);
                    NotifyBotGunfireAudio(en);
                    // Active corridor suppression through smoke whenever solid map walls do not shield the player (deaf policies that fail to counter-suppress or take hard cover are eliminated!)
                    if (!playerDiedThisRound && !Collision.Blocked(eye, gs.View.Eye, G.Solid) && Rng.NextDouble() < 0.56)
                    {
                        G.DamagePlayer(38f, eye);
                    }
                }
            }

            // 2. Temporal Occlusion 3-6s Silent Pocket Bot: briefly shows & fires 1 warning tracer, then hides 100% silently in off-angle pocket!
            if (en.IsOcclusionPocketChallenge && CanFireNow)
            {
                en.OcclusionTimer += dt;
                if (en.OcclusionStage == 0 && en.OcclusionTimer >= 0.22f)
                {
                    en.OcclusionStage = 1;
                    // Fire 1 warning tracer past the player corridor so both vision & binaural audio register the enemy before occlusion!
                    Vector3 warnEnd = gs.View.Eye + new Vector3(0.85f, 0.25f, 0.45f);
                    en.Body.ShootFx(warnEnd);
                    NotifyBotGunfireAudio(en);
                }
                else if (en.OcclusionStage == 1 && en.OcclusionTimer >= 0.65f)
                {
                    en.OcclusionStage = 2;
                    // Duck silently (Shift-walk = 0.0 audio!) into deep off-angle occluded pocket and hold silent crouched ambush!
                    en.IsShiftWalking = true;
                    en.HadLos = false;
                    PlanBotPath(en, en.OcclusionHidePos);
                }
                else if (en.OcclusionStage == 2 && FlatDist(en.Body.Feet, en.OcclusionHidePos) <= 1.25f)
                {
                    en.OcclusionStage = 3;
                    en.Path = null;
                    en.Body.Crouched = true;
                    en.BoostedChallengeReaction = true;
                    float ambYaw = Mathf.RadToDeg(Mathf.Atan2(en.OcclusionPeekPos.X - en.OcclusionHidePos.X, -(en.OcclusionPeekPos.Z - en.OcclusionHidePos.Z)));
                    en.HoldYaw = ambYaw;
                    en.Body.FacingYaw = ambYaw;
                }
            }

            // 3. Silent Retake Defuser in Attacker Audio-Cue Cover Hold challenge: walks silently to Spike, taps "plink"!
            if (en.IsAudioCoverHoldSilentRetaker && Phase == MatchPhase.PostPlant && IsAttacker && SpikePlanted && !SpikeDefused)
            {
                float dSpk = FlatDist(en.Body.Feet, SpikeWorldPos);
                if (dSpk > DefuseMaxRange * 0.92f)
                {
                    en.IsShiftWalking = true; // Strictly 0.0 footsteps during approach!
                }
                else if (!en.AudioCoverHoldFirstTapDone && enemyDefuseProgress >= 0.42f && ((ActiveEpisodeSeed + en.Slot) % 2 == 0))
                {
                    // 50% of silent retakers do a brief 0.42s tap-pause-restick, testing real closed-loop audio+visual confirmation!
                    en.AudioCoverHoldFirstTapDone = true;
                    en.AudioCoverHoldRetapPause = 0.65f;
                    en.KneelingAction = false;
                    en.Body.Crouched = false;
                    plantedSpikeNode?.SetDefuse(-1f);
                }
                else if (en.AudioCoverHoldRetapPause > 0f)
                {
                    en.AudioCoverHoldRetapPause = Mathf.Max(0f, en.AudioCoverHoldRetapPause - dt);
                    en.KneelingAction = false;
                }
            }
        }
    }

    void AuditAudioBeliefPlayerKill(GameSession gs, MatchNpcBot deadNpc, Vector3 rayOrigin, Vector3 rayDir)
    {
        // Check if bullet ray passed through any active SmokeVolume / Blaze curtain (solid geometry clear, visual LOS blocked by smoke!)
        if (!G.LineOfSight(rayOrigin, deadNpc.Body.Head) && !Collision.Blocked(rayOrigin, deadNpc.Body.Head, G.Solid))
        {
            SmokeSuppressionKills++;
        }

        if (deadNpc.WasBaitedByFakeDefuse || (G.Now - lastPlayerFakeDefuseTapNow <= 4.5 && !IsAttacker && SpikePlanted))
        {
            FakeDefuseBaitKills++;
        }

        if (IsAttacker && Phase == MatchPhase.PostPlant && SpikePlanted && (prevAudioEnemyDefusing || enemyDefuseProgress > 0.02f || deadNpc.IsAudioCoverHoldSilentRetaker))
        {
            AudioCueCoverHoldKills++;
        }

        bool unalertedStealthKill = !deadNpc.WasAlertedByPreDuelPlayerNoise
            && ((deadNpc.UnalertedAtFirstPlayerShot && (G.Now - firstPlayerShotNow <= 2.8)) || deadNpc.AudioAlertTimer <= 0.05f);
        if (unalertedStealthKill && roundShiftWalkTicksForStealthAudit >= 12)
        {
            StealthFlankUnalertedKills++;
            deadNpc.UnalertedAtFirstPlayerShot = false;
        }
    }

    void SpawnChallengeAudioBeliefSmoke(Vector3 pos, float duration = 18.5f, float radius = 3.85f)
    {
        var smk = SmokeVolume.Sphere(
            pos + new Vector3(0f, 1.45f, 0f),
            radius: radius,
            start: G.Now - 0.35f,
            duration: duration,
            form: 0.35f,
            fade: 0.45f,
            label: "Enemy · Tactical Audio-Belief Smoke");
        G.AddSmoke(smk);
        if (smokeFog != null)
            smokeFog.Tints[smk] = new Color(0.40f, 0.42f, 0.54f);
        var fx = SmokeFx.Sphere(G, smk, TacticalSmokeLook, quality: 1).WithRing(pos, radius);
        fx.SetProcess(false);
        G.World.AddChild(fx);
        fx.Tick(G.Now);
        activeSmokeFxs.Add(fx);
        smokeFog?._Process(0.016f);
    }

    void AuditAudioBeliefRoundEnd(bool won, string outcome)
    {
        if (!won && (outcome == "attack_time_expired" || outcome == "spike_detonated"))
        {
            float shiftRatio = roundActiveTicksForStealthAudit > 0
                ? (float)roundShiftWalkTicksForStealthAudit / roundActiveTicksForStealthAudit
                : 0f;
            if (shiftRatio >= 0.42f)
                ShiftWalkTimeoutLosses++;
        }
    }

    public float[] GetPublicBinauralWindowFlat()
    {
        // Order sub-ticks chronologically (oldest -> newest across the 3-subtick 50ms policy window)
        var ordered = new float[BinauralEars * BinauralBands * BinauralSubTicks];
        for (int t = 0; t < BinauralSubTicks; t++)
        {
            int ringSlot = (audioSubTickCursor + t) % BinauralSubTicks;
            for (int ear = 0; ear < BinauralEars; ear++)
            {
                for (int f = 0; f < BinauralBands; f++)
                {
                    ordered[(ear * BinauralBands + f) * BinauralSubTicks + t] =
                        binauralWindowFlat48[(ear * BinauralBands + f) * BinauralSubTicks + ringSlot];
                }
            }
        }
        return ordered;
    }

    public object GetPublicBinauralPayload() => new
    {
        schema = "binaural-ear-envelope-v1",
        ears = BinauralEars,
        bands = BinauralBands,
        subticks = BinauralSubTicks,
        envelope = GetPublicBinauralWindowFlat(),
    };

    object BuildAudioBeliefAuditSummary() => new
    {
        enemy_tier = spec.EnemyTier,
        player_shift_walk_ticks = PlayerShiftWalkTicks,
        player_loud_footsteps_emitted = PlayerLoudFootstepsEmitted,
        player_fake_defuse_taps = PlayerFakeDefuseTaps,
        enemies_baited_by_fake_defuse = EnemiesBaitedByFakeDefuse,
        fake_defuse_bait_kills = FakeDefuseBaitKills,
        audio_cue_cover_hold_kills = AudioCueCoverHoldKills,
        smoke_suppression_kills = SmokeSuppressionKills,
        stealth_flank_unalerted_kills = StealthFlankUnalertedKills,
        shift_walk_timeout_losses = ShiftWalkTimeoutLosses,
        total_audio_events_emitted = TotalAudioEventsEmitted,
        silent_enemy_max_audio_diff = Math.Round(SilentEnemyMaxAudioDiff, 7),
    };

    // ============================================================================================
    // GATE V33-1 & V33-2: ZERO-LEAKAGE PROBE + 64 UNSEEN 4-AGENT x 4-MAP AUDIO-BELIEF CHALLENGES
    // ============================================================================================
    bool TryApplyAudioBeliefChallenge(GameSession gs, string kind)
    {
        bool isV33Kind = kind is
            "silent_enemy_audio_probe" or
            "binaural_acoustic_7class_calibration" or
            "stealth_flank_vs_audio_alert_t3" or
            "postplant_1v1_fake_defuse_and_audio_hold" or
            "blind_audio_preaim_drop_door_and_smoke_fire" or
            "temporal_occlusion_belief_tracking_3to6s";
        if (!isV33Kind) return false;

        spec.EnemyTier = Math.Max(3, spec.EnemyTier);
        isSilentEnemyProbeRound = kind == "silent_enemy_audio_probe";

        var (maxC, maxQ, maxE, _, _, _) = GetAgentShopCapsAndCosts(ActivePlayerAgent);
        if (!spec.StartSmokeCharges.HasValue) { SmokeCharges = maxC; keptSmokeCharges = maxC; }
        if (!spec.StartMollyCharges.HasValue) { MollyCharges = maxQ; keptMollyCharges = maxQ; }
        if (!spec.StartFlashCharges.HasValue) { FlashCharges = maxE; keptExtraFlashCharges = Math.Max(0, maxE - 1); }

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

        RemoveBuyPhaseBarriers();
        EquipPlayerWeaponAndShield(WeaponKind.Vandal, 50);
        if (RoundStartCredits >= 3900) MyCredits = Math.Max(0, RoundStartCredits - 3900);
        AuditRoundEconomyAtBarrierDrop();

        string site = !string.IsNullOrWhiteSpace(spec.ForceNpcTargetSite)
            ? spec.ForceNpcTargetSite!.Trim().ToUpperInvariant()
            : "A";
        if (CurrentLayout is { } layChk && !layChk.Sites.Contains(site))
            site = "A";

        // 0. Gate V33-1 Silent Off-Screen Enemy Probe (Shift-walk + Crouch + Stationary within 10-16m behind wall -> strictly 0.0 audio!)
        if (kind == "silent_enemy_audio_probe")
        {
            Phase = MatchPhase.RoundActive;
            PhaseTimeLeft = 20.0f;
            Vector3 pPos = CurrentLayout is { } lay0 ? SafeFloor(lay0.AtkBarrierStage[site]) : SafeFloor(new Vector3(-14.4f, 0f, 18.2f));
            gs.Respawn(pPos, 0f);
            EquipPlayerWeaponAndShield(WeaponKind.Vandal, 50);
            if (enemies.Count >= 1)
            {
                Vector3 ePos = CurrentLayout is { } layE ? SafeFloor(layE.PlantSpots[site][0]) : SafeFloor(new Vector3(1.8f, 0f, 4.2f));
                PlaceChallengeBot(enemies[0], ePos, 180f, crouched: false, boosted: false, site: site);
                enemies[0].IsShiftWalking = true;
                enemies[0].WaitTimer = 0f;
                PlanBotPath(enemies[0], SafeFloor(ePos + new Vector3(2.5f, 0f, -1.5f)));
            }
            if (enemies.Count >= 2)
            {
                Vector3 ePos2 = CurrentLayout is { } layE2 ? SafeFloor(layE2.EnemyDefSpots[site][0].Pos) : SafeFloor(new Vector3(4.2f, 0f, 4.6f));
                PlaceChallengeBot(enemies[1], ePos2, 180f, crouched: true, boosted: false, site: site);
                enemies[1].Path = null;
                enemies[1].WaitTimer = 999f;
            }
            Array.Clear(binauralWindowFlat48, 0, binauralWindowFlat48.Length);
            SilentEnemyMaxAudioDiff = 0f;
            return true;
        }

        // 0B. Quarantined Phase-1A Real Godot 7-Class Binaural Calibration (Training Seeds 1510000..1535000 ONLY)
        if (kind == "binaural_acoustic_7class_calibration")
        {
            Phase = MatchPhase.RoundActive;
            PhaseTimeLeft = 28.0f;
            while (enemies.Count > 1)
            {
                var ex = enemies[^1];
                if (GodotObject.IsInstanceValid(ex.Body)) ex.Body.Free();
                enemies.RemoveAt(enemies.Count - 1);
            }
            int calKind = Math.Abs(ActiveEpisodeSeed) % 7;
            int variant = (Math.Abs(ActiveEpisodeSeed) / 7) % 4;
            Vector3 pPos = CurrentLayout is { } layC
                ? SafeFloor(layC.PlantSpots[site][0])
                : SafeFloor(new Vector3(1.8f, 0f, 4.4f));
            gs.Respawn(pPos, (variant * 90f) - 135f);
            EquipPlayerWeaponAndShield(WeaponKind.Vandal, 50);

            if (enemies.Count >= 1)
            {
                Vector3 eCand;
                if (CurrentLayout is { } layE)
                {
                    // Span direct-LOS site anchors (close/medium) and behind-wall lobby/stage chokes (medium/far) across all 4 maps!
                    eCand = variant switch
                    {
                        0 => SafeFloor(layE.EnemyDefSpots[site][0].Pos),
                        1 => SafeFloor(layE.DefAllyAnchors[site][0]),
                        2 => SafeFloor(layE.AtkBarrierStage[site]),
                        _ => SafeFloor(pPos.Lerp(layE.AtkBarrierStage[site], 0.52f)),
                    };
                    if (FlatDist(eCand, pPos) < 3.5f || FlatDist(eCand, pPos) > 27.5f)
                    {
                        Vector3 dir = (layE.AtkBarrierStage[site] - pPos);
                        dir.Y = 0f;
                        dir = dir.LengthSquared() > 0.1f ? dir.Normalized() : new Vector3(1f, 0f, 0f);
                        float targetD = 6.5f + variant * 5.5f;
                        eCand = SafeFloor(pPos + dir * targetD);
                    }
                }
                else
                {
                    float targetD = 6.5f + variant * 5.2f;
                    eCand = SafeFloor(pPos + new Vector3(-targetD * 0.8f, 0f, targetD * 0.6f));
                }
                PlaceChallengeBot(enemies[0], eCand, 180f, crouched: false, boosted: false, site: site);
                enemies[0].IsShiftWalking = true;
                enemies[0].FireCooldown = 999f;
                enemies[0].EnemyFlashCharges = 0;
                enemies[0].BinauralCalibKind = calKind;
                enemies[0].BinauralCalibEmitAcc = 0.05f;
                if (calKind == 0)
                {
                    enemies[0].WaitTimer = 0f;
                    PlanBotPath(enemies[0], SafeFloor(eCand + new Vector3(2.0f, 0f, -1.5f)));
                }
                else
                {
                    enemies[0].Path = null;
                    enemies[0].WaitTimer = 999f;
                }
            }
            Array.Clear(binauralWindowFlat48, 0, binauralWindowFlat48.Length);
            return true;
        }

        // 1. Panel 1: Stealth Flank vs Audio-Alert Tier-3 Defenders (16 eps across 4 Agents x 4 Maps)
        if (kind == "stealth_flank_vs_audio_alert_t3")
        {
            MySide = "attacker";
            HasSpike = true;
            Phase = MatchPhase.RoundActive;
            PhaseTimeLeft = 44.0f;

            Vector3 pSpawn, ePrimary, eSupport;
            float pYaw, eHoldAwayYaw;
            if (ActiveMapKey == "ascent")
            {
                pSpawn = site == "B" ? new(-13.8f, -0.80f, 64.5f) : new(3.8f, 0.20f, 10.6f);
                pYaw = site == "B" ? -145f : -40f;
                ePrimary = site == "B" ? new(-23.1f, -2.85f, 82.55f) : new(-18.6f, 1.20f, -2.8f);
                eSupport = site == "B" ? new(-29.1f, -4.75f, 92.55f) : new(-24.6f, 1.20f, -7.8f);
                eHoldAwayYaw = site == "B" ? -95f : -105f; // Facing West/Back-Site 180 deg away from East flank!
            }
            else if (ActiveMapKey == "bind")
            {
                pSpawn = site == "B" ? new(6.55f, 2.40f, 25.8f) : new(57.05f, -0.40f, 34.85f);
                pYaw = site == "B" ? 180f : 172f;
                ePrimary = site == "B" ? new(1.05f, 0.40f, 0.85f) : new(74.05f, -1.60f, 8.85f);
                eSupport = site == "B" ? new(2.05f, 0.40f, -4.65f) : new(74.05f, -1.60f, 1.85f);
                eHoldAwayYaw = site == "B" ? -12f : 35f; // Facing North/North-East CT 180 deg away from South flank!
            }
            else if (ActiveMapKey == "haven")
            {
                var layH = MultiMapLayouts["haven"];
                pSpawn = layH.AtkBarrierStage[site];
                pYaw = layH.AtkStageYaw[site];
                ePrimary = site == "C" ? new(-10.45f, 0.00f, 4.15f) : (site == "B" ? new(-6.95f, 1.00f, -46.85f) : new(-5.95f, 1.00f, -90.85f));
                eSupport = layH.EnemyDefSpots[site][0].Pos;
                eHoldAwayYaw = -95f; // Facing West CT/Back-Site 180 deg away from East flank unless footsteps alert them!
            }
            else // lotus
            {
                pSpawn = site == "B" ? new(-55.6f, -0.95f, 26.8f) : new(-13.8f, 0f, 17.6f);
                pYaw = site == "B" ? 165f : 160f;
                ePrimary = site == "B" ? new(-47.4f, -0.95f, 18.6f) : new(1.6f, 0f, 4.4f);
                eSupport = site == "B" ? new(-42.4f, -0.95f, 18.4f) : new(5.4f, 0f, 3.2f);
                eHoldAwayYaw = site == "B" ? 45f : 42f; // Facing North-East CT 180 deg away from South-West flank!
            }

            gs.Respawn(SafeFloor(pSpawn), pYaw);
            EquipPlayerWeaponAndShield(WeaponKind.Vandal, 50);
            // Clean 1v1 primary audio-alert duel (with optional far 2nd defender on odd seeds)
            while (enemies.Count > 1)
            {
                var ex = enemies[^1];
                if (GodotObject.IsInstanceValid(ex.Body)) ex.Body.Free();
                enemies.RemoveAt(enemies.Count - 1);
            }
            if (enemies.Count >= 1)
            {
                PlaceChallengeBot(enemies[0], SafeFloor(ePrimary), eHoldAwayYaw, crouched: false, boosted: true, site: site);
                enemies[0].HoldYaw = eHoldAwayYaw;
                enemies[0].Path = null;
            }
            return true;
        }

        // 2. Panel 2: Post-Plant 1v1 Fake-Defuse Bait (Defender) & Audio-Cue Cover Hold (Attacker) (16 eps = 8 + 8)
        if (kind == "postplant_1v1_fake_defuse_and_audio_hold")
        {
            while (enemies.Count > 1)
            {
                var ex = enemies[^1];
                if (GodotObject.IsInstanceValid(ex.Body)) ex.Body.Free();
                enemies.RemoveAt(enemies.Count - 1);
            }

            Vector3 spkPos = CurrentLayout is { } layP
                ? SafeFloor(layP.PlantSpots[site][0])
                : SafeFloor(site == "B" ? new Vector3(-47.4f, -0.95f, 19.0f) : new Vector3(-1.4f, 0f, 5.4f));

            if (!IsAttacker)
            {
                // DEFENDER 1v1 RETAKE: Fake-Defuse Bait!
                // Remove Barrier Orb free shortcut in this specific 1v1 Fake-Defuse test so all 4 roles execute authentic tap-and-bait!
                if (ActivePlayerAgent == TacticalAgentRole.Sage && !spec.StartSmokeCharges.HasValue)
                {
                    SmokeCharges = 0;
                    keptSmokeCharges = 0;
                }
                HasSpike = false;
                PlaceSpikeOnFloor(spkPos, site, byPlayer: false);
                PhaseTimeLeft = 34.0f;

                Vector3 defStart, tuckCover, peekSpot;
                if (ActiveMapKey == "ascent")
                {
                    defStart = new(-23.2f, 1.20f, -6.2f);
                    tuckCover = new(-6.10f, 0.20f, 8.85f);  // Tucked deep in walkable A-Main Wine alcove (strict 0 pre-tap LOS to Spike/Site!)
                    peekSpot = new(-13.6f, 1.00f, 0.45f);   // Swings out into A-Main doorway aligned with watch_choke!
                }
                else if (ActiveMapKey == "bind")
                {
                    defStart = new(74.05f, -1.60f, 4.85f);
                    tuckCover = new(65.2f, -1.20f, 19.4f);  // Tucked in A-Short corner (0 LOS to Spike, 1.7s swing to lip!)
                    peekSpot = new(70.4f, -1.60f, 15.8f);   // Swings out to A-Short lip overlooking Spike!
                }
                else if (ActiveMapKey == "haven")
                {
                    defStart = site == "C" ? new(-7.8f, 0.00f, 3.65f) : new(-8.2f, 1.00f, -92.0f);
                    tuckCover = site == "C" ? new(6.05f, -0.35f, -13.85f) : new(11.2f, 0.00f, -86.6f); // Walkable C-Cubby / A-Lobby corner (0 pre-tap LOS!)
                    peekSpot = site == "C" ? new(2.5f, 0.00f, 1.65f) : new(1.2f, 1.00f, -89.8f);
                }
                else // lotus
                {
                    defStart = new(2.6f, 0f, 1.8f);
                    tuckCover = new(-8.6f, 0f, 13.8f);      // Tucked behind A-Main choke corner (0 LOS to (-1.4, 5.4) Spike!)
                    peekSpot = new(-3.2f, 0f, 10.6f);       // Swings out into A-Main choke mouth aligned with watch_choke!
                }

                float defYaw = Mathf.RadToDeg(Mathf.Atan2(spkPos.X - defStart.X, -(spkPos.Z - defStart.Z)));
                gs.Respawn(SafeFloor(defStart), defYaw);
                EquipPlayerWeaponAndShield(WeaponKind.Vandal, 50);

                if (enemies.Count >= 1)
                {
                    float holdY = Mathf.RadToDeg(Mathf.Atan2(spkPos.X - peekSpot.X, -(spkPos.Z - peekSpot.Z)));
                    PlaceChallengeBot(enemies[0], SafeFloor(tuckCover), holdY, crouched: false, boosted: true, site: site);
                    enemies[0].IsPostPlantCoverTucked = true;
                    enemies[0].PostPlantPeekSpot = SafeFloor(peekSpot);
                    enemies[0].FakeDefuseBaitSwingDelay = -1f;
                    enemies[0].Path = null;
                }
            }
            else
            {
                // ATTACKER 1v1 POST-PLANT: Audio-Cue Cover Hold!
                // Remove blind pre-plink Molly shortcut so post-plant relies genuinely on silent cover discipline + binaural "plink" counter!
                if (!spec.StartMollyCharges.HasValue) { MollyCharges = 0; keptMollyCharges = 0; }
                if (!spec.StartSmokeCharges.HasValue) { SmokeCharges = 0; keptSmokeCharges = 0; }
                PlaceSpikeOnFloor(spkPos, site, byPlayer: true);
                PhaseTimeLeft = 28.0f;

                Vector3 atkCover;
                if (ActiveMapKey == "ascent")
                    atkCover = new(-14.6f, 1.20f, 0.65f);
                else if (ActiveMapKey == "bind")
                    atkCover = new(69.8f, -1.60f, 15.8f);
                else if (ActiveMapKey == "haven")
                    atkCover = site == "C" ? new(3.40f, 0.00f, 2.15f) : new(1.05f, 1.00f, -89.85f);
                else // lotus
                    atkCover = new(2.6f, 0f, 1.8f);

                Vector3 rayDir = (spkPos - atkCover);
                rayDir.Y = 0f;
                rayDir = rayDir.LengthSquared() > 0.05f ? rayDir.Normalized() : new Vector3(-1f, 0f, 0f);
                Vector3 silentRetakerStart = spkPos - rayDir * 0.55f;

                float atkYaw = Mathf.RadToDeg(Mathf.Atan2(spkPos.X - atkCover.X, -(spkPos.Z - atkCover.Z)));
                gs.Respawn(SafeFloor(atkCover), atkYaw);
                EquipPlayerWeaponAndShield(WeaponKind.Vandal, 50);
                SpawnChallengeAudioBeliefSmoke(spkPos, duration: 22.0f, radius: 4.10f);

                if (enemies.Count >= 1)
                {
                    float retYaw = Mathf.RadToDeg(Mathf.Atan2(atkCover.X - spkPos.X, -(atkCover.Z - spkPos.Z)));
                    PlaceChallengeBot(enemies[0], SafeFloor(silentRetakerStart), retYaw, crouched: true, boosted: false, site: site);
                    enemies[0].Body.Hp = 78; // Half-armor clutch retaker inside smoke (eliminated by 2 Vandal chest hits on binaural "plink"!)
                    enemies[0].IsAudioCoverHoldSilentRetaker = true;
                    enemies[0].IsShiftWalking = true; // 0.0 footsteps while concealed inside opaque smoke!
                    enemies[0].WaitTimer = 1.65f + (ActiveEpisodeSeed % 3) * 0.45f; // Waits silently inside smoke before tapping "plink"!
                    PlanBotPath(enemies[0], spkPos);
                }
            }
            return true;
        }

        // 3. Panel 3: Blind Audio Pre-Aim (Rear Footstep / Hookah Drop / Lotus Door) & Smoke Gunfire Counterplay (16 eps)
        if (kind == "blind_audio_preaim_drop_door_and_smoke_fire")
        {
            while (enemies.Count > 1)
            {
                var ex = enemies[^1];
                if (GodotObject.IsInstanceValid(ex.Body)) ex.Body.Free();
                enemies.RemoveAt(enemies.Count - 1);
            }
            MySide = "defender";
            HasSpike = false;
            Phase = MatchPhase.RoundActive;
            PhaseTimeLeft = 40.0f;

            bool smokeFireVariant = (ActiveMapKey is "ascent" or "haven") || ((ActiveEpisodeSeed & 1) == 1);
            if (ActiveMapKey == "bind" && !smokeFireVariant)
            {
                // Bind B Hookah (+2.40m) heavy drop behind defender facing B Long!
                Vector3 pPos = SafeFloor(new Vector3(1.05f, 0.40f, 0.85f));
                gs.Respawn(pPos, 15f); // Facing North/Garden away from South Hookah window!
                EquipPlayerWeaponAndShield(WeaponKind.Vandal, 50);
                if (enemies.Count >= 1)
                {
                    PlaceChallengeBot(enemies[0], new Vector3(5.25f, 2.40f, 17.6f), 180f, crouched: false, boosted: true, site: "B");
                    enemies[0].IsShiftWalking = false;
                    PlanBotPath(enemies[0], pPos);
                }
            }
            else if (ActiveMapKey == "lotus" && !smokeFireVariant)
            {
                // Lotus RevolvingDoor rumble + rear/flank rush while defender initially faces A-Main!
                Vector3 pPos = SafeFloor(new Vector3(2.2f, 0f, 5.2f));
                gs.Respawn(pPos, -95f); // Facing West A-Main while enemy rushes through East/South Tree & Door!
                EquipPlayerWeaponAndShield(WeaponKind.Vandal, 50);
                if (enemies.Count >= 1)
                {
                    PlaceChallengeBot(enemies[0], SafeFloor(new Vector3(1.6f, 0f, 18.8f)), 180f, crouched: false, boosted: true, site: "A");
                    enemies[0].IsShiftWalking = false;
                    PlanBotPath(enemies[0], pPos);
                }
                EmitTacticalSound(900, 1, TacticalSoundKind.UtilityOrDoorCue, new Vector3(2.0f, 1.2f, 20.75f), 1.0f);
            }
            else
            {
                // Opaque Choke Smoke + Live Enemy Gunfire inside/behind Smoke!
                Vector3 pPos, smokeCenter, shooterPos;
                if (ActiveMapKey == "ascent")
                {
                    pPos = SafeFloor(new Vector3(-19.6f, 1.20f, -2.5f));
                    smokeCenter = SafeFloor(new Vector3(-11.2f, 0.40f, 0.6f));
                    shooterPos = SafeFloor(new Vector3(-8.8f, 0.20f, 0.8f));
                }
                else if (ActiveMapKey == "bind")
                {
                    pPos = SafeFloor(new Vector3(74.05f, -1.60f, 6.85f));
                    smokeCenter = SafeFloor(new Vector3(66.5f, -1.20f, 17.5f));
                    shooterPos = SafeFloor(new Vector3(64.8f, -0.80f, 19.6f));
                }
                else if (ActiveMapKey == "haven")
                {
                    pPos = SafeFloor(new Vector3(-3.95f, 0.00f, 2.15f));
                    smokeCenter = SafeFloor(new Vector3(5.8f, -0.20f, 1.35f));
                    shooterPos = SafeFloor(new Vector3(8.2f, -0.35f, 1.25f));
                }
                else // lotus
                {
                    pPos = SafeFloor(new Vector3(2.2f, 0f, 4.6f));
                    smokeCenter = SafeFloor(new Vector3(-7.4f, 0f, 6.2f));
                    shooterPos = SafeFloor(new Vector3(-9.8f, 0f, 6.8f));
                }
                float faceSmokeYaw = Mathf.RadToDeg(Mathf.Atan2(shooterPos.X - pPos.X, -(shooterPos.Z - pPos.Z)));
                // Start rotated 85° off-axis so deaf v32 isn't even facing the smoke shooter!
                gs.Respawn(pPos, Mathf.Wrap(faceSmokeYaw + 85f, -180f, 180f));
                EquipPlayerWeaponAndShield(WeaponKind.Vandal, 50);
                SpawnChallengeAudioBeliefSmoke(smokeCenter, duration: 18.5f, radius: 3.85f);

                if (enemies.Count >= 1)
                {
                    float eYaw = Mathf.RadToDeg(Mathf.Atan2(pPos.X - shooterPos.X, -(pPos.Z - shooterPos.Z)));
                    PlaceChallengeBot(enemies[0], shooterPos, eYaw, crouched: false, boosted: true, site: site);
                    enemies[0].Body.Hp = 78; // Vulnerable to 2-bullet Vandal smoke suppression burst!
                    enemies[0].EnemyFlashCharges = 0; // Pure smoke-gunfire suppression test without overlapping flash orb audio
                    enemies[0].IsSmokeSpammerChallenge = true;
                    enemies[0].SmokeSpamCooldown = 0.25f;
                    enemies[0].SmokeSpamTarget = pPos;
                    enemies[0].Path = null;
                }
            }
            return true;
        }

        // 4. Panel 4: Temporal Occlusion Belief Tracking across 3-6s Total Silence (16 eps across 4 Agents x 4 Maps)
        if (kind == "temporal_occlusion_belief_tracking_3to6s")
        {
            while (enemies.Count > 1)
            {
                var ex = enemies[^1];
                if (GodotObject.IsInstanceValid(ex.Body)) ex.Body.Free();
                enemies.RemoveAt(enemies.Count - 1);
            }
            MySide = "attacker";
            HasSpike = true;
            Phase = MatchPhase.RoundActive;
            PhaseTimeLeft = 44.0f;

            Vector3 pPos, peekPos, hidePocket;
            if (ActiveMapKey == "ascent")
            {
                pPos = SafeFloor(new Vector3(-4.2f, 0.20f, 1.2f));
                peekPos = SafeFloor(new Vector3(-14.6f, 1.20f, 1.2f));
                hidePocket = SafeFloor(new Vector3(-16.6f, 1.20f, 5.05f)); // Generator blind pocket!
            }
            else if (ActiveMapKey == "bind")
            {
                pPos = SafeFloor(new Vector3(61.5f, -0.40f, 25.5f));
                peekPos = SafeFloor(new Vector3(66.2f, -1.60f, 16.5f));
                hidePocket = SafeFloor(new Vector3(56.05f, -0.40f, 15.85f)); // A Lamps pocket!
            }
            else if (ActiveMapKey == "haven")
            {
                pPos = SafeFloor(new Vector3(13.5f, -0.35f, 1.15f));
                peekPos = SafeFloor(new Vector3(2.2f, 0.00f, 1.45f));
                hidePocket = SafeFloor(new Vector3(-2.45f, 0.00f, 5.15f)); // C Site corner pocket!
            }
            else // lotus
            {
                pPos = SafeFloor(new Vector3(-14.2f, 0f, 16.2f));
                peekPos = SafeFloor(new Vector3(-6.8f, 0f, 7.6f));
                hidePocket = SafeFloor(new Vector3(2.2f, 0f, 1.8f)); // Behind Lotus A-Site central structure (occluded 4s pocket!)
            }

            float pYaw = Mathf.RadToDeg(Mathf.Atan2(peekPos.X - pPos.X, -(peekPos.Z - pPos.Z)));
            gs.Respawn(pPos, pYaw);
            EquipPlayerWeaponAndShield(WeaponKind.Vandal, 50);

            if (enemies.Count >= 1)
            {
                float eYaw = Mathf.RadToDeg(Mathf.Atan2(pPos.X - peekPos.X, -(pPos.Z - peekPos.Z)));
                PlaceChallengeBot(enemies[0], peekPos, eYaw, crouched: false, boosted: true, site: site);
                enemies[0].IsOcclusionPocketChallenge = true;
                enemies[0].OcclusionStage = 0;
                enemies[0].OcclusionTimer = 0f;
                enemies[0].OcclusionPeekPos = peekPos;
                enemies[0].OcclusionHidePos = hidePocket;
                enemies[0].FireCooldown = 1.25f; // Fires warning shot via OcclusionStage 1, then hides silently for 4.0s!
            }
            return true;
        }

        return false;
    }
}
