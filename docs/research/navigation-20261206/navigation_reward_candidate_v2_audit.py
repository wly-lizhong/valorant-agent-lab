"""Finite-task reward arithmetic only; no game or training is executed.

The older discounted candidate remains in navigation_reward_audit.py as evidence.
This revision limits time preference to a small bonus after actual success.
"""
import json
import math
from pathlib import Path

SUCCESS = 10.0
FAILURE = -10.0
SPEED_BONUS_CAP = 0.5
TASK_CAP = 120.0
DISTANCE_SCALE = 10.0


def potential(distance):
    if not math.isfinite(distance) or distance < 0:
        raise ValueError("A nonterminal distance must be finite and nonnegative")
    return -distance / (distance + DISTANCE_SCALE)


def outcome_score(outcome, elapsed, budget=TASK_CAP):
    if not math.isfinite(budget) or budget <= 0:
        raise ValueError("Invalid task budget")
    if not math.isfinite(elapsed) or not 0 <= elapsed <= budget:
        raise ValueError("Invalid elapsed task time")
    if outcome == "success":
        return SUCCESS + SPEED_BONUS_CAP * (1 - elapsed / budget)
    if outcome == "failure":
        return FAILURE
    raise ValueError("Only real terminal outcomes are scored")


def trajectory(seconds, dt, distance_at_fraction, outcome=None):
    steps = round(seconds / dt)
    if steps < 1 or not math.isclose(steps * dt, seconds, abs_tol=1e-9):
        raise ValueError("Synthetic duration must divide into steps")
    reward = shaping = 0.0
    for i in range(steps):
        before = potential(distance_at_fraction(i / steps))
        terminal = i == steps - 1 and outcome is not None
        # An off-mesh failure must still receive the terminal failure score.
        after = 0.0 if terminal else potential(distance_at_fraction((i + 1) / steps))
        delta = after - before
        shaping += delta
        reward += delta
        if terminal:
            reward += outcome_score(outcome, seconds)
    return dict(total=reward, shaping=shaping, seconds=seconds)


def old_complete_return(seconds, success):
    # Exact v0.1 formula, same initial distance 20 m.
    gamma = math.exp(-seconds / 100.0)
    return -5 * (1 - gamma) + gamma * (10 if success else -10) - potential(20)


def main():
    checks = []

    def check(name, passed):
        checks.append(dict(name=name, passed=bool(passed)))
        if not passed:
            raise AssertionError(name)

    def same(a, b):
        return math.isclose(a, b, rel_tol=0, abs_tol=1e-8)

    straight = lambda x: 20 * (1 - x)
    examples = dict(
        success_10s=trajectory(10, .05, straight, "success"),
        success_30s=trajectory(30, .05, straight, "success"),
        success_at_deadline=trajectory(120, .05, straight, "success"),
        idle_20s=trajectory(20, .05, lambda x: 20),
        loop_20s=trajectory(20, .05, lambda x: 20 + 8 * math.sin(2 * math.pi * x)),
        approach_return_20s=trajectory(20, .05, lambda x: 20 - 20 * min(x, 1 - x)),
        timeout=trajectory(120, .05, lambda x: 20, "failure"),
        immediate_failure=trajectory(.05, .05, lambda x: 20, "failure"),
    )
    check("earlier_success_slightly_preferred", examples["success_10s"]["total"] > examples["success_30s"]["total"])
    check("idle_has_no_positive_gain", same(examples["idle_20s"]["total"], 0))
    check("closed_loop_has_no_positive_gain", same(examples["loop_20s"]["total"], 0))
    check("approach_return_has_no_positive_gain", same(examples["approach_return_20s"]["total"], 0))
    check("20hz_40hz_same_return", same(examples["success_10s"]["total"], trajectory(10, .025, straight, "success")["total"]))
    check("earlier_failure_has_no_reward_advantage", same(examples["immediate_failure"]["total"], examples["timeout"]["total"]))
    check("all_successes_beat_all_failures_same_start", examples["success_at_deadline"]["total"] > examples["immediate_failure"]["total"])
    check("speed_bonus_bounded", all(0 <= outcome_score("success", t) - SUCCESS <= SPEED_BONUS_CAP for t in (0, 1, 10, 30, 120)))

    old_risky = .9 * old_complete_return(10, True) + .1 * old_complete_return(10, False)
    old_safe = old_complete_return(30, True)
    new_risky = .9 * examples["success_10s"]["total"] + .1 * trajectory(10, .05, lambda x: 20, "failure")["total"]
    new_safe = examples["success_30s"]["total"]
    check("old_candidate_counterexample_reproduced", old_risky > old_safe)
    check("new_candidate_prefers_safe_in_counterexample", new_safe > new_risky)
    # A bounded scalar bonus STILL does not implement strict success-first order.
    tiny_risk = .99 * outcome_score("success", .05) + .01 * FAILURE
    slow_safe = outcome_score("success", 120)
    check("scalar_reward_still_needs_success_rate_gate", tiny_risk > slow_safe)

    for initial_distance in (.1, 2, 10, 50, 200):
        for duration in (1, 5, 30):
            trace = trajectory(duration, .05, lambda x, d=initial_distance: d * (1 - x), "success")
            check("terminal_telescope_d" + str(initial_distance) + "_t" + str(duration), same(trace["total"], outcome_score("success", duration) - potential(initial_distance)))

    partial = trajectory(5, .05, lambda x: 20 - 10 * x)
    base_value = 4.0
    check("truncation_bootstrap_correct", same(partial["total"] + base_value - potential(10), base_value - potential(20)))
    fall = trajectory(.05, .05, lambda x: 20 if x == 0 else math.inf, "failure")
    check("off_mesh_terminal_failure_kept", same(fall["total"], FAILURE - potential(20)))
    rejected = False
    try:
        trajectory(.05, .05, lambda x: 20 if x == 0 else math.inf)
    except ValueError:
        rejected = True
    check("invalid_nonterminal_distance_rejected", rejected)

    result = dict(
        schema="navigation-reward-arithmetic-audit-v2",
        client_date="2026-12-05",
        scope="Synthetic arithmetic, including an explicit remaining limitation; no game or training validation",
        parameters=dict(success=SUCCESS, failure=FAILURE, success_only_speed_bonus_cap=SPEED_BONUS_CAP,
                        task_budget_seconds=TASK_CAP, gamma=1.0, distance_scale=DISTANCE_SCALE,
                        per_second_cost=0.0, beta=1.0),
        checks=checks, passed=sum(c["passed"] for c in checks), total=len(checks),
        examples=examples,
        risk_counterexample=dict(old_risky=old_risky, old_safe=old_safe, new_risky=new_risky, new_safe=new_safe),
        remaining_limitation=dict(tiny_risk_very_fast=tiny_risk, always_successful_very_slow=slow_safe,
                                  requirement="Independent success-rate promotion gate; scalar reward is not lexicographic"),
    )
    destination = Path(__file__).resolve().parent / "evidence" / "navigation-reward-arithmetic-v2-20261205.json"
    destination.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
