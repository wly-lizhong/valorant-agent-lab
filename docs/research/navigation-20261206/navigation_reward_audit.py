"""Historical v0.1 arithmetic audit, not game tests or the execution default.

This candidate was rejected after a stochastic risk counterexample; see
navigation_reward_candidate_v2_audit.py and navigation-reward-design.md.

Standard library only. Writes a small evidence JSON beside the planning docs.
No project import, model training, game launch, server access, or network use.
"""
import json
import math
from pathlib import Path

TAU = 100.0
TIME_COST = 0.05
DISTANCE_SCALE = 10.0
BETA = 1.0
SUCCESS = 10.0
FAILURE = -10.0
TASK_CAP_SECONDS = 120.0


def potential(distance):
    if not math.isfinite(distance) or distance < 0:
        raise ValueError("Distance must be finite, non-negative and validated")
    return -distance / (distance + DISTANCE_SCALE)


def interval(distance_before, distance_after, dt, terminal=None):
    if not math.isfinite(dt) or dt <= 0:
        raise ValueError("Duration must be positive")
    if terminal not in (None, SUCCESS, FAILURE):
        raise ValueError("Only the registered task outcomes are accepted")
    before = potential(distance_before)
    discount = math.exp(-dt / TAU)
    # A real fall may leave the navigation mesh. Terminal potential is zero;
    # do not discard its failure reward for lack of an after-distance.
    after = 0.0 if terminal is not None else potential(distance_after)
    time = -TIME_COST * TAU * (1.0 - discount)
    end = discount * terminal if terminal is not None else 0.0
    shaping = BETA * (discount * after - before)
    return time + end + shaping, time + end, shaping, discount


def rollout(seconds, dt, distance_at_fraction, terminal=None):
    steps = round(seconds / dt)
    if steps < 1 or not math.isclose(steps * dt, seconds, abs_tol=1e-10):
        raise ValueError("The synthetic duration must divide into equal steps")
    total = base = shaping = 0.0
    weight = 1.0
    for index in range(steps):
        before = distance_at_fraction(index / steps)
        after = distance_at_fraction((index + 1) / steps)
        end = terminal if index == steps - 1 else None
        reward, raw, potential_delta, discount = interval(before, after, dt, end)
        total += weight * reward
        base += weight * raw
        shaping += weight * potential_delta
        weight *= discount
    return dict(total=total, base=base, shaping=shaping,
                seconds=seconds, discount=weight)


def success_predicate(*, in_target=True, correct_floor=True, valid_feet=True,
                      grounded=True, dead=False, rescued=False, hold=0.5,
                      speed=0.0, move_keys_released=True):
    """Proposed scoring-side predicate; truth is not an actor input."""
    return (in_target and correct_floor and valid_feet and grounded
            and not dead and not rescued and hold >= 0.5
            and speed <= 0.1 and move_keys_released)


def main():
    cases = {}
    checks = []

    def check(name, passed):
        checks.append(dict(name=name, passed=bool(passed)))
        if not passed:
            raise AssertionError(name)

    def same(left, right):
        return math.isclose(left, right, abs_tol=1e-8, rel_tol=0)

    cases["success_10s"] = rollout(10, .05, lambda x: 20 * (1 - x), SUCCESS)
    cases["success_30s"] = rollout(30, .05, lambda x: 20 * (1 - x), SUCCESS)
    cases["idle_20s"] = rollout(20, .05, lambda x: 20)
    cases["loop_20s"] = rollout(20, .05, lambda x: 20 + 8 * math.sin(2 * math.pi * x))
    cases["approach_return_20s"] = rollout(20, .05, lambda x: 20 - 20 * min(x, 1 - x))
    cases["timeout_120s"] = rollout(120, .05, lambda x: 20, FAILURE)
    cases["failure_immediately"] = rollout(.05, .05, lambda x: 20, FAILURE)
    fine = rollout(10, .025, lambda x: 20 * (1 - x), SUCCESS)
    check("earlier_success_scores_higher", cases["success_10s"]["total"] > cases["success_30s"]["total"])
    check("idle_is_negative", cases["idle_20s"]["total"] < 0)
    check("closed_loop_has_no_extra_return", same(cases["idle_20s"]["total"], cases["loop_20s"]["total"]))
    check("approach_return_has_no_extra_return", same(cases["idle_20s"]["total"], cases["approach_return_20s"]["total"]))
    check("20hz_40hz_partition_invariance", same(cases["success_10s"]["total"], fine["total"]))
    check("early_failure_not_a_shortcut", cases["failure_immediately"]["total"] < cases["timeout_120s"]["total"])
    check("success_beats_timeout", cases["success_30s"]["total"] > cases["timeout_120s"]["total"])
    check("terminal_shaping_is_same_start_constant", same(cases["success_10s"]["shaping"], -potential(20)) and same(cases["timeout_120s"]["shaping"], -potential(20)))

    partial = rollout(5, .05, lambda x: 20 - 10 * x)
    arbitrary_base_value = 4.0
    corrected_value = arbitrary_base_value - BETA * potential(10)
    shaped_target = partial["total"] + partial["discount"] * corrected_value
    expected_target = partial["base"] + partial["discount"] * arbitrary_base_value - BETA * potential(20)
    check("rollout_cut_bootstrap_cancels_potential", same(shaped_target, expected_target))
    margin = (SUCCESS - FAILURE) * math.exp(-TASK_CAP_SECONDS / TAU) - 2.0
    check("success_failure_margin_with_bounded_optional_cost", margin > 0)

    for label, kwargs in [
        ("wrong_floor", dict(correct_floor=False)),
        ("wrong_goal", dict(in_target=False)),
        ("passing_through", dict(speed=2.0)),
        ("not_held_long_enough", dict(hold=.49)),
        ("pressing_into_wall", dict(move_keys_released=False)),
        ("automatic_fall_rescue", dict(rescued=True)),
        ("dead_in_goal", dict(dead=True)),
    ]:
        check(label + "_not_success", not success_predicate(**kwargs))
    check("valid_stopped_goal_success", success_predicate())

    for initial_distance in (0.1, 2.0, 10.0, 50.0, 200.0):
        for duration in (1.0, 5.0, 30.0):
            synthetic = rollout(duration, .05, lambda x, d=initial_distance: d * (1 - x), SUCCESS)
            expected = (-TIME_COST * TAU * (1 - math.exp(-duration / TAU))
                        + math.exp(-duration / TAU) * SUCCESS
                        - BETA * potential(initial_distance))
            check("telescoping_d" + str(initial_distance) + "_t" + str(duration), same(synthetic["total"], expected))

    rejected = False
    try:
        interval(math.inf, 2.0, .05)
    except ValueError:
        rejected = True
    check("invalid_distance_rejected", rejected)
    fall_reward = interval(20, math.inf, .05, FAILURE)[0]
    check("off_mesh_terminal_failure_is_not_discarded", math.isfinite(fall_reward) and fall_reward < 0)
    result = dict(
        schema="navigation-reward-arithmetic-audit-v1",
        client_date="2026-12-05",
        scope="Synthetic arithmetic and predicate checks only; no game, learning, perception or collision validation",
        parameters=dict(tau_seconds=TAU, time_cost_per_second=TIME_COST,
                        distance_scale_metres=DISTANCE_SCALE, beta=BETA,
                        terminal_success=SUCCESS, terminal_failure=FAILURE,
                        maximum_task_seconds=TASK_CAP_SECONDS,
                        optional_penalty_cap=2.0),
        checks=checks, passed=sum(item["passed"] for item in checks),
        total=len(checks), examples=cases,
        bounded_success_failure_margin=margin,
    )
    destination = Path(__file__).resolve().parent / "evidence" / "navigation-reward-arithmetic-20261205.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(dict(passed=result["passed"], total=result["total"],
                         evidence=str(destination), examples=cases,
                         margin=margin), ensure_ascii=False))


if __name__ == "__main__":
    main()
