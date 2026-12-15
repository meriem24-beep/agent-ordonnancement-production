#!/usr/bin/env python3
"""Validate a generated Projet23 production schedule against the source CSV data.

Checks:
- every operation belonging to a scheduled order appears exactly once;
- operation duration, order release date and technological sequence;
- machine type/tool compatibility and operator skills;
- machine/operator availability and daily working windows;
- no machine or operator overlaps;
- weekends, machine downtime and operator absence;
- sequence-dependent setup separation when the schedule contains product_family.

This validates feasibility of the supplied schedule, not optimality.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from datetime import date, datetime, time, timedelta
from pathlib import Path

import pandas as pd


def read_csv(folder: Path, name: str) -> pd.DataFrame:
    return pd.read_csv(folder / f"{name}.csv")


def parse_dt(value: str) -> datetime:
    return datetime.fromisoformat(str(value))


def parse_date(value: str) -> date:
    return date.fromisoformat(str(value))


def parse_time(value: str) -> time:
    return time.fromisoformat(str(value))


def overlaps(a_start: datetime, a_end: datetime,
             b_start: datetime, b_end: datetime) -> bool:
    return a_start < b_end and b_start < a_end



def has_available_setup_window(
    previous_end: int,
    following_start: int,
    setup_minutes: int,
    availability_windows: list[tuple[int, int]],
    downtime_windows: list[tuple[int, int]],
) -> bool:
    """Return whether a contiguous setup fits between two jobs on one machine."""
    if setup_minutes == 0:
        return True
    for window_start, window_end in availability_windows:
        cursor = max(previous_end, window_start)
        limit = min(following_start, window_end)
        if limit - cursor < setup_minutes:
            continue
        for down_start, down_end in sorted(downtime_windows):
            if down_end <= cursor or down_start >= limit:
                continue
            if down_start - cursor >= setup_minutes:
                return True
            cursor = max(cursor, down_end)
        if limit - cursor >= setup_minutes:
            return True
    return False


def check_frozen_operations(baseline: pd.DataFrame, current: pd.DataFrame,
                            replan_at: datetime) -> tuple[list[str], int]:
    """Ensure operations started before the freeze instant remain unchanged."""
    errors: list[str] = []
    current_by_id = current.set_index("operation_id")
    frozen_count = 0
    for old in baseline.itertuples(index=False):
        old_start = parse_dt(old.start)
        if old_start >= replan_at:
            continue
        frozen_count += 1
        if old.operation_id not in current_by_id.index:
            errors.append(f"Frozen operation {old.operation_id} is missing after replanning.")
            continue
        new = current_by_id.loc[old.operation_id]
        unchanged = (
            str(new.machine_id) == str(old.machine_id)
            and str(new.operator_id) == str(old.operator_id)
            and parse_dt(new.start) == old_start
            and parse_dt(new.end) == parse_dt(old.end)
        )
        if not unchanged:
            errors.append(
                f"Frozen operation {old.operation_id} changed assignment or time after replanning."
            )
    return errors, frozen_count


def validate(data_dir: Path, schedule_path: Path,
             baseline_path: Path | None = None,
             replan_at: datetime | None = None) -> dict:
    orders = read_csv(data_dir, "orders").set_index("order_id", drop=False)
    operations = read_csv(data_dir, "operations")
    machines = read_csv(data_dir, "machines").set_index("machine_id", drop=False)
    operators = read_csv(data_dir, "operators").set_index("operator_id", drop=False)
    tools = read_csv(data_dir, "tools").set_index("tool_id", drop=False)
    disruptions = read_csv(data_dir, "disruptions")
    schedule = pd.read_csv(schedule_path)

    required = {
        "operation_id", "order_id", "sequence", "machine_id", "operator_id",
        "start", "end", "duration_minutes", "machine_type"
    }
    missing_columns = sorted(required - set(schedule.columns))
    if missing_columns:
        raise ValueError(f"Schedule is missing columns: {missing_columns}")

    errors: list[str] = []
    warnings: list[str] = []
    checks = defaultdict(int)

    # Parse schedule timestamps and normalize identifiers.
    schedule = schedule.copy()
    for col in ("operation_id", "order_id", "machine_id", "operator_id"):
        schedule[col] = schedule[col].astype(str)
    schedule["start_dt"] = schedule["start"].map(parse_dt)
    schedule["end_dt"] = schedule["end"].map(parse_dt)

    # Replanning invariant: operations already started at the freeze instant
    # must keep their exact start/end, machine and operator assignment.
    if baseline_path is not None:
        if replan_at is None:
            raise ValueError("--replan-at is required when --baseline is supplied.")
        baseline = pd.read_csv(baseline_path)
        baseline_required = {"operation_id", "machine_id", "operator_id", "start", "end"}
        if not baseline_required.issubset(baseline.columns):
            raise ValueError(
                f"Baseline is missing columns: {sorted(baseline_required - set(baseline.columns))}"
            )
        frozen_errors, frozen_count = check_frozen_operations(
            baseline, schedule, replan_at
        )
        errors.extend(frozen_errors)
        checks["frozen_operations_preserved"] = frozen_count

    # Duplicate operations and coverage for all orders represented in this schedule.
    dupes = schedule[schedule.duplicated("operation_id", keep=False)]["operation_id"].unique()
    for oid in dupes:
        errors.append(f"Operation {oid} appears more than once.")
    checks["unique_operation_assignments"] += 1

    scheduled_orders = set(schedule["order_id"])
    unknown_orders = sorted(scheduled_orders - set(orders.index))
    for oid in unknown_orders:
        errors.append(f"Unknown order in schedule: {oid}")

    ops_by_order = {
        order_id: group.sort_values("sequence")
        for order_id, group in operations[operations.order_id.isin(scheduled_orders)].groupby("order_id")
    }
    expected_ops = set(operations[operations.order_id.isin(scheduled_orders)]["operation_id"])
    actual_ops = set(schedule["operation_id"])
    for oid in sorted(expected_ops - actual_ops):
        errors.append(f"Missing operation from schedule: {oid}")
    for oid in sorted(actual_ops - expected_ops):
        errors.append(f"Unexpected operation in schedule: {oid}")
    checks["operation_coverage"] += 1

    op_lookup = operations.set_index("operation_id", drop=False)
    tool_lookup = tools
    machine_lookup = machines
    operator_lookup = operators

    # Disruptions used by this scenario.
    machine_downtime = []
    absent_operators = []
    for event in disruptions.itertuples(index=False):
        if event.event_type == "panne_machine" and pd.notna(event.start_time) and pd.notna(event.end_time):
            d = parse_date(event.event_date)
            machine_downtime.append((
                str(event.target_id),
                datetime.combine(d, parse_time(event.start_time)),
                datetime.combine(d, parse_time(event.end_time)),
            ))
        elif event.event_type == "absence_operateur" and pd.notna(event.start_time) and pd.notna(event.end_time):
            d = parse_date(event.event_date)
            absent_operators.append((
                str(event.target_id),
                datetime.combine(d, parse_time(event.start_time)),
                datetime.combine(d, parse_time(event.end_time)),
            ))

    # Per-operation checks.
    for row in schedule.itertuples(index=False):
        oid = row.operation_id
        if oid not in op_lookup.index:
            continue
        op = op_lookup.loc[oid]
        start, end = row.start_dt, row.end_dt

        if end <= start:
            errors.append(f"{oid}: end must be later than start.")
            continue

        expected_duration = int(op.processing_time_minutes)
        actual_duration = int((end - start).total_seconds() // 60)
        if actual_duration != expected_duration or int(row.duration_minutes) != expected_duration:
            errors.append(
                f"{oid}: duration mismatch (CSV operation={expected_duration}, "
                f"schedule elapsed={actual_duration}, schedule field={row.duration_minutes})."
            )
        checks["duration_consistency"] += 1

        if row.order_id != op.order_id:
            errors.append(f"{oid}: order_id does not match operations.csv.")
        if int(row.sequence) != int(op.sequence):
            errors.append(f"{oid}: sequence does not match operations.csv.")

        if row.order_id in orders.index:
            release = parse_date(orders.loc[row.order_id, "release_date"])
            if start.date() < release:
                errors.append(f"{oid}: starts before order release date {release}.")
        checks["order_release_dates"] += 1

        if start.weekday() >= 5 or end.date() != start.date():
            errors.append(f"{oid}: operation must stay within one Monday-Friday working day.")
        checks["working_calendar"] += 1

        if row.machine_id not in machine_lookup.index:
            errors.append(f"{oid}: unknown machine {row.machine_id}.")
        else:
            machine = machine_lookup.loc[row.machine_id]
            if str(machine.machine_type) != str(op.required_machine_type):
                errors.append(f"{oid}: machine type is incompatible.")
            if str(machine.tool_id) != str(op.required_tool_id):
                errors.append(f"{oid}: machine tool does not match required tool.")
            if str(row.machine_type) != str(op.required_machine_type):
                errors.append(f"{oid}: schedule machine_type does not match operation requirement.")

            day = start.date()
            if not (parse_date(machine.availability_start) <= day <= parse_date(machine.availability_end)):
                errors.append(f"{oid}: machine is outside its availability dates.")
            daily_limit = datetime.combine(day, time(8, 0)) + pd.Timedelta(
                minutes=int(machine.available_minutes_per_day)
            )
            if start < datetime.combine(day, time(8, 0)) or end > daily_limit:
                errors.append(f"{oid}: outside machine daily availability window.")
        checks["machine_compatibility_and_calendar"] += 1

        if str(op.required_tool_id) not in tool_lookup.index:
            errors.append(f"{oid}: required tool {op.required_tool_id} is unknown.")
        elif str(tool_lookup.loc[str(op.required_tool_id), "compatible_machine_type"]) != str(op.required_machine_type):
            errors.append(f"{oid}: tool is not compatible with required machine type.")
        checks["tool_compatibility"] += 1

        if row.operator_id not in operator_lookup.index:
            errors.append(f"{oid}: unknown operator {row.operator_id}.")
        else:
            operator = operator_lookup.loc[row.operator_id]
            if str(op.required_machine_type) not in str(operator.skills).split(";"):
                errors.append(f"{oid}: operator {row.operator_id} lacks required skill.")
            day = start.date()
            if not (parse_date(operator.availability_start) <= day <= parse_date(operator.availability_end)):
                errors.append(f"{oid}: operator is outside availability dates.")
            shift_start = datetime.combine(day, parse_time(operator.shift_start))
            shift_end = datetime.combine(day, parse_time(operator.shift_end))
            if start < shift_start or end > shift_end:
                errors.append(f"{oid}: outside operator shift.")
        checks["operator_qualification_and_calendar"] += 1

        for target, down_start, down_end in machine_downtime:
            if row.machine_id == target and overlaps(start, end, down_start, down_end):
                errors.append(f"{oid}: overlaps machine downtime on {target} ({down_start}–{down_end}).")
        for target, absent_start, absent_end in absent_operators:
            if row.operator_id == target and overlaps(start, end, absent_start, absent_end):
                errors.append(f"{oid}: overlaps absence of operator {target} ({absent_start}–{absent_end}).")
        checks["disruptions"] += 1

    # Precedence: each operation must start after the previous sequence ends.
    for order_id, group in ops_by_order.items():
        ordered = group.sort_values("sequence")
        rows_by_id = schedule.set_index("operation_id")
        for previous, following in zip(ordered.itertuples(index=False), list(ordered.itertuples(index=False))[1:]):
            if previous.operation_id in rows_by_id.index and following.operation_id in rows_by_id.index:
                prev_end = parse_dt(rows_by_id.loc[previous.operation_id, "end"])
                next_start = parse_dt(rows_by_id.loc[following.operation_id, "start"])
                if next_start < prev_end:
                    errors.append(
                        f"{order_id}: precedence violation {previous.operation_id} -> {following.operation_id}."
                    )
    checks["technological_precedence"] += 1

    # Resource non-overlap, including different orders.
    for resource_col, label in (("machine_id", "machine"), ("operator_id", "operator")):
        for resource, group in schedule.groupby(resource_col):
            ordered = group.sort_values("start_dt")
            rows = list(ordered.itertuples(index=False))
            for left, right in zip(rows, rows[1:]):
                if overlaps(left.start_dt, left.end_dt, right.start_dt, right.end_dt):
                    errors.append(
                        f"Resource conflict on {label} {resource}: "
                        f"{left.operation_id} overlaps {right.operation_id}."
                    )
        checks[f"{label}_non_overlap"] += 1

    # Sequence-dependent setups are inferred from consecutive jobs on each machine.
    # Solver time is compressed to 480 working minutes per weekday. A setup must
    # fit wholly inside one machine availability window and avoid fixed downtime.
    if "product_family" in schedule.columns:
        setup_df = read_csv(data_dir, "setup_times")
        setup_lookup = {
            (str(r.machine_type), str(r.from_product_family), str(r.to_product_family)):
                int(r.setup_time_minutes)
            for r in setup_df.itertuples(index=False)
        }
        horizon_start = min(parse_date(v) for v in machines["availability_start"])
        horizon_end = max(parse_date(v) for v in machines["availability_end"])
        workdays = []
        cursor = horizon_start
        while cursor <= horizon_end:
            if cursor.weekday() < 5:
                workdays.append(cursor)
            cursor += timedelta(days=1)
        day_index = {day: i for i, day in enumerate(workdays)}

        def model_minute(moment: datetime) -> int | None:
            di = day_index.get(moment.date())
            if di is None:
                return None
            return di * 480 + (moment.hour - 8) * 60 + moment.minute

        for machine_id, group in schedule.groupby("machine_id"):
            ordered = list(group.sort_values("start_dt").itertuples(index=False))
            machine_type = str(ordered[0].machine_type) if ordered else ""
            if machine_id not in machine_lookup.index:
                continue
            machine = machine_lookup.loc[machine_id]
            machine_start = parse_date(machine.availability_start)
            machine_end = parse_date(machine.availability_end)
            daily_limit = min(int(machine.available_minutes_per_day), 480)

            downtime_windows = []
            for target, down_start, down_end in machine_downtime:
                if target != machine_id:
                    continue
                ds, de = model_minute(down_start), model_minute(down_end)
                if ds is not None and de is not None:
                    downtime_windows.append((ds, de))

            for left, right in zip(ordered, ordered[1:]):
                required_setup = setup_lookup.get(
                    (machine_type, str(left.product_family), str(right.product_family))
                )
                if required_setup is None:
                    errors.append(
                        f"{machine_id}: setup transition not found for "
                        f"{left.product_family} -> {right.product_family}."
                    )
                    continue
                previous_end = model_minute(left.end_dt)
                following_start = model_minute(right.start_dt)
                availability_windows = [
                    (di * 480, di * 480 + daily_limit)
                    for di, day in enumerate(workdays)
                    if machine_start <= day <= machine_end
                ]
                possible = (
                    previous_end is not None
                    and following_start is not None
                    and has_available_setup_window(
                        previous_end, following_start, required_setup,
                        availability_windows, downtime_windows
                    )
                )
                if not possible:
                    errors.append(
                        f"{machine_id}: no feasible {required_setup}-minute setup window "
                        f"between {left.operation_id} and {right.operation_id}."
                    )
                checks["sequence_dependent_setups"] += 1
    else:
        warnings.append(
            "Schedule has no product_family column: sequence-dependent setups "
            "cannot be independently checked (V1 output format)."
        )

    # Processing times are generated as whole-lot durations (quantity is already
    # incorporated by src_generer_donnees.py); never multiply them again.
    warnings.append(
        "processing_time_minutes is treated as a whole-lot duration; "
        "the generator scales it from quantity. Industrial calibration remains synthetic."
    )
    warnings.append(
        f"Validation covers the {len(scheduled_orders)} scheduled orders only, "
        f"not all {len(orders)} orders in the source dataset."
    )

    return {
        "status": "PASS" if not errors else "FAIL",
        "schedule": str(schedule_path),
        "scheduled_orders": len(scheduled_orders),
        "scheduled_operations": len(schedule),
        "checks": dict(checks),
        "errors": errors,
        "warnings": warnings,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/synthetic_v2"))
    parser.add_argument("--schedule", type=Path, default=Path("reports/solver_v1/schedule.csv"))
    parser.add_argument("--out", type=Path, default=Path("reports/solver_v1/schedule_validation.json"))
    parser.add_argument("--baseline", type=Path,
                        help="Planning initial utilisé pour contrôler le gel en replanification.")
    parser.add_argument("--replan-at", help='Instant de gel, ex. "2026-11-12 09:00".')
    args = parser.parse_args()
    if args.baseline and not args.replan_at:
        parser.error("--baseline exige --replan-at")

    result = validate(
        args.data, args.schedule, args.baseline,
        datetime.fromisoformat(args.replan_at) if args.replan_at else None
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
