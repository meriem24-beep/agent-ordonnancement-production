
#!/usr/bin/env python3
"""Projet23 CP-SAT production scheduling solver.

Implemented constraints:
- one machine and one qualified operator per operation;
- machine/operator non-overlap;
- sequence-dependent setup times on each physical machine;
- operation precedence and order release dates;
- weekdays only (Saturday/Sunday excluded);
- machine daily capacity windows;
- machine downtime and operator absence;
- weighted tardiness + makespan objective.
"""

from __future__ import annotations

import argparse
import json
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd
from ortools.sat.python import cp_model


DAY_MINUTES = 480
START_HOUR = 8


def read_data(folder: Path):
    names = [
        "orders",
        "operations",
        "machines",
        "operators",
        "tools",
        "setup_times",
        "disruptions",
    ]
    return {name: pd.read_csv(folder / f"{name}.csv") for name in names}


def working_dates(start: date, end: date):
    result = []
    current = start

    while current <= end:
        if current.weekday() < 5:
            result.append(current)
        current += timedelta(days=1)

    return result


def clock_minutes(day_index: int, hhmm: str) -> int:
    hour, minute = map(int, hhmm.split(":"))
    return day_index * DAY_MINUTES + (hour - START_HOUR) * 60 + minute


def solve(
    data_dir: Path,
    out_dir: Path,
    order_ids=None,
    time_limit=20,
):
    data = read_data(data_dir)

    orders = data["orders"].copy()
    ops = data["operations"].copy()
    machines = data["machines"].copy()
    operators = data["operators"].copy()
    disruptions = data["disruptions"].copy()

    # ---------------------------------------------------------
    # Planning horizon
    # ---------------------------------------------------------

    horizon_start = date.fromisoformat(str(machines.availability_start.min()))
    horizon_end = date.fromisoformat(str(machines.availability_end.max()))

    days = working_dates(horizon_start, horizon_end)

    if not days:
        raise ValueError("No working days in the machine availability horizon.")

    day_index = {day: index for index, day in enumerate(days)}
    horizon = DAY_MINUTES * len(days)

    if order_ids:
        missing = set(order_ids) - set(orders.order_id)

        if missing:
            raise ValueError(f"Unknown order IDs: {sorted(missing)}")

        orders = orders[orders.order_id.isin(order_ids)].copy()
        ops = ops[ops.order_id.isin(order_ids)].copy()

    if ops.empty:
        raise ValueError("No operations selected.")

    # ---------------------------------------------------------
    # Lookup tables
    # ---------------------------------------------------------

    tool_map = dict(
        zip(
            data["tools"].tool_id,
            data["tools"].compatible_machine_type,
        )
    )

    op_rows = {
        row.operation_id: row
        for row in ops.itertuples(index=False)
    }

    order_rows = {
        row.order_id: row
        for row in orders.itertuples(index=False)
    }

    # ---------------------------------------------------------
    # CP-SAT model
    # ---------------------------------------------------------

    model = cp_model.CpModel()

    starts = {}
    ends = {}

    intervals_by_machine = {
        machine_id: []
        for machine_id in machines.machine_id
    }

    intervals_by_operator = {
        operator_id: []
        for operator_id in operators.operator_id
    }

    chosen = {}
    tardiness = {}

    max_end = model.new_int_var(0, horizon, "makespan")

    # ---------------------------------------------------------
    # Disruptions
    # ---------------------------------------------------------

    machine_down = {}
    operator_absent = set()

    for event in disruptions.itertuples(index=False):
        event_date = date.fromisoformat(str(event.event_date))

        if event_date not in day_index:
            continue

        di = day_index[event_date]

        if (
            event.event_type == "panne_machine"
            and pd.notna(event.start_time)
            and pd.notna(event.end_time)
        ):
            start_down = clock_minutes(di, str(event.start_time))
            end_down = clock_minutes(di, str(event.end_time))

            machine_down[event.target_id] = (
                start_down,
                end_down,
            )

        elif event.event_type == "absence_operateur":
            operator_absent.add((event.target_id, di))

    # ---------------------------------------------------------
    # Operation assignment and optional intervals
    # ---------------------------------------------------------

    for op in ops.itertuples(index=False):
        oid = op.operation_id
        duration = int(op.processing_time_minutes)

        starts[oid] = model.new_int_var(
            0,
            horizon,
            f"start_{oid}",
        )

        ends[oid] = model.new_int_var(
            0,
            horizon,
            f"end_{oid}",
        )

        model.add(ends[oid] == starts[oid] + duration)
        model.add(ends[oid] <= max_end)

        order = order_rows[op.order_id]

        release = date.fromisoformat(str(order.release_date))

        release_day = next(
            (index for index, day in enumerate(days) if day >= release),
            None,
        )

        if release_day is None:
            model.add(0 == 1)
            continue

        model.add(starts[oid] >= release_day * DAY_MINUTES)

        compatible_machines = [
            machine
            for machine in machines.itertuples(index=False)
            if machine.machine_type == op.required_machine_type
            and machine.tool_id == op.required_tool_id
            and tool_map.get(machine.tool_id) == op.required_machine_type
        ]

        compatible_operators = [
            operator
            for operator in operators.itertuples(index=False)
            if op.required_machine_type in str(operator.skills).split(";")
        ]

        alternatives = []

        for machine in compatible_machines:
            machine_start = date.fromisoformat(
                str(machine.availability_start)
            )
            machine_end = date.fromisoformat(
                str(machine.availability_end)
            )

            for operator in compatible_operators:
                operator_start = date.fromisoformat(
                    str(operator.availability_start)
                )
                operator_end = date.fromisoformat(
                    str(operator.availability_end)
                )

                shift_start_minutes = (
                    int(operator.shift_start[:2]) * 60
                    + int(operator.shift_start[3:5])
                )

                shift_end_minutes = (
                    int(operator.shift_end[:2]) * 60
                    + int(operator.shift_end[3:5])
                )

                shift_minutes = (
                    shift_end_minutes - shift_start_minutes
                )

                for di, day in enumerate(days):
                    if not (
                        machine_start <= day <= machine_end
                        and operator_start <= day <= operator_end
                    ):
                        continue

                    if (operator.operator_id, di) in operator_absent:
                        continue

                    capacity = min(
                        int(machine.available_minutes_per_day),
                        shift_minutes,
                    )

                    if duration > capacity:
                        continue

                    # Machine availability starts at 08:00.
                    machine_lo = di * DAY_MINUTES
                    machine_hi = machine_lo + int(
                        machine.available_minutes_per_day
                    )

                    # Operator shift is expressed relative to 08:00.
                    operator_lo = (
                        di * DAY_MINUTES
                        + shift_start_minutes
                        - START_HOUR * 60
                    )

                    operator_hi = (
                        di * DAY_MINUTES
                        + shift_end_minutes
                        - START_HOUR * 60
                    )

                    lo = max(machine_lo, operator_lo)
                    hi = min(machine_hi, operator_hi)

                    if hi - lo < duration:
                        continue

                    assignment = model.new_bool_var(
                        f"assign_{oid}_{machine.machine_id}_"
                        f"{operator.operator_id}_d{di}"
                    )

                    interval = model.new_optional_interval_var(
                        starts[oid],
                        duration,
                        ends[oid],
                        assignment,
                        f"iv_{oid}_{machine.machine_id}_"
                        f"{operator.operator_id}_d{di}",
                    )

                    alternatives.append(assignment)

                    intervals_by_machine[machine.machine_id].append(
                        interval
                    )

                    intervals_by_operator[operator.operator_id].append(
                        interval
                    )

                    model.add(
                        starts[oid] >= lo
                    ).only_enforce_if(assignment)

                    model.add(
                        ends[oid] <= hi
                    ).only_enforce_if(assignment)

                    chosen[
                        (
                            oid,
                            machine.machine_id,
                            operator.operator_id,
                            di,
                        )
                    ] = assignment

        if not alternatives:
            raise ValueError(
                f"No compatible machine/operator/day alternative "
                f"for {oid} ({op.required_machine_type})."
            )

        model.add_exactly_one(alternatives)
        model.add(max_end >= ends[oid])

    # ---------------------------------------------------------
    # Operator non-overlap
    # Machine non-overlap will be added AFTER setup intervals.
    # ---------------------------------------------------------

    for operator_id, intervals in intervals_by_operator.items():
        if len(intervals) > 1:
            model.add_no_overlap(intervals)

# ---------------------------------------------------------
    # Sequence-dependent setup times
    # ---------------------------------------------------------

    setup_lookup = {
        (
            row.machine_type,
            row.from_product_family,
            row.to_product_family,
        ): int(row.setup_time_minutes)
        for row in data["setup_times"].itertuples(index=False)
    }

    for machine in machines.itertuples(index=False):
        machine_id = machine.machine_id
        machine_ops = []

        machine_start = date.fromisoformat(
            str(machine.availability_start)
        )
        machine_end = date.fromisoformat(
            str(machine.availability_end)
        )

        machine_daily_capacity = int(
            machine.available_minutes_per_day
        )

        for oid in ops.operation_id:
            assignment_vars = [
                variable
                for (
                    operation_id,
                    assigned_machine,
                    operator_id,
                    di,
                ), variable in chosen.items()
                if operation_id == oid
                and assigned_machine == machine_id
            ]

            if not assignment_vars:
                continue

            selected = model.new_bool_var(
                f"selected_{oid}_{machine_id}"
            )

            model.add(sum(assignment_vars) == selected)
            machine_ops.append((oid, selected))

        if not machine_ops:
            continue

        arcs = []

        node_by_oid = {
            oid: index + 1
            for index, (oid, _) in enumerate(machine_ops)
        }

        families = {
            oid: str(
                order_rows[op_rows[oid].order_id].product_family
            )
            for oid, _ in machine_ops
        }

        # Unselected operations use their self-loop.
        for oid, selected in machine_ops:
            node = node_by_oid[oid]
            arcs.append((node, node, selected.Not()))

        # First and last operations connect to the depot.
        for oid, selected in machine_ops:
            node = node_by_oid[oid]

            first = model.new_bool_var(
                f"first_{oid}_{machine_id}"
            )

            last = model.new_bool_var(
                f"last_{oid}_{machine_id}"
            )

            arcs.append((0, node, first))
            arcs.append((node, 0, last))

        # Sequence arcs and REAL setup intervals.
        for previous_oid, _ in machine_ops:
            for next_oid, _ in machine_ops:

                if previous_oid == next_oid:
                    continue

                arc = model.new_bool_var(
                    f"sequence_{previous_oid}_{next_oid}_{machine_id}"
                )

                arcs.append(
                    (
                        node_by_oid[previous_oid],
                        node_by_oid[next_oid],
                        arc,
                    )
                )

                setup = setup_lookup.get(
                    (
                        machine.machine_type,
                        families[previous_oid],
                        families[next_oid],
                    )
                )

                if setup is None:
                    raise ValueError(
                        f"Missing setup rule: {machine.machine_type}, "
                        f"{families[previous_oid]} -> "
                        f"{families[next_oid]}"
                    )

                # No setup required for identical families.
                if setup == 0:
                    model.add(
                        starts[next_oid] >= ends[previous_oid]
                    ).only_enforce_if(arc)

                    continue

                setup_day_vars = []

                # A setup must fit entirely inside one machine
                # availability window, on one working day.
                for di, day in enumerate(days):

                    if not (machine_start <= day <= machine_end):
                        continue

                    window_start = di * DAY_MINUTES
                    window_end = (
                        window_start + machine_daily_capacity
                    )

                    if window_end - window_start < setup:
                        continue

                    present = model.new_bool_var(
                        f"setup_present_{previous_oid}_"
                        f"{next_oid}_{machine_id}_d{di}"
                    )

                    setup_start = model.new_int_var(
                        window_start,
                        window_end - setup,
                        f"setup_start_{previous_oid}_"
                        f"{next_oid}_{machine_id}_d{di}"
                    )

                    setup_end = model.new_int_var(
                        window_start + setup,
                        window_end,
                        f"setup_end_{previous_oid}_"
                        f"{next_oid}_{machine_id}_d{di}"
                    )

                    model.add(
                        setup_end == setup_start + setup
                    )

                    # Setup must happen after the previous operation
                    # and before the next operation.
                    model.add(
                        setup_start >= ends[previous_oid]
                    ).only_enforce_if(present)

                    model.add(
                        setup_end <= starts[next_oid]
                    ).only_enforce_if(present)

                    setup_interval = model.new_optional_interval_var(
                        setup_start,
                        setup,
                        setup_end,
                        present,
                        f"setup_interval_{previous_oid}_"
                        f"{next_oid}_{machine_id}_d{di}"
                    )

                    intervals_by_machine[machine_id].append(
                        setup_interval
                    )

                    setup_day_vars.append(present)

                # Exactly one valid setup window must be selected
                # whenever this sequence arc is selected.
                if setup_day_vars:
                    model.add(
                        sum(setup_day_vars) == arc
                    )
                else:
                    model.add(arc == 0)

        model.add_circuit(arcs)


    # ---------------------------------------------------------
    # Machine non-overlap INCLUDING setup intervals
    # and machine downtime
    # ---------------------------------------------------------

    for machine_id, intervals in intervals_by_machine.items():

        if machine_id in machine_down:
            down_start, down_end = machine_down[machine_id]

            downtime_interval = model.new_interval_var(
                down_start,
                down_end - down_start,
                down_end,
                f"downtime_{machine_id}",
            )

            intervals.append(downtime_interval)

        if len(intervals) > 1:
            model.add_no_overlap(intervals)
        # ---------------------------------------------------------
    # Technological precedence
    # ---------------------------------------------------------

    for order_id, group in ops.groupby("order_id"):
        ordered = group.sort_values("sequence")
        operation_ids = list(ordered.operation_id)

        for previous, following in zip(
            operation_ids,
            operation_ids[1:],
        ):
            model.add(
                starts[following] >= ends[previous]
            )

    # ---------------------------------------------------------
    # Due dates and tardiness
    # ---------------------------------------------------------

    priority_weight = {
        "haute": 5,
        "normale": 3,
        "basse": 1,
    }

    for order in orders.itertuples(index=False):
        group = ops[ops.order_id == order.order_id]

        last_operation = (
            group.sort_values("sequence").iloc[-1].operation_id
        )

        due_date = date.fromisoformat(str(order.due_date))

        due_working_day = max(
            (day for day in days if day <= due_date),
            default=days[0],
        )

        due_end = (
            day_index[due_working_day] + 1
        ) * DAY_MINUTES

        delay = model.new_int_var(
            0,
            horizon,
            f"tardiness_{order.order_id}",
        )

        model.add(
            delay >= ends[last_operation] - due_end
        )

        model.add(delay >= 0)

        tardiness[order.order_id] = delay

    # ---------------------------------------------------------
    # Objective
    # ---------------------------------------------------------

    weighted_delay = sum(
        priority_weight.get(str(order.priority), 1)
        * tardiness[order.order_id]
        for order in orders.itertuples(index=False)
    )

    model.minimize(100 * weighted_delay + max_end)

    # ---------------------------------------------------------
    # Solve
    # ---------------------------------------------------------

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = float(time_limit)
    solver.parameters.num_search_workers = 1

    print("Validation:", model.validate() or "OK", flush=True)

    solver.parameters.num_search_workers = 1
    print("Début résolution avec 1 worker...", flush=True)

    status = solver.solve(model)

    print("RESULTAT:", solver.status_name(status), flush=True)

    # ---------------------------------------------------------
    # Export results
    # ---------------------------------------------------------

    out_dir.mkdir(parents=True, exist_ok=True)

    result = {
        "status": solver.status_name(status),
        "objective": None,
        "horizon_working_days": [
            day.isoformat() for day in days
        ],
        "orders": len(orders),
        "operations": len(ops),
        "solver_version": "OR-Tools CP-SAT",
        "objective_definition": (
            "100 * priority-weighted tardiness "
            "(haute=5, normale=3, basse=1) + makespan_minutes"
        ),
        "setup_times_in_model": True,
    }

    if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        result["objective"] = solver.objective_value

        rows = []

        for op in ops.itertuples(index=False):
            oid = op.operation_id

            start_value = solver.value(starts[oid])
            end_value = solver.value(ends[oid])

            assignment = next(
                (
                    key
                    for key, variable in chosen.items()
                    if key[0] == oid
                    and solver.boolean_value(variable)
                ),
                None,
            )

            if assignment is None:
                continue

            _, machine_id, operator_id, di = assignment

            start_clock = (
                datetime.combine(days[di], datetime.min.time())
                + timedelta(
                    hours=START_HOUR,
                    minutes=start_value - di * DAY_MINUTES,
                )
            )

            end_clock = (
                datetime.combine(days[di], datetime.min.time())
                + timedelta(
                    hours=START_HOUR,
                    minutes=end_value - di * DAY_MINUTES,
                )
            )

            rows.append(
                {
                    "operation_id": oid,
                    "order_id": op.order_id,
                    "sequence": int(op.sequence),
                    "machine_id": machine_id,
                    "operator_id": operator_id,
                    "start": start_clock.isoformat(sep=" "),
                    "end": end_clock.isoformat(sep=" "),
                    "duration_minutes": int(
                        op.processing_time_minutes
                    ),
                    "machine_type": op.required_machine_type,
                    "product_family": str(
                        order_rows[op.order_id].product_family
                    ),
                }
            )

        schedule = pd.DataFrame(rows).sort_values(
            ["start", "machine_id"]
        )

        schedule.to_csv(
            out_dir / "schedule.csv",
            index=False,
        )

        order_metrics = []

        for order in orders.itertuples(index=False):
            last_operation = (
                schedule[schedule.order_id == order.order_id]
                .sort_values("sequence")
                .iloc[-1]
            )

            finish = datetime.fromisoformat(last_operation.end)
            due = date.fromisoformat(str(order.due_date))

            delay_days = max(
                0,
                (finish.date() - due).days,
            )

            order_metrics.append(
                {
                    "order_id": order.order_id,
                    "due_date": str(order.due_date),
                    "completion": last_operation.end,
                    "tardiness_days": delay_days,
                    "priority": order.priority,
                }
            )

        pd.DataFrame(order_metrics).to_csv(
            out_dir / "order_metrics.csv",
            index=False,
        )

        result["scheduled_operations"] = len(schedule)
        result["makespan_minutes"] = int(
            solver.value(max_end)
        )

    else:
        result["message"] = (
            "No feasible schedule found within the selected "
            "horizon and modeled constraints."
        )

    report_path = out_dir / "solver_report.json"

    report_path.write_text(
        json.dumps(
            result,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print(
        json.dumps(result, indent=2, ensure_ascii=False)
    )

    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data/synthetic_v2"),
    )

    parser.add_argument(
        "--out",
        type=Path,
        default=Path("reports/solver_v1"),
    )

    parser.add_argument(
        "--orders",
        nargs="*",
        default=["OF001", "OF002", "OF005"],
    )

    parser.add_argument(
        "--time-limit",
        type=float,
        default=20,
    )

    parser.add_argument(
        "--all",
        action="store_true",
        help="Try all orders instead of the default small demonstration subset.",
    )

    args = parser.parse_args()

    selected_order_ids = None if args.all else args.orders

    status = solve(
        args.data,
        args.out,
        selected_order_ids,
        args.time_limit,
    )

    return (
        0
        if status in (cp_model.OPTIMAL, cp_model.FEASIBLE)
        else 2
    )


if __name__ == "__main__":
    raise SystemExit(main())
