"""Machine metadata shared by the plots: which machine a result set is from."""

from collections.abc import Mapping

import pandas as pd

from eval.machines import MACHINES, Machine


def machine_display_names(
    machine_configs: Mapping[str, Machine] = MACHINES,
) -> dict[str, str]:
    """Return display names from the shared machine configuration."""
    return {
        machine_name: machine.display_name
        for machine_name, machine in machine_configs.items()
    }


def result_machine_label(
    df: pd.DataFrame, machine_configs: Mapping[str, Machine] = MACHINES
) -> tuple[str, str]:
    """Return the single machine identifier and display label in a result set."""
    machines = set(df["machine"])
    assert len(machines) == 1
    machine = str(next(iter(machines)))
    try:
        display_name = machine_configs[machine].display_name
    except KeyError as error:
        raise ValueError(f"machine '{machine}' is not configured") from error
    return machine, display_name
