"""
Trackers of a run.
"""


class Tracker:
    """
    Hooks called during a run. Each one does nothing here.

    A subclass follows a run elsewhere by overriding the hooks it needs. `Pipeline.run` and
    `Pipeline.run_zone` take it as `tracker`.

    Examples:
        Print the time of each pass:

        >>> class PrintTracker(Tracker):
        ...     def pass_done(self, entry):
        ...         print(f"pass {entry['cycle']}: {entry['time_s']:.0f} s")
        ...
        >>> case.run(tracker=PrintTracker())
    """

    def start(self, d: dict, run_dir: str, zones: list, n_passes: int):
        """
        Called before the first zone.

        Args:
            d (dict): The checked input.
            run_dir (str): Results folder. None when nothing is saved.
            zones (list): Zones of the run.
            n_passes (int): Largest number of passes.
        """

    def zone_done(self, k: int, zone: str, out: dict):
        """
        Called after each zone of each pass.

        Args:
            k (int): Pass.
            zone (str): Zone.
            out (dict): `build`, `solution` and `profiles` of the zone. In the cycle, also
                `solid_in`, `gas_in`, `gas` and `water`.
        """

    def pass_done(self, entry: dict):
        """
        Called after each pass.

        Args:
            entry (dict): The entry of the pass in `CycleResult.history`.
        """

    def finish(self, result):
        """
        Called at the end of the run.

        Args:
            result (CycleResult | None): The result. None for one zone.
        """

    def fail(self, error: Exception):
        """
        Called when the run stops with an error. The error is raised again after it.

        Args:
            error (Exception): The error.
        """


def __getattr__(name):
    if name == "ClearMLTracker":
        from pyMBTSA.tracking.clearml import ClearMLTracker
        return ClearMLTracker
    raise AttributeError(name)


__all__ = ["Tracker", "ClearMLTracker"]
