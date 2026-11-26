"""
pyMBTSA: model of CO2 capture by moving-bed temperature swing adsorption, in JAX.
"""
import jax

jax.config.update("jax_enable_x64", True)

from pyMBTSA.cycle.case import CaseError, load_case, read_case
from pyMBTSA.cycle.export import export_results
from pyMBTSA.cycle.pipeline import CycleResult, Pipeline
from pyMBTSA.numerics.mesh_convergence import gci_celik, is_converged, mesh_study, zone_qois
from pyMBTSA.tracking import Tracker
from pyMBTSA.utils import logs

logs.setup()
set_log_level = logs.set_log_level

__all__ = ["Pipeline", "CycleResult", "export_results", "load_case", "read_case", "CaseError", "Tracker",
           "set_log_level", "mesh_study", "gci_celik", "zone_qois", "is_converged"]
