"""
Precooling zone.
"""
import dataclasses

from pyMBTSA.models.cooling import COOLING_PURGE
from pyMBTSA.models.desorption import initialize_conditions


PRECOOLING = dataclasses.replace(COOLING_PURGE, name="precooling")
