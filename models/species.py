"""
The species of a case and the layout of the zone state they define.
"""
from dataclasses import dataclass

from pyMBTSA.properties.gas import CATALOG, GasData


@dataclass(frozen=True)
class Species:
    """
    Gas and adsorbing species of a case; defines the layout of the zone state.

    Attributes:
        gas (tuple): Every gas species, in the order of the mole fractions y_gas.
        balance (str): The gas species that closes the gas phase (no concentration block).
        adsorbing (tuple): The species with a loading block and an LDF rate.
        condensable (tuple): Species left out of the dry-basis mole fractions of the metrics.
        data (tuple): properties.gas.GasData of each gas species; None takes them from
            properties.gas.CATALOG.

    Raises:
        ValueError: Repeated or missing species, a balance or adsorbing species not in
            `gas`, a condensable balance species, or a species without properties.
    """
    gas: tuple
    balance: str
    adsorbing: tuple
    condensable: tuple = ()
    data: tuple = None

    def __post_init__(self):
        object.__setattr__(self, "gas", tuple(self.gas))
        object.__setattr__(self, "adsorbing", tuple(self.adsorbing))
        object.__setattr__(self, "condensable", tuple(self.condensable))
        if len(set(self.gas)) != len(self.gas) or len(self.gas) < 2:
            raise ValueError(f"species.gas = {list(self.gas)}: at least two distinct species")
        if self.balance not in self.gas:
            raise ValueError(f"species.balance = {self.balance!r} is not in species.gas "
                             f"{list(self.gas)}")
        if len(set(self.adsorbing)) != len(self.adsorbing) or not self.adsorbing:
            raise ValueError(f"species.adsorbing = {list(self.adsorbing)}: at least one, "
                             "without repetition")
        for name, group in (("adsorbing", self.adsorbing), ("condensable", self.condensable)):
            extra = [s for s in group if s not in self.gas]
            if extra:
                raise ValueError(f"species.{name}: {extra} are not in species.gas")
        if self.balance in self.condensable:
            raise ValueError("species.condensable: the balance species cannot be left out of "
                             "the dry basis")
        if self.data is None:
            missing = [s for s in self.gas if s not in CATALOG]
            if missing:
                raise ValueError(f"gas species {missing} have no properties in the catalog "
                                 f"({list(CATALOG)}): give them in the gases: block")
            object.__setattr__(self, "data", tuple(CATALOG[s] for s in self.gas))
        data = tuple(self.data)
        if [g.name for g in data] != list(self.gas) or not all(isinstance(g, GasData)
                                                              for g in data):
            raise ValueError("species.data: one GasData per gas species, in their order")
        object.__setattr__(self, "data", data)

    @property
    def explicit(self) -> tuple:
        """The gas species with a concentration block (all but the balance)."""
        return tuple(s for s in self.gas if s != self.balance)

    @property
    def product(self) -> str:
        """The species the separation metrics follow: the first explicit one."""
        return self.explicit[0]

    def gas_index(self, sp: str) -> int:
        """Index of species `sp` in `gas`."""
        return self.gas.index(sp)

    def ads_index(self, sp: str) -> int:
        """Index of species `sp` in `adsorbing`."""
        return self.adsorbing.index(sp)

    def gas_data(self, sp: str) -> GasData:
        """GasData of species `sp`."""
        return self.data[self.gas.index(sp)]


DRY_CO2_N2 = Species(gas=("CO2", "N2"), balance="N2", adsorbing=("CO2", "N2"))


def state_names(species: Species, exchanger: bool) -> list:
    """
    Names of the N-blocks of a zone with gas, in the order of the state.

    Args:
        species (Species): The species of the zone.
        exchanger (bool): The zone has the exchanger states Tf and T_hx.

    Returns:
        list: For example ["Cg_CO2", "q_CO2", "q_N2", "Tg", "Ts"].
    """
    names = [f"Cg_{s}" for s in species.explicit] + [f"q_{s}" for s in species.adsorbing]
    names += ["Tg", "Ts"]
    if exchanger:
        names += ["Tf", "T_hx"]
    return names


THERMAL_NAMES = ["Ts", "T_hx", "Tf"]
