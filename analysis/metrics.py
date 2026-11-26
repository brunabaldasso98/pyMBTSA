"""
Performance metrics of the MBTSA cycle.
"""


def co2_mole_fraction(C_co2, C_n2):
    """
    CO₂ mole fraction of a dry CO₂/N₂ stream [-].

    ```text
    y = C_co2 / (C_co2 + C_n2)
    ```

    Args:
        C_co2 (float): CO₂ concentration or molar flow.
        C_n2 (float): N₂ concentration or molar flow, in the same unit.

    Returns:
        float: CO₂ mole fraction [-].
    """
    return C_co2 / (C_co2 + C_n2)


def co2_purity(C_co2, C_n2):
    """
    CO₂ purity of the product [-].

    The formula is that of `co2_mole_fraction`, applied to the product stream.

    Args:
        C_co2 (float): CO₂ concentration or molar flow of the product.
        C_n2 (float): N₂ concentration or molar flow of the product, in the same unit.

    Returns:
        float: CO₂ purity [-].
    """
    return co2_mole_fraction(C_co2, C_n2)


def co2_purity_from_composition(y2):
    """
    CO₂ purity from the outlet compositions [-].

    The purity is the CO₂ mole fraction of the product itself.

    Args:
        y2 (float): CO₂ mole fraction of the product [-].

    Returns:
        float: CO₂ purity [-].
    """
    return y2


def recovery_linear(y0, y1, clip=False):
    """
    CO₂ capture of the adsorption, linearized for a dilute gas [-].

    ```text
    Rec = (y0 - y1) / y0
    ```

    The value falls below `recovery_exact` when `y0` is not small, by up to about 2
    percentage points at `y0 = 0.08`.

    Args:
        y0 (float): CO₂ mole fraction of the feed [-].
        y1 (float): CO₂ mole fraction of the lean gas [-].
        clip (bool): Limits the result to the range 0 to 1.

    Returns:
        float: CO₂ capture [-].
    """
    rec = (y0 - y1) / y0
    if clip:
        rec = max(0.0, min(1.0, rec))
    return rec


def recovery_exact(y0, y1, clip=False):
    """
    CO₂ capture of the adsorption, with N₂ as the inert basis [-].

    ```text
    Rec = 1 - (1 - y0)/(1 - y1) * (y1/y0)
    ```

    The value equals `recovery_linear` when `y0` and `y1` are small.

    Args:
        y0 (float): CO₂ mole fraction of the feed [-].
        y1 (float): CO₂ mole fraction of the lean gas [-].
        clip (bool): Limits the result to the range 0 to 1.

    Returns:
        float: CO₂ capture [-].
    """
    rec = 1.0 - ((1.0 - y0) / (1.0 - y1)) * (y1 / y0)
    if clip:
        rec = max(0.0, min(1.0, rec))
    return rec


def lean_to_feed_flow_ratio(y0, y1, y2):
    """
    Molar flow of the lean gas over that of the feed, from the compositions only [-].

    The ratio follows from the CO₂ and total balances.

    ```text
    F1/F0 = (y2 - y0) / (y2 - y1)
    ```

    Args:
        y0 (float): CO₂ mole fraction of the feed [-].
        y1 (float): CO₂ mole fraction of the lean gas [-].
        y2 (float): CO₂ mole fraction of the product [-].

    Returns:
        float: Flow ratio [-].
    """
    return (y2 - y0) / (y2 - y1)


def recovery_from_compositions(y0, y1, y2):
    """
    CO₂ recovery on the product side, from the outlet compositions only [-].

    ```text
    Rec = (y0 - y1)/(y2 - y1) * (y2/y0)
    ```

    No flow rate is needed, so the function also applies to measured compositions.

    Args:
        y0 (float): CO₂ mole fraction of the feed [-].
        y1 (float): CO₂ mole fraction of the lean gas [-].
        y2 (float): CO₂ mole fraction of the product [-].

    Returns:
        float: CO₂ recovery [-].
    """
    return (1.0 - lean_to_feed_flow_ratio(y0, y1, y2)) * (y2 / y0)


def recovery_product_side(F0, y0, F2, y2):
    """
    CO₂ recovery on the product side, from the molar flows [-].

    ```text
    Rec = (F2*y2) / (F0*y0)
    ```

    At the cyclic steady state the value equals `recovery_exact`. The difference between the
    two measures the closure of the CO₂ balance.

    Args:
        F0 (float): Molar flow of the feed [mol/s].
        y0 (float): CO₂ mole fraction of the feed [-].
        F2 (float): Molar flow of the product [mol/s].
        y2 (float): CO₂ mole fraction of the product [-].

    Returns:
        float: CO₂ recovery [-].
    """
    return (F2 * y2) / (F0 * y0)
