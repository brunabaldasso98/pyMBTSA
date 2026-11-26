"""
Geometry of a rectangular moving bed.
"""


def cross_sectional_area(width, depth):
    """
    Bed cross-sectional area, A = width·depth.

    Args:
        width (float): Bed width [m].
        depth (float): Bed depth [m].

    Returns:
        float: Area [m²].
    """
    return width * depth


def specific_surface_area(ead, dp, xi_pack=0.0):
    """
    Gas-solid interfacial area per bed volume for spherical particles, Asg = 6·(1 - ε - ξ)/dp.

    Args:
        ead (float): Bed void fraction ε [-].
        dp (float): Particle diameter [m].
        xi_pack (float): Volume fraction of structured packing ξ [-] (ε + ξ + φ_solid = 1).

    Returns:
        float: Asg [1/m].
    """
    return 6.0 * (1.0 - ead - xi_pack) / dp


def wall_surface_area(width, depth):
    """
    Wall area per bed volume, Awg = 2·(width + depth)/(width·depth).

    Args:
        width (float): Bed width [m].
        depth (float): Bed depth [m].

    Returns:
        float: Awg [1/m].
    """
    return 2.0 * (depth + width) / (depth * width)


def hydraulic_diameter(width, depth):
    """
    Hydraulic diameter, Dw = 2·width·depth/(width + depth).

    Args:
        width (float): Bed width [m].
        depth (float): Bed depth [m].

    Returns:
        float: Dw [m].
    """
    return 2.0 * width * depth / (width + depth)


def aspect_ratio(width, depth):
    """
    Cross-section aspect ratio, min/max.

    Args:
        width (float): Bed width [m].
        depth (float): Bed depth [m].

    Returns:
        float: Ratio [-] (1 for a square section).
    """
    return min(width, depth) / max(width, depth)
