"""
Selection of the function of a mode string from a table {mode: function}.
"""


def mode(table, *names):
    """
    Decorator that enters the function in `table` under each of `names`.

    Args:
        table (dict): Table {mode: function} to fill.
        *names (str): Mode names of the function.

    Returns:
        Callable: The decorator; it returns the function unchanged.
    """
    def register(fn):
        for name in names:
            table[name] = fn
        return fn
    return register


def pick(table, mode, field):
    """
    Function of `mode` in `table`.

    Args:
        table (dict): Table {mode: function}.
        mode (str): Mode to look up.
        field (str): Name of the input key, used in the error message.

    Returns:
        Callable: The function of `mode`.

    Raises:
        ValueError: `mode` is not in `table`; the message lists the valid modes.
    """
    try:
        return table[mode]
    except KeyError:
        valid = " or ".join(repr(k) for k in table)
        raise ValueError(f"unknown {field}: {mode!r}. Use {valid}.") from None
