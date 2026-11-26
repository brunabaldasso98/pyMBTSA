"""
Logging of the package.
"""
import logging
import sys


LOGGER_NAME = "pyMBTSA"


def formatter():
    """
    Formatter of the package messages.

    Returns:
        logging.Formatter: Plain messages; WARNING and above get the level as a prefix.
    """
    fmt = logging.Formatter("%(message)s")
    plain = fmt.format

    def format_record(record):
        msg = plain(record)
        if record.levelno >= logging.WARNING:
            return f"{record.levelname}: {msg}"
        return msg

    fmt.format = format_record
    return fmt


def setup(level=logging.INFO, stream=None):
    """
    Attaches the package stream handler (once) and sets the level.

    Args:
        level (int | str): Logging level.
        stream (IO): Output stream. Default: stdout.

    Returns:
        logging.Logger: The package logger.
    """
    logger = logging.getLogger(LOGGER_NAME)
    if not any(getattr(h, "pymbtsa", False) for h in logger.handlers):
        handler = logging.StreamHandler(stream or sys.stdout)
        handler.setFormatter(formatter())
        handler.pymbtsa = True
        logger.addHandler(handler)
    logger.setLevel(level)
    logger.propagate = False
    return logger


def set_log_level(level):
    """
    Sets the level of the pyMBTSA messages.

    Args:
        level (int | str): `logging.DEBUG`, `INFO`, `WARNING` or `ERROR`, or its name.

    Examples:
        Show only warnings and errors:

        >>> import pyMBTSA
        >>> pyMBTSA.set_log_level("WARNING")
    """
    logging.getLogger(LOGGER_NAME).setLevel(level)


def add_file(path, level=logging.DEBUG):
    """
    Also writes the package messages to a file (the run log).

    Args:
        path (str): Log file.
        level (int | str): Logging level of the file.

    Returns:
        logging.FileHandler: The handler, to pass to `remove_handler`.
    """
    handler = logging.FileHandler(path, encoding="utf-8")
    handler.setFormatter(formatter())
    handler.setLevel(level)
    logging.getLogger(LOGGER_NAME).addHandler(handler)
    return handler


def remove_handler(handler):
    """
    Detaches a handler from the package logger and closes it.

    Args:
        handler (logging.Handler): Handler returned by `add_file`.
    """
    logging.getLogger(LOGGER_NAME).removeHandler(handler)
    handler.close()
