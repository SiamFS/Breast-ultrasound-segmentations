import logging
import os
import sys
from datetime import datetime

# Use this logger in all files
logger = logging.getLogger('busi')


def setup_logger(run_name, log_dir='logs'):
    """
    Write the main messages to the screen and a short log, and everything to a verbose log

    Args:
        run_name: Name of the run
        log_dir: Folder for the log files

    Returns:
        Path of the verbose log file
    """
    close_logger()
    os.makedirs(log_dir, exist_ok=True)

    # A new file for each run, old logs are never overwritten
    time_text = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
    name = f'{time_text}_{run_name}'
    number = 2
    while os.path.exists(os.path.join(log_dir, f'{name}.log')):
        name = f'{time_text}_{run_name}_{number}'
        number += 1
    short_path = os.path.join(log_dir, f'{name}.log')
    verbose_path = os.path.join(log_dir, f'{name}_verbose.log')

    logger.setLevel(logging.DEBUG)
    logger.propagate = False

    # Full details in the verbose log
    verbose_handler = logging.FileHandler(verbose_path, encoding='utf-8')
    verbose_handler.setLevel(logging.DEBUG)
    verbose_handler.setFormatter(logging.Formatter('%(asctime)s | %(levelname)s | %(message)s'))
    logger.addHandler(verbose_handler)

    # Short log, same lines as the screen
    short_handler = logging.FileHandler(short_path, encoding='utf-8')
    short_handler.setLevel(logging.INFO)
    short_handler.setFormatter(logging.Formatter('%(message)s'))
    logger.addHandler(short_handler)

    # Main messages on the screen
    screen_handler = logging.StreamHandler(sys.stdout)
    screen_handler.setLevel(logging.INFO)
    screen_handler.setFormatter(logging.Formatter('%(message)s'))
    logger.addHandler(screen_handler)

    # Write crashes to the log
    sys.excepthook = log_crash

    logger.info(f"Log file: {short_path}")
    logger.info(f"Verbose log file: {verbose_path}")
    return verbose_path


def close_logger():
    """Close the log file"""
    for handler in list(logger.handlers):
        handler.close()
        logger.removeHandler(handler)


def log_crash(error_type, error, traceback):
    """Save the full error message in the log"""
    if issubclass(error_type, KeyboardInterrupt):
        logger.warning("Stopped by the user")
    else:
        logger.error("The program crashed", exc_info=(error_type, error, traceback))
