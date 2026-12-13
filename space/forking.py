"""Setup and checks for a process that will fork a compute worker."""

import os
import threading


def configure_fork_parent():
    """Disable background progress and analytics before importing the page stack."""
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
    from tqdm import tqdm

    tqdm.monitor_interval = 0


def require_single_thread_for_fork():
    """Refuse a page-owned fork if another Python thread could hold a lock."""
    if threading.active_count() != 1:
        others = [thread.name for thread in threading.enumerate() if thread is not threading.current_thread()]
        raise RuntimeError(f"cannot fork the compute worker with live page threads: {', '.join(others)}")
