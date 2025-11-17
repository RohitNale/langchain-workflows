import functools
import time
from typing import Any, Callable


def timer(func: Callable) -> Callable:
    """
    A decorator that calculates and displays the execution time of the decorated function.
    The timing output format is derived directly from the user's provided code block.
    """

    @functools.wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        print(f"{' START: ' + func.__name__.upper() + ' ':-^40}")
        start = time.perf_counter()
        result = func(*args, **kwargs)
        end = time.perf_counter()

        # Calculate the execution time
        duration_seconds = end - start
        minutes = int(duration_seconds // 60)
        seconds = duration_seconds % 60

        # Print the execution time
        print(f"{'':-^40}")
        print(f"Duration: {minutes} minutes {seconds:.4f} seconds")
        print(f"{' END: ' + func.__name__.upper() + ' ':-^40}")
        # --- END Timing Block ---

        return result

    return wrapper