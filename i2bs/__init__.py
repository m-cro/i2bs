"""Turn images into Minecraft pixel art built from shelves full of banners."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("i2bs")
except PackageNotFoundError:  # running from a source tree that isn't installed
    __version__ = "0.0.0+unknown"


def _usable_cpus() -> int:
    """CPUs this process may really use: its affinity, capped by a cgroup v2 CPU quota
    (Docker's --cpus, compose's `cpus:`), which os.cpu_count() doesn't see."""
    import os

    try:
        n = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        n = os.cpu_count() or 1
    try:
        with open("/sys/fs/cgroup/cpu.max") as f:
            quota, period = f.read().split()[:2]
        if quota != "max" and int(period) > 0:
            n = min(n, max(1, -(-int(quota) // int(period))))  # round up: 1.5 CPUs -> 2
    except (OSError, ValueError):
        pass
    return max(1, n)


def _cap_blas_threads() -> None:
    """Size numpy's BLAS thread pool to the CPUs this process may really use.

    OpenBLAS starts one thread per CPU it sees. In a container limited to 2 CPUs on a
    12-thread machine, it still starts 12, and they spend most of their time throttled:
    a 6-layer Pattern Mode preview took 2 s instead of 0.25 s. This has to run before
    numpy is imported; a value set in the environment wins.
    """
    import os

    if not any(v in os.environ for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")):
        os.environ["OPENBLAS_NUM_THREADS"] = str(_usable_cpus())


_cap_blas_threads()
