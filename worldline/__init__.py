"""WorldLine: deterministic simulation testing for asyncio services.

Run a distributed system inside one thread, on a virtual clock, with a
simulated network and disks that can fail on a schedule. Every run is a pure
function of its seed, so a failure found on the ten-thousandth try can be
replayed exactly, shrunk to the few faults that matter, and stepped through.

The kernel:

* :class:`~worldline.loop.SimLoop` is the asyncio event loop with virtual time.
* :class:`~worldline.world.World` holds the processes, network, disks and trace.
* :class:`~worldline.world.Context` is what code under test is handed.
* :mod:`worldline.faults` describes crashes and partitions as data.
"""

from .disk import Disk, DiskConfig
from .faults import Fault, FaultProfile
from .history import History, Op
from .loop import SimLoop
from .network import NetConfig, Network
from .rng import Rng
from .trace import Trace
from .world import Context, Process, Violation, World

__version__ = "0.1.0"

__all__ = [
    "Context",
    "Disk",
    "DiskConfig",
    "Fault",
    "FaultProfile",
    "History",
    "NetConfig",
    "Network",
    "Op",
    "Process",
    "Rng",
    "SimLoop",
    "Trace",
    "Violation",
    "World",
    "__version__",
]
