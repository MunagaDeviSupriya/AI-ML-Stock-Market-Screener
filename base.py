"""Abstract interface every data provider must implement.

Keeping this thin is what makes it possible to run the ENTIRE pipeline
(screening, dashboard, ML) against a synthetic feed with zero setup, and
then swap in a real broker feed later by writing one more class.
"""

from abc import ABC, abstractmethod
from typing import Callable, List
from ..tick import Tick


class BaseDataProvider(ABC):
    """A provider streams Tick objects for a universe of symbols."""

    @abstractmethod
    def get_symbols(self) -> List[str]:
        """Return the list of tradable symbols this provider will stream."""
        raise NotImplementedError

    @abstractmethod
    def start(self, on_tick: Callable[[Tick], None]) -> None:
        """Begin streaming. Calls on_tick(tick) for every new tick.

        Implementations may run this on a background thread; start()
        itself should return promptly (non-blocking) so the caller can
        keep control of the main thread for the UI event loop.
        """
        raise NotImplementedError

    @abstractmethod
    def stop(self) -> None:
        """Stop streaming and release any resources (sockets, threads)."""
        raise NotImplementedError
