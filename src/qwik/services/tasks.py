"""GUI-independent, cancellable execution primitives for long analyses."""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from threading import Event, Lock
from typing import Callable, Generic, TypeVar

T = TypeVar("T")


@dataclass(frozen=True, slots=True)
class TaskFailure:
    error_type: str
    message: str


class TaskCancelled(Exception):
    """Raised by cooperative workers when cancellation is requested."""


class TaskHandle(Generic[T]):
    def __init__(self, future: Future[T], cancel_event: Event) -> None:
        self._future = future
        self._cancel_event = cancel_event

    @property
    def future(self) -> Future[T]:
        return self._future

    def cancel(self) -> bool:
        self._cancel_event.set()
        return self._future.cancel()

    def cancelled(self) -> bool:
        return self._cancel_event.is_set() or self._future.cancelled()


class TaskRunner:
    """Run pure workers in a pool while preventing conflicting task names."""

    def __init__(self, max_workers: int = 2) -> None:
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="qwik")
        self._active: dict[str, TaskHandle[object]] = {}
        self._lock = Lock()

    def submit(self, name: str, worker: Callable[[Event], T]) -> TaskHandle[T]:
        if not name.strip():
            raise ValueError("task name must not be empty")
        cancel_event = Event()

        def run() -> T:
            return worker(cancel_event)

        with self._lock:
            previous = self._active.get(name)
            if previous and not previous.future.done():
                raise RuntimeError(f"task already running: {name}")
            future: Future[T] = self._executor.submit(run)
            handle = TaskHandle(future, cancel_event)
            self._active[name] = handle  # type: ignore[assignment]
            future.add_done_callback(lambda _future: self._remove(name, handle))
            return handle

    def _remove(self, name: str, handle: TaskHandle[object]) -> None:
        with self._lock:
            if self._active.get(name) is handle:
                self._active.pop(name, None)

    def shutdown(self, wait: bool = True) -> None:
        self._executor.shutdown(wait=wait, cancel_futures=True)
