import asyncio
from collections.abc import Callable, Coroutine, MutableMapping
from contextlib import suppress
from functools import update_wrapper
from inspect import iscoroutinefunction
from typing import Any, Concatenate, ParamSpec, Protocol, TypeVar, cast

from cachetools.keys import hashkey, methodkey

P = ParamSpec("P")
R = TypeVar("R", covariant=True)

_MISSING = object()


class CachedAsyncFunction(Protocol[P, R]):
    def __call__(self, *args: P.args, **kwargs: P.kwargs) -> Coroutine[Any, Any, R]: ...

    cache: MutableMapping[Any, Any]
    cache_clear: Callable[[], None]


class CachedAsyncMethod(Protocol[P, R]):
    def __call__(self, *args: P.args, **kwargs: P.kwargs) -> Coroutine[Any, Any, R]: ...

    cache: Callable[[Any], MutableMapping[Any, Any]]
    cache_clear: Callable[[Any], None]


def _remove_if_current(
    store: MutableMapping[Any, Any],
    key: Any,
    value: Any,
) -> None:
    if store.get(key) is value:
        store.pop(key, None)


async def _run_cached(
    cache_store: MutableMapping[Any, Any],
    inflight_store: dict[Any, tuple[MutableMapping[Any, Any], asyncio.Task[R]]],
    inflight_key: Any,
    cache_key: Any,
    coro_factory: Callable[[], Coroutine[Any, Any, R]],
) -> R:
    while True:
        # Completed results live in the user-provided cache.
        cached_value = cache_store.get(cache_key, _MISSING)
        if cached_value is not _MISSING:
            return cast("R", cached_value)

        entry = inflight_store.get(inflight_key)
        # Cache hit for an in-flight computation
        if entry is not None:
            task = entry[1]
            if task.cancelled():
                _remove_if_current(inflight_store, inflight_key, entry)
                continue

            if task.done():
                # Failed computations are not cached.
                if task.exception() is not None:
                    _remove_if_current(inflight_store, inflight_key, entry)
                    continue
                return cast("R", task.result())

            if task.get_loop() is not asyncio.get_running_loop():
                raise RuntimeError("Use one event loop per decorated function/cache.")

            # Every caller is an equal waiter.
            return await asyncio.shield(task)

        return cast(
            "R",
            await asyncio.shield(
                _run_inflight(
                    cache_store=cache_store,
                    inflight_store=inflight_store,
                    inflight_key=inflight_key,
                    cache_key=cache_key,
                    coro_factory=coro_factory,
                )
            ),
        )


def _run_inflight(
    cache_store: MutableMapping[Any, Any],
    inflight_store: dict[Any, tuple[MutableMapping[Any, Any], asyncio.Task[R]]],
    inflight_key: Any,
    cache_key: Any,
    coro_factory: Callable[[], Coroutine[Any, Any, R]],
) -> asyncio.Task[R]:
    entry: tuple[MutableMapping[Any, Any], asyncio.Task[R]] | None = None

    async def compute() -> R:
        result = await coro_factory()
        # entry is None only when an eager task factory completes the computation
        # before it is registered below.
        if entry is None or inflight_store.get(inflight_key) is entry:
            with suppress(ValueError):
                cache_store[cache_key] = result

        return result

    task = asyncio.create_task(compute())
    entry = (cache_store, task)
    inflight_store[inflight_key] = entry

    def on_done(done_task: asyncio.Task[R]) -> None:
        _remove_if_current(inflight_store, inflight_key, entry)
        if not done_task.cancelled():
            # Retrieve the exception so it is not reported as never retrieved,
            # even when every waiter has gone away.
            done_task.exception()

    task.add_done_callback(on_done)
    return task


def _clear_cache(
    cache_store: MutableMapping[Any, Any],
    inflight_store: dict[Any, tuple[MutableMapping[Any, Any], asyncio.Task[Any]]],
) -> None:
    for inflight_key, entry in list(inflight_store.items()):
        if entry[0] is not cache_store:
            continue
        # Detach the computation instead of cancelling it.
        inflight_store.pop(inflight_key, None)

    cache_store.clear()


def cached(
    cache: MutableMapping[Any, Any],
    *,
    key: Callable[..., Any] = hashkey,
) -> Callable[[Callable[P, Coroutine[Any, Any, R]]], CachedAsyncFunction[P, R]]:
    def decorator(
        fn: Callable[P, Coroutine[Any, Any, R]],
    ) -> CachedAsyncFunction[P, R]:
        if not iscoroutinefunction(fn):
            raise TypeError(f"Expected Coroutine function, got {fn}")

        cache_store = cache
        inflight_store: dict[Any, tuple[MutableMapping[Any, Any], asyncio.Task[R]]] = {}

        async def wrapper(
            *args: P.args,
            **kwargs: P.kwargs,
        ) -> R:
            cache_key = key(*args, **kwargs)
            return await _run_cached(
                cache_store=cache_store,
                inflight_store=inflight_store,
                inflight_key=cache_key,
                cache_key=cache_key,
                coro_factory=lambda: fn(*args, **kwargs),
            )

        def cache_clear() -> None:
            _clear_cache(cache_store, inflight_store)

        wrapped = cast("CachedAsyncFunction[P, R]", update_wrapper(wrapper, fn))
        wrapped.cache = cache_store
        wrapped.cache_clear = cache_clear

        return wrapped

    return decorator


def cachedmethod(
    cache: Callable[[Any], MutableMapping[Any, Any]],
    *,
    key: Callable[..., Any] = methodkey,
) -> Callable[
    [Callable[Concatenate[Any, P], Coroutine[Any, Any, R]]],
    CachedAsyncMethod[P, R],
]:
    def decorator(
        method: Callable[Concatenate[Any, P], Coroutine[Any, Any, R]],
    ) -> CachedAsyncMethod[P, R]:
        if not iscoroutinefunction(method):
            raise TypeError(f"Expected coroutine function, got {method!r}")

        inflight_store: dict[Any, tuple[MutableMapping[Any, Any], asyncio.Task[R]]] = {}

        async def wrapper(
            self: Any,
            *args: P.args,
            **kwargs: P.kwargs,
        ) -> R:
            cache_store = cache(self)
            cache_key = key(self, *args, **kwargs)
            return await _run_cached(
                cache_store=cache_store,
                inflight_store=inflight_store,
                inflight_key=(id(cache_store), cache_key),
                cache_key=cache_key,
                coro_factory=lambda: method(
                    self,
                    *args,
                    **kwargs,
                ),
            )

        def cache_clear(self: Any) -> None:
            cache_store = cache(self)
            _clear_cache(cache_store, inflight_store)

        wrapped = cast("CachedAsyncMethod[P, R]", update_wrapper(wrapper, method))
        wrapped.cache = cache
        wrapped.cache_clear = cache_clear

        return wrapped

    return decorator
