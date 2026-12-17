import asyncio
import threading
from contextvars import ContextVar
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from cachetools import Cache, LRUCache, TTLCache

from acachetools import cached

ctx_var: ContextVar[str] = ContextVar("ctx_var", default="default")


async def identity(*args: Any, **kwargs: Any):
    return args + tuple(kwargs.items())


def test_cached_rejects_non_coroutine_function():
    def sync_function():
        pass

    decorator = cached({})

    with pytest.raises(TypeError, match="Expected Coroutine"):
        decorator(sync_function)  # type: ignore

    with pytest.raises(TypeError, match="Expected Coroutine"):
        decorator(123)  # type: ignore


async def test_cached_returns_cached_result():
    mock = AsyncMock(return_value="bar")
    decorated_fn = cached({})(mock)

    assert await decorated_fn("foo") == "bar"
    assert await decorated_fn("foo") == "bar"
    assert await decorated_fn("foo") == "bar"
    assert mock.call_count == 1


async def test_cached_caches_different_keys_independently():
    mock = AsyncMock(side_effect=lambda x: x)
    decorated_fn = cached({})(mock)

    assert await decorated_fn(1) == 1
    assert await decorated_fn(2) == 2
    assert await decorated_fn(1) == 1

    assert mock.call_count == 2


async def test_cached_prevents_cache_stampede():
    started = asyncio.Event()
    release = asyncio.Event()

    async def mock_coro(*args: Any, **kwargs: Any):
        started.set()
        await release.wait()
        return "bar"

    mock = AsyncMock(side_effect=mock_coro)
    decorated_fn = cached({})(mock)
    tasks = [asyncio.create_task(decorated_fn()) for _ in range(5)]

    await started.wait()
    await asyncio.sleep(0)
    assert mock.call_count == 1
    release.set()
    results = await asyncio.gather(*tasks)
    assert results == ["bar"] * 5
    assert mock.call_count == 1


async def test_cached_does_not_cache_exception_during_stampede():
    started = asyncio.Event()
    release = asyncio.Event()

    async def mock_coro():
        started.set()
        await release.wait()
        raise RuntimeError("boom")

    mock = AsyncMock(side_effect=mock_coro)
    decorated_fn = cached({})(mock)

    tasks = [asyncio.create_task(decorated_fn()) for _ in range(5)]

    await started.wait()
    await asyncio.sleep(0)

    release.set()

    results = await asyncio.gather(
        *tasks,
        return_exceptions=True,
    )

    assert all(isinstance(result, RuntimeError) for result in results)

    mock.side_effect = None
    mock.return_value = "success"
    assert await decorated_fn() == "success"
    assert mock.call_count == 2


async def test_cached_params_are_passed_through():
    decorated_fn = cached({})(identity)
    assert await decorated_fn(0) == (0,)
    assert await decorated_fn("foo", bar="baz") == ("foo", ("bar", "baz"))


async def test_cached_does_not_cache_failed_result():
    mock = AsyncMock()
    mock.side_effect = [RuntimeError("Temporary Error"), "success_value"]

    decorated_fn = cached({})(mock)

    with pytest.raises(RuntimeError, match="Temporary Error"):
        await decorated_fn()

    assert await decorated_fn() == "success_value"
    assert len(mock.mock_calls) == 2


async def test_cached_returns_result_when_cache_rejects_value():
    # cachetools raises ValueError when a value exceeds maxsize.
    cache = Cache(maxsize=1, getsizeof=lambda _: 2)
    mock = AsyncMock(return_value="ok")
    decorated_fn = cached(cache)(mock)

    assert await asyncio.gather(decorated_fn(), decorated_fn()) == ["ok", "ok"]
    assert cache == {}

    calls_before = mock.call_count
    assert await decorated_fn() == "ok"
    assert cache == {}
    assert mock.call_count > calls_before


async def test_cached_propagates_value_error_from_computation():
    cache = Cache(maxsize=1, getsizeof=lambda _: 2)
    mock = AsyncMock(side_effect=ValueError("invalid value"))
    decorated_fn = cached(cache)(mock)

    with pytest.raises(ValueError, match="invalid value"):
        await decorated_fn()


async def test_cached_works_with_eager_task_factory():
    if not hasattr(asyncio, "eager_task_factory"):
        pytest.skip("eager_task_factory requires Python 3.12+")

    loop = asyncio.get_running_loop()
    previous_factory = loop.get_task_factory()
    loop.set_task_factory(asyncio.eager_task_factory)
    try:
        mock = AsyncMock(return_value="ok")
        decorated_fn = cached({})(mock)

        assert await decorated_fn() == "ok"
        assert decorated_fn.cache == {(): "ok"}

        assert await decorated_fn() == "ok"
        assert mock.call_count == 1
    finally:
        loop.set_task_factory(previous_factory)


async def test_cached_context_variables_are_isolated():
    ctx_var.set("parent_value")

    async def writer_coro():
        assert ctx_var.get() == "parent_value"
        ctx_var.set("mutated_inside")
        return "done"

    decorated_fn = cached({})(writer_coro)
    assert await decorated_fn() == "done"

    # The computation runs in its own task with a copied context, so changes
    # made inside it do not leak back to the caller.
    assert ctx_var.get() == "parent_value"


async def test_cached_cache_clear_removes_all_entries():
    cache: dict[Any, str] = {}
    mock = AsyncMock(return_value="bar")
    decorated_fn = cached(cache)(mock)
    assert decorated_fn.cache is cache

    await decorated_fn("foo")
    assert len(cache) == 1

    decorated_fn.cache_clear()
    assert decorated_fn.cache is cache
    assert len(cache) == 0

    await decorated_fn("foo")
    assert len(cache) == 1
    assert mock.call_count == 2


async def test_cached_waiter_cancellation_does_not_affect_others():
    started = asyncio.Event()
    release = asyncio.Event()

    async def mock_coro(*args: Any, **kwargs: Any) -> str:
        started.set()
        await release.wait()
        return "ok"

    mock = AsyncMock(side_effect=mock_coro)
    decorated_fn = cached({})(mock)

    owner = asyncio.create_task(decorated_fn("key"))

    await started.wait()
    waiter1 = asyncio.create_task(decorated_fn("key"))
    waiter2 = asyncio.create_task(decorated_fn("key"))
    await asyncio.sleep(0)

    waiter1.cancel()
    await asyncio.sleep(0)
    release.set()

    results = await asyncio.gather(
        owner,
        waiter1,
        waiter2,
        return_exceptions=True,
    )

    assert results[0] == "ok"
    assert isinstance(results[1], asyncio.CancelledError)
    assert results[2] == "ok"
    assert mock.call_count == 1


async def test_cached_owner_cancellation_does_not_cancel_waiters():
    started = asyncio.Event()
    release = asyncio.Event()

    async def mock_coro(*args: Any, **kwargs: Any):
        started.set()
        await release.wait()
        return "ok"

    mock = AsyncMock(side_effect=mock_coro)
    decorated_fn = cached({})(mock)
    owner = asyncio.create_task(decorated_fn("key"))
    await started.wait()

    waiter1 = asyncio.create_task(decorated_fn("key"))
    waiter2 = asyncio.create_task(decorated_fn("key"))
    await asyncio.sleep(0)

    owner.cancel()
    release.set()

    results = await asyncio.gather(
        owner,
        waiter1,
        waiter2,
        return_exceptions=True,
    )

    assert isinstance(results[0], asyncio.CancelledError)
    assert results[1] == "ok"
    assert results[2] == "ok"
    assert mock.call_count == 1

    # The detached computation still populated the cache.
    assert await decorated_fn("key") == "ok"
    assert mock.call_count == 1


async def test_cached_reuses_completed_result():
    mock = AsyncMock(return_value="ok")
    decorated = cached({})(mock)

    await asyncio.gather(*(decorated() for _ in range(5)))

    assert await decorated() == "ok"
    assert mock.call_count == 1


async def test_cached_cache_clear_discards_running_result():
    started = asyncio.Event()
    release = asyncio.Event()

    mock = AsyncMock()

    async def mock_coro():
        started.set()
        await release.wait()
        return "ok"

    mock.side_effect = mock_coro
    decorated_fn = cached({})(mock)
    owner = asyncio.create_task(decorated_fn())
    await started.wait()

    waiter = asyncio.create_task(decorated_fn())
    await asyncio.sleep(0)

    decorated_fn.cache_clear()
    release.set()

    assert await asyncio.gather(owner, waiter) == ["ok", "ok"]
    assert mock.call_count == 1

    # The running result was not stored in the cleared cache.
    assert await decorated_fn() == "ok"
    assert mock.call_count == 2


async def test_cached_cache_clear_does_not_cancel_inflight():
    started = asyncio.Event()
    release = asyncio.Event()

    async def mock_coro():
        started.set()
        await release.wait()
        return "ok"

    mock = AsyncMock(side_effect=mock_coro)
    decorated_fn = cached({})(mock)

    owner = asyncio.create_task(decorated_fn())
    await started.wait()

    waiter = asyncio.create_task(decorated_fn())
    await asyncio.sleep(0)
    decorated_fn.cache_clear()

    release.set()

    assert await asyncio.gather(owner, waiter) == ["ok", "ok"]


async def test_cached_cache_clear_allows_fresh_computation_for_new_callers():
    first_started = asyncio.Event()
    second_started = asyncio.Event()
    release_first = asyncio.Event()
    release_second = asyncio.Event()
    calls = 0

    @cached({})
    async def fn(key: str):
        nonlocal calls
        calls += 1
        call_id = calls
        if call_id == 1:
            first_started.set()
            await release_first.wait()
        else:
            second_started.set()
            await release_second.wait()
        return key, call_id

    old_owner = asyncio.create_task(fn("key"))
    await first_started.wait()

    old_waiter = asyncio.create_task(fn("key"))
    await asyncio.sleep(0)

    fn.cache_clear()

    # A caller arriving after the clear must not join the detached computation.
    new_caller = asyncio.create_task(fn("key"))
    await second_started.wait()
    assert calls == 2

    release_first.set()
    assert await asyncio.gather(old_owner, old_waiter) == [
        ("key", 1),
        ("key", 1),
    ]

    # The old computation did not repopulate the cleared cache.
    assert fn.cache == {}

    release_second.set()
    assert await new_caller == ("key", 2)
    assert fn.cache == {("key",): ("key", 2)}
    assert await fn("key") == ("key", 2)
    assert calls == 2


async def test_cached_computation_continues_when_all_waiters_cancel():
    started = asyncio.Event()
    release = asyncio.Event()
    finished = asyncio.Event()
    calls = 0

    @cached({})
    async def fn():
        nonlocal calls
        calls += 1
        started.set()
        await release.wait()
        finished.set()
        return "ok"

    owner = asyncio.create_task(fn())
    await started.wait()

    waiter = asyncio.create_task(fn())
    await asyncio.sleep(0)

    owner.cancel()
    waiter.cancel()
    await asyncio.gather(owner, waiter, return_exceptions=True)

    release.set()
    await finished.wait()

    assert calls == 1

    # The detached computation still populated the cache.
    assert await fn() == "ok"
    assert calls == 1
    assert fn.cache == {(): "ok"}


async def test_cached_uses_custom_key_function():
    key = MagicMock(return_value="shared")
    mock = AsyncMock(side_effect=lambda x: x)
    decorated_fn = cached(
        {},
        key=key,
    )(mock)

    assert await decorated_fn(1) == 1
    assert await decorated_fn(2) == 1

    assert mock.call_count == 1
    assert key.call_count == 2
    key.assert_any_call(1)
    key.assert_any_call(2)


async def test_cached_works_with_ttl_cache():
    mock = AsyncMock(return_value="ok")

    decorated_fn = cached(
        TTLCache(maxsize=10, ttl=0.05),
    )(mock)

    assert await decorated_fn() == "ok"
    assert await decorated_fn() == "ok"
    assert mock.call_count == 1

    await asyncio.sleep(0.1)

    assert await decorated_fn() == "ok"
    assert mock.call_count == 2


async def test_cached_stores_result_not_future():
    mock = AsyncMock(return_value="bar")
    decorated_fn = cached({})(mock)

    await decorated_fn("foo")

    assert decorated_fn.cache == {("foo",): "bar"}


async def test_cached_treats_future_result_as_a_value():
    future = asyncio.get_running_loop().create_future()
    future.set_result("ok")
    mock = AsyncMock(return_value=future)

    decorated_fn = cached({})(mock)

    assert await decorated_fn() is future
    assert await decorated_fn() is future
    assert mock.call_count == 1
    assert decorated_fn.cache == {(): future}


async def test_cached_ttl_does_not_expire_while_computing():
    now = 0.0
    calls = 0
    started = asyncio.Event()
    release = asyncio.Event()

    @cached(TTLCache(maxsize=10, ttl=1, timer=lambda: now))
    async def fn():
        nonlocal calls
        calls += 1
        started.set()
        await release.wait()
        return calls

    first = asyncio.create_task(fn())
    await started.wait()

    now = 2.0  # Would expire if the in-flight Future were stored in the cache.
    second = asyncio.create_task(fn())
    await asyncio.sleep(0)

    assert calls == 1

    release.set()

    assert await asyncio.gather(first, second) == [1, 1]
    assert calls == 1


async def test_cached_ttl_starts_when_result_is_cached():
    now = 0.0
    calls = 0
    started = asyncio.Event()
    release = asyncio.Event()

    @cached(TTLCache(maxsize=10, ttl=1, timer=lambda: now))
    async def fn():
        nonlocal calls
        calls += 1
        started.set()
        await release.wait()
        return calls

    first = asyncio.create_task(fn())
    await started.wait()

    now = 0.9
    release.set()

    assert await first == 1

    now = 1.1  # Only 0.2 seconds after completion.
    assert await fn() == 1
    assert calls == 1


async def test_cached_does_not_duplicate_when_pending_entry_is_evicted():
    calls = 0
    started = {1: asyncio.Event(), 2: asyncio.Event()}
    release = {1: asyncio.Event(), 2: asyncio.Event()}

    @cached(LRUCache(maxsize=1))
    async def fn(key: int):
        nonlocal calls
        calls += 1
        call_id = calls
        started[key].set()
        await release[key].wait()
        return key, call_id

    first = asyncio.create_task(fn(1))
    await started[1].wait()

    second = asyncio.create_task(fn(2))
    await started[2].wait()  # Evicts key 1 from the result cache.

    third = asyncio.create_task(fn(1))
    await asyncio.sleep(0)

    assert calls == 2

    release[1].set()
    release[2].set()

    results = await asyncio.gather(first, second, third)
    assert results[0] == results[2] == (1, 1)
    assert results[1] == (2, 2)


def test_cached_rejects_pending_task_from_a_different_event_loop():
    started = threading.Event()
    release = threading.Event()
    errors: list[BaseException] = []

    @cached({})
    async def fn():
        started.set()
        while not release.is_set():
            await asyncio.sleep(0.01)
        return "ok"

    def run_first_loop() -> None:
        async def main() -> None:
            try:
                assert await fn() == "ok"
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)

        asyncio.run(main())

    thread = threading.Thread(target=run_first_loop)
    thread.start()
    try:
        assert started.wait(timeout=1)

        async def call_from_second_loop() -> None:
            with pytest.raises(RuntimeError, match="Use one event loop"):
                await fn()

        asyncio.run(call_from_second_loop())
    finally:
        release.set()
        thread.join(timeout=1)

    assert not thread.is_alive()
    assert errors == []


async def test_cached_info_tracks_hits_and_misses():
    mock = AsyncMock(return_value="value")

    @cached({}, info=True)
    async def fn(x: int):
        return await mock(x)

    # first call computes -> miss
    assert await fn(1) == "value"
    assert fn.cache_info().hits == 0
    assert fn.cache_info().misses == 1
    assert fn.cache_info().currsize == 1

    # same key returns cached value -> hit
    assert await fn(1) == "value"
    assert fn.cache_info().hits == 1
    assert fn.cache_info().misses == 1

    # different key computes -> miss
    assert await fn(2) == "value"
    assert fn.cache_info().hits == 1
    assert fn.cache_info().misses == 2
    assert fn.cache_info().currsize == 2
    assert mock.call_count == 2


async def test_cached_info_counts_stampede_as_single_miss():
    started = asyncio.Event()
    release = asyncio.Event()

    async def slow():
        started.set()
        await release.wait()
        return "ok"

    mock = AsyncMock(side_effect=slow)

    @cached({}, info=True)
    async def fn():
        return await mock()

    tasks = [asyncio.create_task(fn()) for _ in range(5)]
    await started.wait()
    await asyncio.sleep(0)

    # only the leader started the computation
    assert fn.cache_info().misses == 1
    assert fn.cache_info().hits == 0

    release.set()
    assert await asyncio.gather(*tasks) == ["ok"] * 5

    # waiting callers are not counted as hits/misses; only the computation start was counted
    assert fn.cache_info().misses == 1
    assert fn.cache_info().hits == 0

    # after completion, cached result is a hit
    assert await fn() == "ok"
    assert fn.cache_info().hits == 1
    assert fn.cache_info().misses == 1
    assert mock.call_count == 1


async def test_cached_info_does_not_count_failed_attempt_as_hit():
    mock = AsyncMock(side_effect=[RuntimeError("boom"), "ok"])

    @cached({}, info=True)
    async def fn():
        return await mock()

    with pytest.raises(RuntimeError, match="boom"):
        await fn()

    assert fn.cache_info() == (0, 1, None, 0)

    assert await fn() == "ok"
    assert fn.cache_info() == (0, 2, None, 1)

    assert await fn() == "ok"
    assert fn.cache_info() == (1, 2, None, 1)


async def test_cached_cache_info_is_reset_by_cache_clear():
    mock = AsyncMock(side_effect=[1, 2])

    @cached({}, info=True)
    async def fn(x: int):
        return await mock(x)

    assert await fn(1) == 1
    assert await fn(1) == 1
    assert fn.cache_info() == (1, 1, None, 1)

    fn.cache_clear()
    assert fn.cache_info() == (0, 0, None, 0)
    assert fn.cache == {}

    # cleared cache means next call recomputes
    assert await fn(1) == 2
    assert fn.cache_info() == (0, 1, None, 1)


async def test_cached_without_info_does_not_expose_cache_info():
    @cached({})
    async def fn():
        return "ok"

    assert fn.cache_info() == (None, None, None, None)


async def test_cached_info_with_unstored_value_counts_miss_each_time():
    # cache rejects values larger than maxsize, so nothing is stored
    cache = Cache(maxsize=1, getsizeof=lambda _: 2)
    mock = AsyncMock(return_value="ok")

    @cached(cache, info=True)
    async def fn():
        return await mock()

    assert await fn() == "ok"
    assert await fn() == "ok"

    # no cache hit was possible because value was never stored
    assert fn.cache_info().hits == 0
    assert fn.cache_info().misses == 2
    assert fn.cache_info().maxsize == 1
    assert fn.cache_info().currsize == 0
    assert mock.call_count == 2
