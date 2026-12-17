import asyncio
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from cachetools import Cache

from acachetools import cachedmethod


class DummyService:
    def __init__(self):
        self.my_cache = {}


def resolver(self_obj: DummyService) -> dict:
    return self_obj.my_cache


async def test_cachedmethod_returns_cached_result():
    mock = AsyncMock(return_value="bar")
    decorated = cachedmethod(resolver)(mock)
    service = DummyService()

    assert await decorated(service, "foo") == "bar"
    assert await decorated(service, "foo") == "bar"
    assert mock.call_count == 1


async def test_cachedmethod_caches_different_keys_independently():
    mock = AsyncMock(side_effect=lambda self, x: x)
    decorated = cachedmethod(resolver)(mock)
    service = DummyService()

    assert await decorated(service, 1) == 1
    assert await decorated(service, 2) == 2
    assert await decorated(service, 1) == 1

    assert mock.call_count == 2


async def test_cachedmethod_caches_instance_independently():
    mock = AsyncMock(side_effect=lambda self, x: x)
    decorated = cachedmethod(resolver)(mock)
    s1, s2 = DummyService(), DummyService()

    await decorated(s1, 1)
    await decorated(s2, 1)

    assert mock.call_count == 2


async def test_cachedmethod_prevents_cache_stampede():
    started, release = asyncio.Event(), asyncio.Event()

    async def mock_coro(self, *args: Any, **kwargs: Any):
        started.set()
        await release.wait()
        return "bar"

    mock = AsyncMock(side_effect=mock_coro)
    decorated = cachedmethod(resolver)(mock)
    service = DummyService()
    tasks = [asyncio.create_task(decorated(service)) for _ in range(5)]

    await started.wait()
    await asyncio.sleep(0)
    assert mock.call_count == 1
    release.set()
    results = await asyncio.gather(*tasks)
    assert results == ["bar"] * 5
    assert mock.call_count == 1


async def test_cachedmethod_does_not_cache_exception_during_stampede():
    started, release = asyncio.Event(), asyncio.Event()

    async def mock_coro(self, *args: Any, **kwargs: Any):
        started.set()
        await release.wait()
        raise RuntimeError("boom")

    mock = AsyncMock(side_effect=mock_coro)
    decorated = cachedmethod(resolver)(mock)
    service = DummyService()

    tasks = [asyncio.create_task(decorated(service)) for _ in range(5)]
    await started.wait()
    await asyncio.sleep(0)
    release.set()

    results = await asyncio.gather(*tasks, return_exceptions=True)
    assert all(isinstance(r, RuntimeError) for r in results)

    mock.side_effect = None
    mock.return_value = "success"
    assert await decorated(service) == "success"
    assert mock.call_count == 2


async def test_cachedmethod_does_not_cache_failed_result():
    mock = AsyncMock()
    mock.side_effect = [RuntimeError("Temporary Error"), "success_value"]
    decorated = cachedmethod(resolver)(mock)
    service = DummyService()

    with pytest.raises(RuntimeError, match="Temporary Error"):
        await decorated(service)

    assert await decorated(service) == "success_value"
    assert len(mock.mock_calls) == 2


async def test_cachedmethod_returns_result_when_cache_rejects_value():
    cache: Cache = Cache(maxsize=1, getsizeof=lambda _: 2)
    mock = AsyncMock(side_effect=lambda self, x: x)
    decorated = cachedmethod(resolver)(mock)
    service = DummyService()
    service.my_cache = cache  # type: ignore

    assert await asyncio.gather(
        decorated(service, "a"),
        decorated(service, "a"),
    ) == ["a", "a"]
    assert cache == {}

    calls_before = mock.call_count
    assert await decorated(service, "a") == "a"
    assert cache == {}
    assert mock.call_count > calls_before


async def test_cachedmethod_cache_clear_removes_instance_entries():
    mock = AsyncMock(return_value="bar")
    decorated = cachedmethod(resolver)(mock)
    s1, s2 = DummyService(), DummyService()

    await decorated(s1, "foo")
    assert len(s1.my_cache) == 1

    await decorated(s2, "foo")
    decorated.cache_clear(s1)
    assert len(s2.my_cache) == 1

    assert decorated.cache(s1) is s1.my_cache
    assert decorated.cache(s2) is s2.my_cache

    await decorated(s1, "foo")
    assert mock.call_count == 3


async def test_cachedmethod_waiter_cancellation_does_not_affect_others():
    started, release = asyncio.Event(), asyncio.Event()

    async def mock_coro(self, *args: Any, **kwargs: Any) -> str:
        started.set()
        await release.wait()
        return "ok"

    mock = AsyncMock(side_effect=mock_coro)
    decorated = cachedmethod(resolver)(mock)
    service = DummyService()

    owner = asyncio.create_task(decorated(service, "key"))
    await started.wait()
    waiter1 = asyncio.create_task(decorated(service, "key"))
    waiter2 = asyncio.create_task(decorated(service, "key"))
    await asyncio.sleep(0)

    waiter1.cancel()
    await asyncio.sleep(0)
    release.set()

    results = await asyncio.gather(owner, waiter1, waiter2, return_exceptions=True)
    assert results[0] == "ok"
    assert isinstance(results[1], asyncio.CancelledError)
    assert results[2] == "ok"
    assert mock.call_count == 1


async def test_cachedmethod_owner_cancellation_does_not_cancel_waiters():
    started = asyncio.Event()
    release = asyncio.Event()

    async def mock_coro(self, *args: Any, **kwargs: Any):
        started.set()
        await release.wait()
        return "ok"

    mock = AsyncMock(side_effect=mock_coro)
    decorated = cachedmethod(resolver)(mock)
    service = DummyService()

    owner = asyncio.create_task(decorated(service, "key"))
    await started.wait()
    waiter1 = asyncio.create_task(decorated(service, "key"))
    waiter2 = asyncio.create_task(decorated(service, "key"))
    await asyncio.sleep(0)
    owner.cancel()
    release.set()

    results = await asyncio.gather(owner, waiter1, waiter2, return_exceptions=True)
    assert isinstance(results[0], asyncio.CancelledError)
    assert results[1] == "ok"
    assert results[2] == "ok"
    assert mock.call_count == 1

    # The detached computation still populated the cache.
    assert await decorated(service, "key") == "ok"
    assert mock.call_count == 1


async def test_cachedmethod_reuses_completed_result():
    mock = AsyncMock(return_value="ok")
    decorated = cachedmethod(resolver)(mock)
    service = DummyService()

    await asyncio.gather(*(decorated(service) for _ in range(5)))

    assert await decorated(service) == "ok"
    assert mock.call_count == 1


async def test_cachedmethod_cache_clear_discards_running_result():
    started = asyncio.Event()
    release = asyncio.Event()

    mock = AsyncMock()

    async def mock_coro(self):
        started.set()
        await release.wait()
        return "ok"

    mock.side_effect = mock_coro
    decorated = cachedmethod(resolver)(mock)
    service = DummyService()

    owner = asyncio.create_task(decorated(service))
    await started.wait()

    waiter = asyncio.create_task(decorated(service))
    await asyncio.sleep(0)

    decorated.cache_clear(service)
    release.set()

    assert await asyncio.gather(owner, waiter) == ["ok", "ok"]
    assert mock.call_count == 1

    # The running result was not stored in the cleared cache.
    assert await decorated(service) == "ok"
    assert mock.call_count == 2


async def test_cachedmethod_cache_clear_does_not_cancel_inflight():
    started = asyncio.Event()
    release = asyncio.Event()

    async def mock_coro(self):
        started.set()
        await release.wait()
        return "ok"

    mock = AsyncMock(side_effect=mock_coro)
    decorated = cachedmethod(resolver)(mock)
    service = DummyService()

    owner = asyncio.create_task(decorated(service))
    await started.wait()

    waiter = asyncio.create_task(decorated(service))
    await asyncio.sleep(0)
    decorated.cache_clear(service)

    release.set()

    assert await asyncio.gather(owner, waiter) == ["ok", "ok"]


async def test_cachedmethod_uses_custom_key_function():
    key = MagicMock(return_value="shared")
    mock = AsyncMock(side_effect=lambda self, x: x)
    service = DummyService()
    decorated = cachedmethod(
        resolver,
        key=key,
    )(mock)

    assert await decorated(service, 1) == 1
    assert await decorated(service, 2) == 1

    assert mock.call_count == 1
    assert key.call_count == 2
    key.assert_any_call(service, 1)
    key.assert_any_call(service, 2)


async def test_cachedmethod_concurrent_instances_do_not_share_inflight():
    class Service:
        def __init__(self, index: int):
            self.index = index
            self.cache: dict[Any, Any] = {}

    started = [asyncio.Event(), asyncio.Event()]
    release = asyncio.Event()
    calls = 0

    async def mock_coro(self: Service, value: str):
        nonlocal calls
        calls += 1
        started[self.index].set()
        await release.wait()
        return self.index, value

    mock = AsyncMock(side_effect=mock_coro)
    decorated = cachedmethod(lambda self: self.cache)(mock)
    first, second = Service(0), Service(1)

    task1 = asyncio.create_task(decorated(first, "key"))
    task2 = asyncio.create_task(decorated(second, "key"))

    await asyncio.gather(started[0].wait(), started[1].wait())

    assert calls == 2

    release.set()

    assert await asyncio.gather(task1, task2) == [
        (0, "key"),
        (1, "key"),
    ]


async def test_cachedmethod_info_tracks_hits_and_misses():
    mock = AsyncMock(side_effect=lambda self, x: x)

    class Service:
        def __init__(self):
            self.cache: dict[Any, Any] = {}

        @cachedmethod(lambda self: self.cache, info=True)
        async def fn(self, x: int):
            return await mock(self, x)

    service = Service()

    assert await service.fn(1) == 1
    assert Service.fn.cache_info() == (0, 1, None, None)

    assert await service.fn(1) == 1
    assert Service.fn.cache_info() == (1, 1, None, None)

    assert await service.fn(2) == 2
    assert Service.fn.cache_info() == (1, 2, None, None)
    assert mock.call_count == 2


async def test_cachedmethod_info_counts_stampede_as_single_miss():
    started = asyncio.Event()
    release = asyncio.Event()

    async def slow(self):
        started.set()
        await release.wait()
        return "ok"

    mock = AsyncMock(side_effect=slow)

    class Service:
        def __init__(self):
            self.cache: dict[Any, Any] = {}

        @cachedmethod(lambda self: self.cache, info=True)
        async def fn(self):
            return await mock(self)

    service = Service()
    tasks = [asyncio.create_task(service.fn()) for _ in range(5)]
    await started.wait()
    await asyncio.sleep(0)

    assert Service.fn.cache_info().misses == 1
    assert Service.fn.cache_info().hits == 0

    release.set()
    assert await asyncio.gather(*tasks) == ["ok"] * 5

    # no duplicate miss/hit for joined waiters
    assert Service.fn.cache_info() == (0, 1, None, None)

    assert await service.fn() == "ok"
    assert Service.fn.cache_info() == (1, 1, None, None)
    assert mock.call_count == 1


async def test_cachedmethod_info_does_not_count_failed_attempt_as_hit():
    mock = AsyncMock(side_effect=[RuntimeError("boom"), "ok"])

    class Service:
        def __init__(self):
            self.cache: dict[Any, Any] = {}

        @cachedmethod(lambda self: self.cache, info=True)
        async def fn(self):
            return await mock(self)

    service = Service()

    with pytest.raises(RuntimeError, match="boom"):
        await service.fn()
    assert Service.fn.cache_info() == (0, 1, None, None)

    assert await service.fn() == "ok"
    assert Service.fn.cache_info() == (0, 2, None, None)

    assert await service.fn() == "ok"
    assert Service.fn.cache_info() == (1, 2, None, None)


async def test_cachedmethod_cache_info_is_reset_by_cache_clear():
    mock = AsyncMock(side_effect=[1, 2])

    class Service:
        def __init__(self):
            self.cache: dict[Any, Any] = {}

        @cachedmethod(lambda self: self.cache, info=True)
        async def fn(self, x: int):
            return await mock(self, x)

    service = Service()

    assert await service.fn(1) == 1
    assert await service.fn(1) == 1
    assert Service.fn.cache_info() == (1, 1, None, None)

    Service.fn.cache_clear(service)
    assert Service.fn.cache_info() == (0, 0, None, None)
    assert service.cache == {}

    assert await service.fn(1) == 2
    assert Service.fn.cache_info() == (0, 1, None, None)


async def test_cachedmethod_without_info_does_not_expose_cache_info():
    class Service:
        def __init__(self):
            self.cache: dict[Any, Any] = {}

        @cachedmethod(lambda self: self.cache)
        async def fn(self):
            return "ok"

    assert Service.fn.cache_info() == (None, None, None, None)


async def test_cachedmethod_info_is_shared_across_instances_but_cache_is_not():
    mock = AsyncMock(side_effect=lambda self, x: (id(self), x))

    class Service:
        def __init__(self):
            self.cache: dict[Any, Any] = {}

        @cachedmethod(lambda self: self.cache, info=True)
        async def fn(self, x: int):
            return await mock(self, x)

    a = Service()
    b = Service()

    assert await a.fn(1) == (id(a), 1)
    assert await b.fn(1) == (id(b), 1)  # different instance cache -> miss
    assert Service.fn.cache_info() == (0, 2, None, None)

    assert await a.fn(1) == (id(a), 1)  # hit on a's cache
    assert await b.fn(1) == (id(b), 1)  # hit on b's cache
    assert Service.fn.cache_info() == (2, 2, None, None)
    assert mock.call_count == 2
