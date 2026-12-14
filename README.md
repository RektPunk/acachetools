<div style="text-align: center;">
  <img src="https://capsule-render.vercel.app/api?type=transparent&fontColor=0047AB&text=acachetools&height=120&fontSize=90">
</div>

**acachetools** provides asyncio-compatible versions of `cachetools.cached()` and `cachetools.cachedmethod()`, with support for [`cachetools`](https://github.com/tkem/cachetools) cache implementations such as `TTLCache` and `LRUCache`. Concurrent calls with the same cache key share a single in-flight computation, preventing cache stampedes.

## Installation

```bash
pip install acachetools
```

## Usage

Both decorators accept `key=...` for custom cache keys (defaults: `hashkey` / `methodkey` from `cachetools.keys`).

### `cached`

```python
import asyncio

from acachetools import cached
from cachetools import TTLCache


@cached(
    TTLCache(maxsize=128, ttl=60), info=True
)  # default: info=False; cache_info() unavailable when False
async def fetch_user(user_id: int) -> dict[str, int]:
    print(f"[cached] fetching user {user_id}")
    await asyncio.sleep(1)
    return {"id": user_id}


async def main() -> None:
    # cached: concurrent calls for the same key share one in-flight computation.
    first, second = await asyncio.gather(fetch_user(1), fetch_user(1))
    print(first, second)

    # cache hit
    await fetch_user(1)

    # CacheInfo(hits=1, misses=1, maxsize=128, currsize=1)
    print(fetch_user.cache_info())

    # clear cache and reset info counters
    fetch_user.cache_clear()
    print("after clear:", fetch_user.cache_info())


asyncio.run(main())
```

### `cachedmethod`

```python
import asyncio

from acachetools import cachedmethod
from cachetools import LRUCache


class UserService:
    def __init__(self) -> None:
        self.cache = LRUCache(maxsize=128)

    @cachedmethod(
        lambda self: self.cache, info=True
    )  # default: info=False; cache_info() unavailable when False
    async def fetch_user(self, user_id: int) -> dict[str, int]:
        print(f"[cachedmethod] fetching user {user_id}")
        await asyncio.sleep(1)
        return {"id": user_id}


async def main() -> None:
    # cachedmethod: same behavior, but cache is owned by the instance.
    service = UserService()
    first, second = await asyncio.gather(service.fetch_user(1), service.fetch_user(1))
    print(first, second)

    # cache hit
    await service.fetch_user(1)

    # CacheInfo(hits=1, misses=1, maxsize=None, currsize=None)
    print(UserService.fetch_user.cache_info())

    # clear cache and reset info counters
    UserService.fetch_user.cache_clear(service)
    print("after clear:", UserService.fetch_user.cache_info())


asyncio.run(main())
```

### Behavior

- **Cancellation:** Cancelling a caller does not cancel the shared computation.
- **Cache invalidation:** `cache_clear()` clears cached results without cancelling in-flight computations.
- **Cache info:** With `info=True`, `cache_info()` returns `cachetools.CacheInfo(hits, misses, maxsize, currsize)`. Hits count completed cache lookups; misses count new computations (joined in-flight calls are not counted separately). For `cachedmethod`, counters are tracked per decorator (shared across instances), so `maxsize`/`currsize` are `None`.
- **Context propagation:** Each computation runs with a copy of the initiating caller's context.
- **Cache storage failures:** Values that cannot be stored, such as those exceeding `maxsize`, are returned normally but not cached.

### Limitations

- **Event loop and thread safety:** Each decorated function and its cache must be used from a single event loop and thread. Cross-loop access to an in-flight computation raises `RuntimeError`.
- **`cachedmethod` scope:** All instances of a decorated method share its in-flight state, even when they use separate caches. Therefore, the decorated method must also be used from a single event loop and thread.
