import asyncio
import gc

import pytest

from git_theta.async_utils import run_map


def test_run_map_keeps_input_order():
    async def check():
        second_completed = asyncio.Event()

        async def run_item(key, value):
            if key == "first":
                await second_completed.wait()
            else:
                second_completed.set()
            return key, 2 * value

        assert await run_map({}, run_item) == {}
        result = await run_map({"first": 1, "second": 2}, run_item)
        assert list(result.items()) == [("first", 2), ("second", 4)]

    asyncio.run(check())


@pytest.mark.parametrize("max_concurrency", [-1, 2])
def test_run_map_waits_for_sibling_cancellation_on_error(max_concurrency):
    async def check():
        waiting = asyncio.Event()
        cleaned_up = asyncio.Event()

        async def run_item(key, _):
            if key == "failed":
                await waiting.wait()
                raise ValueError("checkpoint is invalid")

            try:
                waiting.set()
                await asyncio.Future()
            finally:
                await asyncio.sleep(0)
                cleaned_up.set()

        with pytest.raises(ValueError, match="checkpoint is invalid"):
            await run_map({"failed": None, "pending": None}, run_item, max_concurrency)

        assert cleaned_up.is_set()

    asyncio.run(check())


@pytest.mark.parametrize("failure_at", ["mapping", "callback"])
def test_run_map_cancels_scheduled_work_on_setup_error(failure_at):
    async def check():
        pending = asyncio.get_running_loop().create_future()

        class WorkItems(dict):
            def items(self):
                yield "pending", None
                if failure_at == "mapping":
                    raise ValueError("could not prepare work")
                yield "failed", None

        def run_item(key, _):
            if key == "failed":
                raise ValueError("could not prepare work")
            return pending

        with pytest.raises(ValueError, match="could not prepare work"):
            await run_map(WorkItems(), run_item)

        assert pending.cancelled()

    asyncio.run(check())


def test_run_map_waits_for_all_worker_cleanup_on_caller_cancellation():
    loop_errors = []

    async def check():
        started = asyncio.Queue()
        cleaned_up = set()
        asyncio.get_running_loop().set_exception_handler(
            lambda _, context: loop_errors.append(context["message"])
        )

        async def run_item(key, _):
            try:
                started.put_nowait(key)
                await asyncio.Future()
            finally:
                if key == "slow":
                    await asyncio.sleep(0)
                    await asyncio.sleep(0)
                cleaned_up.add(key)

        task = asyncio.create_task(run_map({"fast": None, "slow": None}, run_item))
        await started.get()
        await started.get()
        task.cancel()

        with pytest.raises(asyncio.CancelledError):
            await task

        assert cleaned_up == {"fast", "slow"}

    asyncio.run(check())
    gc.collect()
    assert not loop_errors
