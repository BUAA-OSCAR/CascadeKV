# SPDX-License-Identifier: Apache-2.0
"""Detach CascadeKV while SGLang's scheduler can still service requests."""

import asyncio
import logging
from functools import cache

logger = logging.getLogger(__name__)


@cache
def register():
    """SGLang general plugin entry point. No CUDA imports in the parent."""
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    HookRegistry.register(
        "sglang.srt.entrypoints.engine.Engine.shutdown", _before_shutdown, HookType.BEFORE
    )


async def _detach(manager):
    while True:
        reply = await manager.update_cache_linker(attach=False)
        if reply.success:
            return
        # The last result can precede the last offload acknowledgement.
        if "scheduler is not idle" not in reply.message:
            raise RuntimeError(reply.message)
        await asyncio.sleep(0.05)


async def detach(engine, *, timeout=30):
    """Drain the external linker before shutdown on a running event loop."""
    await asyncio.wait_for(_detach(engine.tokenizer_manager), timeout)
    engine._ckv_shutdown_handled = True
    logger.info("CascadeKV external linker detached before engine shutdown")


def _before_shutdown(engine):
    # Engine also registers shutdown with atexit, before startup is complete.
    if (
        getattr(engine, "_ckv_shutdown_handled", False)
        or getattr(engine, "_attached", False)
        or getattr(engine, "tokenizer_manager", None) is None
        or not hasattr(engine, "loop")
    ):
        return
    try:
        args = engine.server_args.resolved_dict()
        config = args.get("unified_cache_external_linker_config") or {}
        if not (
            args.get("enable_unified_cache_external_linker")
            and args.get("unified_cache_external_linker_backend") == "dynamic"
            and config.get("linker_module_path") == "cascadekv.sglang"
            and config.get("linker") == "CascadeKVLinker"
        ):
            return
        # Even on timeout the original shutdown will terminate the workers.
        # Never send a second RPC to those dead workers at interpreter exit.
        engine._ckv_shutdown_handled = True
        if engine.loop.is_running() or engine.loop.is_closed():
            raise RuntimeError("await detach(engine) before stopping the event loop")
        engine.loop.run_until_complete(detach(engine))
    except Exception:
        # A crashed scheduler cannot answer the RPC. Always let SGLang reap it.
        logger.exception("CascadeKV detach failed, continuing SGLang shutdown")
