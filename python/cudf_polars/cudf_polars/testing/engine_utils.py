# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Helpers for :class:`polars.GPUEngine` tests."""

from __future__ import annotations

import importlib.util
import weakref
from dataclasses import dataclass, fields
from typing import TYPE_CHECKING, Any, Literal, TypeVar

if TYPE_CHECKING:
    from contextlib import AbstractContextManager

    import polars as pl

    from cudf_polars.engine.core import StreamingEngine
    from cudf_polars.engine.options import StreamingOptions


STREAMING_ENGINE_FIXTURE_PARAMS: list[str] = []
if importlib.util.find_spec("rapidsmpf") is not None:
    STREAMING_ENGINE_FIXTURE_PARAMS.extend(["spmd", "spmd-small"])
    # ``DaskEngine`` and ``RayEngine`` both reject construction inside an
    # ``rrun`` cluster.
    from rapidsmpf.bootstrap import is_running_with_rrun as _is_running_with_rrun

    if not _is_running_with_rrun():  # pragma: no cover
        if importlib.util.find_spec("distributed") is not None:
            STREAMING_ENGINE_FIXTURE_PARAMS.append("dask")
        if importlib.util.find_spec("ray") is not None:
            STREAMING_ENGINE_FIXTURE_PARAMS.append("ray")
ALL_ENGINE_FIXTURE_PARAMS = ["in-memory", *STREAMING_ENGINE_FIXTURE_PARAMS]


@dataclass
class EngineFixtureParam:
    """
    Decoded engine parametrization identifier.

    Attributes
    ----------
    full_name
        Full parametrization id e.g. "in-memory", "spmd", or "spmd-small".
    engine_name
        Backend name (e.g. ``"in-memory"`` or ``"spmd"``).
    blocksize_mode
        Block size mode, either ``"medium"`` or ``"small"``.
    """

    full_name: str
    engine_name: str
    blocksize_mode: Literal["medium", "small"]

    def __init__(self, full_name: str):
        self.full_name = full_name
        if full_name.endswith("-small"):
            self.engine_name = full_name.removesuffix("-small")
            self.blocksize_mode = "small"
        else:
            # Covers ``"in-memory"`` and bare backend names like ``"spmd"``.
            self.engine_name = full_name
            self.blocksize_mode = "medium"


def is_streaming_engine(obj: Any) -> bool:
    """Return ``True`` if ``obj`` is a :class:`StreamingEngine`."""
    try:
        from cudf_polars.engine.core import StreamingEngine
    except ImportError:  # pragma: no cover; only triggered without rapidsmpf
        return False
    return isinstance(obj, StreamingEngine)


def warns_on_spmd(  # pragma: no cover; rapidsmpf-only path
    engine: Any,
    *args: Any,
    when: bool = True,
    **kwargs: Any,
) -> AbstractContextManager[Any]:
    """
    ``pytest.warns(*args, **kwargs)`` on SPMD; ``nullcontext`` otherwise.

    ``pytest.warns`` only captures warnings emitted in the test process. On
    multi-process backends (``DaskEngine``, ``RayEngine``) the fallback
    warning fires on workers/actors and only appears in worker logs/stdout,
    so the assertion is replaced with a passthrough on those backends.

    The optional ``when`` kwarg lets callers compose an additional gate (e.g.
    a parametrize value) without an outer ``if``.
    """
    import contextlib

    import pytest

    from cudf_polars.engine.spmd import SPMDEngine

    if when and isinstance(engine, SPMDEngine):
        return pytest.warns(*args, **kwargs)
    return contextlib.nullcontext()


SMALL_MAX_ROWS_PER_PARTITION = 4
SMALL_TARGET_PARTITION_SIZE = 500


def create_streaming_options(
    blocksize_mode: Literal["medium", "small"],
) -> StreamingOptions:
    """
    Create :class:`StreamingOptions` for a block size mode.

    Parameters
    ----------
    blocksize_mode
        Block size configuration. ``"medium"`` uses moderate partition sizes,
        while ``"small"`` uses very small partitions and sets
        ``fallback_mode=SILENT`` to avoid excessive warnings from CPU fallback.

    Returns
    -------
    The streaming options for the given block size.
    """
    from cudf_polars.engine.options import StreamingOptions
    from cudf_polars.utils.config import StreamingFallbackMode

    # ``allow_gpu_sharing=True`` is always set so the cached multi-rank
    # engines (Dask workers, Ray actors with ``num_ranks > 1``) don't trip
    # the UUID-collision guard on every ``_reset(...)``.
    match blocksize_mode:
        case "medium":
            return StreamingOptions(
                max_rows_per_partition=50,
                dynamic_planning={},
                target_partition_size=1_000_000,
                raise_on_fail=True,
                allow_gpu_sharing=True,
            )
        case "small":
            return StreamingOptions(
                max_rows_per_partition=SMALL_MAX_ROWS_PER_PARTITION,
                dynamic_planning={},
                target_partition_size=SMALL_TARGET_PARTITION_SIZE,
                raise_on_fail=True,
                fallback_mode=StreamingFallbackMode.SILENT,
                allow_gpu_sharing=True,
            )
        case _:  # pragma: no cover
            raise ValueError(f"Unknown blocksize_mode: {blocksize_mode!r}")


def merge_streaming_options(
    base: StreamingOptions, overrides: StreamingOptions
) -> StreamingOptions:
    """
    Merge override options into the base streaming options.

    Parameters
    ----------
    base
        The base streaming options.
    overrides
        Any additional streaming options.

    Returns
    -------
    The merged streaming options with overrides overriding any base options.
    """
    from cudf_polars.engine.options import StreamingOptions

    return StreamingOptions(**{**base.to_dict(), **overrides.to_dict()})


EngineT = TypeVar("EngineT", bound="StreamingEngine")

# The generation and the cluster and context options of each engine's last
# reset by :func:`configure_streaming_engine`.
_RESET_OPTIONS: weakref.WeakKeyDictionary[
    StreamingEngine, tuple[object, dict[str, Any]]
] = weakref.WeakKeyDictionary()


def configure_streaming_engine[EngineT: "StreamingEngine"](
    engine: EngineT, options: StreamingOptions
) -> EngineT:
    """
    Return an engine that runs queries on ``engine``'s ranks with ``options``.

    ``engine`` is reset when a cluster or context option (see
    :data:`~cudf_polars.engine.core.OPTION_LIFETIMES`) differs from its last
    reset by this function, or when ``options`` enables statistics, so that
    each caller starts with empty statistics. The other options are applied with
    :meth:`~cudf_polars.engine.core.StreamingEngine.with_options`, so engines
    returned by earlier calls stay usable until the next reset.

    Parameters
    ----------
    engine
        Streaming engine whose ranks to use. The caller owns its lifecycle.
    options
        Configuration options for the returned engine.

    Returns
    -------
    A view of ``engine`` configured with ``options``.
    """
    from cudf_polars.engine.core import OPTION_LIFETIMES

    categories = {f.name: f.metadata.get("category") for f in fields(options)}
    lifetime_options = {
        name: value
        for name, value in options.to_dict().items()
        if name in OPTION_LIFETIMES or categories[name] == "rapidsmpf"
    }
    executor_options = options.to_executor_options()
    engine_options = options.to_engine_options()
    if (
        _RESET_OPTIONS.get(engine) != (engine._generation, lifetime_options)
        or options.statistics is True
        or options.kvikio_statistics is True
    ):
        engine._reset(
            rapidsmpf_options=options.to_rapidsmpf_options(),
            executor_options={
                k: v for k, v in executor_options.items() if k in OPTION_LIFETIMES
            },
            engine_options={
                k: v for k, v in engine_options.items() if k in OPTION_LIFETIMES
            },
        )
        _RESET_OPTIONS[engine] = (engine._generation, lifetime_options)
    return engine.with_options(
        executor_options={
            k: v for k, v in executor_options.items() if k not in OPTION_LIFETIMES
        },
        engine_options={
            k: v for k, v in engine_options.items() if k not in OPTION_LIFETIMES
        },
    )


def get_blocksize_mode(obj: pl.GPUEngine) -> Literal["medium", "small"]:
    """
    Infer the block size mode for a GPU engine.

    Parameters
    ----------
    obj
        Engine instance to inspect.

    Returns
    -------
      - "small": Engine is configured with a reduced ``max_rows_per_partition``.
      - "medium": Standard configuration, or non-streaming engine.
    """
    if not is_streaming_engine(obj):
        return "medium"

    # ``max_rows_per_partition`` is the defining signal for "small", it is
    # what triggers multi-partition behavior. Other fields in the small
    # baseline (``fallback_mode``, ``target_partition_size`` etc.) are
    # deliberately ignored so callers that override them on top of the
    # small baseline are still classified as ``"small"``.
    executor_options = obj.config["executor_options"]
    small_max_rows = create_streaming_options("small").max_rows_per_partition
    if executor_options.get("max_rows_per_partition") == small_max_rows:
        return "small"
    return "medium"
