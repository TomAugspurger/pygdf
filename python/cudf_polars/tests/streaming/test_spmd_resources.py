# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for engines created from shared :class:`SPMDResources`."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

import polars as pl

from cudf_polars.engine.hardware_binding import HardwareBindingPolicy
from cudf_polars.engine.options import StreamingOptions
from cudf_polars.engine.spmd import SPMDEngine, SPMDResources

if TYPE_CHECKING:
    from rapidsmpf.communicator.communicator import Communicator

pytestmark = pytest.mark.spmd


@pytest.fixture
def comm(spmd_engine: SPMDEngine) -> Communicator:
    return spmd_engine.comm


def test_engines_share_resources(comm: Communicator) -> None:
    with SPMDResources(comm=comm) as resources:
        with resources.create_engine() as first:
            assert first.comm is comm
            assert first.py_executor is resources.py_executor
            first_context = first.context
            result = pl.LazyFrame({"a": [1, 2, 3]}).collect(engine=first)
            assert sorted(result["a"].to_list()) == [1, 2, 3]
        with resources.create_engine(
            executor_options={"max_rows_per_partition": 2}
        ) as second:
            assert second.comm is comm
            assert second.py_executor is resources.py_executor
            assert second.context is not first_context
            assert second.config["executor_options"]["max_rows_per_partition"] == 2
            result = pl.LazyFrame({"a": [1, 2, 3]}).collect(engine=second)
            assert sorted(result["a"].to_list()) == [1, 2, 3]


def test_engine_shutdown_keeps_resources(comm: Communicator) -> None:
    with SPMDResources(comm=comm) as resources:
        engine = resources.create_engine()
        engine.shutdown()
        with pytest.raises(RuntimeError, match="after shutdown"):
            _ = engine.comm
        with pytest.raises(pl.exceptions.ComputeError, match="shut down"):
            pl.LazyFrame({"a": [1]}).collect(engine=engine)
        assert resources.comm is comm
        assert not resources.py_executor._shutdown


def test_one_live_engine(comm: Communicator) -> None:
    with SPMDResources(comm=comm) as resources:
        with (
            resources.create_engine(),
            pytest.raises(RuntimeError, match="still live"),
        ):
            resources.create_engine()
        with resources.create_engine():
            pass


def test_resources_shutdown_shuts_down_live_engine(comm: Communicator) -> None:
    resources = SPMDResources(comm=comm)
    engine = resources.create_engine()
    py_executor = resources.py_executor
    resources.shutdown()
    resources.shutdown()  # idempotent
    with pytest.raises(RuntimeError, match="after shutdown"):
        _ = engine.context
    assert py_executor._shutdown
    with pytest.raises(RuntimeError, match="after shutdown"):
        resources.create_engine()
    # A borrowed communicator outlives the resources.
    with SPMDEngine(comm=comm) as other:
        result = pl.LazyFrame({"a": [1]}).collect(engine=other)
        assert result["a"].to_list() == [1]


def test_resource_options(comm: Communicator) -> None:
    binding = HardwareBindingPolicy(enabled=False)
    with SPMDResources(
        comm=comm,
        executor_options={"num_py_executors": 2},
        engine_options={"hardware_binding": binding},
    ) as resources:
        assert resources.py_executor._max_workers == 2
        with resources.create_engine(
            executor_options={"num_py_executors": 2},
            engine_options={"hardware_binding": binding},
        ) as engine:
            assert engine.config["executor_options"]["num_py_executors"] == 2
        with pytest.raises(ValueError, match="num_py_executors"):
            resources.create_engine(executor_options={"num_py_executors": 3})
        with pytest.raises(ValueError, match="hardware_binding"):
            resources.create_engine(
                engine_options={"hardware_binding": HardwareBindingPolicy()}
            )
        # A rejected engine does not hold the resources.
        with resources.create_engine():
            pass


def test_resources_reject_engine_options(comm: Communicator) -> None:
    with pytest.raises(ValueError, match="max_rows_per_partition"):
        SPMDResources(comm=comm, executor_options={"max_rows_per_partition": 2})


def test_create_engine_rejects_reserved_keys(comm: Communicator) -> None:
    with SPMDResources(comm=comm) as resources:
        with pytest.raises(TypeError, match="reserved"):
            resources.create_engine(executor_options={"cluster": "spmd"})
        with resources.create_engine():
            pass


def test_from_options_ignores_engine_options(comm: Communicator) -> None:
    options = StreamingOptions(num_py_executors=2, max_rows_per_partition=2)
    with SPMDResources.from_options(options, comm=comm) as resources:
        assert resources.py_executor._max_workers == 2
        assert "max_rows_per_partition" not in resources.executor_options
