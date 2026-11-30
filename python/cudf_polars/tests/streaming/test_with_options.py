# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for StreamingEngine.with_options."""

from __future__ import annotations

import dataclasses
import uuid

import pytest

import polars as pl

from cudf_polars.engine.core import check_query_options
from cudf_polars.engine.hardware_binding import HardwareBindingPolicy
from cudf_polars.engine.spmd import SPMDEngine
from cudf_polars.quent import QuentConfig, QuentQueryConfig
from cudf_polars.testing.asserts import assert_gpu_result_equal

pytestmark = pytest.mark.spmd


def test_with_options_leaves_engine_unchanged(streaming_engine) -> None:
    before = streaming_engine.config["executor_options"]["max_rows_per_partition"]

    view = streaming_engine.with_options(
        executor_options={"max_rows_per_partition": 3},
        engine_options={"raise_on_fail": False},
    )

    assert type(view).__name__ == type(streaming_engine).__name__
    assert isinstance(view, type(streaming_engine._owner))
    assert view.config["executor_options"]["max_rows_per_partition"] == 3
    assert view.config["raise_on_fail"] is False
    assert view.nranks == streaming_engine.nranks
    assert (
        streaming_engine.config["executor_options"]["max_rows_per_partition"] == before
    )
    assert streaming_engine.config["raise_on_fail"] is True
    assert_gpu_result_equal(
        pl.LazyFrame({"a": [1, 2, 3, 4, 5]}), engine=view, check_row_order=False
    )


@pytest.mark.parametrize(
    "executor_options,engine_options,match",
    [
        ({"num_py_executors": 4}, {}, "num_py_executors"),
        ({"kvikio_statistics": True}, {}, "kvikio_statistics"),
        ({}, {"hardware_binding": HardwareBindingPolicy()}, "hardware_binding"),
        ({}, {"allow_gpu_sharing": True}, "allow_gpu_sharing"),
    ],
)
def test_with_options_rejects_lifetime_options(
    streaming_engine, executor_options, engine_options, match
) -> None:
    with pytest.raises(ValueError, match=match):
        streaming_engine.with_options(
            executor_options=executor_options, engine_options=engine_options
        )


def test_with_options_rejects_reserved_keys(streaming_engine) -> None:
    with pytest.raises(TypeError, match="reserved"):
        streaming_engine.with_options(executor_options={"cluster": "spmd"})


def test_view_shutdown_keeps_ranks(streaming_engine) -> None:
    view = streaming_engine.with_options()
    with view:
        pass
    view.shutdown()
    assert_gpu_result_equal(
        pl.LazyFrame({"a": [1, 2, 3]}), engine=view, check_row_order=False
    )
    with pytest.raises(TypeError, match="Reset the engine"):
        view._reset()


def test_view_of_shut_down_engine_raises(spmd_engine) -> None:
    engine = SPMDEngine(comm=spmd_engine.comm)
    view = engine.with_options(executor_options={"max_rows_per_partition": 2})
    engine.shutdown()
    with pytest.raises(pl.exceptions.ComputeError, match="shut down"):
        pl.LazyFrame({"a": [1]}).collect(engine=view)
    with pytest.raises(pl.exceptions.ComputeError, match="shut down"):
        pl.LazyFrame({"a": [1]}).collect(engine=engine)
    with pytest.raises(RuntimeError, match="shut down"):
        view.with_options()


def test_check_query_options_quent_query_metadata(tmp_path) -> None:
    quent_context = QuentConfig(output_root=str(tmp_path))
    renamed = dataclasses.replace(
        quent_context, query=QuentQueryConfig(query_name="Q1")
    )

    check_query_options({}, {}, current_quent_context=None)
    check_query_options({"quent_context": None}, {}, current_quent_context=None)
    check_query_options(
        {"quent_context": renamed}, {}, current_quent_context=quent_context
    )
    with pytest.raises(ValueError, match="quent_context"):
        check_query_options(
            {"quent_context": quent_context}, {}, current_quent_context=None
        )
    with pytest.raises(ValueError, match="quent_context"):
        check_query_options(
            {
                "quent_context": dataclasses.replace(
                    quent_context, engine_id=uuid.uuid4()
                )
            },
            {},
            current_quent_context=quent_context,
        )
