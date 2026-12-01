# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Configure optional Quent NVTX injection before loading GPU libraries."""

from __future__ import annotations

import importlib
import os

# NVTX clients initialize on their first annotation and cannot be attached
# later. Advertise the optional bridge before cudf-polars imports libcudf,
# RapidsMPF, KvikIO, or Python's nvtx package.
try:
    _quent_native = importlib.import_module("cudf_polars_quent.cudf_polars_quent")
except ImportError:
    pass
else:
    _library_path = _quent_native.__file__
    assert _library_path is not None
    os.environ.setdefault("NVTX_INJECTION64_PATH", _library_path)
