# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""The tuners: which config a kernel launches with (``bayesian_autotune``) and which launch path a host function
takes (``path_autotune``), both measured per key and cached on disk.

- ``bayesian``: the kernel tuner, a Triton ``Autotuner``; ``search`` its config search, ``failures`` its failure
  handling;
- ``path``: the path tuner;
- ``timing``: timing and the cold operand sets both tuners time over;
- ``cache``: where results live and the cross-rank tuning lock;
- ``config``: ``FINEGRAINED_AUTOTUNE_CONFIG``.
"""

from .bayesian import bayesian_autotune
from .path import path_autotune

__all__ = ["bayesian_autotune", "path_autotune"]
