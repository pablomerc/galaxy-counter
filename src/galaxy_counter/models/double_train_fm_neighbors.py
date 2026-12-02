"""Backward-compatible alias for :mod:`galaxy_counter.models.flow_matching`.

The model used to live in this module. Older commands such as
``--module double_train_fm_neighbors.py`` and imports such as
``from galaxy_counter.models.double_train_fm_neighbors import ConditionalFlowMatchingModule``
keep working through this file.
"""

from galaxy_counter.models.flow_matching import (  # noqa: F401
    ConditionalFlowMatchingModule,
    ResNetEncoder,
    is_h100_gpu,
    load_checkpoint,
)
