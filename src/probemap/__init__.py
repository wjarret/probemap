"""probemap -- modular machine learning for RNA chemical-probing data.

Public API for the Task A featurization milestone::

    import probemap

    profiles = probemap.read_shapemapper_profile("example1_rnasep_profile.txt",
                                                 rna_id="rnasep")
    rings = probemap.read_ringmapper_corrs("example1-rnasep.corrs",
                                           rna_id="rnasep")
    labels = probemap.paired_labels_from_ct(profiles, "RNaseP.ct")

    result = probemap.featurize(profiles, task="paired", rings=rings,
                                labels=labels)
    print(result.report)        # what was filled in, and what it may distort
    result.frame().to_csv("features.csv", index=False)
"""

from __future__ import annotations

from .errors import (
    MissingInputError,
    ParseError,
    ProbemapError,
    UnknownModuleError,
)
from .featurize import (
    DEFAULT_FILL_VALUE,
    FeatureTable,
    MissingValueReport,
    featurize,
)
from .features import (
    DEFAULT_MODULES,
    FeatureContext,
    FeatureModule,
    available_modules,
    default_modules,
    get_module,
    register_module,
)
from .io import (
    STANDARD_COLUMNS,
    read_ct,
    read_dot_bracket,
    read_generic_table,
    read_ringmapper_corrs,
    read_shape_dot_pair,
    read_shape_file,
    read_shapemapper_profile,
)
from .labels import (
    label_summary,
    paired_labels_from_ct,
    paired_labels_from_table,
)
from .baseline import (
    DEFAULT_THRESHOLD,
    ReactivityThresholdBaseline,
    check_direction,
)
from .ensemble import (
    WeightFit,
    WeightedAverageEnsemble,
    ensemble,
)
from .evaluate import (
    EvaluationReport,
    FoldResult,
    MetricSet,
    compare,
    evaluate,
    groups_overlap_table,
    measured_mask,
)
from .qc import BatchEffectReport, check_batch_effects
from .train import (
    ModelBackend,
    Predictor,
    TrainedModel,
    columns_for_modules,
    train,
)

__version__ = "0.0.1"

__all__ = [
    "__version__",
    # errors
    "ProbemapError",
    "ParseError",
    "MissingInputError",
    "UnknownModuleError",
    # io
    "STANDARD_COLUMNS",
    "read_shapemapper_profile",
    "read_ringmapper_corrs",
    "read_shape_file",
    "read_dot_bracket",
    "read_shape_dot_pair",
    "read_ct",
    "read_generic_table",
    # labels
    "paired_labels_from_ct",
    "paired_labels_from_table",
    "label_summary",
    # features
    "FeatureContext",
    "FeatureModule",
    "DEFAULT_MODULES",
    "available_modules",
    "default_modules",
    "get_module",
    "register_module",
    # featurize
    "featurize",
    "FeatureTable",
    "MissingValueReport",
    "DEFAULT_FILL_VALUE",
    # qc (optional diagnostic, SPEC 5.2 -- not wired into any pipeline)
    "check_batch_effects",
    "BatchEffectReport",
    # train / evaluate / baseline (SPEC 6)
    "train",
    "TrainedModel",
    "ModelBackend",
    "Predictor",
    "columns_for_modules",
    "ensemble",
    "WeightedAverageEnsemble",
    "WeightFit",
    "evaluate",
    "EvaluationReport",
    "FoldResult",
    "MetricSet",
    "measured_mask",
    "compare",
    "groups_overlap_table",
    "ReactivityThresholdBaseline",
    "check_direction",
    "DEFAULT_THRESHOLD",
]
