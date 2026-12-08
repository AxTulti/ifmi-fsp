import numpy as np
import pandas as pd

from fsp_algorithms.CustomMapping import CustomColumnMapping
from fsp_algorithms.IFMI import (
    IndependentForwardMutualInformation,
    IndependentForwardMutualInformation_v2,
)
from fsp_algorithms.RandomSelector import RandomColumnSampling
from utils.information_functions import (
    pearson_correlation,
    spearman_correlation,
    subsampled_mutual_information,
)

VALID_VERSIONS = ("v1", "v2", "v3", "all")

MI_FUNCTIONS = {
    "Pearson": pearson_correlation,
    "Spearman": spearman_correlation,
    "Mutual Information": subsampled_mutual_information,
}


def build_experiments(
    df: pd.DataFrame,
    versions: list[str],
    target: str = "label",
    natural_views_mapping: dict[str, list[str]] | None = None,
    include_baselines: bool = True,
    alpha: float = 1.0,
    k: int = 5,
) -> dict:
    """Build a dictionary of view-segmentation experiments for the requested IFMI versions.

    Args:
        df: Input dataset containing features and the target column.
        versions: Non-empty list containing one or more of ('v1', 'v2', 'v3', 'all').
        target: Name of the target column.
        natural_views_mapping: Optional mapping for the 'Natural Views' baseline.
            If None, columns are grouped by 'v_i' / 'vi' prefixes for i in 1..6.
        include_baselines: Whether to include 'Natural Views' and 'All In One View'.
        alpha: IFMI alpha parameter.
        k: IFMI k parameter.

    Returns:
        Dictionary mapping experiment names to configured view-segmentation instances.
    """
    if isinstance(versions, str) or not versions:
        raise ValueError(
            f"versions must be a non-empty list containing at least one of {VALID_VERSIONS}."
        )

    invalid = [v for v in versions if v not in VALID_VERSIONS]
    if invalid:
        raise ValueError(
            f"Invalid version(s): {invalid}. Valid options are {VALID_VERSIONS}."
        )

    experiments = {}

    if include_baselines:
        if natural_views_mapping is None:
            print("Error, No natural views provided.")
            return
            
        experiments["Natural Views"] = CustomColumnMapping(
            df, target, custom_mapping=natural_views_mapping
        )
        experiments["All In One View"] = RandomColumnSampling(
            df, target, 1, len(df.columns)
        )

    version_configs = {
        "v1": (IndependentForwardMutualInformation, "", {"m": 0.0}),
        "v2": (IndependentForwardMutualInformation_v2, " v2", {"m": 0.0, "gamma": 0.5}),
        "v3": (IndependentForwardMutualInformation_v2, " v3", {"m": 0.0, "gamma": 1}),
        "all": (IndependentForwardMutualInformation, " All", {"m": -np.inf}),
    }

    for version in versions:
        cls, suffix, extra_kwargs = version_configs[version]
        for mi_name, mi_fn in MI_FUNCTIONS.items():
            experiments[f"IFMI ({mi_name}){suffix}"] = cls(
                df,
                alpha=alpha,
                k=k,
                mutual_information_function=mi_fn,
                target=target,
                **extra_kwargs,
            )

    return experiments
