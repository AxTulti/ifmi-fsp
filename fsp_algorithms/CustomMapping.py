import pandas as pd
import numpy as np

class CustomColumnMapping:
    def __init__(
        self,
        df: pd.DataFrame = None,
        target: str = None,
        custom_mapping: dict | list = None
    ):
        self.df = df.reset_index(drop=True)
        self.target = target
        self.custom_mapping = custom_mapping
        self.k = len(self.custom_mapping)
        self.k_views = None
        self.selected_features = 0

        self.select_features()

    def select_features(self) -> list[pd.DataFrame]:
        if isinstance(self.custom_mapping, dict):
            view_cols_list = list(self.custom_mapping.values())
        elif isinstance(self.custom_mapping, list):
            view_cols_list = self.custom_mapping

        self.k = len(view_cols_list)
        views = []
        for cols in view_cols_list:
            view_cols = [self.df.columns[c] if isinstance(c, int) and c not in self.df.columns else c for c in cols]
            view_df = pd.DataFrame(self.df[view_cols].values, columns=view_cols)
            views.append(view_df)

        self.k_views = views
        self.selected_features = sum(len(v.columns) for v in self.k_views)
        return self.k_views

    def fit_transform(self) -> list[pd.DataFrame]:
        return self.select_features()

    @property
    def mapping(self) -> dict[str, list[str]]:
        if isinstance(self.custom_mapping, dict):
            return {str(k): list(view.columns) for k, view in zip(self.custom_mapping.keys(), self.k_views)}
        return {f"View {i}": list(view.columns) for i, view in enumerate(self.k_views)}

    def get_feature_indices(self, use_df_columns: bool = False) -> list[list[int]]:
        if self.k_views is None:
            if self.df is not None and self.custom_mapping is not None:
                self.select_features()
            else:
                return []

        if use_df_columns:
            cols = list(self.df.columns)
            col_to_idx = {col: i for i, col in enumerate(cols)}
            result = []
            for view in self.k_views:
                view_cols = set(view.columns)
                result.append([col_to_idx[col] for col in cols if col in view_cols])
            return result
        else:
            feature_cols = [c for c in self.df.columns if c != self.target]
            feat_to_idx = {col: i for i, col in enumerate(feature_cols)}
            result = []
            for view in self.k_views:
                view_cols = set(view.columns)
                result.append([feat_to_idx[col] for col in feature_cols if col in view_cols])
            return result

    get_view_indices = get_feature_indices

    @property
    def view_indices(self) -> list[list[int]]:
        return self.get_feature_indices(use_df_columns=False)

    def __str__(self) -> str:
        if self.k_views is None:
            return "custom_column_mapping (not fitted)"

        orig_features = [col for col in self.df.columns if col != self.target] if self.df is not None else []
        total_orig = len(orig_features)

        assigned_features = set()
        view_lines = []
        for i, view in enumerate(self.k_views):
            cols = list(view.columns)
            assigned_features.update(cols)
            cols_str = "\n".join(f"    - {col}" for col in cols) if cols else "    (empty)"
            view_lines.append(f"  [View {i}] ({len(cols)} features):\n{cols_str}")

        header = "=" * 60
        sub_header = "-" * 60

        orig_preview = ", ".join(orig_features[:8]) + ("..." if total_orig > 8 else "")

        result = [
            header,
            "Custom Column Mapping - View Mapping",
            header,
            f"Target: {self.target} | Parameters: k={self.k}",
            f"Original Features ({total_orig} total): [{orig_preview}]",
            f"Assigned Features: {len(assigned_features)}",
            sub_header,
            "Mapping by View:",
            "\n".join(view_lines),
            header,
        ]
        return "\n".join(result)
