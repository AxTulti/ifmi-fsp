import pandas as pd
import numpy as np

class RandomColumnSampling:
    """Baseline: Partitions features randomly across k views without redundancy minimization."""
    def __init__(
        self,
        df: pd.DataFrame = None,
        target: str = None,
        k: int = 6,
        n_features_per_view: int = 5,
        random_state: int = 42,
    ):
        self.df = df.reset_index(drop=True)
        self.target = target
        self.k = k
        self.n_features_per_view = n_features_per_view
        self.random_state = random_state
        self.k_views = None
        self.selected_features = None

        if self.df is not None and self.target is not None:
            self.select_features()

    def select_features(self) -> list[pd.DataFrame]:
        rng = np.random.RandomState(self.random_state)
        available_cols = [c for c in self.df.columns if c != self.target]
        total_needed = min(len(available_cols), self.k * self.n_features_per_view)
        self.selected_features = total_needed
        
        selected = rng.choice(available_cols, size=total_needed, replace=False)
        
        views = []
        chunk_size = total_needed // self.k
        for i in range(self.k):
            view_cols = list(selected[i * chunk_size : (i + 1) * chunk_size])
            view_df = pd.DataFrame(self.df[view_cols].values, columns=view_cols)
            views.append(view_df)
        self.k_views = views
        return self.k_views

    def fit_transform(self) -> list[pd.DataFrame]:
        return self.select_features()

    @property
    def mapping(self) -> dict[str, list[str]]:
        if self.k_views is None:
            return {}
        return {f"View {i}": list(view.columns) for i, view in enumerate(self.k_views)}

    def get_feature_indices(self, use_df_columns: bool = False) -> list[list[int]]:
        """
        Returns a list of lists of integers referring to each feature corresponding
        to each view, ordered by the feature's order in the dataset.
        
        Parameters:
        -----------
        use_df_columns : bool, default=False
            If False, integers represent 0-based indices among features (excluding target).
            If True, integers represent column indices in self.df.columns.
        """
        if self.k_views is None:
            if self.df is not None and self.target is not None:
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
            return "random_column_sampling (not fitted)"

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
            "Random Column Sampling - View Mapping",
            header,
            f"Target: {self.target} | Parameters: k={self.k}, n_features_per_view={self.n_features_per_view}",
            f"Original Features ({total_orig} total): [{orig_preview}]",
            f"Assigned Features: {len(assigned_features)}",
            sub_header,
            "Mapping by View:",
            "\n".join(view_lines),
            header,
        ]
        return "\n".join(result)