import pandas as pd
from collections.abc import Callable
import numpy as np

class IndependentForwardMutualInformation():
    df: pd.DataFrame
    alpha: float
    k: int
    m: float
    mutual_information_function: Callable[[pd.Series, pd.Series], float]
    target: str

    def __init__(
        self,
        df: pd.DataFrame = None,
        alpha: float = 0.5,
        k: int = 2,
        m: float = 0.0,
        mutual_information_function: Callable[[pd.Series, pd.Series], float] = None,
        target: str = None,
    ):
        self.df = df.reset_index(drop=True)
        self.alpha = alpha
        self.k = k
        self.m = m
        self.mutual_information_function = mutual_information_function
        self.target = target
        self.k_views = None

    def Eval(self, X_i: pd.Series, S_n: pd.DataFrame):
        mutual_information: float = self.mutual_information_function(
            X_i,
            self.df[self.target]
        )
        
        redundant_information_in_view = [ 
                            self.mutual_information_function( self.df[column_in_view], X_i ) 
                            for column_in_view in S_n.columns
                            ]
        
        sum_of_redundant_information_in_view = np.sum(redundant_information_in_view)
        
        return mutual_information - self.alpha * sum_of_redundant_information_in_view
    
    
    def select_features(self):
        columns: list[str] = [column for column in self.df.columns if column != self.target]
        evaluation_vs_target: list[float] = [ 
                self.mutual_information_function(self.df[column], self.df[self.target]) for column in columns
                ]
        
        queue = [columns[i] for i in np.argsort(evaluation_vs_target)[::-1]]
        
        k_views = [ pd.DataFrame() for _ in range(self.k) ]
        
        # initialize k views
        selected_features = 0
        for i in range(min(self.k, len(queue))):
            element = queue[i]
            k_views[i][element] = self.df[element].values
            
            selected_features += 1
            
        # from the k-th element to end
        for column in queue[self.k:]:
            eval_per_view = []
            
            for view in k_views:
                eval_per_view.append(self.Eval(self.df[column], view))
            
            if max(eval_per_view) < self.m: continue
            
            max_evaluated_view = np.argmax(eval_per_view)
            
            # k_views[max_evaluated_view][column] = self.df[column].values ##### This raises performance Warning on large iterations
            # Add new column to best view
            k_views[max_evaluated_view] = pd.concat([k_views[max_evaluated_view], self.df[column]], axis=1)
            selected_features += 1
        
        self.k_views = k_views
        self.selected_features = selected_features
        
        return self.k_views
    
    def fit_transform(self):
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
            if self.df is not None and self.target is not None and self.mutual_information_function is not None:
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
            return "IndependentForwardMutualInformation (not fitted)"

        orig_features = [col for col in self.df.columns if col != self.target]
        total_orig = len(orig_features)
        
        assigned_features = set()
        view_lines = []
        for i, view in enumerate(self.k_views):
            cols = list(view.columns)
            assigned_features.update(cols)
            cols_str = "\n".join(f"    - {col}" for col in cols) if cols else "    (empty)"
            view_lines.append(f"  [View {i}] ({len(cols)} features):\n{cols_str}")

        discarded = [col for col in orig_features if col not in assigned_features]
        
        header = "=" * 60
        sub_header = "-" * 60
        
        orig_preview = ", ".join(orig_features[:8]) + ("..." if total_orig > 8 else "")
        
        result = [
            header,
            "Independent Forward Mutual Information (IFMI) - View Mapping",
            header,
            f"Target: {self.target} | Parameters: k={self.k}, alpha={self.alpha}, m={self.m}",
            f"Original Features ({total_orig} total): [{orig_preview}]",
            f"Assigned Features: {len(assigned_features)} | Discarded: {len(discarded)}",
            sub_header,
            "Mapping by View:",
            "\n".join(view_lines),
            sub_header,
        ]
        
        if discarded:
            disc_preview = ", ".join(discarded[:8]) + (f" ... ({len(discarded) - 8} more)" if len(discarded) > 8 else "")
            result.append(f"Discarded Features ({len(discarded)}): [{disc_preview}]")
            result.append(header)
        else:
            result.append(header)
            
        return "\n".join(result)
    
    
    


class IndependentForwardMutualInformation_v2(IndependentForwardMutualInformation):
    gamma: float
    
    def __init__(
        self,
        df: pd.DataFrame = None,
        alpha: float = 0.5,
        k: int = 2,
        m: float = 0.0,
        mutual_information_function: Callable[[pd.Series, pd.Series], float] = None,
        target: str = None,
        gamma: float = 0.5
    ):
        super().__init__(
            df=df, 
            alpha=alpha, 
            k=k, 
            m=m, 
            mutual_information_function=mutual_information_function, 
            target=target
        )
        self.gamma = gamma
        
    def Eval(self, X_i: pd.Series, S_n: pd.DataFrame):
        mutual_information: float = self.mutual_information_function(
            X_i,
            self.df[self.target]
        )
        
        redundant_information_in_view = [ 
                            self.mutual_information_function( self.df[column_in_view], X_i ) 
                            for column_in_view in S_n.columns
                            ]
        
        sum_of_redundant_information_in_view = np.sum(redundant_information_in_view)
        
        return mutual_information - ((self.alpha ) / (len(S_n.columns) * self.gamma ** (len(S_n.columns) - 1))) * sum_of_redundant_information_in_view
    
    
