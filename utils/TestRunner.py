import pandas as pd

import numpy as np
from fsp_algorithms.IFMI import IndependentForwardMutualInformation, IndependentForwardMutualInformation_v2
from fsp_algorithms.RandomSelector import RandomColumnSampling
from fsp_algorithms.CustomMapping import CustomColumnMapping
from utils.view_test_evaluations import evaluate_multiview_segmentation
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm.auto import tqdm

type FSPalgorithm = IndependentForwardMutualInformation | IndependentForwardMutualInformation_v2 | RandomColumnSampling | CustomColumnMapping

class TestRunner():
    experiments: dict[str, FSPalgorithm]
    k_views_baselines: int
    df_random_baseline: pd.DataFrame

    def __init__(
        self,
        df_random_baseline: pd.DataFrame,
        experiments: dict[str, FSPalgorithm] = {},
        k_views_baseline: int = 5,
    ):
        self.df_random_baseline = df_random_baseline
        self.experiments = experiments
        self.k = k_views_baseline
        self.results = {}
    
    def run_experiments(self):
        def _run(name, algorithm):
            print(f"Running {name}...")
            views = algorithm.fit_transform()
            views_index = algorithm.view_indices
            return name, evaluate_multiview_segmentation(views, views_index, algorithm.df, 'label')

        with ThreadPoolExecutor() as executor:
            futures = [executor.submit(_run, name, alg) for name, alg in self.experiments.items()]
            raw_results = {}
            for future in tqdm(as_completed(futures), total=len(futures), desc="Running experiments"):
                name, res = future.result()
                raw_results[name] = res

        self.results.update({name: raw_results[name] for name in self.experiments if name in raw_results})
        return self.results
    
    def run_random_baseline(self, number_of_features: int):
        if (self.results == {}): return
        features_per_view = int(np.floor( number_of_features / self.k ))
        
        random_runs = []
        
        for seed in [10, 20, 30, 40, 50]:
            rand_views = RandomColumnSampling(self.df_random_baseline, 'label', k=self.k, n_features_per_view=features_per_view, random_state=seed)
            rand_idx = rand_views.view_indices
            random_runs.append(evaluate_multiview_segmentation(rand_views.fit_transform(), rand_idx, self.df_random_baseline, 'label'))
            
        random_avg = {metric: float(np.mean([run[metric] for run in random_runs])) for metric in random_runs[0].keys()}
        
        self.results[f"Random Sampling (f: {features_per_view * self.k} k: {self.k}) (5 avg)"] = random_avg
        
        return self.results
        
    def determine_baselines_based_on_selected_features(self, treshold: float = 0.15):
        if self.results == {}: return
        
        features_per_experiment = []
        for name, algorithm in self.experiments.items():
            features_per_experiment.append(algorithm.selected_features)
        
        
        features_per_experiment.sort()
        features_per_experiment = np.array(features_per_experiment)
        pct_increment_features = (np.diff(features_per_experiment) / features_per_experiment[:-1])
        
        run_baseline_mask = pct_increment_features >= treshold
        
        
        # We always run the first test so the first element of this is True
        run_baseline_mask = np.insert(run_baseline_mask, 0, True)
        
        random_baselines_to_run = features_per_experiment[run_baseline_mask]
        
        self.random_baselines_to_run = random_baselines_to_run
        
        return random_baselines_to_run
    
    def run_baselines(self):
        self.determine_baselines_based_on_selected_features()
        
        for baseline in self.random_baselines_to_run:
            self.run_random_baseline(baseline)
            
        return self.results
    
    def run_experiments_and_baseline(self):
        if self.experiments == {}: return
        self.run_experiments()
        self.run_baselines()
        
        