"""
Comprehensive experimental framework for Learning-Augmented MAX-CUT Streaming.

Implements 4 core experiments:
1. Sparsity-Adaptive Gain (SAHO vs Uniform)
2. Adversarial Robustness (ARSP under attack)
3. Temporal Community Benefit (TCAO vs SAHO)
4. Baseline Comparison (all methods)

All metrics are cut_fraction = cut_edges / total_edges.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Any
from pathlib import Path
import time
from scipy import stats

# Import our modules
import sys
sys.path.insert(0, str(Path(__file__).parent))

from sketch import StreamingSketchManager
from data_loader import load_dataset, DEFAULT_DATA_PATHS
from baselines import GreedyStreaming, RandomCut, UniformOracle, SemiStreamingDP
from saho_oracle import SAHOracle, HubModel, PeripheralModel
from saho_streamer import SAHOStreamer
from arsp_streaming import ARSPStreamer, budget_limited_adversary
from tcao_oracle import TCAOStreamer

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)


class ExperimentRunner:
    """Manages and runs all experiments."""
    
    def __init__(self, data_paths: Dict[str, str] = None, 
                 results_dir: str = "results"):
        self.data_paths = data_paths or DEFAULT_DATA_PATHS
        self.results_dir = Path(results_dir)
        self.figures_dir = self.results_dir / "figures"
        
        self.results_dir.mkdir(exist_ok=True)
        self.figures_dir.mkdir(exist_ok=True)
        
        self.results = {}
    
    def _get_training_data(self, dataset_name: str, 
                          train_fraction: float = 0.1):
        """
        Get training data for oracles.
        
        Returns:
            (X_edge, y_edge, X_hub, y_hub, X_peripheral, y_peripheral, n_vertices)
            - X_edge (n, 7): Standard edge features for Uniform/ARSP/TCAO
            - X_hub (n, 9): GNN-inspired features for SAHO hub model
            - X_peripheral (n, 5): Simple features for SAHO peripheral model
            - y_*: Greedy-based labels (1 if edge in greedy cut)
        """
        loader = load_dataset(dataset_name, self.data_paths, shuffle=False)
        all_edges = loader.get_all_edges()
        loader_stats = loader.get_statistics()
        n_vertices = loader_stats['n_vertices']
        
        n_train = max(100, int(len(all_edges) * train_fraction))
        train_edges = all_edges[:n_train]
        
        # Create sketch for features
        sketch = StreamingSketchManager(n_vertices)
        
        X_edge = []    # 7-dim edge features
        X_hub = []     # 9-dim hub features
        X_periph = []  # 5-dim peripheral features
        y_labels = []
        
        # Use greedy to get labels
        greedy = GreedyStreaming(n_vertices)
        
        # Temporary hub/peripheral models for feature extraction
        hub_model = HubModel(sketch)
        periph_model = PeripheralModel(sketch)
        
        for u, v in train_edges:
            sketch.update(u, v)
            
            # Standard edge features (7-dim)
            edge_feat = sketch.get_edge_features(u, v)
            X_edge.append(edge_feat)
            
            # Hub features (9-dim)
            hub_feat = hub_model.extract_features(u, v)
            X_hub.append(hub_feat)
            
            # Peripheral features (5-dim)
            periph_feat = periph_model.extract_features(u, v)
            X_periph.append(periph_feat)
            
            # Label: 1 if greedy puts in cut
            greedy.process_edge(u, v)
            label = 1 if greedy.partition[u] != greedy.partition[v] else 0
            y_labels.append(label)
        
        X_edge = np.array(X_edge)
        X_hub = np.array(X_hub)
        X_periph = np.array(X_periph)
        y_labels = np.array(y_labels)
        
        # Handle single-class case
        if len(np.unique(y_labels)) < 2:
            n_flip = max(1, len(y_labels) // 5)
            flip_idx = np.random.RandomState(42).choice(len(y_labels), n_flip, replace=False)
            y_labels[flip_idx] = 1 - y_labels[flip_idx]
        
        return X_edge, y_labels, X_hub, X_periph, n_vertices

    def _run_streaming(self, algo, loader, sketch=None):
        """
        Run a streaming algorithm on a dataset loader.
        
        Returns dict with cut_fraction, runtime, etc.
        """
        start_time = time.time()
        ratio_over_time = []
        edge_counts = []
        
        for i, (u, v) in enumerate(loader.stream()):
            if sketch is not None:
                sketch.update(u, v)
            algo.process_edge(u, v)
            
            if i % 1000 == 0 and i > 0:
                ratio_over_time.append(algo.get_approximation_ratio())
                edge_counts.append(i)
        
        runtime = time.time() - start_time
        final_ratio = algo.get_approximation_ratio()
        
        return {
            'cut_fraction': final_ratio,
            'runtime': runtime,
            'ratio_over_time': ratio_over_time,
            'edge_counts': edge_counts
        }

    def experiment_1_sparsity_comparison(self, datasets: List[str] = None, 
                                        n_runs: int = 5) -> pd.DataFrame:
        """
        Experiment 1: Compare SAHO vs Uniform Oracle on sparse graphs.
        
        SAHO uses SAHOracle (hub GBM + peripheral LR).
        Uniform uses single LogisticRegression.
        Both get exactly the same training data, same stream.
        """
        print("\n=== Experiment 1: Sparsity-Adaptive Gain (SAHO) ===")
        
        datasets = datasets or ['enron', 'ottawa']
        results = []
        
        for dataset in datasets:
            print(f"\nDataset: {dataset}")
            
            # Get training data (with hub/peripheral features for SAHO)
            X_edge, y_labels, X_hub, X_periph, n_vertices = self._get_training_data(dataset)
            
            for run in range(n_runs):
                print(f"  Run {run+1}/{n_runs}...")
                
                # --- Uniform Oracle ---
                loader = load_dataset(dataset, self.data_paths, shuffle=True, seed=run)
                stats_l = loader.get_statistics()
                sketch_u = StreamingSketchManager(n_vertices)
                uniform = UniformOracle(n_vertices, sketch_u)
                uniform.train(X_edge, y_labels)
                
                uniform_result = self._run_streaming(uniform, loader, sketch_u)
                results.append({
                    'dataset': dataset,
                    'method': 'Uniform Oracle',
                    'run': run,
                    'cut_fraction': uniform_result['cut_fraction'],
                    'runtime': uniform_result['runtime'],
                    'n_vertices': n_vertices,
                    'n_edges': stats_l['n_edges'],
                })
                print(f"    Uniform: {uniform_result['cut_fraction']:.4f}")
                
                # --- SAHO ---
                loader = load_dataset(dataset, self.data_paths, shuffle=True, seed=run)
                sketch_s = StreamingSketchManager(n_vertices)
                saho = SAHOStreamer(n_vertices, sketch_s)
                saho.train(X_hub, y_labels, X_periph, y_labels)
                
                saho_result = self._run_streaming(saho, loader, sketch_s)
                saho_stats = saho.get_statistics()
                results.append({
                    'dataset': dataset,
                    'method': 'SAHO',
                    'run': run,
                    'cut_fraction': saho_result['cut_fraction'],
                    'runtime': saho_result['runtime'],
                    'n_vertices': n_vertices,
                    'n_edges': stats_l['n_edges'],
                    'hub_queries': saho_stats.get('hub_queries', 0),
                    'peripheral_queries': saho_stats.get('peripheral_queries', 0),
                })
                print(f"    SAHO: {saho_result['cut_fraction']:.4f} "
                      f"(hub={saho_stats.get('hub_queries',0)}, "
                      f"periph={saho_stats.get('peripheral_queries',0)})")
        
        df = pd.DataFrame(results)
        
        # Statistical test
        for dataset in datasets:
            subset = df[df['dataset'] == dataset]
            uniform_ratios = subset[subset['method'] == 'Uniform Oracle']['cut_fraction'].values
            saho_ratios = subset[subset['method'] == 'SAHO']['cut_fraction'].values
            
            if len(uniform_ratios) >= 3 and len(saho_ratios) >= 3:
                try:
                    stat, pval = stats.wilcoxon(uniform_ratios, saho_ratios)
                except ValueError:
                    pval = 1.0
                print(f"\n{dataset}: Wilcoxon p-value = {pval:.4f}")
            
            print(f"  Uniform: {np.mean(uniform_ratios):.4f} ± {np.std(uniform_ratios):.4f}")
            print(f"  SAHO: {np.mean(saho_ratios):.4f} ± {np.std(saho_ratios):.4f}")
            gain = ((np.mean(saho_ratios) / np.mean(uniform_ratios)) - 1) * 100 if np.mean(uniform_ratios) > 0 else 0
            print(f"  Gain: {gain:+.2f}%")
        
        return df

    def experiment_2_adversarial_robustness(self, dataset: str = 'enron',
                                           betas: List[float] = None) -> pd.DataFrame:
        """
        Experiment 2: Test ARSP robustness under adversarial reordering.
        
        Uses ARSP (confidence ensemble + dynamic thresholding).
        Compares against Greedy and Uniform baselines under same attack.
        """
        print("\n=== Experiment 2: Adversarial Robustness (ARSP) ===")
        
        betas = betas or [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
        results = []
        
        X_edge, y_labels, X_hub, X_periph, n_vertices = self._get_training_data(dataset)
        
        for beta in betas:
            print(f"\nβ = {beta}...")
            
            loader = load_dataset(dataset, self.data_paths, shuffle=False)
            all_edges = loader.get_all_edges()
            loader_stats = loader.get_statistics()
            n_vertices_local = loader_stats['n_vertices']
            
            # Apply adversarial attack
            if beta > 0:
                attacked_edges = budget_limited_adversary(all_edges, beta, seed=42)
            else:
                attacked_edges = all_edges
            
            # --- ARSP ---
            sketch_a = StreamingSketchManager(n_vertices_local)
            arsp = ARSPStreamer(n_vertices_local, sketch_a)
            arsp.train(X_edge, y_labels)
            
            for u, v in attacked_edges:
                sketch_a.update(u, v)
                arsp.process_edge(u, v)
            
            arsp_ratio = arsp.get_approximation_ratio()
            arsp_stats = arsp.get_statistics()
            
            # --- Greedy baseline under same attack ---
            greedy = GreedyStreaming(n_vertices_local)
            for u, v in attacked_edges:
                greedy.process_edge(u, v)
            greedy_ratio = greedy.get_approximation_ratio()
            
            # --- Uniform under same attack ---
            sketch_u = StreamingSketchManager(n_vertices_local)
            uniform = UniformOracle(n_vertices_local, sketch_u)
            uniform.train(X_edge, y_labels)
            for u, v in attacked_edges:
                sketch_u.update(u, v)
                uniform.process_edge(u, v)
            uniform_ratio = uniform.get_approximation_ratio()
            
            results.append({
                'beta': beta,
                'ARSP': arsp_ratio,
                'Greedy': greedy_ratio,
                'Uniform': uniform_ratio,
                'trust_rate': arsp_stats['trust_rate']
            })
            
            print(f"  ARSP: {arsp_ratio:.4f} (trust={arsp_stats['trust_rate']:.4f})")
            print(f"  Greedy: {greedy_ratio:.4f}")
            print(f"  Uniform: {uniform_ratio:.4f}")
        
        df = pd.DataFrame(results)
        return df

    def experiment_3_temporal_evolution(self, dataset: str = 'enron',
                                       time_splits: int = 6) -> pd.DataFrame:
        """
        Experiment 3: Test TCAO on temporal community evolution.
        
        Compares TCAO (community-aware oracle) vs SAHO (sparsity-adaptive)
        on temporal slices of the edge stream.
        """
        print("\n=== Experiment 3: Temporal Community Benefit (TCAO vs SAHO) ===")
        print(f"\nDataset: {dataset}, {time_splits} time splits")
        
        results = []
        X_edge, y_labels, X_hub, X_periph, n_vertices = self._get_training_data(dataset)
        
        loader = load_dataset(dataset, self.data_paths, shuffle=False)
        all_edges = loader.get_all_edges()
        loader_stats = loader.get_statistics()
        
        split_size = len(all_edges) // time_splits
        
        for split_idx in range(time_splits):
            print(f"  Time split {split_idx+1}/{time_splits}...")
            
            start_idx = split_idx * split_size
            end_idx = min((split_idx + 1) * split_size, len(all_edges))
            split_edges = all_edges[start_idx:end_idx]
            
            # --- SAHO ---
            sketch1 = StreamingSketchManager(n_vertices)
            saho = SAHOStreamer(n_vertices, sketch1)
            saho.train(X_hub, y_labels, X_periph, y_labels)
            
            for u, v in split_edges:
                sketch1.update(u, v)
                saho.process_edge(u, v)
            
            saho_ratio = saho.get_approximation_ratio()
            
            # --- TCAO ---
            sketch2 = StreamingSketchManager(n_vertices)
            tcao = TCAOStreamer(n_vertices, sketch2, n_communities=5)
            tcao.train(X_edge, y_labels)
            
            for u, v in split_edges:
                sketch2.update(u, v)
                tcao.process_edge(u, v)
            
            tcao_ratio = tcao.get_approximation_ratio()
            
            results.append({
                'time_split': split_idx,
                'method': 'SAHO',
                'cut_fraction': saho_ratio
            })
            results.append({
                'time_split': split_idx,
                'method': 'TCAO',
                'cut_fraction': tcao_ratio
            })
            
            print(f"    SAHO: {saho_ratio:.4f}, TCAO: {tcao_ratio:.4f}")
        
        df = pd.DataFrame(results)
        
        saho_mean = df[df['method'] == 'SAHO']['cut_fraction'].mean()
        tcao_mean = df[df['method'] == 'TCAO']['cut_fraction'].mean()
        if saho_mean > 0:
            improvement = ((tcao_mean / saho_mean) - 1) * 100
        else:
            improvement = 0
        
        print(f"\nMean SAHO: {saho_mean:.4f}, Mean TCAO: {tcao_mean:.4f}")
        print(f"TCAO improvement over SAHO: {improvement:+.2f}%")
        
        return df

    def experiment_4_baseline_comparison(self, datasets: List[str] = None) -> pd.DataFrame:
        """
        Experiment 4: Compare ALL methods on all datasets.
        
        Methods: Greedy, Random, Uniform, SAHO, ARSP, TCAO
        """
        print("\n=== Experiment 4: Baseline Comparison (ALL Methods) ===")
        
        datasets = datasets or ['enron', 'ottawa']
        results = []
        
        for dataset in datasets:
            print(f"\nDataset: {dataset}")
            
            X_edge, y_labels, X_hub, X_periph, n_vertices = self._get_training_data(dataset)
            
            # --- Greedy ---
            print("  Running Greedy...")
            loader = load_dataset(dataset, self.data_paths, shuffle=False)
            stats_l = loader.get_statistics()
            greedy = GreedyStreaming(n_vertices)
            res = self._run_streaming(greedy, loader)
            results.append({
                'Dataset': dataset.capitalize(),
                'Method': 'Greedy',
                'Cut Fraction': res['cut_fraction'],
                'Runtime (s)': res['runtime'],
                'Nodes': n_vertices,
                'Edges': stats_l['n_edges']
            })
            print(f"    Greedy: {res['cut_fraction']:.4f}")
            
            # --- Random ---
            print("  Running Random...")
            loader = load_dataset(dataset, self.data_paths, shuffle=False)
            random_cut = RandomCut(n_vertices, seed=42)
            res = self._run_streaming(random_cut, loader)
            results.append({
                'Dataset': dataset.capitalize(),
                'Method': 'Random',
                'Cut Fraction': res['cut_fraction'],
                'Runtime (s)': res['runtime'],
                'Nodes': n_vertices,
                'Edges': stats_l['n_edges']
            })
            print(f"    Random: {res['cut_fraction']:.4f}")
            
            # --- Uniform Oracle ---
            print("  Running Uniform Oracle...")
            loader = load_dataset(dataset, self.data_paths, shuffle=False)
            sketch_u = StreamingSketchManager(n_vertices)
            uniform = UniformOracle(n_vertices, sketch_u)
            uniform.train(X_edge, y_labels)
            res = self._run_streaming(uniform, loader, sketch_u)
            results.append({
                'Dataset': dataset.capitalize(),
                'Method': 'Uniform',
                'Cut Fraction': res['cut_fraction'],
                'Runtime (s)': res['runtime'],
                'Nodes': n_vertices,
                'Edges': stats_l['n_edges']
            })
            print(f"    Uniform: {res['cut_fraction']:.4f}")
            
            # --- SAHO ---
            print("  Running SAHO...")
            loader = load_dataset(dataset, self.data_paths, shuffle=False)
            sketch_s = StreamingSketchManager(n_vertices)
            saho = SAHOStreamer(n_vertices, sketch_s)
            saho.train(X_hub, y_labels, X_periph, y_labels)
            res = self._run_streaming(saho, loader, sketch_s)
            results.append({
                'Dataset': dataset.capitalize(),
                'Method': 'SAHO',
                'Cut Fraction': res['cut_fraction'],
                'Runtime (s)': res['runtime'],
                'Nodes': n_vertices,
                'Edges': stats_l['n_edges']
            })
            print(f"    SAHO: {res['cut_fraction']:.4f}")
            
            # --- ARSP ---
            print("  Running ARSP...")
            loader = load_dataset(dataset, self.data_paths, shuffle=False)
            sketch_a = StreamingSketchManager(n_vertices)
            arsp = ARSPStreamer(n_vertices, sketch_a)
            arsp.train(X_edge, y_labels)
            res = self._run_streaming(arsp, loader, sketch_a)
            results.append({
                'Dataset': dataset.capitalize(),
                'Method': 'ARSP',
                'Cut Fraction': res['cut_fraction'],
                'Runtime (s)': res['runtime'],
                'Nodes': n_vertices,
                'Edges': stats_l['n_edges']
            })
            print(f"    ARSP: {res['cut_fraction']:.4f}")
            
            # --- TCAO ---
            print("  Running TCAO...")
            loader = load_dataset(dataset, self.data_paths, shuffle=False)
            sketch_t = StreamingSketchManager(n_vertices)
            tcao = TCAOStreamer(n_vertices, sketch_t, n_communities=5)
            tcao.train(X_edge, y_labels)
            res = self._run_streaming(tcao, loader, sketch_t)
            results.append({
                'Dataset': dataset.capitalize(),
                'Method': 'TCAO',
                'Cut Fraction': res['cut_fraction'],
                'Runtime (s)': res['runtime'],
                'Nodes': n_vertices,
                'Edges': stats_l['n_edges']
            })
            print(f"    TCAO: {res['cut_fraction']:.4f}")
        
        df = pd.DataFrame(results)
        
        # Print pivot table
        pivot = df.pivot_table(index='Dataset', columns='Method', values='Cut Fraction')
        print("\n" + pivot.to_string())
        
        return df

    def plot_results(self, exp1_df: pd.DataFrame, exp2_df: pd.DataFrame, 
                    exp3_df: pd.DataFrame, exp4_df: pd.DataFrame):
        """Generate publication-quality figures."""
        
        # Figure 1: Sparsity comparison
        fig, ax = plt.subplots(1, 1, figsize=(8, 6))
        sns.barplot(data=exp1_df, x='dataset', y='cut_fraction', hue='method', ax=ax)
        ax.set_xlabel('Dataset', fontsize=12)
        ax.set_ylabel('Cut Fraction', fontsize=12)
        ax.set_title('Experiment 1: SAHO vs Uniform Oracle', fontsize=14)
        ax.legend(title='Method')
        plt.tight_layout()
        plt.savefig(self.figures_dir / 'exp1_sparsity_comparison.png', dpi=300)
        plt.savefig(self.figures_dir / 'exp1_sparsity_comparison.pdf')
        plt.close()
        
        # Figure 2: Adversarial robustness
        fig, ax = plt.subplots(1, 1, figsize=(8, 6))
        ax.plot(exp2_df['beta'], exp2_df['ARSP'], 'o-', linewidth=2, markersize=8, label='ARSP')
        ax.plot(exp2_df['beta'], exp2_df['Greedy'], 's--', linewidth=2, markersize=8, label='Greedy')
        ax.plot(exp2_df['beta'], exp2_df['Uniform'], '^:', linewidth=2, markersize=8, label='Uniform')
        ax.set_xlabel('Adversarial Budget (β)', fontsize=12)
        ax.set_ylabel('Cut Fraction', fontsize=12)
        ax.set_title('Experiment 2: Adversarial Robustness', fontsize=14)
        ax.grid(True, alpha=0.3)
        ax.legend()
        plt.tight_layout()
        plt.savefig(self.figures_dir / 'exp2_adversarial_robustness.png', dpi=300)
        plt.savefig(self.figures_dir / 'exp2_adversarial_robustness.pdf')
        plt.close()
        
        # Figure 3: Temporal evolution
        fig, ax = plt.subplots(1, 1, figsize=(8, 6))
        for method in exp3_df['method'].unique():
            subset = exp3_df[exp3_df['method'] == method]
            ax.plot(subset['time_split'], subset['cut_fraction'], 'o-', 
                   label=method, linewidth=2, markersize=8)
        ax.set_xlabel('Time Split', fontsize=12)
        ax.set_ylabel('Cut Fraction', fontsize=12)
        ax.set_title('Experiment 3: TCAO vs SAHO Temporal Evolution', fontsize=14)
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(self.figures_dir / 'exp3_temporal_evolution.png', dpi=300)
        plt.savefig(self.figures_dir / 'exp3_temporal_evolution.pdf')
        plt.close()
        
        # Figure 4: Baseline comparison bar chart
        fig, ax = plt.subplots(1, 1, figsize=(10, 6))
        sns.barplot(data=exp4_df, x='Dataset', y='Cut Fraction', hue='Method', ax=ax)
        ax.set_xlabel('Dataset', fontsize=12)
        ax.set_ylabel('Cut Fraction', fontsize=12)
        ax.set_title('Experiment 4: All Methods Comparison', fontsize=14)
        ax.legend(title='Method', bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.tight_layout()
        plt.savefig(self.figures_dir / 'exp4_baseline_comparison.png', dpi=300)
        plt.savefig(self.figures_dir / 'exp4_baseline_comparison.pdf')
        plt.close()
        
        print(f"\n✓ Figures saved to {self.figures_dir}")


def run_all_experiments():
    """Run all four experiments and generate results."""
    runner = ExperimentRunner()
    
    print("=" * 60)
    print("Learning-Augmented MAX-CUT Streaming - Full Evaluation")
    print("Learning-Augmented MAX-CUT Streaming - Full Evaluation")
    print("=" * 60)
    
    # Experiment 1: Sparsity
    exp1_df = runner.experiment_1_sparsity_comparison(
        datasets=['enron', 'ottawa'], n_runs=3
    )
    exp1_df.to_csv(runner.results_dir / 'exp1_sparsity.csv', index=False)
    
    # Experiment 2: Adversarial
    exp2_df = runner.experiment_2_adversarial_robustness(
        dataset='enron', betas=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
    )
    exp2_df.to_csv(runner.results_dir / 'exp2_adversarial.csv', index=False)
    
    # Experiment 3: Temporal
    exp3_df = runner.experiment_3_temporal_evolution(
        dataset='enron', time_splits=4
    )
    exp3_df.to_csv(runner.results_dir / 'exp3_temporal.csv', index=False)
    
    # Experiment 4: Baselines
    exp4_df = runner.experiment_4_baseline_comparison(
        datasets=['enron', 'ottawa']
    )
    exp4_df.to_csv(runner.results_dir / 'exp4_baselines.csv', index=False)
    
    # Generate plots
    runner.plot_results(exp1_df, exp2_df, exp3_df, exp4_df)
    
    print("\n" + "=" * 60)
    print("✓ All experiments complete")
    print(f"✓ Results saved to {runner.results_dir}")
    print("=" * 60)
    
    return exp1_df, exp2_df, exp3_df, exp4_df


if __name__ == "__main__":
    run_all_experiments()
