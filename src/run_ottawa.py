"""
Run all experiments on Ottawa Road dataset only.
Results are saved to results/ottawa_*.csv
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from experiments import ExperimentRunner


def run_ottawa_experiments():
    """Run all 4 experiments on Ottawa dataset."""
    runner = ExperimentRunner()
    
    print("=" * 60)
    print("Ottawa Road Network - Full Evaluation")
    print("=" * 60)
    
    # Experiment 1: Sparsity
    exp1_df = runner.experiment_1_sparsity_comparison(
        datasets=['ottawa'], n_runs=3
    )
    exp1_df.to_csv(runner.results_dir / 'ottawa_exp1_sparsity.csv', index=False)
    
    # Experiment 2: Adversarial Robustness
    exp2_df = runner.experiment_2_adversarial_robustness(
        dataset='ottawa', betas=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
    )
    exp2_df.to_csv(runner.results_dir / 'ottawa_exp2_adversarial.csv', index=False)
    
    # Experiment 3: Temporal
    exp3_df = runner.experiment_3_temporal_evolution(
        dataset='ottawa', time_splits=4
    )
    exp3_df.to_csv(runner.results_dir / 'ottawa_exp3_temporal.csv', index=False)
    
    # Experiment 4: Baselines
    exp4_df = runner.experiment_4_baseline_comparison(
        datasets=['ottawa']
    )
    exp4_df.to_csv(runner.results_dir / 'ottawa_exp4_baselines.csv', index=False)
    
    print("\n" + "=" * 60)
    print("✓ All Ottawa experiments complete")
    print(f"✓ Results saved to {runner.results_dir}")
    print("=" * 60)
    
    return exp1_df, exp2_df, exp3_df, exp4_df


if __name__ == "__main__":
    run_ottawa_experiments()
