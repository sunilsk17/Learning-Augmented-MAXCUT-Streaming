"""
Adversarial-Robust Stream Processing (ARSP) - Innovation #2

Implements confidence-based predictions with ensemble voting.
Robust to adversarial stream reordering via dynamic thresholding.
"""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from typing import Dict, Tuple, List
from collections import deque


class ConfidenceEnsemble:
    """
    Ensemble of 3 models for confidence estimation.
    
    Confidence = 1 - disagreement across models.
    High disagreement → low confidence → don't trust prediction.
    """
    
    def __init__(self, sketch_manager):
        """
        Args:
            sketch_manager: StreamingSketchManager for features
        """
        self.sketch = sketch_manager
        
        # Three diverse models
        self.model1 = LogisticRegression(random_state=42, max_iter=500)
        self.model2 = RandomForestClassifier(n_estimators=30, max_depth=10, random_state=42)
        self.model3 = GradientBoostingClassifier(n_estimators=30, max_depth=5, random_state=42)
        
        self.scaler = StandardScaler()
        self.is_trained = False
        
    def train(self, X_train: np.ndarray, y_train: np.ndarray):
        """Train all three models."""
        X_scaled = self.scaler.fit_transform(X_train)
        
        self.model1.fit(X_scaled, y_train)
        self.model2.fit(X_scaled, y_train)
        self.model3.fit(X_scaled, y_train)
        
        self.is_trained = True
        
    def predict_with_confidence(self, features: np.ndarray) -> Tuple[float, float]:
        """
        Predict with confidence score.
        
        Returns:
            (prediction, confidence): 
                prediction ∈ [0,1] = average probability
                confidence ∈ [0,1] = 1 - disagreement
        """
        if not self.is_trained:
            return 0.5, 0.0
        
        features_scaled = self.scaler.transform(features.reshape(1, -1))
        
        # Get predictions from all models
        p1 = self.model1.predict_proba(features_scaled)[0, 1]
        p2 = self.model2.predict_proba(features_scaled)[0, 1]
        p3 = self.model3.predict_proba(features_scaled)[0, 1]
        
        # Average prediction
        prediction = (p1 + p2 + p3) / 3
        
        # Confidence = 1 - variance across models
        # High variance → models disagree → low confidence
        probs = np.array([p1, p2, p3])
        variance = np.var(probs)
        confidence = max(0.0, 1.0 - 4 * variance)  # Scale so variance=0.25 → confidence=0
        
        return prediction, confidence


class DynamicThreshold:
    """
    Adaptive confidence threshold scheduler.
    
    τ(t) decreases with stream progress:
    - Early in stream: require high confidence (conservative)
    - Late in stream: accept lower confidence (more data seen)
    """
    
    def __init__(self, initial_threshold: float = 0.7, 
                 final_threshold: float = 0.3,
                 decay_rate: float = 0.0001):
        """
        Args:
            initial_threshold: Starting threshold
            final_threshold: Minimum threshold
            decay_rate: Exponential decay rate
        """
        self.tau0 = initial_threshold
        self.tau_min = final_threshold
        self.decay = decay_rate
        self.edges_seen = 0
        
        # Track sketch stability (for adaptive decay)
        self.sketch_changes = deque(maxlen=100)  # Last 100 edges
        
    def get_threshold(self) -> float:
        """Get current threshold."""
        # Exponential decay
        tau = self.tau0 * np.exp(-self.decay * self.edges_seen) + self.tau_min
        return float(tau)
    
    def update(self, sketch_changed: bool = True):
        """
        Update threshold based on stream progress.
        
        Args:
            sketch_changed: Whether sketch changed significantly on last edge
        """
        self.edges_seen += 1
        self.sketch_changes.append(sketch_changed)
        
    def get_statistics(self) -> Dict[str, any]:
        """Get threshold statistics."""
        stability = 1 - (sum(self.sketch_changes) / max(1, len(self.sketch_changes)))
        return {
            "current_threshold": self.get_threshold(),
            "edges_seen": self.edges_seen,
            "sketch_stability": stability
        }


class ARSPStreamer:
    """
    Adversarial-Robust Streaming Processor.
    
    Main algorithm that uses confidence ensemble + dynamic thresholding
    to make robust cut decisions.
    """
    
    def __init__(self, n_vertices: int, sketch_manager):
        """
        Args:
            n_vertices: Number of vertices
            sketch_manager: StreamingSketchManager instance
        """
        self.n = n_vertices
        self.sketch = sketch_manager
        
        self.ensemble = ConfidenceEnsemble(sketch_manager)
        self.threshold = DynamicThreshold()
        
        self.partition = np.zeros(n_vertices, dtype=np.int32)
        self.assigned = np.zeros(n_vertices, dtype=bool)
        self.cut_edges = 0
        self.total_edges = 0
        
        # Statistics
        self.trusted_predictions = 0
        self.rejected_predictions = 0
        
    def train(self, X_train: np.ndarray, y_train: np.ndarray):
        """Train ensemble."""
        self.ensemble.train(X_train, y_train)
        
    def process_edge(self, u: int, v: int):
        """Process edge with robust prediction."""
        self.total_edges += 1
        
        # Get features
        features = self.sketch.get_edge_features(u, v)
        
        # Get prediction + confidence
        p_cut, confidence = self.ensemble.predict_with_confidence(features)
        
        # Get current threshold
        tau = self.threshold.get_threshold()
        
        # Only use prediction if confidence > threshold
        if confidence >= tau:
            use_prediction = True
            self.trusted_predictions += 1
        else:
            # Fall back to greedy heuristic
            use_prediction = False
            self.rejected_predictions += 1
            p_cut = 0.5  # Treat as uncertain
        
        # Assignment logic (same as UniformOracle)
        u_assigned = self.assigned[u]
        v_assigned = self.assigned[v]
        
        if not u_assigned and not v_assigned:
            if p_cut > 0.5:
                self.partition[u] = 0
                self.partition[v] = 1
                self.cut_edges += 1
            else:
                self.partition[u] = 0
                self.partition[v] = 0
            self.assigned[u] = True
            self.assigned[v] = True
            
        elif u_assigned and not v_assigned:
            if p_cut > 0.5:
                self.partition[v] = 1 - self.partition[u]
                self.cut_edges += 1
            else:
                self.partition[v] = self.partition[u]
            self.assigned[v] = True
            
        elif v_assigned and not u_assigned:
            if p_cut > 0.5:
                self.partition[u] = 1 - self.partition[v]
                self.cut_edges += 1
            else:
                self.partition[u] = self.partition[v]
            self.assigned[u] = True
            
        else:
            if self.partition[u] != self.partition[v]:
                self.cut_edges += 1
        
        # Update threshold
        sketch_changed = (self.total_edges % 10 == 0)  # Simplified stability check
        self.threshold.update(sketch_changed)
        
    def get_approximation_ratio(self) -> float:
        """Get current approximation ratio."""
        if self.total_edges == 0:
            return 0.0
        return self.cut_edges / self.total_edges
    
    def get_statistics(self) -> Dict[str, any]:
        """Get ARSP statistics."""
        total_decisions = self.trusted_predictions + self.rejected_predictions
        return {
            "cut_edges": self.cut_edges,
            "total_edges": self.total_edges,
            "ratio": self.get_approximation_ratio(),
            "trusted_predictions": self.trusted_predictions,
            "rejected_predictions": self.rejected_predictions,
            "trust_rate": self.trusted_predictions / total_decisions if total_decisions > 0 else 0,
            **self.threshold.get_statistics()
        }


# Adversarial attack simulators

def fisher_yates_shuffle(edges: List[Tuple[int, int]], 
                         fraction: float, 
                         seed: int = 42) -> List[Tuple[int, int]]:
    """
    Fisher-Yates shuffle of a fraction of edges.
    
    Args:
        edges: List of edges
        fraction: Fraction to shuffle (0 to 1)
        seed: Random seed
    
    Returns:
        Shuffled edge list
    """
    edges = edges.copy()
    n_shuffle = int(len(edges) * fraction)
    
    np.random.seed(seed)
    shuffle_indices = np.random.choice(len(edges), size=n_shuffle, replace=False)
    
    # Shuffle selected indices
    shuffled_subset = [edges[i] for i in shuffle_indices]
    np.random.shuffle(shuffled_subset)
    
    # Replace in original list
    for i, idx in enumerate(shuffle_indices):
        edges[idx] = shuffled_subset[i]
    
    return edges


def worst_case_ordering(edges: List[Tuple[int, int]], 
                       oracle_predictions: List[float]) -> List[Tuple[int, int]]:
    """
    Order edges by oracle uncertainty (most uncertain first).
    
    Adversarial strategy: show edges oracle is uncertain about first,
    corrupting its learning.
    
    Args:
        edges: List of edges
        oracle_predictions: Predicted probabilities for each edge
    
    Returns:
        Reordered edge list
    """
    # Uncertainty = distance from 0.5
    uncertainties = [abs(p - 0.5) for p in oracle_predictions]
    
    # Sort by uncertainty (ascending = most uncertain first)
    sorted_indices = np.argsort(uncertainties)
    reordered = [edges[i] for i in sorted_indices]
    
    return reordered


def budget_limited_adversary(edges: List[Tuple[int, int]], 
                             budget_fraction: float,
                             seed: int = 42) -> List[Tuple[int, int]]:
    """
    Adversary can reorder up to budget_fraction of edges.
    
    Strategy: Move high-degree edges to end (delay information about
    high-degree vertices, forcing early decisions without enough data).
    
    Args:
        edges: List of edges
        budget_fraction: Fraction of edges adversary can reorder
        seed: Random seed
    
    Returns:
        Attacked edge list
    """
    edges = edges.copy()
    n_reorder = int(len(edges) * budget_fraction)
    
    if n_reorder == 0:
        return edges
    
    # Compute actual vertex degrees from the edges
    from collections import Counter
    degree = Counter()
    for u, v in edges:
        degree[u] += 1
        degree[v] += 1
    
    # Importance of an edge = sum of endpoint degrees
    importance = np.array([degree[u] + degree[v] for u, v in edges])
    
    # Select top budget_fraction most important edges
    important_indices = set(np.argsort(importance)[-n_reorder:].tolist())
    
    # Move these to end
    important_edges = [edges[i] for i in sorted(important_indices)]
    remaining_edges = [e for i, e in enumerate(edges) if i not in important_indices]
    
    # Shuffle important edges to avoid trivial ordering
    np.random.seed(seed)
    np.random.shuffle(important_edges)
    
    return remaining_edges + important_edges
