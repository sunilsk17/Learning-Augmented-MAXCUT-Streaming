"""
Baseline algorithms for MAX-CUT streaming.

Implements:
1. GreedyStreaming: Classical 0.5-approximation
2. RandomCut: Random partition baseline 
3. UniformOracle: Single ML model (replicates Dong et al. 2024)
4. SemiStreamingDP: O(n) space dynamic programming upper bound
"""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from typing import Dict, List, Tuple, Set
from collections import defaultdict


class BaselineMAXCUT:
    """Base class for MAX-CUT streaming algorithms."""
    
    def __init__(self, n_vertices: int):
        """
        Args:
            n_vertices: Number of vertices in graph
        """
        self.n = n_vertices
        self.partition = np.zeros(n_vertices, dtype=np.int32)  # 0 or 1 for each vertex
        self.cut_edges = 0
        self.total_edges = 0
        
    def process_edge(self, u: int, v: int):
        """
        Process streaming edge (u,v).
        
        Args:
            u, v: Vertex IDs
        """
        raise NotImplementedError
    
    def get_cut_value(self) -> int:
        """Get current cut value (number of edges across partition)."""
        return self.cut_edges
    
    def get_approximation_ratio(self) -> float:
        """
        Get cut fraction = cut_edges / total_edges.
        
        Note: This is NOT the true approximation ratio (ALG/OPT),
        which requires knowing OPT. This is the fraction of stream
        edges that cross the partition.
        """
        if self.total_edges == 0:
            return 0.0
        return self.cut_edges / self.total_edges
    
    def get_partition(self) -> np.ndarray:
        """Get current partition assignment."""
        return self.partition.copy()


class GreedyStreaming(BaselineMAXCUT):
    """
    Classical greedy streaming algorithm.
    
    For each edge (u,v):
    - If neither u nor v is assigned: assign to opposite sides
    - If only one is assigned: assign the other to maximize cut
    - If both assigned: no change
    
    Achieves 0.5-approximation.
    """
    
    def __init__(self, n_vertices: int):
        super().__init__(n_vertices)
        self.assigned = np.zeros(n_vertices, dtype=bool)
        
    def process_edge(self, u: int, v: int):
        """Greedy assignment to maximize cut."""
        self.total_edges += 1
        
        u_assigned = self.assigned[u]
        v_assigned = self.assigned[v]
        
        if not u_assigned and not v_assigned:
            # Assign to opposite sides
            self.partition[u] = 0
            self.partition[v] = 1
            self.assigned[u] = True
            self.assigned[v] = True
            self.cut_edges += 1
            
        elif u_assigned and not v_assigned:
            # Assign v to opposite of u
            self.partition[v] = 1 - self.partition[u]
            self.assigned[v] = True
            self.cut_edges += 1
            
        elif v_assigned and not u_assigned:
            # Assign u to opposite of v
            self.partition[u] = 1 - self.partition[v]
            self.assigned[u] = True
            self.cut_edges += 1
            
        else:
            # Both assigned - check if in cut
            if self.partition[u] != self.partition[v]:
                self.cut_edges += 1


class RandomCut(BaselineMAXCUT):
    """
    Random partition baseline.
    
    Assigns each vertex randomly to side 0 or 1.
    Expected approximation ratio: 0.5
    """
    
    def __init__(self, n_vertices: int, seed: int = 42):
        super().__init__(n_vertices)
        np.random.seed(seed)
        self.partition = np.random.randint(0, 2, size=n_vertices)
        
    def process_edge(self, u: int, v: int):
        """Count if edge is in cut."""
        self.total_edges += 1
        if self.partition[u] != self.partition[v]:
            self.cut_edges += 1


class UniformOracle(BaselineMAXCUT):
    """
    Single ML oracle (baseline from Dong et al. 2024).
    
    Trains logistic regression on holdout optimal labels,
    predicts cut probability for each edge.
    """
    
    def __init__(self, n_vertices: int, sketch_manager=None):
        """
        Args:
            n_vertices: Number of vertices
            sketch_manager: StreamingSketchManager for features
        """
        super().__init__(n_vertices)
        self.sketch = sketch_manager
        self.model = LogisticRegression(random_state=42, max_iter=1000)
        self.scaler = StandardScaler()
        
        self.is_trained = False
        self.assigned = np.zeros(n_vertices, dtype=bool)
        
    def train(self, X_train: np.ndarray, y_train: np.ndarray):
        """
        Train oracle on labeled data.
        
        Args:
            X_train: Feature matrix (n_samples, n_features)
            y_train: Labels (1 if edge in optimal cut, 0 otherwise)
        """
        X_scaled = self.scaler.fit_transform(X_train)
        self.model.fit(X_scaled, y_train)
        self.is_trained = True
        
    def predict_cut_probability(self, features: np.ndarray) -> float:
        """
        Predict probability that edge should be in cut.
        
        Args:
            features: Feature vector for edge
            
        Returns:
            Probability in [0, 1]
        """
        if not self.is_trained:
            return 0.5  # Default to random
        
        features_scaled = self.scaler.transform(features.reshape(1, -1))
        prob = self.model.predict_proba(features_scaled)[0, 1]
        return prob
        
    def process_edge(self, u: int, v: int):
        """Process edge using oracle predictions."""
        self.total_edges += 1
        
        # Get features
        if self.sketch is not None:
            features = self.sketch.get_edge_features(u, v)
            p_cut = self.predict_cut_probability(features)
        else:
            p_cut = 0.5
        
        u_assigned = self.assigned[u]
        v_assigned = self.assigned[v]
        
        # Decision logic based on prediction
        if not u_assigned and not v_assigned:
            if p_cut > 0.5:
                # Assign to opposite sides
                self.partition[u] = 0
                self.partition[v] = 1
                self.cut_edges += 1
            else:
                # Assign to same side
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
            # Both assigned
            if self.partition[u] != self.partition[v]:
                self.cut_edges += 1


class SemiStreamingDP(BaselineMAXCUT):
    """
    Semi-streaming with O(n) space.
    
    Stores all vertices seen so far and computes approximate optimal cut
    using dynamic programming on degree-ordered vertices.
    
    This is an upper bound baseline (uses more space than our methods).
    """
    
    def __init__(self, n_vertices: int):
        super().__init__(n_vertices)
        self.adjacency = defaultdict(set)  # Store graph in memory
        
    def process_edge(self, u: int, v: int):
        """Store edge in adjacency list."""
        self.total_edges += 1
        self.adjacency[u].add(v)
        self.adjacency[v].add(u)
        
    def compute_cut(self):
        """
        Compute approximate optimal cut using greedy heuristic.
        
        Sorts vertices by degree and greedily assigns to side that maximizes cut.
        """
        vertices = list(self.adjacency.keys())
        if not vertices:
            return
        
        # Sort by degree (descending)
        degrees = {v: len(self.adjacency[v]) for v in vertices}
        sorted_vertices = sorted(vertices, key=lambda v: degrees[v], reverse=True)
        
        # Greedy assignment
        for v in sorted_vertices:
            # Count neighbors in each partition
            count_0 = sum(1 for u in self.adjacency[v] if self.partition[u] == 0)
            count_1 = sum(1 for u in self.adjacency[v] if self.partition[u] == 1)
            
            # Assign to side that maximizes cut
            if count_0 > count_1:
                self.partition[v] = 1
            else:
                self.partition[v] = 0
        
        # Recompute cut value
        self.cut_edges = 0
        for u in self.adjacency:
            for v in self.adjacency[u]:
                if u < v and self.partition[u] != self.partition[v]:
                    self.cut_edges += 1
        
    def get_approximation_ratio(self) -> float:
        """Compute cut first, then return ratio."""
        self.compute_cut()
        return super().get_approximation_ratio()
