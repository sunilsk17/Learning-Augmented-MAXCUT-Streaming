"""
Sparsity-Adaptive Hierarchical Oracle (SAHO) - Innovation #1

Two-tier architecture:
- Hub Model (high-degree vertices): Uses Graph Neural Network features
- Peripheral Model (low-degree vertices): Uses fast linear classifier

Adaptively selects model based on vertex degree distribution.
"""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from typing import Dict, Tuple, Optional
from collections import defaultdict


class SparsityDetector:
    """
    Online sparsity detection using degree distribution analysis.
    
    Determines hub threshold (top 5% vertices) dynamically.
    """
    
    def __init__(self, degree_sketch):
        """
        Args:
            degree_sketch: DegreeSketch instance
        """
        self.degree_sketch = degree_sketch
        self.hub_threshold = 10  # Initial threshold
        self.update_interval = 1000  # Update every N edges
        self.edges_since_update = 0
        
    def update(self):
        """Update hub threshold based on current degree distribution."""
        stats = self.degree_sketch.get_statistics()
        # Hub = vertices with degree > 95th percentile
        self.hub_threshold = max(10, stats['p95'])
        
    def is_hub(self, vertex: int) -> bool:
        """Check if vertex is a hub."""
        deg = self.degree_sketch.get_degree(vertex)
        return deg >= self.hub_threshold
    
    def maybe_update(self):
        """Conditionally update threshold."""
        self.edges_since_update += 1
        if self.edges_since_update >= self.update_interval:
            self.update()
            self.edges_since_update = 0


class HubModel:
    """
    GNN-inspired model for high-degree vertices.
    
    Uses 2-hop neighborhood aggregation features:
    - Degree of vertex
    - Sum of neighbor degrees (1-hop)
    - Sum of 2-hop neighbor degrees
    - Clustering coefficient
    """
    
    def __init__(self, sketch_manager):
        """
        Args:
            sketch_manager: StreamingSketchManager for graph features
        """
        self.sketch = sketch_manager
        self.model = GradientBoostingClassifier(
            n_estimators=50,
            max_depth=5,
            learning_rate=0.1,
            random_state=42
        )
        self.scaler = StandardScaler()
        self.is_trained = False
        
    def extract_features(self, u: int, v: int) -> np.ndarray:
        """
        Extract GNN-inspired features for edge (u,v).
        
        Features:
        - deg_u, deg_v
        - |deg_u - deg_v|
        - sum of neighbor degrees (1-hop) for u, v
        - clustering coefficient for u, v
        - triangle counts for u, v
        """
        deg_u = self.sketch.degree_sketch.get_degree(u)
        deg_v = self.sketch.degree_sketch.get_degree(v)
        
        # 1-hop aggregation: sum of neighbor degrees
        neighbors_u = self.sketch.degree_sketch.get_neighbors(u)
        neighbors_v = self.sketch.degree_sketch.get_neighbors(v)
        
        sum_deg_u = sum(self.sketch.degree_sketch.get_degree(n) for n in neighbors_u)
        sum_deg_v = sum(self.sketch.degree_sketch.get_degree(n) for n in neighbors_v)
        
        # Clustering and triangles
        cc_u = self.sketch.triangle_sketch.get_clustering_coefficient(u)
        cc_v = self.sketch.triangle_sketch.get_clustering_coefficient(v)
        tri_u = self.sketch.triangle_sketch.get_triangle_count(u)
        tri_v = self.sketch.triangle_sketch.get_triangle_count(v)
        
        features = np.array([
            deg_u, deg_v, abs(deg_u - deg_v),
            sum_deg_u, sum_deg_v,
            cc_u, cc_v,
            tri_u, tri_v
        ], dtype=np.float32)
        
        return features
        
    def train(self, X_train: np.ndarray, y_train: np.ndarray):
        """Train hub model."""
        X_scaled = self.scaler.fit_transform(X_train)
        self.model.fit(X_scaled, y_train)
        self.is_trained = True
        
    def predict_proba(self, features: np.ndarray) -> float:
        """Predict cut probability."""
        if not self.is_trained:
            return 0.5
        
        features_scaled = self.scaler.transform(features.reshape(1, -1))
        prob = self.model.predict_proba(features_scaled)[0, 1]
        return prob


class PeripheralModel:
    """
    Fast linear classifier for low-degree vertices.
    
    Uses simple local features:
    - Degrees
    - Triangle counts
    """
    
    def __init__(self, sketch_manager):
        """
        Args:
            sketch_manager: StreamingSketchManager for graph features
        """
        self.sketch = sketch_manager
        self.model = LogisticRegression(random_state=42, max_iter=500)
        self.scaler = StandardScaler()
        self.is_trained = False
        
    def extract_features(self, u: int, v: int) -> np.ndarray:
        """
        Extract simple features for edge (u,v).
        
        Features: [deg_u, deg_v, |deg_u - deg_v|, tri_u, tri_v]
        """
        deg_u = self.sketch.degree_sketch.get_degree(u)
        deg_v = self.sketch.degree_sketch.get_degree(v)
        tri_u = self.sketch.triangle_sketch.get_triangle_count(u)
        tri_v = self.sketch.triangle_sketch.get_triangle_count(v)
        
        features = np.array([
            deg_u, deg_v, abs(deg_u - deg_v),
            tri_u, tri_v
        ], dtype=np.float32)
        
        return features
        
    def train(self, X_train: np.ndarray, y_train: np.ndarray):
        """Train peripheral model."""
        X_scaled = self.scaler.fit_transform(X_train)
        self.model.fit(X_scaled, y_train)
        self.is_trained = True
        
    def predict_proba(self, features: np.ndarray) -> float:
        """Predict cut probability."""
        if not self.is_trained:
            return 0.5
        
        features_scaled = self.scaler.transform(features.reshape(1, -1))
        prob = self.model.predict_proba(features_scaled)[0, 1]
        return prob


class SAHOracle:
    """
    Sparsity-Adaptive Hierarchical Oracle.
    
    Unified interface that adaptively selects between hub and peripheral models.
    """
    
    def __init__(self, sketch_manager):
        """
        Args:
            sketch_manager: StreamingSketchManager instance
        """
        self.sketch = sketch_manager
        self.sparsity_detector = SparsityDetector(sketch_manager.degree_sketch)
        self.hub_model = HubModel(sketch_manager)
        self.peripheral_model = PeripheralModel(sketch_manager)
        
        self.hub_queries = 0
        self.peripheral_queries = 0
        
    def train(self, X_hub: np.ndarray, y_hub: np.ndarray, 
              X_peripheral: np.ndarray, y_peripheral: np.ndarray):
        """
        Train both models.
        
        Args:
            X_hub, y_hub: Training data for hub model
            X_peripheral, y_peripheral: Training data for peripheral model
        """
        if len(X_hub) > 0:
            self.hub_model.train(X_hub, y_hub)
        if len(X_peripheral) > 0:
            self.peripheral_model.train(X_peripheral, y_peripheral)
        
    def predict(self, u: int, v: int) -> Tuple[float, str]:
        """
        Predict cut probability for edge (u,v).
        
        Returns:
            (probability, model_type): probability and which model was used
        """
        # Update sparsity detector
        self.sparsity_detector.maybe_update()
        
        # Check if either vertex is a hub
        is_hub_edge = (self.sparsity_detector.is_hub(u) or 
                       self.sparsity_detector.is_hub(v))
        
        if is_hub_edge:
            features = self.hub_model.extract_features(u, v)
            prob = self.hub_model.predict_proba(features)
            self.hub_queries += 1
            return prob, "hub"
        else:
            features = self.peripheral_model.extract_features(u, v)
            prob = self.peripheral_model.predict_proba(features)
            self.peripheral_queries += 1
            return prob, "peripheral"
    
    def get_statistics(self) -> Dict[str, any]:
        """Get oracle usage statistics."""
        total = self.hub_queries + self.peripheral_queries
        return {
            "hub_queries": self.hub_queries,
            "peripheral_queries": self.peripheral_queries,
            "hub_fraction": self.hub_queries / total if total > 0 else 0,
            "hub_threshold": self.sparsity_detector.hub_threshold
        }
