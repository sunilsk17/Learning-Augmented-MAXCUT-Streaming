"""
Temporal Community-Aware Oracle (TCAO) - Innovation #3

Integrates sliding-window community detection with oracle predictions.
Adapts to temporal community evolution in dynamic streams.
"""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from typing import Dict, Set, List, Tuple
from collections import defaultdict


class SlidingWindowCommunity:
    """
    Lightweight community detection on sliding window.
    
    Uses modularity-based clustering on degree sketch.
    Updates every W edges.
    """
    
    def __init__(self, sketch_manager, window_size: int = 1000, n_communities: int = 10):
        """
        Args:
            sketch_manager: StreamingSketchManager
            window_size: Update community every W edges
            n_communities: Number of communities to detect
        """
        self.sketch = sketch_manager
        self.window_size = window_size
        self.k = n_communities
        
        self.communities = {}  # vertex -> community_id
        self.edges_since_update = 0
        
        # Community statistics
        self.community_sizes = defaultdict(int)
        
    def update(self):
        """Detect communities using K-means on vertex features."""
        # Get all vertices with degree > 0
        vertices = []
        features = []
        
        for v in range(self.sketch.degree_sketch.n):
            deg = self.sketch.degree_sketch.get_degree(v)
            if deg > 0:
                vertices.append(v)
                # Feature: [degree, triangle_count, clustering_coeff]
                feat = self.sketch.get_vertex_features(v)
                features.append(feat)
        
        if len(vertices) < self.k:
            # Not enough vertices, assign all to community 0
            for v in vertices:
                self.communities[v] = 0
            return
        
        # K-means clustering
        X = np.array(features)
        kmeans = KMeans(n_clusters=self.k, random_state=42, n_init=10)
        labels = kmeans.fit_predict(X)
        
        # Update community assignments
        self.communities = {v: int(labels[i]) for i, v in enumerate(vertices)}
        
        # Update sizes
        self.community_sizes = defaultdict(int)
        for c in labels:
            self.community_sizes[int(c)] += 1
        
    def maybe_update(self):
        """Conditionally update communities."""
        self.edges_since_update += 1
        if self.edges_since_update >= self.window_size:
            self.update()
            self.edges_since_update = 0
    
    def get_community(self, vertex: int) -> int:
        """Get community ID for vertex."""
        return self.communities.get(vertex, -1)  # -1 if not assigned
    
    def in_same_community(self, u: int, v: int) -> bool:
        """Check if u and v are in same community."""
        c_u = self.get_community(u)
        c_v = self.get_community(v)
        
        if c_u == -1 or c_v == -1:
            return False
        
        return c_u == c_v
    
    def get_statistics(self) -> Dict[str, any]:
        """Get community statistics."""
        if not self.community_sizes:
            return {"n_communities": 0, "avg_size": 0}
        
        return {
            "n_communities": len(self.community_sizes),
            "avg_size": np.mean(list(self.community_sizes.values())),
            "max_size": max(self.community_sizes.values()),
            "min_size": min(self.community_sizes.values())
        }


class CommunityEmbedding:
    """
    Maintains embeddings (centroids) for each community.
    
    Uses exponential moving average to update embeddings online.
    """
    
    def __init__(self, n_communities: int, feature_dim: int = 3, alpha: float = 0.1):
        """
        Args:
            n_communities: Number of communities
            feature_dim: Dimension of feature vectors (3 for vertex features)
            alpha: EMA smoothing factor
        """
        self.k = n_communities
        self.d = feature_dim
        self.alpha = alpha
        
        # Initialize random embeddings
        self.embeddings = np.random.randn(n_communities, feature_dim) * 0.1
        self.update_counts = np.zeros(n_communities)
        
    def update_embedding(self, community_id: int, features: np.ndarray):
        """
        Update community embedding with new observation.
        
        Args:
            community_id: Community ID
            features: Feature vector
        """
        if community_id < 0 or community_id >= self.k:
            return
        
        # Exponential moving average
        self.embeddings[community_id] = (
            self.alpha * features + 
            (1 - self.alpha) * self.embeddings[community_id]
        )
        self.update_counts[community_id] += 1
    
    def get_embedding(self, community_id: int) -> np.ndarray:
        """Get embedding for community."""
        if community_id < 0 or community_id >= self.k:
            return np.zeros(self.d)
        return self.embeddings[community_id]
    
    def similarity(self, features: np.ndarray, community_id: int) -> float:
        """
        Compute cosine similarity between features and community embedding.
        
        Returns value in [-1, 1], higher = more similar
        """
        if community_id < 0 or community_id >= self.k:
            return 0.0
        
        emb = self.get_embedding(community_id)
        
        # Cosine similarity
        norm_f = np.linalg.norm(features)
        norm_e = np.linalg.norm(emb)
        
        if norm_f == 0 or norm_e == 0:
            return 0.0
        
        return float(np.dot(features, emb) / (norm_f * norm_e))


class TCAOracle:
    """
    Temporal Community-Aware Oracle.
    
    Combines ML predictions with community priors:
    p'(u,v in cut) = α·p_ML(u,v) + (1-α)·prior(u,v)
    
    where prior(u,v) = 1 if u,v in different communities, else 0
    """
    
    def __init__(self, sketch_manager, n_communities: int = 10, 
                 ml_weight: float = 0.7, window_size: int = 1000):
        """
        Args:
            sketch_manager: StreamingSketchManager
            n_communities: Number of communities
            ml_weight: Weight for ML prediction (α)
            window_size: Community update frequency
        """
        self.sketch = sketch_manager
        self.alpha = ml_weight
        
        self.community_detector = SlidingWindowCommunity(
            sketch_manager, window_size, n_communities
        )
        self.embeddings = CommunityEmbedding(n_communities)
        
        # ML model
        self.model = LogisticRegression(random_state=42, max_iter=500)
        self.scaler = StandardScaler()
        self.is_trained = False
        
    def train(self, X_train: np.ndarray, y_train: np.ndarray):
        """Train ML model."""
        X_scaled = self.scaler.fit_transform(X_train)
        self.model.fit(X_scaled, y_train)
        self.is_trained = True
        
    def predict(self, u: int, v: int) -> float:
        """
        Predict cut probability with community awareness.
        
        Returns:
            Probability in [0, 1]
        """
        # Update communities
        self.community_detector.maybe_update()
        
        # Get ML prediction
        features = self.sketch.get_edge_features(u, v)
        
        if self.is_trained:
            features_scaled = self.scaler.transform(features.reshape(1, -1))
            p_ml = self.model.predict_proba(features_scaled)[0, 1]
        else:
            p_ml = 0.5
        
        # Get community prior
        same_community = self.community_detector.in_same_community(u, v)
        prior = 0.0 if same_community else 1.0
        
        # Combine
        p_combined = self.alpha * p_ml + (1 - self.alpha) * prior
        
        # Update embeddings
        c_u = self.community_detector.get_community(u)
        c_v = self.community_detector.get_community(v)
        self.embeddings.update_embedding(c_u, self.sketch.get_vertex_features(u))
        self.embeddings.update_embedding(c_v, self.sketch.get_vertex_features(v))
        
        return p_combined
    
    def get_statistics(self) -> Dict[str, any]:
        """Get TCAO statistics."""
        return {
            "ml_weight": self.alpha,
            **self.community_detector.get_statistics()
        }


class TCAOStreamer:
    """
    Streaming algorithm using TCAO oracle.
    """
    
    def __init__(self, n_vertices: int, sketch_manager, 
                 n_communities: int = 10, ml_weight: float = 0.7):
        """
        Args:
            n_vertices: Number of vertices
            sketch_manager: StreamingSketchManager
            n_communities: Number of communities
            ml_weight: ML weight in TCAO
        """
        self.n = n_vertices
        self.sketch = sketch_manager
        
        self.oracle = TCAOracle(sketch_manager, n_communities, ml_weight)
        
        self.partition = np.zeros(n_vertices, dtype=np.int32)
        self.assigned = np.zeros(n_vertices, dtype=bool)
        self.cut_edges = 0
        self.total_edges = 0
        
    def train(self, X_train: np.ndarray, y_train: np.ndarray):
        """Train oracle."""
        self.oracle.train(X_train, y_train)
        
    def process_edge(self, u: int, v: int):
        """Process edge using TCAO predictions."""
        self.total_edges += 1
        
        p_cut = self.oracle.predict(u, v)
        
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
        
    def get_approximation_ratio(self) -> float:
        """Get approximation ratio."""
        if self.total_edges == 0:
            return 0.0
        return self.cut_edges / self.total_edges
    
    def get_statistics(self) -> Dict[str, any]:
        """Get statistics."""
        return {
            "cut_edges": self.cut_edges,
            "total_edges": self.total_edges,
            "ratio": self.get_approximation_ratio(),
            **self.oracle.get_statistics()
        }
