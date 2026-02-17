"""
Streaming sketches for efficient graph feature extraction.

Implements three core sketches:
1. DegreeSketch: O(n) space per-vertex degree tracking
2. L2GraphSketch: Count-Min + AMS sketch for approximate graph representation
3. TriangleSketch: Local triangle counting for clustering coefficient
"""

import numpy as np
from collections import defaultdict
from typing import Dict, Tuple, Set


class DegreeSketch:
    """
    Maintains exact per-vertex degrees in streaming fashion.
    Space: O(n) for n vertices.
    """
    
    def __init__(self, n_vertices: int):
        """
        Args:
            n_vertices: Maximum number of vertices expected
        """
        self.n = n_vertices
        self.degrees = np.zeros(n_vertices, dtype=np.int32)
        self.neighbors = defaultdict(set)  # For exact neighbor tracking
        
    def update(self, u: int, v: int):
        """
        Process edge (u, v) and update degrees.
        
        Args:
            u, v: Vertex IDs (0-indexed)
        """
        if u >= self.n or v >= self.n:
            raise ValueError(f"Vertex ID {max(u,v)} exceeds n_vertices={self.n}")
        
        # Only increment if this is a new edge
        if v not in self.neighbors[u]:
            self.degrees[u] += 1
            self.degrees[v] += 1
            self.neighbors[u].add(v)
            self.neighbors[v].add(u)
    
    def get_degree(self, u: int) -> int:
        """Get degree of vertex u."""
        return int(self.degrees[u])
    
    def get_neighbors(self, u: int) -> Set[int]:
        """Get neighbors of vertex u."""
        return self.neighbors[u]
    
    def get_degree_distribution(self) -> np.ndarray:
        """
        Get degree distribution histogram.
        Returns array where index i = count of vertices with degree i.
        """
        max_deg = int(np.max(self.degrees))
        hist = np.bincount(self.degrees, minlength=max_deg+1)
        return hist
    
    def get_statistics(self) -> Dict[str, float]:
        """Get summary statistics of degree distribution."""
        active_degrees = self.degrees[self.degrees > 0]
        if len(active_degrees) == 0:
            return {"mean": 0, "std": 0, "max": 0, "p50": 0, "p95": 0, "p99": 0}
        
        return {
            "mean": float(np.mean(active_degrees)),
            "std": float(np.std(active_degrees)),
            "max": float(np.max(active_degrees)),
            "p50": float(np.percentile(active_degrees, 50)),
            "p95": float(np.percentile(active_degrees, 95)),
            "p99": float(np.percentile(active_degrees, 99))
        }


class L2GraphSketch:
    """
    Count-Min Sketch for approximate edge queries and graph representation.
    Used for lightweight community detection on approximate graph.
    
    Space: O(w × d) where w=width, d=depth (typically w=1000, d=5)
    """
    
    def __init__(self, width: int = 1000, depth: int = 5, seed: int = 42):
        """
        Args:
            width: Width of Count-Min sketch
            depth: Depth (number of hash functions)
            seed: Random seed for hash functions
        """
        self.width = width
        self.depth = depth
        self.sketch = np.zeros((depth, width), dtype=np.int32)
        
        # Generate hash seeds
        np.random.seed(seed)
        self.hash_seeds = np.random.randint(0, 2**31, size=depth)
        
        # Track edges for approximate reconstruction
        self.edge_set = set()  # For small graphs, track exactly
        self.max_edges_exact = 10000  # Switch to sketch-only after this
        
    def _hash(self, u: int, v: int, hash_idx: int) -> int:
        """Hash function for edge (u,v) using hash function hash_idx."""
        # Ensure symmetric: hash(u,v) = hash(v,u)
        # Use Python int to avoid numpy overflow
        key = int(min(u, v)) * 1000000 + int(max(u, v))
        seed = int(self.hash_seeds[hash_idx])
        return ((key * seed) % 2147483647) % self.width
    
    def update(self, u: int, v: int):
        """Add edge (u,v) to sketch."""
        # Update sketch
        for d in range(self.depth):
            idx = self._hash(u, v, d)
            self.sketch[d, idx] += 1
        
        # Track exactly if small enough
        if len(self.edge_set) < self.max_edges_exact:
            edge = (min(u, v), max(u, v))
            self.edge_set.add(edge)
    
    def query(self, u: int, v: int) -> int:
        """
        Query estimated count of edge (u,v).
        Returns minimum across all hash functions (Count-Min estimate).
        """
        counts = []
        for d in range(self.depth):
            idx = self._hash(u, v, d)
            counts.append(self.sketch[d, idx])
        return min(counts)
    
    def has_edge(self, u: int, v: int, threshold: int = 1) -> bool:
        """Check if edge (u,v) likely exists (query >= threshold)."""
        return self.query(u, v) >= threshold
    
    def get_edges(self) -> Set[Tuple[int, int]]:
        """Get tracked edges (only if using exact mode)."""
        return self.edge_set


class TriangleSketch:
    """
    Approximate local triangle counting for clustering coefficient.
    
    For vertex u, estimates triangles = |{(v,w) : u~v, u~w, v~w}| / 2
    where ~ denotes edge.
    
    Space: O(n) for n vertices (stores per-vertex triangle counts)
    """
    
    def __init__(self, degree_sketch: DegreeSketch):
        """
        Args:
            degree_sketch: Reference to DegreeSketch for neighbor queries
        """
        self.degree_sketch = degree_sketch
        self.triangle_counts = defaultdict(int)
        
    def update(self, u: int, v: int):
        """
        Process edge (u,v) and update triangle counts.
        
        For each new edge (u,v), increment triangle count for u, v, 
        and all common neighbors.
        """
        # Get neighbors
        u_neighbors = self.degree_sketch.get_neighbors(u)
        v_neighbors = self.degree_sketch.get_neighbors(v)
        
        # Find common neighbors (forms triangles)
        common = u_neighbors & v_neighbors
        
        # Each common neighbor w forms triangle (u,v,w)
        for w in common:
            self.triangle_counts[u] += 1
            self.triangle_counts[v] += 1
            self.triangle_counts[w] += 1
    
    def get_triangle_count(self, u: int) -> int:
        """Get approximate number of triangles involving vertex u."""
        return self.triangle_counts[u]
    
    def get_clustering_coefficient(self, u: int) -> float:
        """
        Get clustering coefficient for vertex u.
        
        C(u) = (# triangles involving u) / (degree_u choose 2)
        Returns 0 if degree < 2.
        """
        deg = self.degree_sketch.get_degree(u)
        if deg < 2:
            return 0.0
        
        triangles = self.triangle_counts[u]
        max_triangles = deg * (deg - 1) / 2
        
        return min(1.0, triangles / max_triangles)
    
    def get_statistics(self) -> Dict[str, float]:
        """Get summary statistics of triangle counts."""
        if len(self.triangle_counts) == 0:
            return {"mean_triangles": 0, "mean_clustering": 0}
        
        vertices = list(self.triangle_counts.keys())
        clusterings = [self.get_clustering_coefficient(v) for v in vertices]
        
        return {
            "mean_triangles": float(np.mean(list(self.triangle_counts.values()))),
            "mean_clustering": float(np.mean(clusterings))
        }


class StreamingSketchManager:
    """
    Unified manager for all sketches.
    Processes stream and updates all sketches simultaneously.
    """
    
    def __init__(self, n_vertices: int, sketch_width: int = 1000, sketch_depth: int = 5):
        """
        Args:
            n_vertices: Maximum number of vertices
            sketch_width: Width for L2GraphSketch
            sketch_depth: Depth for L2GraphSketch
        """
        self.degree_sketch = DegreeSketch(n_vertices)
        self.l2_sketch = L2GraphSketch(width=sketch_width, depth=sketch_depth)
        self.triangle_sketch = TriangleSketch(self.degree_sketch)
        
        self.edges_processed = 0
        
    def update(self, u: int, v: int):
        """Process edge (u,v) and update all sketches."""
        self.degree_sketch.update(u, v)
        self.l2_sketch.update(u, v)
        self.triangle_sketch.update(u, v)
        self.edges_processed += 1
    
    def get_vertex_features(self, u: int) -> np.ndarray:
        """
        Extract feature vector for vertex u.
        
        Features: [degree, triangle_count, clustering_coeff]
        """
        deg = self.degree_sketch.get_degree(u)
        tri = self.triangle_sketch.get_triangle_count(u)
        cc = self.triangle_sketch.get_clustering_coefficient(u)
        
        return np.array([deg, tri, cc], dtype=np.float32)
    
    def get_edge_features(self, u: int, v: int) -> np.ndarray:
        """
        Extract feature vector for edge (u,v).
        
        Features: [deg_u, deg_v, |deg_u - deg_v|, tri_u, tri_v, cc_u, cc_v]
        """
        deg_u = self.degree_sketch.get_degree(u)
        deg_v = self.degree_sketch.get_degree(v)
        tri_u = self.triangle_sketch.get_triangle_count(u)
        tri_v = self.triangle_sketch.get_triangle_count(v)
        cc_u = self.triangle_sketch.get_clustering_coefficient(u)
        cc_v = self.triangle_sketch.get_clustering_coefficient(v)
        
        return np.array([
            deg_u, deg_v, abs(deg_u - deg_v),
            tri_u, tri_v,
            cc_u, cc_v
        ], dtype=np.float32)
    
    def get_all_statistics(self) -> Dict[str, any]:
        """Get statistics from all sketches."""
        return {
            "edges_processed": self.edges_processed,
            "degree_stats": self.degree_sketch.get_statistics(),
            "triangle_stats": self.triangle_sketch.get_statistics()
        }
