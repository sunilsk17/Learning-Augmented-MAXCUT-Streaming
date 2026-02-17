"""
SAHOStreamer: Streaming wrapper for the Sparsity-Adaptive Hierarchical Oracle.

Integrates SAHOracle into the streaming process_edge pattern used by
the experiment framework.
"""

import numpy as np
from typing import Dict, Tuple
from saho_oracle import SAHOracle


class SAHOStreamer:
    """
    Streaming MAX-CUT algorithm using the Sparsity-Adaptive Hierarchical Oracle.
    
    Uses SAHOracle to adaptively select between hub model (GBM, 9 features)
    and peripheral model (LR, 5 features) based on vertex degree.
    """
    
    def __init__(self, n_vertices: int, sketch_manager):
        """
        Args:
            n_vertices: Number of vertices in graph
            sketch_manager: StreamingSketchManager instance
        """
        self.n = n_vertices
        self.sketch = sketch_manager
        
        self.oracle = SAHOracle(sketch_manager)
        
        self.partition = np.zeros(n_vertices, dtype=np.int32)
        self.assigned = np.zeros(n_vertices, dtype=bool)
        self.cut_edges = 0
        self.total_edges = 0
    
    def train(self, X_hub: np.ndarray, y_hub: np.ndarray,
              X_peripheral: np.ndarray, y_peripheral: np.ndarray):
        """
        Train the SAHO oracle with separate hub and peripheral data.
        
        Args:
            X_hub: Hub feature matrix (n_samples, 9)
            y_hub: Hub labels
            X_peripheral: Peripheral feature matrix (n_samples, 5)
            y_peripheral: Peripheral labels
        """
        self.oracle.train(X_hub, y_hub, X_peripheral, y_peripheral)
    
    def process_edge(self, u: int, v: int):
        """Process streaming edge using SAHO oracle predictions."""
        self.total_edges += 1
        
        # Get oracle prediction (automatically selects hub vs peripheral model)
        p_cut, model_type = self.oracle.predict(u, v)
        
        u_assigned = self.assigned[u]
        v_assigned = self.assigned[v]
        
        if not u_assigned and not v_assigned:
            if p_cut > 0.5:
                # Oracle says cut — assign to opposite sides
                self.partition[u] = 0
                self.partition[v] = 1
                self.cut_edges += 1
            else:
                # Oracle says same side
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
            # Both assigned — count if in cut
            if self.partition[u] != self.partition[v]:
                self.cut_edges += 1
    
    def get_approximation_ratio(self) -> float:
        """Get cut fraction = cut_edges / total_edges."""
        if self.total_edges == 0:
            return 0.0
        return self.cut_edges / self.total_edges
    
    def get_statistics(self) -> Dict[str, any]:
        """Get SAHO streaming statistics."""
        oracle_stats = self.oracle.get_statistics()
        return {
            "cut_edges": self.cut_edges,
            "total_edges": self.total_edges,
            "cut_fraction": self.get_approximation_ratio(),
            **oracle_stats
        }
