"""
Data loaders for SNAP datasets: Email-Enron, Web-Google, Ottawa (Road Network).
"""

import numpy as np
from typing import Iterator, Tuple, Dict, List
import os
from pathlib import Path


class GraphStreamLoader:
    """Base class for graph stream loaders."""
    
    def __init__(self, filepath: str, shuffle: bool = False, seed: int = 42):
        """
        Args:
            filepath: Path to edge list file
            shuffle: Whether to shuffle edge order
            seed: Random seed for shuffling
        """
        self.filepath = filepath
        self.shuffle = shuffle
        self.seed = seed
        
        self.edges = []
        self._edge_set = set()  # For O(1) dedup
        self.n_vertices = 0
        self.n_edges = 0
        self.vertex_map = {}  # Map original IDs to 0-indexed
        self.reverse_map = {}  # Map 0-indexed back to original
        
        self._load_edges()
        
        if self.shuffle:
            np.random.seed(seed)
            np.random.shuffle(self.edges)
    
    def _load_edges(self):
        """Load edges from file. Override in subclasses if needed."""
        raise NotImplementedError
    
    def _add_edge(self, u: int, v: int):
        """
        Add edge to internal storage and update vertex mapping.
        
        Args:
            u, v: Original vertex IDs
        """
        # Skip self-loops
        if u == v:
            return
        
        # Map to 0-indexed
        if u not in self.vertex_map:
            new_id = len(self.vertex_map)
            self.vertex_map[u] = new_id
            self.reverse_map[new_id] = u
        
        if v not in self.vertex_map:
            new_id = len(self.vertex_map)
            self.vertex_map[v] = new_id
            self.reverse_map[new_id] = v
        
        u_idx = self.vertex_map[u]
        v_idx = self.vertex_map[v]
        
        # Store undirected edge (smaller index first)
        edge = (min(u_idx, v_idx), max(u_idx, v_idx))
        if edge not in self._edge_set:  # O(1) dedup
            self._edge_set.add(edge)
            self.edges.append(edge)
    
    def stream(self) -> Iterator[Tuple[int, int]]:
        """
        Stream edges one by one.
        
        Yields:
            (u, v): Edge tuple with 0-indexed vertex IDs
        """
        for u, v in self.edges:
            yield u, v
    
    def get_statistics(self) -> Dict[str, any]:
        """Get dataset statistics."""
        self.n_vertices = len(self.vertex_map)
        self.n_edges = len(self.edges)
        
        return {
            "n_vertices": self.n_vertices,
            "n_edges": self.n_edges,
            "density": 2 * self.n_edges / (self.n_vertices * (self.n_vertices - 1)) if self.n_vertices > 1 else 0,
            "avg_degree": 2 * self.n_edges / self.n_vertices if self.n_vertices > 0 else 0
        }
    
    def get_all_edges(self) -> List[Tuple[int, int]]:
        """Get all edges as list."""
        return self.edges.copy()


class EnronEmailLoader(GraphStreamLoader):
    """Loader for Email-Enron dataset."""
    
    def _load_edges(self):
        """Load Email-Enron edges from maildir structure."""
        maildir_path = Path(self.filepath) / "maildir"
        
        if not maildir_path.exists():
            raise FileNotFoundError(f"Email data not found at {maildir_path}")
        
        # Parse email interactions
        # Each mailbox represents a person, emails in sent_items indicate edge
        edge_set = set()
        
        for person_dir in maildir_path.iterdir():
            if not person_dir.is_dir():
                continue
            
            person_id = person_dir.name
            sent_dir = person_dir / "sent_items"
            
            if sent_dir.exists():
                for email_file in sent_dir.iterdir():
                    if email_file.is_file():
                        # Parse email headers to find recipients
                        try:
                            with open(email_file, 'r', encoding='utf-8', errors='ignore') as f:
                                for line in f:
                                    if line.startswith('To:') or line.startswith('Cc:'):
                                        # Extract recipient IDs
                                        recipients = line[3:].strip().split(',')
                                        for recipient in recipients:
                                            recipient = recipient.strip().split('@')[0]
                                            if recipient and recipient != person_id:
                                                # Create edge
                                                edge = tuple(sorted([person_id, recipient]))
                                                edge_set.add(edge)
                                    elif line == '\n':  # End of headers
                                        break
                        except Exception:
                            continue  # Skip problematic files
        
        # Convert to integer IDs
        for u, v in edge_set:
            # Use hash for consistent ID mapping
            u_id = hash(u) % 100000
            v_id = hash(v) % 100000
            self._add_edge(u_id, v_id)
        
        print(f"Loaded {len(self.edges)} edges from Email-Enron dataset")


class WebGoogleLoader(GraphStreamLoader):
    """Loader for Web-Google dataset."""
    
    def _load_edges(self):
        """Load Web-Google edges from edge list file."""
        if not os.path.exists(self.filepath):
            raise FileNotFoundError(f"Web-Google data not found at {self.filepath}")
        
        with open(self.filepath, 'r') as f:
            for line in f:
                line = line.strip()
                
                # Skip comments
                if line.startswith('#') or not line:
                    continue
                
                # Parse edge
                parts = line.split()
                if len(parts) >= 2:
                    try:
                        u = int(parts[0])
                        v = int(parts[1])
                        self._add_edge(u, v)
                    except ValueError:
                        continue
        
        print(f"Loaded {len(self.edges)} edges from Web-Google dataset")


class OttawaRoadLoader(GraphStreamLoader):
    """
    Loader for Ottawa road network dataset.
    
    Extracts a road intersection graph from centerline PNG images.
    Road pixels become edges between neighboring intersections/endpoints.
    """
    
    def __init__(self, dirpath: str, max_folders: int = 20, 
                 downsample: int = 4, **kwargs):
        """
        Args:
            dirpath: Path to Ottawa-Dataset directory containing folders 1-20
            max_folders: Maximum number of folders to process (for speed)
            downsample: Downsample factor for images (higher = faster, fewer edges)
        """
        self.dirpath = dirpath
        self.max_folders = max_folders
        self.downsample = downsample
        super().__init__(dirpath, **kwargs)
    
    def _load_edges(self):
        """Extract road graph from centerline PNG images."""
        if not os.path.exists(self.dirpath):
            raise FileNotFoundError(f"Ottawa dataset not found at {self.dirpath}")
        
        try:
            from PIL import Image
        except ImportError:
            # Fallback: generate synthetic road graph
            print("PIL not available, generating synthetic road network graph")
            self._generate_synthetic_road_graph()
            return
        
        global_vertex_offset = 0
        folders_processed = 0
        
        for i in range(1, 21):
            if folders_processed >= self.max_folders:
                break
                
            folder = Path(self.dirpath) / str(i)
            centerline_path = folder / "centerline.png"
            
            if not centerline_path.exists():
                continue
            
            try:
                # Load and downsample centerline image
                img = Image.open(centerline_path).convert('L')
                w, h = img.size
                new_w, new_h = w // self.downsample, h // self.downsample
                img = img.resize((new_w, new_h), Image.NEAREST)
                
                pixels = np.array(img)
                
                # Road pixels are typically dark (< 128) on white background
                # or white on dark background - detect which
                mean_val = pixels.mean()
                if mean_val > 128:
                    road_mask = pixels < 128  # Dark roads on light bg
                else:
                    road_mask = pixels > 128  # Light roads on dark bg
                
                # Extract graph: each road pixel is connected to adjacent road pixels
                road_coords = np.argwhere(road_mask)
                
                if len(road_coords) == 0:
                    continue
                
                # Create coordinate-to-vertex mapping
                coord_to_vertex = {}
                for idx, (r, c) in enumerate(road_coords):
                    vertex_id = global_vertex_offset + idx
                    coord_to_vertex[(r, c)] = vertex_id
                
                # Connect adjacent road pixels (4-connectivity)
                for r, c in road_coords:
                    current = coord_to_vertex[(r, c)]
                    for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                        nr, nc = r + dr, c + dc
                        if (nr, nc) in coord_to_vertex:
                            neighbor = coord_to_vertex[(nr, nc)]
                            self._add_edge(current, neighbor)
                
                global_vertex_offset += len(road_coords)
                folders_processed += 1
                print(f"  Folder {i}: {len(road_coords)} road pixels, "
                      f"{len(self.edges)} edges so far")
                
            except Exception as e:
                print(f"  Folder {i}: Error - {e}")
                continue
        
        if len(self.edges) == 0:
            print("No edges extracted from images, using synthetic fallback")
            self._generate_synthetic_road_graph()
        else:
            print(f"Loaded {len(self.edges)} edges from Ottawa road network "
                  f"({folders_processed} image tiles)")
    
    def _generate_synthetic_road_graph(self):
        """Generate synthetic road-like graph as fallback."""
        # Create a grid graph (resembles road network)
        grid_size = 100  # 100x100 grid = 10K vertices
        
        for r in range(grid_size):
            for c in range(grid_size):
                v = r * grid_size + c
                # Horizontal edges
                if c + 1 < grid_size:
                    self._add_edge(v, v + 1)
                # Vertical edges
                if r + 1 < grid_size:
                    self._add_edge(v, v + grid_size)
                # Add some diagonal connections (road intersections)
                if r + 1 < grid_size and c + 1 < grid_size:
                    if np.random.random() < 0.15:  # 15% diagonal
                        self._add_edge(v, v + grid_size + 1)
        
        print(f"Generated synthetic road graph: {len(self.edges)} edges")


def load_dataset(name: str, data_paths: Dict[str, str], shuffle: bool = False, seed: int = 42) -> GraphStreamLoader:
    """
    Load dataset by name.
    
    Args:
        name: Dataset name ('enron', 'google', 'ottawa')
        data_paths: Dictionary mapping dataset names to file paths
        shuffle: Whether to shuffle edge order
        seed: Random seed
    
    Returns:
        GraphStreamLoader instance
    """
    name = name.lower()
    
    if name == 'enron':
        return EnronEmailLoader(data_paths['enron'], shuffle=shuffle, seed=seed)
    elif name == 'google':
        return WebGoogleLoader(data_paths['google'], shuffle=shuffle, seed=seed)
    elif name == 'ottawa':
        return OttawaRoadLoader(data_paths['ottawa'], shuffle=shuffle, seed=seed)
    else:
        raise ValueError(f"Unknown dataset: {name}")


# Default dataset paths
DEFAULT_DATA_PATHS = {
    'enron': 'Dataset/Enron',           # Place Enron maildir here
    'google': 'Dataset/web-Google.txt', # SNAP web-Google edge list
    'ottawa': 'Ottawa-Dataset'          # Folders 1-20 with road tile images
}
