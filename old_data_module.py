import os
import torch
torch.set_float32_matmul_precision('medium')
import numpy as np
import pandas as pd
from torch_geometric.data import HeteroData
import pytorch_lightning as pl
from torch.utils.data import DataLoader, TensorDataset, random_split
from sklearn.model_selection import train_test_split
from tqdm import tqdm
import pickle
import torch_sparse
from pathlib import Path
import torch_geometric
from torch_geometric.loader import DataLoader as GeometricDataLoader
from sklearn.preprocessing import MinMaxScaler

class HeteroGraphDataModule(pl.LightningDataModule):
    def __init__(
        self, 
        data_dir, 
        batch_size=32, 
        num_workers=8, 
        stage="ssl",  # One of: "ssl", "supervised", "finetune", "inference"
        edge_drop=0.1,
        feature_mask=0.1,
        train_ratio=0.8,
        val_ratio=0.1,
        test_ratio=0.1,
        shuffle=True,
        similarity_threshold=0.3,  # Added per schema
        min_max_scale_edges=True,  # Added per schema
        include_metabolites_in_experimental=False,  # For inference options A/B
        use_test_data=True,  # Whether to use test data for validation and testing
        sample_fraction=1.0  # Fraction of simulation data to use (0.0-1.0)
    ):
        """Initialize the heterogeneous graph data module
        
        Args:
            data_dir: Directory containing the data files
            batch_size: Batch size for dataloaders
            num_workers: Number of workers for dataloaders
            stage: Training stage, one of "ssl", "supervised", "finetune", "inference"
            edge_drop: Probability of dropping an edge during training
            feature_mask: Probability of masking a feature during training
            train_ratio: Ratio of data to use for training
            val_ratio: Ratio of data to use for validation
            test_ratio: Ratio of data to use for testing
            shuffle: Whether to shuffle the data
            similarity_threshold: Threshold for similarity edges
            min_max_scale_edges: Whether to min-max scale edge attributes
            include_metabolites_in_experimental: Whether to include metabolites in experimental data for inference
            use_test_data: Whether to use separate test files for validation and testing
            sample_fraction: Fraction of simulation data to use (for quick tests)
        """
        super().__init__()
        self.data_dir = data_dir
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.stage = stage
        self.edge_drop = edge_drop
        self.feature_mask = feature_mask
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio
        self.shuffle = shuffle
        self.similarity_threshold = similarity_threshold
        self.min_max_scale_edges = min_max_scale_edges
        self.include_metabolites_in_experimental = include_metabolites_in_experimental
        self.use_test_data = use_test_data
        self.sample_fraction = max(0.01, min(1.0, sample_fraction))  # Ensure between 0.01 and 1.0
        
        # Check that the ratios sum to 1
        assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-5, "Train, val, and test ratios must sum to 1"
        
        # Initialize for later
        self.graph_dataset = None
        self.train_dataset = None
        self.val_dataset = None
        self.test_dataset = None
        self.node_features = None
        self.edge_scalers = {}  # For min-max scaling edge attributes
        
        # Map to store features
        self.bacteria_features = {}
        self.metabolite_features = {}
        self.pathway_features = {}
        self.metabolite_list = []
        
        # ESM embedding dimension (frozen) - will be inferred from loaded embeddings
        self.esm_dim = None
        
        # Pathway dimension - will be inferred from pathway data
        self.pathway_dim = None
        
        # Metabolite dimension - will be inferred from simulation data
        self.metabolite_dim = None
        
        # Total microbe feature dimension - will be computed after loading data
        self.microbe_feature_dim = None
        
        # Edge types for each stage - simplified to match model
        self.edge_types = {
            'ssl': [
                ('microbe', 'has', 'pathway'),
                ('microbe', 'sim', 'microbe'),
                ('microbe', 'prod', 'metabolite'),
                ('metabolite', 'cons', 'microbe')
            ],
            'supervised': [
                ('microbe', 'has', 'pathway'),
                ('microbe', 'sim', 'microbe'),
                ('microbe', 'prod', 'metabolite'),
                ('metabolite', 'cons', 'microbe')
            ],
            'finetune': [
                ('microbe', 'has', 'pathway'),
                ('microbe', 'sim', 'microbe')
            ],
            'inference': [
                ('microbe', 'has', 'pathway'),
                ('microbe', 'sim', 'microbe')
            ]
        }
    
    def prepare_data(self):
        # This method is called only once and on the global level
        # Download or prepare data if needed
        pass
    
    def _load_experimental_data(self):
        """Load experimental data from train_experimental_normalized.csv
        Format: experiment_name, bacteria1_abundance, bacteria2_abundance, ...
        """
        experimental_path = os.path.join(self.data_dir, "train/train_experimental_normalized.csv")
        
        if not os.path.exists(experimental_path):
            return pd.DataFrame(), [], []
        
        # Load normalized experimental data
        exp_data = pd.read_csv(experimental_path)
        
        # Drop experiment name column (first column)
        exp_data = exp_data.iloc[:, 1:]
        
        # Get bacteria IDs from column names
        bacteria_ids = exp_data.columns.values
        
        # Store which samples are experimental
        is_experimental = np.ones(len(exp_data), dtype=bool)
        
        return exp_data, bacteria_ids, is_experimental
    
    def _load_pathway_scores(self, bacteria_ids):
        """Load pathway scores and create pathway fingerprints
        Returns log1p transformed pathway scores after filtering low values
        """
        pathway_file = os.path.join(self.data_dir, "subsystem_scores_per_microbe_renamed_filtered.csv")
        if not os.path.exists(pathway_file):
            return None
            
        # Load pathway data
        pathway_df = pd.read_csv(pathway_file)
        
        # Get pathway names from the first column
        pathway_names = pathway_df['Pathways'].values
        
        # Remove the 'Pathways' column and convert to matrix
        pathway_scores = pathway_df.drop('Pathways', axis=1)
        
        # Update pathway dimension
        self.pathway_dim = len(pathway_names)
        
        # Initialize scores matrix
        pathway_scores_matrix = np.zeros((len(bacteria_ids), self.pathway_dim))
        
        # Fill in scores for each bacteria
        for i, bacteria_id in enumerate(bacteria_ids):
            if bacteria_id in pathway_scores.columns:
                # Get scores and convert to numpy array
                scores = pathway_scores[bacteria_id].values.astype(float)
                
                # Replace NaN with 0
                scores = np.nan_to_num(scores, nan=0.0)
                
                # Filter out low importance scores before log1p
                scores[scores < 1e-6] = 0
                
                # Apply log1p transform
                scores = np.log1p(scores)
                
                pathway_scores_matrix[i] = scores
        
        # Convert to tensor and check for NaN
        pathway_scores_tensor = torch.tensor(pathway_scores_matrix, dtype=torch.float)
        
        return pathway_scores_tensor
    
    def _load_simulation_data(self):
        """Load simulation data from train_simulations_corrected.csv
        Format: bacteria1,bacteria2,bacteria1_biomass,bacteria2_biomass,metabolite_probs...
        """
        simulation_path = os.path.join(self.data_dir, "train/train_simulations_corrected.csv")
        
        if not os.path.exists(simulation_path):
            return pd.DataFrame(), [], []
        
        # Load simulation data
        sim_data = pd.read_csv(simulation_path)
        
        # Apply sampling if sample_fraction < 1.0
        if self.sample_fraction < 1.0:
            # Calculate number of samples to keep
            original_size = len(sim_data)
            num_samples = max(1, int(original_size * self.sample_fraction))
            
            # Sample the data
            sim_data = sim_data.sample(n=num_samples, random_state=42)
            
            # Print information about sampling only once per run
            if not hasattr(self, '_sampling_info_printed'):
                print(f"Using {self.sample_fraction:.1%} of simulation data ({num_samples}/{original_size} samples)")
                self._sampling_info_printed = True
        
        # Extract bacteria IDs
        bacteria1_ids = sim_data['bacteria1'].values
        bacteria2_ids = sim_data['bacteria2'].values
        
        # Combine all unique bacteria IDs
        all_bacteria_ids = np.unique(np.concatenate([bacteria1_ids, bacteria2_ids]))
        
        # Store which samples are from simulation
        is_experimental = np.zeros(len(sim_data), dtype=bool)
        
        # Extract metabolite columns (excluding bacteria and biomass columns)
        non_metabolite_cols = ['bacteria1', 'bacteria2', 'bacteria1_biomass', 'bacteria2_biomass']
        metabolite_cols = [col for col in sim_data.columns if col not in non_metabolite_cols]
        
        # Update metabolite list and dimension
        self.metabolite_list = metabolite_cols
        self.metabolite_dim = len(metabolite_cols)
        
        return sim_data, all_bacteria_ids, is_experimental
    
    def _load_esm_embeddings(self, mapping_csv_path, embeddings_dir):
        """Load ESM embeddings for bacteria"""
        mapping = pd.read_csv(mapping_csv_path)
        mapping_dict = {str(int(float(row['ID']))): str(row['ncbiid']) 
                       for _, row in mapping.iterrows()}
        
        embeddings = {}
        embeddings_dir = Path(embeddings_dir)
        
        # Load first embedding to get dimension
        first_file = next(embeddings_dir.glob("uniprot_*.npy"))
        first_emb = np.load(first_file)
        self.esm_dim = first_emb.shape[0]
        
        for strain_id, ncbiid in mapping_dict.items():
            file_path = embeddings_dir / f"uniprot_{ncbiid}.npy"
            if file_path.exists():
                emb = np.load(file_path)
                embeddings[strain_id] = emb
        
        return embeddings
    
    def _create_bacteria_features(self, bacteria_ids):
        """Create features for bacteria nodes: ESM embedding + pathway scores + metabolite fingerprint
        Features: [ESM 2560 ‖ log1p(pathway_scores 80) ‖ metabolite fingerprint 64]
        """
        # Directory containing the ESM features
        embeddings_dir = os.path.join(self.data_dir, "embeddings")
        mapping_csv_path = os.path.join(self.data_dir, "anaerobic_strains_map.csv")
        
        # Convert all bacteria IDs to strings for consistent comparison
        bacteria_ids_str = [str(int(float(b_id))) for b_id in bacteria_ids]
        
        # Create mapping from bacteria ID to index
        bacteria_id_to_idx = {b_id: idx for idx, b_id in enumerate(bacteria_ids_str)}
        
        # Load pathway scores first to get dimension
        pathway_scores = self._load_pathway_scores(bacteria_ids_str)
        
        # Load ESM embeddings to get dimension
        if os.path.exists(embeddings_dir) and os.path.exists(mapping_csv_path):
            embeddings_dict = self._load_esm_embeddings(mapping_csv_path, embeddings_dir)
        else:
            return None, None
        
        # Create metabolite fingerprint - 64-dimensional features as specified in blueprint
        # This is a learnable embedding that's initialized randomly and will be learned during training
        metabolite_fingerprint_dim = 64
        
        # Calculate total feature dimension
        self.microbe_feature_dim = self.esm_dim + self.pathway_dim + metabolite_fingerprint_dim
        
        # Initialize features with zeros
        bacteria_features = np.zeros((len(bacteria_ids_str), self.microbe_feature_dim))
        
        # Fill in ESM embeddings (first self.esm_dim dimensions)
        loaded_count = 0
        for bacteria_id in bacteria_ids_str:
            if bacteria_id in embeddings_dict:
                idx = bacteria_id_to_idx[bacteria_id]
                bacteria_features[idx, :self.esm_dim] = embeddings_dict[bacteria_id]
                loaded_count += 1
        
        # Add pathway scores to the next section of the feature vector
        if pathway_scores is not None:
            bacteria_features[:, self.esm_dim:self.esm_dim+self.pathway_dim] = pathway_scores.numpy()
        
        # Add metabolite fingerprint (initialized randomly) - will be learned during training
        # Using a consistent random seed for reproducibility
        np.random.seed(42)
        bacteria_features[:, self.esm_dim+self.pathway_dim:] = np.random.randn(len(bacteria_ids_str), metabolite_fingerprint_dim) * 0.02
        
        # Convert to tensor with float32 (will be converted to bfloat16 later if needed)
        bacteria_features = torch.tensor(bacteria_features, dtype=torch.float32)
        
        return bacteria_features, bacteria_id_to_idx
    
    def _create_metabolite_features(self):
        """Create learnable embeddings for metabolites - 128d as specified in blueprint"""
        if not self.metabolite_list:
            return None, None
        
        # Create a mapping from metabolite name to index
        metabolite_name_to_idx = {m_name: idx for idx, m_name in enumerate(self.metabolite_list)}
        
        # Initialize learnable embeddings with small random values, 128d as in blueprint
        metabolite_features = torch.randn(len(self.metabolite_list), 128) * 0.02
        self.metabolite_dim = 128  # Update dimension to match blueprint
        
        return metabolite_features, metabolite_name_to_idx

    def _create_pathway_features(self, pathway_names):
        """Create learnable embeddings for pathways - 256d as specified in blueprint"""
        # Initialize learnable embeddings with small random values, use float32
        pathway_features = torch.randn(len(pathway_names), 256) * 0.02
        self.pathway_dim = 256  # Update dimension to match blueprint
        
        return pathway_features

    def _create_bacteria_similarity_edges(self, bacteria_features, threshold=None):
        """Create edges between similar bacteria based on cosine similarity of pathway vectors
        Uses ONLY the pathway fingerprint vectors for similarity calculation
        """
        if threshold is None:
            threshold = self.similarity_threshold
        
        # Extract pathway portion of features
        start_idx = self.esm_dim
        pathway_vectors = bacteria_features[:, start_idx:]
        
        # Replace any NaN values with 0
        pathway_vectors = torch.nan_to_num(pathway_vectors, nan=0.0)
        
        # Convert to float32 for computations
        pathway_vectors = pathway_vectors.float()
        
        # Compute cosine similarity with epsilon in denominator to avoid division by zero
        norm = torch.norm(pathway_vectors, p=2, dim=1, keepdim=True)
        # Add small epsilon to avoid division by zero
        normalized_features = pathway_vectors / (norm + 1e-8)
        
        # Compute pairwise similarities
        similarity_matrix = torch.mm(normalized_features, normalized_features.t())
        
        # Create mask for upper triangle (excluding diagonal)
        mask = torch.triu(torch.ones_like(similarity_matrix), diagonal=1).bool()
        
        # Get indices and values where similarity > threshold
        similar_pairs = torch.where(torch.logical_and(similarity_matrix > threshold, mask))
        similarity_values = similarity_matrix[similar_pairs]
        
        # Create edge index tensor
        if len(similar_pairs[0]) > 0:
            # Create forward edges
            similar_edges_forward = torch.stack([similar_pairs[0], similar_pairs[1]])
            
            # Create backward edges by swapping source and target
            similar_edges_backward = torch.stack([similar_pairs[1], similar_pairs[0]])
            
            # Combine forward and backward edges for bidirectional message flow
            similar_edges = torch.cat([similar_edges_forward, similar_edges_backward], dim=1)
            
            # Duplicate similarity values for backward edges
            similar_weights = torch.cat([similarity_values, similarity_values])
            
            # Ensure edge indices are Long (integer type) and weights are float
            similar_edges = similar_edges.long()
            similar_weights = similar_weights.float()
        else:
            similar_edges = torch.zeros((2, 0), dtype=torch.long)
            similar_weights = torch.zeros(0, dtype=torch.float)
        
        return similar_edges, similar_weights

    def _scale_edge_attributes(self, edge_attr_dict):
        """Min-max scale edge attributes to [0, 1] range if enabled"""
        if not self.min_max_scale_edges:
            return edge_attr_dict
            
        scaled_attr_dict = {}
        for edge_type, attr in edge_attr_dict.items():
            if edge_type not in self.edge_scalers:
                self.edge_scalers[edge_type] = MinMaxScaler()
                
            # Reshape for sklearn
            attr_2d = attr.view(-1, 1)
            scaled_attr = self.edge_scalers[edge_type].fit_transform(attr_2d)
            scaled_attr_dict[edge_type] = torch.from_numpy(scaled_attr.flatten())
            
        return scaled_attr_dict

    def _filter_edges_for_stage(self, data):
        """Filter edges based on current stage"""
        if self.stage in ['finetune', 'inference']:
            # Remove metabolite interaction edges for fine-tuning and inference
            edge_types_to_keep = [
                ('microbe', 'has', 'pathway'),
                ('microbe', 'sim', 'microbe')
            ]
            
            # Create new data object with filtered edges
            filtered_data = HeteroData()
            
            # Copy node features
            filtered_data['microbe'].x = data['microbe'].x
            filtered_data['pathway'].x = data['pathway'].x
            if self.include_metabolites_in_experimental:
                filtered_data['metabolite'].x = data['metabolite'].x
            
            # Copy only allowed edges
            for edge_type in edge_types_to_keep:
                if edge_type in data.edge_index_dict:
                    filtered_data[edge_type].edge_index = data[edge_type].edge_index
                    filtered_data[edge_type].edge_attr = data[edge_type].edge_attr
            
            # Copy all metadata and target info from the original data
            for key in data.keys():
                if key != 'microbe' and key != 'pathway' and key != 'metabolite' and not isinstance(key, tuple):
                    filtered_data[key] = data[key]
            
            return filtered_data
        
        return data

    def _create_pathway_edges(self, bacteria_ids):
        """Create edges between bacteria and pathways based on pathway scores
        Returns:
            pathway_edge_dict: Dictionary of edge indices for each edge type
            pathway_attr_dict: Dictionary of edge attributes for each edge type
            pathway_names: List of pathway names
        """
        pathway_file = os.path.join(self.data_dir, "subsystem_scores_per_microbe_renamed_filtered.csv")
        if not os.path.exists(pathway_file):
            raise FileNotFoundError(f"Pathway scores file not found at {pathway_file}")
            
        # Load pathway data
        pathway_df = pd.read_csv(pathway_file)
        
        # Get pathway names from the first column
        pathway_names = pathway_df['Pathways'].values
        
        # Remove the 'Pathways' column and convert to matrix
        pathway_scores = pathway_df.drop('Pathways', axis=1)
        
        # Convert bacteria IDs to strings for consistent comparison
        bacteria_ids = [str(int(float(b_id))) for b_id in bacteria_ids]
        
        # Create mappings
        bacteria_to_idx = {b_id: idx for idx, b_id in enumerate(bacteria_ids)}
        pathway_to_idx = {name: idx for idx, name in enumerate(pathway_names)}
        
        # Initialize edge lists
        has_edges_forward = []  # (microbe -> pathway)
        has_edges_backward = []  # (pathway -> microbe)
        has_attr_forward = []   # Edge attributes for forward edges
        has_attr_backward = []  # Edge attributes for backward edges
        
        # Create edges for each bacteria-pathway pair with score > 1e-6
        for bacteria_id in bacteria_ids:
            if bacteria_id in pathway_scores.columns:
                bacteria_idx = bacteria_to_idx[bacteria_id]
                scores = pathway_scores[bacteria_id].values
                
                # Find pathways with significant scores
                significant_pathways = np.where(scores > 1e-6)[0]
                
                for pathway_idx in significant_pathways:
                    score = scores[pathway_idx]
                    
                    # Forward edge (microbe -> pathway)
                    has_edges_forward.append([bacteria_idx, pathway_idx])
                    has_attr_forward.append(score)
                    
                    # Backward edge (pathway -> microbe) for bi-directional message flow
                    has_edges_backward.append([pathway_idx, bacteria_idx])
                    has_attr_backward.append(score)
        
        # Convert to tensors
        if has_edges_forward:
            # Stack forward and backward edges for bi-directional message flow
            # First convert to tensors
            has_edges_forward_tensor = torch.tensor(has_edges_forward, dtype=torch.long).t()
            has_edges_backward_tensor = torch.tensor(has_edges_backward, dtype=torch.long).t()
            
            # Concatenate forward and backward edge indices
            has_edges = torch.cat([has_edges_forward_tensor, has_edges_backward_tensor], dim=1)
            
            # Stack forward and backward edge attributes
            has_attr_forward_tensor = torch.tensor(has_attr_forward, dtype=torch.float)
            has_attr_backward_tensor = torch.tensor(has_attr_backward, dtype=torch.float)
            has_attr = torch.cat([has_attr_forward_tensor, has_attr_backward_tensor])
        else:
            has_edges = torch.zeros((2, 0), dtype=torch.long)
            has_attr = torch.zeros(0, dtype=torch.float)
        
        # Create edge dictionaries with bi-directional edges in a single edge_type
        pathway_edge_dict = {
            ('microbe', 'has', 'pathway'): has_edges
        }
        
        pathway_attr_dict = {
            ('microbe', 'has', 'pathway'): has_attr
        }
        
        return pathway_edge_dict, pathway_attr_dict, pathway_names

    def _create_interaction_edges(self, exp_data, sim_data, bacteria_id_to_idx, metabolite_name_to_idx):
        """Create edges between bacteria and metabolites based on simulation data
        Creates edges for:
        - microbe produces metabolite (prod)
        - metabolite consumed by microbe (cons)
        
        Edge direction is determined by the sign of the flux:
        - Positive flux: bacteria1 produces metabolite, bacteria2 consumes it
        - Negative flux: bacteria2 produces metabolite, bacteria1 consumes it
        
        Returns:
            interaction_edge_dict: Dictionary of edge indices for each edge type
            interaction_attr_dict: Dictionary of edge attributes for each edge type
        """
        # Initialize edge lists
        prod_edges_forward = []  # (microbe -> metabolite)
        prod_edges_backward = [] # (metabolite -> microbe) for reverse message flow
        cons_edges_forward = []  # (metabolite -> microbe)
        cons_edges_backward = [] # (microbe -> metabolite) for reverse message flow
        
        # Initialize edge attributes
        prod_attr_forward = []   # Production flux values
        prod_attr_backward = []  # Production flux values for reverse edges
        cons_attr_forward = []   # Consumption flux values
        cons_attr_backward = []  # Consumption flux values for reverse edges
        
        if sim_data is not None and len(sim_data) > 0:
            # Get metabolite columns (excluding bacteria and biomass columns)
            non_metabolite_cols = ['bacteria1', 'bacteria2', 'bacteria1_biomass', 'bacteria2_biomass']
            metabolite_cols = [col for col in sim_data.columns if col not in non_metabolite_cols]
            
            # Process each simulation row
            for _, row in sim_data.iterrows():
                bacteria1_id = str(int(float(row['bacteria1'])))
                bacteria2_id = str(int(float(row['bacteria2'])))
                
                if bacteria1_id in bacteria_id_to_idx and bacteria2_id in bacteria_id_to_idx:
                    b1_idx = bacteria_id_to_idx[bacteria1_id]
                    b2_idx = bacteria_id_to_idx[bacteria2_id]
                    
                    # Process each metabolite
                    for col in metabolite_cols:
                        if col in metabolite_name_to_idx:
                            m_idx = metabolite_name_to_idx[col]
                            flux = row[col]
                            
                            # Positive flux: bacteria1 produces, bacteria2 consumes
                            if flux > 0:
                                # Apply log1p transformation for numerical stability
                                log_flux = torch.log1p(torch.tensor(abs(flux)))
                                
                                # Production edge: microbe -> metabolite 
                                prod_edges_forward.append([b1_idx, m_idx])
                                prod_attr_forward.append(log_flux)
                                
                                # Reverse production edge: metabolite -> microbe (for message flow)
                                prod_edges_backward.append([m_idx, b1_idx])
                                prod_attr_backward.append(log_flux)
                                
                                # Consumption edge: metabolite -> microbe
                                cons_edges_forward.append([m_idx, b2_idx])
                                cons_attr_forward.append(log_flux)
                                
                                # Reverse consumption edge: microbe -> metabolite (for message flow)
                                cons_edges_backward.append([b2_idx, m_idx])
                                cons_attr_backward.append(log_flux)
                                
                            # Negative flux: bacteria2 produces, bacteria1 consumes
                            elif flux < 0:
                                flux_abs = abs(flux)
                                # Apply log1p transformation for numerical stability
                                log_flux = torch.log1p(torch.tensor(flux_abs))
                                
                                # Production edge: microbe -> metabolite
                                prod_edges_forward.append([b2_idx, m_idx])
                                prod_attr_forward.append(log_flux)
                                
                                # Reverse production edge: metabolite -> microbe (for message flow)
                                prod_edges_backward.append([m_idx, b2_idx])
                                prod_attr_backward.append(log_flux)
                                
                                # Consumption edge: metabolite -> microbe
                                cons_edges_forward.append([m_idx, b1_idx])
                                cons_attr_forward.append(log_flux)
                                
                                # Reverse consumption edge: microbe -> metabolite (for message flow)
                                cons_edges_backward.append([b1_idx, m_idx])
                                cons_attr_backward.append(log_flux)
                                
        # Convert to tensors
        if prod_edges_forward:
            # Convert production edges to tensors and combine forward/backward for bidirectional flow
            prod_forward_tensor = torch.tensor(prod_edges_forward, dtype=torch.long).t()
            prod_backward_tensor = torch.tensor(prod_edges_backward, dtype=torch.long).t()
            prod_edges = torch.cat([prod_forward_tensor, prod_backward_tensor], dim=1)
            
            # Convert production edge attributes to tensors and combine
            prod_attr_forward_tensor = torch.tensor(prod_attr_forward, dtype=torch.float)
            prod_attr_backward_tensor = torch.tensor(prod_attr_backward, dtype=torch.float)
            prod_attr = torch.cat([prod_attr_forward_tensor, prod_attr_backward_tensor])
            
            # Convert consumption edges to tensors and combine forward/backward for bidirectional flow
            cons_forward_tensor = torch.tensor(cons_edges_forward, dtype=torch.long).t()
            cons_backward_tensor = torch.tensor(cons_edges_backward, dtype=torch.long).t()
            cons_edges = torch.cat([cons_forward_tensor, cons_backward_tensor], dim=1)
            
            # Convert consumption edge attributes to tensors and combine
            cons_attr_forward_tensor = torch.tensor(cons_attr_forward, dtype=torch.float)
            cons_attr_backward_tensor = torch.tensor(cons_attr_backward, dtype=torch.float)
            cons_attr = torch.cat([cons_attr_forward_tensor, cons_attr_backward_tensor])
        else:
            # Create empty tensors if no edges
            prod_edges = torch.zeros((2, 0), dtype=torch.long)
            prod_attr = torch.zeros(0, dtype=torch.float)
            cons_edges = torch.zeros((2, 0), dtype=torch.long)
            cons_attr = torch.zeros(0, dtype=torch.float)
        
        # Create edge dictionaries with bidirectional edges in each type
        interaction_edge_dict = {
            ('microbe', 'prod', 'metabolite'): prod_edges,
            ('metabolite', 'cons', 'microbe'): cons_edges
        }
        
        interaction_attr_dict = {
            ('microbe', 'prod', 'metabolite'): prod_attr,
            ('metabolite', 'cons', 'microbe'): cons_attr
        }
        
        return interaction_edge_dict, interaction_attr_dict

    def _create_graphs(self):
        """Create heterogeneous graphs from the experimental and simulation data
        Returns a list of graphs, one for each experiment or simulation"""
        exp_data, exp_bacteria_ids, exp_is_experimental = self._load_experimental_data()
        sim_data, sim_bacteria_ids, sim_is_experimental = self._load_simulation_data()
        
        # Convert all bacteria IDs to strings to avoid type comparison issues
        exp_bacteria_ids = [str(int(float(id))) for id in exp_bacteria_ids]
        sim_bacteria_ids = [str(int(float(id))) for id in sim_bacteria_ids]
        
        # Combine bacteria IDs from both datasets
        all_bacteria_ids = np.unique(np.concatenate([exp_bacteria_ids, sim_bacteria_ids]))
        
        # Create features for bacteria and metabolites
        bacteria_features, bacteria_id_to_idx = self._create_bacteria_features(all_bacteria_ids)
        metabolite_features, metabolite_name_to_idx = self._create_metabolite_features()
        
        # Create pathway edges and get pathway list
        pathway_edge_dict, pathway_attr_dict, pathway_names = self._create_pathway_edges(all_bacteria_ids)
        
        # Create pathway features (initialize as learnable embeddings)
        pathway_features = torch.randn(len(pathway_names), self.pathway_dim, dtype=torch.bfloat16) * 0.02
        pathway_name_to_idx = {name: idx for idx, name in enumerate(pathway_names)}
        
        # Create similarity edges between bacteria
        similar_to_edges, similar_to_weights = self._create_bacteria_similarity_edges(bacteria_features)
        
        # List to store individual graphs
        graphs = []
        
        # Process experimental data - each row is a separate experiment
        if exp_data is not None and len(exp_data) > 0:
            for idx, row in exp_data.iterrows():
                # Create a new graph for this experiment
                data = HeteroData()
                
                # Add node features
                data["microbe"].x = bacteria_features
                data["metabolite"].x = metabolite_features
                data["pathway"].x = pathway_features
                
                # Add pathway edges - these are shared across all graphs
                for edge_type in pathway_edge_dict:
                    data[edge_type].edge_index = pathway_edge_dict[edge_type]
                    data[edge_type].edge_attr = pathway_attr_dict[edge_type]
                
                # Add similarity edges - these are shared across all graphs
                if similar_to_edges.size(1) > 0:
                    data["microbe", "sim", "microbe"].edge_index = similar_to_edges
                    data["microbe", "sim", "microbe"].edge_attr = similar_to_weights
                
                # Create a single-row DataFrame for this experiment
                single_exp_data = pd.DataFrame([row])
                single_exp_data.index = [idx]  # Preserve the original index
                
                # Track this sample as experimental
                data.is_experimental = torch.tensor([True])
                data.experiment_id = idx
                data.simulation_id = -1  # Set simulation_id to -1 for experimental data
                
                # Add target data specific to this experiment
                data = self._add_target_data(data, single_exp_data, None, bacteria_id_to_idx, metabolite_name_to_idx)
                
                # Store the id_to_idx mappings
                data.bacteria_id_to_idx = bacteria_id_to_idx
                data.metabolite_name_to_idx = metabolite_name_to_idx
                data.pathway_name_to_idx = pathway_name_to_idx
                
                # Add to list of graphs
                graphs.append(data)
        
        # Process simulation data - each row is a separate simulation
        if sim_data is not None and len(sim_data) > 0:
            for idx, row in sim_data.iterrows():
                # Create a new graph for this simulation
                data = HeteroData()
                
                # Add node features
                data["microbe"].x = bacteria_features
                data["metabolite"].x = metabolite_features
                data["pathway"].x = pathway_features
                
                # Add pathway edges - these are shared across all graphs
                for edge_type in pathway_edge_dict:
                    data[edge_type].edge_index = pathway_edge_dict[edge_type]
                    data[edge_type].edge_attr = pathway_attr_dict[edge_type]
                
                # Add similarity edges - these are shared across all graphs
                if similar_to_edges.size(1) > 0:
                    data["microbe", "sim", "microbe"].edge_index = similar_to_edges
                    data["microbe", "sim", "microbe"].edge_attr = similar_to_weights
                
                # Create a single-row DataFrame for this simulation
                single_sim_data = pd.DataFrame([row])
                single_sim_data.index = [idx]  # Preserve the original index
                
                # Track this sample as simulation
                data.is_experimental = torch.tensor([False])
                data.simulation_id = idx
                # Add experiment_id with -1 as default for simulation data
                data.experiment_id = -1
                
                # Add target data specific to this simulation
                data = self._add_target_data(data, None, single_sim_data, bacteria_id_to_idx, metabolite_name_to_idx)
                
                # Store the id_to_idx mappings
                data.bacteria_id_to_idx = bacteria_id_to_idx
                data.metabolite_name_to_idx = metabolite_name_to_idx
                data.pathway_name_to_idx = pathway_name_to_idx
                
                # Add to list of graphs
                graphs.append(data)
        
        # Add batch_size property to every graph for profiling
        for graph in graphs:
            graph.batch_size = 1
        
        return graphs
    
    def _add_target_data(self, data, exp_data, sim_data, bacteria_id_to_idx, metabolite_name_to_idx):
        """Add target data to the graph for supervised learning and fine-tuning
        
        Args:
            data: The graph data
            exp_data: Experimental data for a single experiment (can be None)
            sim_data: Simulation data for a single simulation (can be None)
            bacteria_id_to_idx: Dictionary mapping bacteria IDs to indices
            metabolite_name_to_idx: Dictionary mapping metabolite names to indices
            
        Returns:
            data: The updated graph data with target information
        """
        # Get total number of bacteria and metabolites
        num_bacteria = len(bacteria_id_to_idx)
        num_metabolites = len(metabolite_name_to_idx)
        
        # Create target matrices for metabolite presence (binary) and metabolite abundance (continuous values)
        # These will be used for traditional metabolite-based loss calculations
        metabolite_presence = torch.zeros((num_bacteria, num_metabolites), dtype=torch.float)
        metabolite_abundance = torch.zeros((num_bacteria, num_metabolites), dtype=torch.float)
        
        # Create target vectors for microbe presence and abundance (what we're really trying to predict)
        microbe_presence = torch.zeros((num_bacteria, 1), dtype=torch.float)
        microbe_abundance = torch.zeros((num_bacteria, 1), dtype=torch.float)
        
        # Create a matrix of flux values (initialized to zero)
        flux_matrix = torch.zeros((num_bacteria, num_bacteria, num_metabolites), dtype=torch.float)
        
        # For experimental data
        if exp_data is not None and len(exp_data) > 0:
            # Process the single row
            row = exp_data.iloc[0]
            
            # First column contains abundance values for each bacteria
            for col_idx, col_name in enumerate(exp_data.columns):
                if col_name in bacteria_id_to_idx:
                    bacteria_id = col_name
                    bacteria_idx = bacteria_id_to_idx[bacteria_id]
                    abundance_value = row[col_name]
                    
                    # Set microbe presence (1 if present, 0 otherwise)
                    microbe_presence[bacteria_idx, 0] = 1.0 if abundance_value > 0 else 0.0
                    
                    # Set microbe abundance (log-transformed)
                    microbe_abundance[bacteria_idx, 0] = torch.log1p(torch.tensor(float(abundance_value)))
            
            # For experimental data, create an M-dimensional zero tensor for flux
            # These flux values won't be used in loss calculation (handled by is_experimental flag)
            net_flux = torch.zeros(len(metabolite_name_to_idx), dtype=torch.float)
            data.metabolite_flux = net_flux
        
        # For simulation data
        if sim_data is not None and len(sim_data) > 0:
            # Process the single row
            row = sim_data.iloc[0]
            
            # Get the two bacteria in this simulation
            bacteria1_id = str(int(float(row['bacteria1'])))
            bacteria2_id = str(int(float(row['bacteria2'])))
            
            if bacteria1_id in bacteria_id_to_idx and bacteria2_id in bacteria_id_to_idx:
                b1_idx = bacteria_id_to_idx[bacteria1_id]
                b2_idx = bacteria_id_to_idx[bacteria2_id]
                
                # Set microbe presence to 1 for both bacteria
                microbe_presence[b1_idx, 0] = 1.0
                microbe_presence[b2_idx, 0] = 1.0
                
                # Set microbe abundance using biomass if available
                microbe_abundance[b1_idx, 0] = torch.log1p(torch.tensor(float(row['bacteria1_biomass'])))
                microbe_abundance[b2_idx, 0] = torch.log1p(torch.tensor(float(row['bacteria2_biomass'])))
                
                # Process metabolites
                non_metabolite_cols = ['bacteria1', 'bacteria2', 'bacteria1_biomass', 'bacteria2_biomass']
                metabolite_cols = [col for col in sim_data.columns if col not in non_metabolite_cols]
                
                # Initialize net flux vector (M-dimensional)
                net_flux = torch.zeros(len(metabolite_name_to_idx), dtype=torch.float)
                
                # Process each metabolite
                for col in metabolite_cols:
                    if col in metabolite_name_to_idx:
                        m_idx = metabolite_name_to_idx[col]
                        flux = row[col]
                        
                        # Add to net flux (keeping sign)
                        # Apply log1p while preserving sign
                        if flux != 0:
                            sign = 1 if flux > 0 else -1
                            net_flux[m_idx] = sign * torch.log1p(torch.tensor(abs(flux)))
                
                # Store the net flux vector
                data.metabolite_flux = net_flux
        
        # If neither experimental nor simulation data, initialize with zeros
        if not hasattr(data, 'metabolite_flux'):
            net_flux = torch.zeros(len(metabolite_name_to_idx), dtype=torch.float)
            data.metabolite_flux = net_flux
        
        # Add target data to the graph
        data.metabolite_presence = metabolite_presence
        data.metabolite_abundance = metabolite_abundance
        data.microbe_presence = microbe_presence
        data.microbe_abundance = microbe_abundance
        
        return data
    
    def setup(self, stage=None):
        """Setup datasets based on stage"""
        # Create training graph dataset if not already created
        if self.graph_dataset is None:
            self.graph_dataset = self._create_graphs()
            
            # Apply filtering to each graph based on stage
            filtered_graphs = []
            for graph in self.graph_dataset:
                filtered_graph = self._filter_edges_for_stage(graph)
                filtered_graphs.append(filtered_graph)
            
            self.graph_dataset = filtered_graphs
        
        # Set up separate test data if requested
        test_graphs = []
        if self.use_test_data:
            # Create separate test graphs
            test_graphs = self._create_test_graphs()
            
            # Filter edges on test graphs based on stage
            filtered_test_graphs = []
            for graph in test_graphs:
                filtered_graph = self._filter_edges_for_stage(graph)
                filtered_test_graphs.append(filtered_graph)
            
            test_graphs = filtered_test_graphs
            print(f"Using separate test data: {len(test_graphs)} test graphs loaded")
        else:
            print("Not using separate test data, will split training data")
            
        # Set up datasets
        if self.train_dataset is None and self.val_dataset is None and self.test_dataset is None:
            # Filter training data based on stage
            if self.stage == 'ssl':
                # For SSL, use all data (both experimental and simulation)
                self.train_dataset = self.graph_dataset
            elif self.stage == 'supervised':
                # For supervised learning, use only simulation data
                try:
                    # Try using is_experimental attribute
                    self.train_dataset = [g for g in self.graph_dataset if hasattr(g, 'is_experimental') and not g.is_experimental[0]]
                except Exception as e:
                    print(f"Warning: Error filtering supervised data: {e}")
                    # Fallback to using all data
                    self.train_dataset = self.graph_dataset
                print(f"Supervised stage: Using {len(self.train_dataset)} simulation graphs for training")
            elif self.stage in ['finetune', 'inference']:
                # For fine-tuning, use only experimental data
                try:
                    # Try using is_experimental attribute
                    self.train_dataset = [g for g in self.graph_dataset if hasattr(g, 'is_experimental') and g.is_experimental[0]]
                except Exception as e:
                    print(f"Warning: Error filtering finetune data: {e}")
                    # Fallback to using all data
                    self.train_dataset = self.graph_dataset
                print(f"Finetune stage: Using {len(self.train_dataset)} experimental graphs for training")
            
            # For validation and testing, set up based on use_test_data and stage
            if self.use_test_data:
                if self.stage in ['ssl', 'supervised']:
                    # For SSL and supervised stages with test data, use all test data for both validation and testing
                    self.val_dataset = test_graphs
                    self.test_dataset = test_graphs
                    print(f"Using {len(self.val_dataset)} test graphs for validation")
                    print(f"Using {len(self.test_dataset)} test graphs for testing")
                else:
                    # For fine-tuning and inference with test data, split test data by experimental/simulation
                    try:
                        val_graphs = [g for g in test_graphs if hasattr(g, 'is_experimental') and g.is_experimental[0]]
                        test_sim_graphs = [g for g in test_graphs if hasattr(g, 'is_experimental') and not g.is_experimental[0]]
                        
                        self.val_dataset = val_graphs
                        self.test_dataset = test_sim_graphs
                        
                        print(f"Using {len(self.val_dataset)} experimental test graphs for validation")
                        print(f"Using {len(self.test_dataset)} simulation test graphs for testing")
                    except Exception as e:
                        print(f"Warning: Error splitting test data: {e}")
                        # Split evenly
                        split_idx = len(test_graphs) // 2
                        val_graphs = test_graphs[:split_idx]
                        test_graphs = test_graphs[split_idx:]
                        
                        self.val_dataset = val_graphs
                        self.test_dataset = test_graphs
                        
                        print(f"Split test data evenly: {len(self.val_dataset)} for validation, {len(self.test_dataset)} for testing")
            else:
                # If not using separate test data, split the training data
                print("Splitting training data for validation and testing")
                train_size = int(len(self.train_dataset) * self.train_ratio / (self.train_ratio + self.val_ratio + self.test_ratio))
                val_size = int(len(self.train_dataset) * self.val_ratio / (self.train_ratio + self.val_ratio + self.test_ratio))
                test_size = len(self.train_dataset) - train_size - val_size
                
                # Split the dataset
                train_data, val_test_data = torch.utils.data.random_split(
                    self.train_dataset, 
                    [train_size, val_size + test_size],
                    generator=torch.Generator().manual_seed(42)
                )
                
                # Further split val_test_data into validation and test sets
                val_data, test_data = torch.utils.data.random_split(
                    val_test_data,
                    [val_size, test_size],
                    generator=torch.Generator().manual_seed(42)
                )
                
                # Update datasets
                self.train_dataset = train_data
                self.val_dataset = val_data
                self.test_dataset = test_data
                
                print(f"Split training data: {len(self.train_dataset)} for training, {len(self.val_dataset)} for validation, {len(self.test_dataset)} for testing")

    def train_dataloader(self):
        return GeometricDataLoader(self.train_dataset, batch_size=self.batch_size,
                                 shuffle=self.shuffle, num_workers=self.num_workers)
    
    def val_dataloader(self):
        return GeometricDataLoader(self.val_dataset, batch_size=self.batch_size,
                                 shuffle=False, num_workers=self.num_workers)
    
    def test_dataloader(self):
        return GeometricDataLoader(self.test_dataset, batch_size=self.batch_size,
                                 shuffle=False, num_workers=self.num_workers)
    
    def get_node_features(self):
        """Get node feature dimensions for the model"""
        if self.graph_dataset is None:
            self.setup()
        
        node_features = {
            'microbe': self.microbe_feature_dim,
            'pathway': self.pathway_dim,
            'metabolite': self.metabolite_dim
        }
        
        return node_features

    def get_batch_size(self):
        """Return the actual batch size being used"""
        return self.batch_size  # Return the original batch size for logging purposes

    def _load_test_experimental_data(self):
        """Load test experimental data from test_experimental_normalized.csv
        Format: experiment_name, bacteria1_abundance, bacteria2_abundance, ...
        """
        experimental_path = os.path.join(self.data_dir, "test/test_experimental_normalized.csv")
        
        if not os.path.exists(experimental_path):
            return pd.DataFrame(), [], []
        
        # Load normalized experimental data
        exp_data = pd.read_csv(experimental_path)
        
        # Drop experiment name column (first column)
        exp_data = exp_data.iloc[:, 1:]
        
        # Get bacteria IDs from column names
        bacteria_ids = exp_data.columns.values
        
        # Store which samples are experimental
        is_experimental = np.ones(len(exp_data), dtype=bool)
        
        return exp_data, bacteria_ids, is_experimental
    
    def _load_test_simulation_data(self):
        """Load test simulation data from test_simulations_corrected.csv
        Format: bacteria1,bacteria2,bacteria1_biomass,bacteria2_biomass,metabolite_probs...
        """
        simulation_path = os.path.join(self.data_dir, "test/test_simulations_corrected.csv")
        
        if not os.path.exists(simulation_path):
            return pd.DataFrame(), [], []
        
        # Load simulation data
        sim_data = pd.read_csv(simulation_path)
        
        # Apply sampling if sample_fraction < 1.0
        if self.sample_fraction < 1.0:
            # Calculate number of samples to keep
            original_size = len(sim_data)
            num_samples = max(1, int(original_size * self.sample_fraction))
            
            # Sample the data
            sim_data = sim_data.sample(n=num_samples, random_state=42)
            
            # We already printed sampling info in _load_simulation_data
        
        # Extract bacteria IDs
        bacteria1_ids = sim_data['bacteria1'].values
        bacteria2_ids = sim_data['bacteria2'].values
        
        # Combine all unique bacteria IDs
        all_bacteria_ids = np.unique(np.concatenate([bacteria1_ids, bacteria2_ids]))
        
        # Store which samples are from simulation
        is_experimental = np.zeros(len(sim_data), dtype=bool)
        
        # Extract metabolite columns (excluding bacteria and biomass columns)
        non_metabolite_cols = ['bacteria1', 'bacteria2', 'bacteria1_biomass', 'bacteria2_biomass']
        metabolite_cols = [col for col in sim_data.columns if col not in non_metabolite_cols]
        
        # Update metabolite list and dimension
        if not self.metabolite_list:  # Only update if not already set
            self.metabolite_list = metabolite_cols
            self.metabolite_dim = len(metabolite_cols)
        
        return sim_data, all_bacteria_ids, is_experimental
    
    def _create_test_graphs(self):
        """Create heterogeneous graphs from the test data, one per experiment/simulation"""
        exp_data, exp_bacteria_ids, exp_is_experimental = self._load_test_experimental_data()
        sim_data, sim_bacteria_ids, sim_is_experimental = self._load_test_simulation_data()
        
        # Convert all bacteria IDs to strings to avoid type comparison issues
        exp_bacteria_ids = [str(int(float(id))) for id in exp_bacteria_ids]
        sim_bacteria_ids = [str(int(float(id))) for id in sim_bacteria_ids]
        
        # Combine bacteria IDs from both datasets
        all_bacteria_ids = np.unique(np.concatenate([exp_bacteria_ids, sim_bacteria_ids]))
        
        # Create features for bacteria and metabolites using same method as training data
        bacteria_features, bacteria_id_to_idx = self._create_bacteria_features(all_bacteria_ids)
        metabolite_features, metabolite_name_to_idx = self._create_metabolite_features()
        
        # Create pathway edges and get pathway list
        pathway_edge_dict, pathway_attr_dict, pathway_names = self._create_pathway_edges(all_bacteria_ids)
        
        # Create pathway features (initialize as learnable embeddings)
        pathway_features = torch.randn(len(pathway_names), self.pathway_dim, dtype=torch.bfloat16) * 0.02
        pathway_name_to_idx = {name: idx for idx, name in enumerate(pathway_names)}
        
        # Create similarity edges between bacteria
        similar_to_edges, similar_to_weights = self._create_bacteria_similarity_edges(bacteria_features)
        
        # List to store individual graphs
        graphs = []
        
        # Process experimental data - each row is a separate experiment
        if exp_data is not None and len(exp_data) > 0:
            for idx, row in exp_data.iterrows():
                # Create a new graph for this experiment
                data = HeteroData()
                
                # Add node features
                data["microbe"].x = bacteria_features
                data["metabolite"].x = metabolite_features
                data["pathway"].x = pathway_features
                
                # Add pathway edges - these are shared across all graphs
                for edge_type in pathway_edge_dict:
                    data[edge_type].edge_index = pathway_edge_dict[edge_type]
                    data[edge_type].edge_attr = pathway_attr_dict[edge_type]
                
                # Add similarity edges - these are shared across all graphs
                if similar_to_edges.size(1) > 0:
                    data["microbe", "sim", "microbe"].edge_index = similar_to_edges
                    data["microbe", "sim", "microbe"].edge_attr = similar_to_weights
                
                # Create a single-row DataFrame for this experiment
                single_exp_data = pd.DataFrame([row])
                single_exp_data.index = [idx]  # Preserve the original index
                
                # Track this sample as experimental
                data.is_experimental = torch.tensor([True])
                data.experiment_id = idx
                
                # Add target data specific to this experiment
                data = self._add_target_data(data, single_exp_data, None, bacteria_id_to_idx, metabolite_name_to_idx)
                
                # Store the id_to_idx mappings
                data.bacteria_id_to_idx = bacteria_id_to_idx
                data.metabolite_name_to_idx = metabolite_name_to_idx
                data.pathway_name_to_idx = pathway_name_to_idx
                
                # Add to list of graphs
                graphs.append(data)
        
        # Process simulation data - each row is a separate simulation
        if sim_data is not None and len(sim_data) > 0:
            for idx, row in sim_data.iterrows():
                # Create a new graph for this simulation
                data = HeteroData()
                
                # Add node features
                data["microbe"].x = bacteria_features
                data["metabolite"].x = metabolite_features
                data["pathway"].x = pathway_features
                
                # Add pathway edges - these are shared across all graphs
                for edge_type in pathway_edge_dict:
                    data[edge_type].edge_index = pathway_edge_dict[edge_type]
                    data[edge_type].edge_attr = pathway_attr_dict[edge_type]
                
                # Add similarity edges - these are shared across all graphs
                if similar_to_edges.size(1) > 0:
                    data["microbe", "sim", "microbe"].edge_index = similar_to_edges
                    data["microbe", "sim", "microbe"].edge_attr = similar_to_weights
                
                # Create a single-row DataFrame for this simulation
                single_sim_data = pd.DataFrame([row])
                single_sim_data.index = [idx]  # Preserve the original index
                
                # Track this sample as simulation
                data.is_experimental = torch.tensor([False])
                data.simulation_id = idx
                # Add experiment_id with -1 as default for simulation data
                data.experiment_id = -1
                
                # Add target data specific to this simulation
                data = self._add_target_data(data, None, single_sim_data, bacteria_id_to_idx, metabolite_name_to_idx)
                
                # Store the id_to_idx mappings
                data.bacteria_id_to_idx = bacteria_id_to_idx
                data.metabolite_name_to_idx = metabolite_name_to_idx
                data.pathway_name_to_idx = pathway_name_to_idx
                
                # Add to list of graphs
                graphs.append(data)
        
        # Add batch_size property to every graph for profiling
        for graph in graphs:
            graph.batch_size = 1
            
        return graphs
