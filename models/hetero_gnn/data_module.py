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
        similarity_threshold=0.85,  # Added per schema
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
        # self.use_test_data = use_test_data # Removed: Always use test data
        self.sample_fraction = max(0.01, min(1.0, sample_fraction))  # Ensure between 0.01 and 1.0
        
        self.all_unique_bacteria_ids_str = [] # Will store all unique microbe IDs as strings
        self._temp_all_bacteria_for_fingerprint = set() # Temporary set to gather all bacteria IDs
        # Check that the ratios sum to 1 - No longer needed as we don't split train/val/test from one source
        # assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-5, "Train, val, and test ratios must sum to 1"
        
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
        self.num_global_metabolites = 0
        self.static_metabolite_fingerprints = {}
        
        # ESM embedding dimension (frozen) - will be inferred from loaded embeddings
        self.esm_dim = None
        
        # Pathway dimension for microbe features (from scores file, e.g., 80)
        self.microbe_pathway_score_dim = None 
        
        # Pathway node's own embedding dimension (learnable, e.g., 256)
        self.pathway_node_embedding_dim = 256 # As per blueprint for pathway node
        
        # Metabolite node's own embedding dimension (learnable, e.g., 128)
        self.metabolite_node_embedding_dim = 128 # As per blueprint for metabolite node
        
        # Total microbe feature dimension - will be computed after loading data
        self.microbe_feature_dim = None
        
        # Edge types for each stage - simplified to match model
        self.edge_types = {
            'ssl': [
                ('microbe', 'has', 'pathway'),
                ('pathway', 'rev_has', 'microbe'),
                ('microbe', 'sim', 'microbe'),
                ('microbe', 'prod', 'metabolite'),
                ('metabolite', 'rev_prod', 'microbe'),
                ('metabolite', 'cons', 'microbe'),
                ('microbe', 'rev_cons', 'metabolite')
            ],
            'supervised': [
                ('microbe', 'has', 'pathway'),
                ('pathway', 'rev_has', 'microbe'),
                ('microbe', 'sim', 'microbe'),
                ('microbe', 'prod', 'metabolite'),
                ('metabolite', 'rev_prod', 'microbe'),
                ('metabolite', 'cons', 'microbe'),
                ('microbe', 'rev_cons', 'metabolite')
            ],
            'finetune': [
                ('microbe', 'has', 'pathway'),
                ('pathway', 'rev_has', 'microbe'),
                ('microbe', 'sim', 'microbe')
                # Metabolite related edges are excluded for finetune
            ],
            'inference': [
                ('microbe', 'has', 'pathway'),
                ('pathway', 'rev_has', 'microbe'),
                ('microbe', 'sim', 'microbe')
                # Metabolite related edges are excluded for inference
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
        
        
    def _load_pathway_scores(self, bacteria_ids_input_list):
        """Load pathway scores for microbe features.
        Returns log1p transformed pathway scores, with all NaNs forced to zero."""
        pathway_file = os.path.join(self.data_dir, "subsystem_scores_per_microbe_renamed_filtered.csv")
        
        # Load pathway data
        pathway_df = pd.read_csv(pathway_file)
        pathway_names = pathway_df['Pathways'].values
        pathway_scores_df = pathway_df.drop('Pathways', axis=1)
        pathway_scores_df.columns = [str(int(float(col))) for col in pathway_scores_df.columns]
        self.microbe_pathway_score_dim = len(pathway_names)

        # Initialize scores matrix
        matrix = np.zeros((len(bacteria_ids_input_list), self.microbe_pathway_score_dim),
                          dtype=float)

        for i, b_id in enumerate(bacteria_ids_input_list):
            if b_id in pathway_scores_df.columns:
                scores = pathway_scores_df[b_id].astype(float).values
                # **Zero out NaNs explicitly**
                scores = np.nan_to_num(scores, nan=0.0, posinf=0.0, neginf=0.0)
                # now filter tiny values if you still want:
                scores[np.abs(scores) < 1e-6] = 0.0
                matrix[i] = scores

        # log1p-transform
        matrix = np.log1p(matrix)
        return torch.tensor(matrix, dtype=torch.float)
    
    
    def _load_simulation_data(self):
        """Load simulation data from train/train_simulations_corrected.csv
        Format: bacteria1,bacteria2,bacteria1_biomass,bacteria2_biomass,metabolite_probs...
        """
        simulation_path = os.path.join(self.data_dir, "train/train_simulations_corrected.csv")
        print(f"Attempting to load simulation data from: {simulation_path}") # DEBUG
        
        if not os.path.exists(simulation_path):
            print(f"ERROR: Simulation data file not found at {simulation_path}") # DEBUG
            return pd.DataFrame(), [], []
        
        sim_data = pd.read_csv(simulation_path)
        print(f"Loaded simulation data: {len(sim_data)} rows before sampling.") # DEBUG
        
        if self.sample_fraction < 1.0:
            # Calculate number of samples to keep
            original_size = len(sim_data)
            num_samples = max(1, int(original_size * self.sample_fraction))
            
            # Sample the data
            sim_data = sim_data.sample(n=num_samples, random_state=42)
            
            if not hasattr(self, '_sampling_info_printed'):
                print(f"Using {self.sample_fraction:.1%} of simulation data ({num_samples}/{original_size} samples)")
                self._sampling_info_printed = True
        print(f"Simulation data after sampling: {len(sim_data)} rows.") # DEBUG
        
        if sim_data.empty:
            print("WARNING: sim_data DataFrame is empty after loading/sampling.") # DEBUG

        bacteria1_ids = sim_data['bacteria1'].values if 'bacteria1' in sim_data else []
        bacteria2_ids = sim_data['bacteria2'].values if 'bacteria2' in sim_data else []
        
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
    
    def _load_full_simulation_data_for_fingerprint(self):
        """Loads the full simulation data without sampling, specifically for fingerprint calculation."""
        simulation_path = os.path.join(self.data_dir, "train/train_simulations_corrected.csv")
        if not os.path.exists(simulation_path):
            print(f"Error: Full simulation data file not found for fingerprint: {simulation_path}")
            return pd.DataFrame(), [] # Return empty DataFrame and empty metabolite list
        
        sim_data_full = pd.read_csv(simulation_path)
        
        non_metabolite_cols = ['bacteria1', 'bacteria2', 'bacteria1_biomass', 'bacteria2_biomass']
        # Ensure metabolite_cols are sorted for consistent ordering if this list is used elsewhere for indexing
        metabolite_cols = sorted([col for col in sim_data_full.columns if col not in non_metabolite_cols])
        
        return sim_data_full, metabolite_cols

    def _clean_and_stringify_ids(self, id_list):
        """Helper to convert a list of IDs to string. Assumes IDs are numeric or numeric-like."""
        cleaned_ids = []
        for b_id in id_list:
            if pd.isna(b_id):
                continue
            # Direct conversion: float (for scientific notation) -> int -> str
            cleaned_ids.append(str(int(float(b_id))))
        return cleaned_ids

    def _gather_all_bacteria_ids(self):
        """Gathers all unique bacteria IDs from all relevant data sources."""
        # Load all relevant data sources to get a comprehensive list of bacteria IDs
        exp_data_df, exp_b_ids_raw, _ = self._load_experimental_data()
        sim_data_sampled_df, sim_b_ids_raw, _ = self._load_simulation_data()
        sim_data_full_df, _ = self._load_full_simulation_data_for_fingerprint()

        test_exp_data_df, test_exp_b_ids_raw, _ = self._load_test_experimental_data()
        test_sim_data_df, test_sim_b_ids_raw, _ = self._load_test_simulation_data()

        # Accumulate all IDs into a set to ensure uniqueness before cleaning
        all_ids_set = set()
        sources_to_process = [
            exp_b_ids_raw, sim_b_ids_raw, 
            test_exp_b_ids_raw, test_sim_b_ids_raw
        ]
        if not sim_data_full_df.empty:
            sources_to_process.extend([
                sim_data_full_df['bacteria1'].unique(),
                sim_data_full_df['bacteria2'].unique()
            ])
        if not test_sim_data_df.empty: # Ensure test simulation IDs are also included
            sources_to_process.extend([
                test_sim_data_df['bacteria1'].unique(),
                test_sim_data_df['bacteria2'].unique()
            ])

        for id_source in sources_to_process:
            for b_id in id_source:
                if pd.notna(b_id):
                    all_ids_set.add(str(int(float(b_id))))
        
        self.all_unique_bacteria_ids_str = sorted(list(all_ids_set))
        if not self.all_unique_bacteria_ids_str:
            print("Warning: No unique bacteria IDs found after gathering from all sources.")

    def _calculate_static_metabolite_fingerprints(self):
        """Calculates static metabolite fingerprints for all unique bacteria based on full simulation data."""
        print("Calculating static metabolite fingerprints...")
        
        # Ensure all unique bacteria IDs are gathered first
        if not self.all_unique_bacteria_ids_str:
            self._gather_all_bacteria_ids()

        if not self.all_unique_bacteria_ids_str:
            print("Warning: No unique bacteria IDs available. Cannot calculate fingerprints.")
            self.num_global_metabolites = 0
            self.static_metabolite_fingerprints = {}
            self.metabolite_list = [] 
            # Removed print("DEBUG DATAMODULE: _calculate_static_metabolite_fingerprints - sim_data_full is empty, self.metabolite_list set to [].")
            return

        sim_data_full, global_metabolite_list_names = self._load_full_simulation_data_for_fingerprint()

        if sim_data_full.empty:
            print("Warning: Full simulation data is empty. Cannot calculate metabolite fingerprints.")
            self.num_global_metabolites = 0
            self.static_metabolite_fingerprints = {}
            # Ensure metabolite_list is also empty if fingerprinting fails this way
            self.metabolite_list = [] 
            print("DEBUG DATAMODULE: _calculate_static_metabolite_fingerprints - sim_data_full is empty, self.metabolite_list set to [].")
            return

        self.metabolite_list = global_metabolite_list_names # Set the global list of metabolites
        # Removed print(f"DEBUG DATAMODULE: _calculate_static_metabolite_fingerprints - Loaded {len(global_metabolite_list_names)} global metabolite names. First 5: {global_metabolite_list_names[:5]}")
        self.num_global_metabolites = len(self.metabolite_list)
        metabolite_to_idx_map = {name: i for i, name in enumerate(self.metabolite_list)}

        # Use the pre-gathered self.all_unique_bacteria_ids_str
        num_all_bacteria = len(self.all_unique_bacteria_ids_str)
        microbe_id_to_row_idx = {b_id: i for i, b_id in enumerate(self.all_unique_bacteria_ids_str)}
        raw_fingerprints = np.zeros((num_all_bacteria, self.num_global_metabolites))

        for _, row in tqdm(sim_data_full.iterrows(), total=len(sim_data_full), desc="Processing fluxes for fingerprints"):
            b1_id_str = str(int(float(row['bacteria1'])))
            b2_id_str = str(int(float(row['bacteria2'])))

            b1_row_idx = microbe_id_to_row_idx.get(b1_id_str)
            b2_row_idx = microbe_id_to_row_idx.get(b2_id_str)

            for met_name, met_idx in metabolite_to_idx_map.items():
                flux = float(row[met_name])
                if flux == 0: continue

                # p_ij^m is flux when i is b1, j is b2.
                # Positive flux: b1 produces metabolite, b2 consumes it
                # Negative flux: b2 produces metabolite, b1 consumes it
                
                if b1_row_idx is not None: # microbe b1's role
                    if flux > 0: # b1 produces
                        raw_fingerprints[b1_row_idx, met_idx] += flux 
                    elif flux < 0: # b1 consumes (flux is neg, so b2 prod. for b1)
                        raw_fingerprints[b1_row_idx, met_idx] += flux # flux is already negative
                
                if b2_row_idx is not None: # microbe b2's role
                    if flux > 0: # b2 consumes (flux is pos, so b1 prod. for b2)
                        raw_fingerprints[b2_row_idx, met_idx] -= flux # b2 consumes, so -ve contribution to its net score
                    elif flux < 0: # b2 produces
                        raw_fingerprints[b2_row_idx, met_idx] -= flux # flux is neg, b2 prod is -flux, so add -flux to its net_score
        
        # Post-process: log-compress and normalize for each microbe
        for i in range(num_all_bacteria):
            net_score_vector = raw_fingerprints[i, :]
            processed_vector = np.sign(net_score_vector) * np.log1p(np.abs(net_score_vector))
            norm = np.linalg.norm(processed_vector)
            if norm > 1e-8:
                processed_vector /= norm
            else:
                processed_vector = np.zeros_like(processed_vector) # Avoid NaN for all-zero vectors
            
            microbe_id = self.all_unique_bacteria_ids_str[i]
            self.static_metabolite_fingerprints[microbe_id] = torch.tensor(processed_vector, dtype=torch.float32)
        
        print(f"Calculated {len(self.static_metabolite_fingerprints)} static metabolite fingerprints of dim {self.num_global_metabolites}.")

    def _create_bacteria_features(self, bacteria_ids_list_cleaned_strings):
        """Create features for bacteria nodes: ESM embedding + pathway scores + STATIC metabolite fingerprint.
        `bacteria_ids_list_cleaned_strings` must be the global list of unique, cleaned string IDs.
        """
        # Directory containing the ESM features
        embeddings_dir = os.path.join(self.data_dir, "embeddings")
        mapping_csv_path = os.path.join(self.data_dir, "anaerobic_strains_map.csv")
        
        # Input bacteria_ids_list_cleaned_strings is already the processed list of unique string IDs
        # No further processing needed for this list itself.
        bacteria_ids_str_for_processing = bacteria_ids_list_cleaned_strings
        
        # Create mapping from bacteria ID (already string) to index
        bacteria_id_to_idx = {b_id: idx for idx, b_id in enumerate(bacteria_ids_str_for_processing)}
        
        # Load pathway scores first (sets self.microbe_pathway_score_dim)
        # Pass the cleaned string ID list to _load_pathway_scores
        pathway_scores_for_microbes = self._load_pathway_scores(bacteria_ids_str_for_processing)
        
        if pathway_scores_for_microbes is None:
            # Pathway scores are essential for microbe features.
            print("CRITICAL ERROR: Pathway scores are missing (returned None from _load_pathway_scores), which are essential for microbe features. Raising ValueError.")
            raise ValueError("Pathway scores are missing or failed to load; cannot create complete microbe features.")
        
        # Load ESM embeddings to get dimension
        if os.path.exists(embeddings_dir) and os.path.exists(mapping_csv_path):
            embeddings_dict = self._load_esm_embeddings(mapping_csv_path, embeddings_dir)
        else:
            return None, None
        
        if self.esm_dim is None or self.microbe_pathway_score_dim is None or self.num_global_metabolites is None:
             raise ValueError("Critical dimensions (ESM, pathway score, or global metabolite count) not set before creating microbe features.")
        
        # The fingerprint dimension is self.num_global_metabolites
        self.microbe_feature_dim = self.esm_dim + self.microbe_pathway_score_dim + self.num_global_metabolites
        
        bacteria_features_np = np.zeros((len(bacteria_ids_str_for_processing), self.microbe_feature_dim), dtype=np.float32)
        
        # Fill in ESM embeddings
        loaded_count = 0
        for bacteria_id_str_key in bacteria_ids_str_for_processing: # Iterate over the cleaned string list
            # embeddings_dict keys are str(int(float(original_id)))
            # We assume bacteria_id_str_key is already in this canonical format
            if bacteria_id_str_key in embeddings_dict:
                idx = bacteria_id_to_idx[bacteria_id_str_key]
                bacteria_features_np[idx, :self.esm_dim] = embeddings_dict[bacteria_id_str_key]
                loaded_count += 1
        
        # Add pathway scores to the next section of the feature vector
        bacteria_features_np[:, self.esm_dim : self.esm_dim + self.microbe_pathway_score_dim] = pathway_scores_for_microbes.numpy()
        
        # Add pre-calculated static metabolite fingerprint
        fingerprint_start_idx = self.esm_dim + self.microbe_pathway_score_dim
        for i, b_id_str in enumerate(bacteria_ids_str_for_processing):
            if b_id_str in self.static_metabolite_fingerprints:
                bacteria_features_np[i, fingerprint_start_idx:] = self.static_metabolite_fingerprints[b_id_str].numpy()
            else:
                # This case should ideally not happen if all_unique_bacteria_ids_str was comprehensive
                print(f"Warning: No static metabolite fingerprint found for microbe ID {b_id_str}. Using zeros.")
                # Fingerprint part will remain zeros, which is a safe default.
        
        bacteria_features = torch.tensor(bacteria_features_np, dtype=torch.float32)
        return bacteria_features, bacteria_id_to_idx
    
    def _create_metabolite_features(self):
        """Create learnable embeddings for metabolite nodes - self.metabolite_node_embedding_dim (e.g., 128d)
           Uses Xavier uniform initialization.
        """
        # Removed print(f"DEBUG DATAMODULE: _create_metabolite_features called. Current len(self.metabolite_list): {len(self.metabolite_list)}")
        # if self.metabolite_list:
        #     Removed print(f"DEBUG DATAMODULE: _create_metabolite_features - First 5 metabolites in self.metabolite_list: {self.metabolite_list[:5]}")

        # self.metabolite_list is populated by _calculate_static_metabolite_fingerprints or _load_full_simulation_data_for_fingerprint
        # It represents the global list of all metabolite names from the simulation data.
        if not self.metabolite_list:
            # If there are truly no metabolites found globally from sim data, create an empty mapping and a 0-node feature tensor.
            # The model's Linear layer for metabolites will handle in_channels=0 if get_node_features reflects this.
            # However, get_node_features returns self.metabolite_node_embedding_dim which is fixed (e.g. 128).
            # So, the feature tensor should be (0, self.metabolite_node_embedding_dim)
            print("Warning: Global metabolite_list is empty. Creating 0-node metabolite features.")
            metabolite_name_to_idx = {}
            metabolite_features_tensor = torch.empty((0, self.metabolite_node_embedding_dim), dtype=torch.float32)
            # self.metabolite_dim (old) is now self.num_global_metabolites
            return metabolite_features_tensor, metabolite_name_to_idx
        
        metabolite_name_to_idx = {m_name: idx for idx, m_name in enumerate(self.metabolite_list)}
        
        metabolite_features_tensor = torch.empty(len(self.metabolite_list), self.metabolite_node_embedding_dim)
        torch.nn.init.xavier_uniform_(metabolite_features_tensor)
        # self.metabolite_dim was used for the number of metabolite types from sim data columns.
        # self.metabolite_node_embedding_dim is the feature dim of each metabolite node.
        
        return metabolite_features_tensor, metabolite_name_to_idx

    def _create_pathway_features(self, pathway_names):
        """Create learnable embeddings for pathway nodes - self.pathway_node_embedding_dim (e.g., 256d)
           Uses Xavier uniform initialization.
        """
        # Initialize learnable embeddings with Xavier uniform initialization
        pathway_features_tensor = torch.empty(len(pathway_names), self.pathway_node_embedding_dim)
        torch.nn.init.xavier_uniform_(pathway_features_tensor)
        # self.pathway_dim was being overwritten. Using self.pathway_node_embedding_dim for clarity.
        
        return pathway_features_tensor

    def _create_bacteria_similarity_edges(self, bacteria_features, threshold=None):
        """Create edges between similar bacteria based on cosine similarity of ONLY pathway score vectors."""
        if threshold is None:
            threshold = self.similarity_threshold
        
        if self.esm_dim is None or self.microbe_pathway_score_dim is None:
            raise ValueError("ESM or microbe pathway score dimensions not set for similarity calculation.")

        # Extract ONLY the pathway score portion of microbe features
        # pathway_scores are after ESM embeddings
        start_idx = self.esm_dim
        end_idx = self.esm_dim + self.microbe_pathway_score_dim
        pathway_score_vectors = bacteria_features[:, start_idx:end_idx]
        
        # # Replace any NaN values with 0 (should not happen if data is clean)
        # pathway_score_vectors = torch.nan_to_num(pathway_score_vectors, nan=0.0)
        
        # Convert to float32 for computations
        pathway_score_vectors = pathway_score_vectors.float()
        
        # Compute cosine similarity with epsilon in denominator to avoid division by zero
        norm = torch.norm(pathway_score_vectors, p=2, dim=1, keepdim=True)
        # Add small epsilon to avoid division by zero
        normalized_features = pathway_score_vectors / (norm + 1e-8)
        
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
        """Filter edges and attributes for the current stage, ensuring structural consistency."""
        # Enforce that sample_id must exist
        if not hasattr(data, 'sample_id') or data.sample_id is None:
            raise ValueError("Input graph is missing required 'sample_id'. This signals a data processing error.")

        new_filtered_data = HeteroData()

        # 1. Node Stores: Enforce required node features
        defined_node_types = ['microbe', 'pathway', 'metabolite']
        for node_type_key in defined_node_types:
            _ = new_filtered_data[node_type_key] # Ensure store exists in new graph
            dim = 0
            if node_type_key == 'microbe': dim = self.microbe_feature_dim or 0
            elif node_type_key == 'pathway': dim = self.pathway_node_embedding_dim or 0
            elif node_type_key == 'metabolite': dim = self.metabolite_node_embedding_dim or 0

            # For microbe and pathway, require .x to exist and be valid
            if node_type_key in ['microbe', 'pathway']:
                try:
                    source_x = data[node_type_key].x
                except (KeyError, AttributeError):
                    raise ValueError(f"Input graph {data.sample_id} is missing required node feature '.x' for node type '{node_type_key}'.")
                if source_x is None or not isinstance(source_x, torch.Tensor) or source_x.numel() == 0:
                    raise ValueError(f"Input graph {data.sample_id} has invalid or empty node feature '.x' for node type '{node_type_key}'.")
                new_filtered_data[node_type_key].x = source_x
            else: # metabolite
                # For metabolite nodes, handle differently based on stage
                if self.stage == 'finetune':
                    # During finetune, create empty metabolite store to avoid isolated nodes
                    new_filtered_data[node_type_key].x = torch.empty((0, dim), dtype=torch.float32)
                else:
                    # For other stages, keep metabolite nodes if they exist
                    try:
                        source_x = data[node_type_key].x
                        if source_x is not None:
                            new_filtered_data[node_type_key].x = source_x
                        else:
                            new_filtered_data[node_type_key].x = torch.empty((0, dim), dtype=torch.float32)
                    except (KeyError, AttributeError):
                        new_filtered_data[node_type_key].x = torch.empty((0, dim), dtype=torch.float32)

        # 2. Edge Stores: Only include edge types allowed for the current stage
        allowed_edge_types_for_stage = self.edge_types.get(self.stage, [])
        for edge_type in allowed_edge_types_for_stage:
            # look in data.edge_index_dict, not data
            if edge_type in data.edge_index_dict:
                new_filtered_data[edge_type].edge_index = data.edge_index_dict[edge_type]
                if edge_type in data.edge_attr_dict:
                    # Ensure edge_attr has at least 1 feature dimension if it has edges
                    # If it has 0 edges, its shape should be (0, num_features_for_that_edge_type) or (0,1) if scalar
                    current_edge_attr = data[edge_type].edge_attr
                    if current_edge_attr.numel() > 0 and current_edge_attr.ndim == 1:
                        new_filtered_data[edge_type].edge_attr = current_edge_attr.unsqueeze(-1) # [E] -> [E,1]
                    elif current_edge_attr.numel() == 0 and current_edge_attr.ndim == 2 and current_edge_attr.shape[1] == 0:
                        # It was (0,0), make it (0,1)
                        new_filtered_data[edge_type].edge_attr = torch.empty((0,1), dtype=current_edge_attr.dtype, device=current_edge_attr.device)
                    else:
                        new_filtered_data[edge_type].edge_attr = current_edge_attr
                else: # No edge_attr on source, create (0,1) for consistency if edge_index is also empty, or (E,1) if edges exist but no attr
                    num_edges_for_type = data[edge_type].edge_index.shape[1] if hasattr(data[edge_type], 'edge_index') else 0
                    new_filtered_data[edge_type].edge_attr = torch.empty((num_edges_for_type, 1), dtype=torch.float, device=data.device if hasattr(data, 'device') else torch.device('cpu'))
            else:
                new_filtered_data[edge_type].edge_index = torch.empty((2, 0), dtype=torch.long)
                new_filtered_data[edge_type].edge_attr = torch.empty((0, 1), dtype=torch.float) # Ensure [0,1] shape

        # Copy graph-level attributes (is_experimental, sample_id, etc.)
        if hasattr(data, 'is_experimental') and data.is_experimental is not None:
            new_filtered_data.is_experimental = data.is_experimental
        else:
            # Attempt to infer is_experimental from sample_id if attribute is missing
            # This is a fallback, ideally is_experimental is always present on input data obj
            if hasattr(data, 'sample_id') and isinstance(data.sample_id, str):
                if data.sample_id.startswith('exp_') or data.sample_id.startswith('test_exp_'):
                    new_filtered_data.is_experimental = torch.tensor([True])
                elif data.sample_id.startswith('sim_') or data.sample_id.startswith('test_sim_'):
                    new_filtered_data.is_experimental = torch.tensor([False])
                else:
                    raise ValueError(f"Input graph {data.sample_id} is missing 'is_experimental' and it cannot be inferred from sample_id.")
            else:
                 raise ValueError(f"Input graph {getattr(data, 'sample_id', 'UnknownSample')} is missing required 'is_experimental' attribute.")

        new_filtered_data.sample_id = data.sample_id

        # Target attributes - ensure all graphs have these attributes with consistent types
        target_attributes = [
            'metabolite_flux', 'microbe_presence', 'microbe_abundance', 
            'rank_indices', 'rank_targets',
            'metabolite_interaction_prob_target', 'original_metabolite_flux' # Added new targets
        ]
        for key in target_attributes:
            if hasattr(data, key) and getattr(data, key) is not None:
                setattr(new_filtered_data, key, getattr(data, key))
            else:
                # Default initializations for missing target attributes
                if key == 'rank_indices':
                    setattr(new_filtered_data, key, torch.empty((0, 2), dtype=torch.long))
                elif key == 'metabolite_flux' or key == 'original_metabolite_flux' or key == 'metabolite_interaction_prob_target':
                    # Determine expected length based on metabolite_name_to_idx if available on the graph
                    # or fall back to 0 if not (though metabolite_name_to_idx should be there now)
                    num_metabolites = 0
                    if hasattr(data, 'metabolite_name_to_idx') and data.metabolite_name_to_idx:
                        num_metabolites = len(data.metabolite_name_to_idx)
                    elif hasattr(self, 'metabolite_list') and self.metabolite_list: # Fallback to global list
                        num_metabolites = len(self.metabolite_list)
                    setattr(new_filtered_data, key, torch.zeros(num_metabolites, dtype=torch.float))
                elif key == 'microbe_presence' or key == 'microbe_abundance':
                    num_microbes = 0
                    if hasattr(data, 'bacteria_id_to_idx') and data.bacteria_id_to_idx:
                        num_microbes = len(data.bacteria_id_to_idx)
                    elif self.all_unique_bacteria_ids_str: # Fallback to global list
                        num_microbes = len(self.all_unique_bacteria_ids_str)
                    
                    if key == 'microbe_presence':
                        setattr(new_filtered_data, key, torch.zeros(num_microbes, dtype=torch.float))
                    else: # microbe_abundance is [N,1]
                        setattr(new_filtered_data, key, torch.zeros((num_microbes, 1), dtype=torch.float))
                else: # For rank_targets or any other unspecified
                    setattr(new_filtered_data, key, torch.zeros(0, dtype=torch.float))

        # Mapping dictionaries - these were correctly removed from HeteroData objects themselves
        # to prevent collation issues, but DataModule instance holds them.
        # No need to copy them to new_filtered_data here as attributes. 

        return new_filtered_data


    def _create_pathway_edges(self, bacteria_ids_list, threshold: float = 1e-6):
        # 1) Get the (N_microbe × N_pathway) log1p-transformed score matrix:
        pathway_file = os.path.join(self.data_dir, "subsystem_scores_per_microbe_renamed_filtered.csv")
        pathway_df = pd.read_csv(pathway_file)
        pathway_names = pathway_df['Pathways'].values
        score_mat = self._load_pathway_scores(bacteria_ids_list)   # [N, P] float tensor 
        if score_mat is None:
            raise ValueError("Pathway scores failed to load.")

        # 2) Find all (microbe_idx, pathway_idx) pairs where score > threshold
        nz = torch.nonzero(score_mat > threshold, as_tuple=False)  # shape [E,2]
        if nz.numel() == 0:
            # no edges at all:
            empty_index = torch.zeros((2, 0), dtype=torch.long)
            empty_attr  = torch.zeros((0,),    dtype=torch.float)
            return {
                ('microbe','has','pathway'):      empty_index,
                ('pathway','rev_has','microbe'):  empty_index.clone(),
            }, {
                ('microbe','has','pathway'):      empty_attr,
                ('pathway','rev_has','microbe'):  empty_attr.clone(),
            },  # (and your pathway_names list if you return it here)
        
        # 3) Split into source/target, and mirror for the reverse relation
        microbe_idx = nz[:,0]
        pathway_idx = nz[:,1]
        edge_index = torch.stack([microbe_idx, pathway_idx], dim=0)        # [2, E]
        edge_attr  = score_mat[microbe_idx, pathway_idx]                  # [E]

        # reverse edges
        rev_edge_index = torch.stack([pathway_idx, microbe_idx], dim=0)
        rev_edge_attr  = edge_attr.clone()

        return {
            ('microbe','has','pathway'):      edge_index,
            ('pathway','rev_has','microbe'):  rev_edge_index,
        }, {
            ('microbe','has','pathway'):      edge_attr,
            ('pathway','rev_has','microbe'):  rev_edge_attr,
        }, pathway_names  



    def _create_interaction_edges(self, sim_data, bacteria_id_to_idx, metabolite_name_to_idx):
        """Create distinct forward and reverse interaction edges based on simulation data.
           Attributes are log1p(+p) as per blueprint.
        """
        interaction_edge_dict = {}
        interaction_attr_dict = {}

        # Initialize lists for all 4 distinct edge types
        m_prod_met_edges, m_prod_met_attrs = [], []
        met_revprod_m_edges, met_revprod_m_attrs = [], []
        met_cons_m_edges, met_cons_m_attrs = [], []
        m_revcons_met_edges, m_revcons_met_attrs = [], []
        
        if sim_data is not None and not sim_data.empty and metabolite_name_to_idx:
            non_metabolite_cols = ['bacteria1', 'bacteria2', 'bacteria1_biomass', 'bacteria2_biomass']
            metabolite_cols = [col for col in sim_data.columns if col not in non_metabolite_cols]
            
            for _, row in sim_data.iterrows():
                b1_id_str = str(int(float(row['bacteria1'])))
                b2_id_str = str(int(float(row['bacteria2'])))
                
                if b1_id_str in bacteria_id_to_idx and b2_id_str in bacteria_id_to_idx:
                    b1_idx = bacteria_id_to_idx[b1_id_str]
                    b2_idx = bacteria_id_to_idx[b2_id_str]
                    
                    for met_col in metabolite_cols:
                        if met_col in metabolite_name_to_idx:
                            m_idx = metabolite_name_to_idx[met_col]
                            flux = row[met_col]
                            
                            if flux != 0:
                                log1p_abs_flux = torch.log1p(torch.tensor(abs(flux), dtype=torch.float))
                                
                                if flux > 0: # b1 produces, b2 consumes
                                    m_prod_met_edges.append([b1_idx, m_idx])
                                    m_prod_met_attrs.append(log1p_abs_flux)
                                    met_revprod_m_edges.append([m_idx, b1_idx])
                                    met_revprod_m_attrs.append(log1p_abs_flux)
                                
                                    met_cons_m_edges.append([m_idx, b2_idx])
                                    met_cons_m_attrs.append(log1p_abs_flux)
                                    m_revcons_met_edges.append([b2_idx, m_idx])
                                    m_revcons_met_attrs.append(log1p_abs_flux)
                                elif flux < 0: # b2 produces, b1 consumes
                                    m_prod_met_edges.append([b2_idx, m_idx])
                                    m_prod_met_attrs.append(log1p_abs_flux)
                                    met_revprod_m_edges.append([m_idx, b2_idx])
                                    met_revprod_m_attrs.append(log1p_abs_flux)
                                
                                    met_cons_m_edges.append([m_idx, b1_idx])
                                    met_cons_m_attrs.append(log1p_abs_flux)
                                    m_revcons_met_edges.append([b1_idx, m_idx])
                                    m_revcons_met_attrs.append(log1p_abs_flux)
                                
        # Store in dictionaries
        edge_definitions = [
            (('microbe', 'prod', 'metabolite'), m_prod_met_edges, m_prod_met_attrs),
            (('metabolite', 'rev_prod', 'microbe'), met_revprod_m_edges, met_revprod_m_attrs),
            (('metabolite', 'cons', 'microbe'), met_cons_m_edges, met_cons_m_attrs),
            (('microbe', 'rev_cons', 'metabolite'), m_revcons_met_edges, m_revcons_met_attrs)
        ]

        for etype, edges, attrs in edge_definitions:
            interaction_edge_dict[etype] = torch.tensor(edges, dtype=torch.long).t() if edges else torch.zeros((2,0), dtype=torch.long)
            interaction_attr_dict[etype] = torch.tensor(attrs, dtype=torch.float) if attrs else torch.zeros(0, dtype=torch.float)
        
        return interaction_edge_dict, interaction_attr_dict

    def _create_graphs(self):
        """Create heterogeneous graphs. Metabolite nodes/features only for simulation data/graphs."""
        # Initialize debug print counters
        if not hasattr(self, '_debug_create_graphs_counters'):
            self._debug_create_graphs_counters = {
                'bacteria_features': True,
                'pathway_features': True,
                'metabolite_features': True,
                'exp_graph': True,
                'sim_graph': True
            }

        # Load experimental and simulation dataframes first
        exp_data, _, _ = self._load_experimental_data()
        sim_data, _, _ = self._load_simulation_data()
        
        # Ensure all unique bacteria IDs are available (should be called in setup() already)
        if not self.all_unique_bacteria_ids_str:
            print("Warning: self.all_unique_bacteria_ids_str is empty in _create_graphs. Calling _gather_all_bacteria_ids().")
            self._gather_all_bacteria_ids()
            if not self.all_unique_bacteria_ids_str:
                raise ValueError("Cannot proceed with graph creation: No unique bacteria IDs found.")
        
        # Use the globally determined unique string IDs for creating features
        bacteria_features, bacteria_id_to_idx = self._create_bacteria_features(self.all_unique_bacteria_ids_str)
        # Removed DEBUG_CREATE_GRAPHS: Initial bacteria_features shape and debug counter

        # Pathway setup is common to all graphs
        pathway_edge_dict, pathway_attr_dict, pathway_names = self._create_pathway_edges(self.all_unique_bacteria_ids_str)
        pathway_features = self._create_pathway_features(pathway_names)
        # Removed DEBUG_CREATE_GRAPHS: Initial pathway_features shape and debug counter

        pathway_name_to_idx = {name: idx for idx, name in enumerate(pathway_names)}
        similar_to_edges, similar_to_weights = self._create_bacteria_similarity_edges(bacteria_features)
        
        # Metabolite setup - features are global, but interaction edges will be per-sample for sim data
        metabolite_features, metabolite_name_to_idx = (None, None)
        if not self.metabolite_list: # Ensure metabolite_list is populated (should be by setup)
             self._calculate_static_metabolite_fingerprints()
        if self.metabolite_list:
            metabolite_features, metabolite_name_to_idx = self._create_metabolite_features()

        graphs = []
        # Process experimental data 
        if exp_data is not None and not exp_data.empty:
            for idx, row in exp_data.iterrows():
                data = HeteroData()
                data["microbe"].x = bacteria_features
                data["pathway"].x = pathway_features
                _ = data['metabolite'] 
                data["metabolite"].x = torch.empty((0, self.metabolite_node_embedding_dim), dtype=torch.float32)
                for etype, val in pathway_edge_dict.items(): data[etype].edge_index = val
                for etype, val in pathway_attr_dict.items(): data[etype].edge_attr = val
                
                # Conditionally add similarity edges based on stage
                if similar_to_edges.size(1) > 0:
                    data["microbe", "sim", "microbe"].edge_index = similar_to_edges
                    data["microbe", "sim", "microbe"].edge_attr = similar_to_weights
                
                data.is_experimental = torch.tensor([True]); data.sample_id = f"exp_{idx}"
                single_exp_data = pd.DataFrame([row]); single_exp_data.index = [idx]
                # Exp data typically doesn't have sim-style interaction edges/fluxes; _add_target_data handles targets.
                # Pass the global metabolite_name_to_idx for consistent target vector sizing.
                data = self._add_target_data(data, single_exp_data, None, bacteria_id_to_idx, metabolite_name_to_idx)
                if metabolite_name_to_idx: data.metabolite_name_to_idx = metabolite_name_to_idx
                graphs.append(data)
        
        # Process simulation data
        if sim_data is not None and not sim_data.empty:
            for idx, row in sim_data.iterrows():
                data = HeteroData()
                data["microbe"].x = bacteria_features
                data["pathway"].x = pathway_features
                if metabolite_features is not None: data["metabolite"].x = metabolite_features
                else: _ = data['metabolite']; data["metabolite"].x = torch.empty((0, self.metabolite_node_embedding_dim), dtype=torch.float32)
                
                for etype, val in pathway_edge_dict.items(): data[etype].edge_index = val
                for etype, val in pathway_attr_dict.items(): data[etype].edge_attr = val
                
                # Conditionally add similarity edges based on stage
                if similar_to_edges.size(1) > 0:
                    data["microbe", "sim", "microbe"].edge_index = similar_to_edges
                    data["microbe", "sim", "microbe"].edge_attr = similar_to_weights

                # Create sample-specific interaction edges for this simulation row
                single_sim_row_df = pd.DataFrame([row]) # Pass as DataFrame for _create_interaction_edges
                sample_interaction_edge_dict, sample_interaction_attr_dict = ({}, {})
                if metabolite_name_to_idx: # Only if metabolites are defined globally
                    sample_interaction_edge_dict, sample_interaction_attr_dict = self._create_interaction_edges(
                        single_sim_row_df, bacteria_id_to_idx, metabolite_name_to_idx
                    )
                
                if metabolite_features is not None and metabolite_name_to_idx: # Redundant check, but safe
                    for etype, val in sample_interaction_edge_dict.items(): data[etype].edge_index = val
                    for etype, val in sample_interaction_attr_dict.items(): data[etype].edge_attr = val

                data.is_experimental = torch.tensor([False]); data.sample_id = f"sim_{idx}"
                data = self._add_target_data(data, None, single_sim_row_df, bacteria_id_to_idx, metabolite_name_to_idx)
                if metabolite_name_to_idx: data.metabolite_name_to_idx = metabolite_name_to_idx
                graphs.append(data)
        return graphs
    
    def _add_target_data(self, data, exp_data, sim_data, bacteria_id_to_idx, metabolite_name_to_idx):
        """Add target data. metabolite_name_to_idx can be None for experimental data.
           `bacteria_id_to_idx` is derived from self.all_unique_bacteria_ids_str.
        """
        # Initialize counters for logging one of each type
        if not hasattr(self, '_debug_exp_logged_count'): self._debug_exp_logged_count = 0
        if not hasattr(self, '_debug_sim_logged_count'): self._debug_sim_logged_count = 0

        num_bacteria = len(bacteria_id_to_idx)
        microbe_presence_target = torch.zeros(num_bacteria, dtype=torch.float)
        microbe_abundance_target = torch.zeros((num_bacteria, 1), dtype=torch.float) # Raw normalized abundances

        net_flux_len = len(metabolite_name_to_idx) if metabolite_name_to_idx else 0
        # Keep original signed flux if needed elsewhere, or for understanding directionality from source data
        original_metabolite_flux = torch.zeros(net_flux_len, dtype=torch.float)
        metabolite_interaction_prob_target = torch.zeros(net_flux_len, dtype=torch.float)


        true_abundances_for_ranking = {}

        if exp_data is not None and not exp_data.empty:
            row = exp_data.iloc[0]
            for col_name_raw in exp_data.columns:
                b_id_str_key = str(int(float(col_name_raw)))
                
                if b_id_str_key in bacteria_id_to_idx:
                    b_idx = bacteria_id_to_idx[b_id_str_key]
                    abundance_value = float(row[col_name_raw]) # This is assumed to be normalized [0,1]
                    true_abundances_for_ranking[b_idx] = abundance_value
                    microbe_presence_target[b_idx] = 1.0 if abundance_value > 1e-6 else 0.0 # Use a small threshold for presence
                    microbe_abundance_target[b_idx, 0] = torch.tensor(abundance_value)

        if sim_data is not None and not sim_data.empty:
            row = sim_data.iloc[0]
            b1_id_str_key = str(int(float(row['bacteria1'])))
            b2_id_str_key = str(int(float(row['bacteria2'])))
            
            b1_biomass = float(row['bacteria1_biomass']) # Assumed to be normalized [0,1] for consistency
            b2_biomass = float(row['bacteria2_biomass']) # Assumed to be normalized [0,1] for consistency

            if b1_id_str_key in bacteria_id_to_idx:
                b1_idx_val = bacteria_id_to_idx[b1_id_str_key]
                microbe_presence_target[b1_idx_val] = 1.0 if b1_biomass > 1e-6 else 0.0
                microbe_abundance_target[b1_idx_val, 0] = torch.tensor(b1_biomass)
                true_abundances_for_ranking[b1_idx_val] = b1_biomass
            if b2_id_str_key in bacteria_id_to_idx:
                b2_idx_val = bacteria_id_to_idx[b2_id_str_key]
                microbe_presence_target[b2_idx_val] = 1.0 if b2_biomass > 1e-6 else 0.0
                microbe_abundance_target[b2_idx_val, 0] = torch.tensor(b2_biomass)
                true_abundances_for_ranking[b2_idx_val] = b2_biomass

            if metabolite_name_to_idx: 
                current_original_flux_vector = torch.zeros(len(metabolite_name_to_idx), dtype=torch.float)
                non_metabolite_cols = ['bacteria1', 'bacteria2', 'bacteria1_biomass', 'bacteria2_biomass']
                metabolite_cols = [col for col in sim_data.columns if col not in non_metabolite_cols]
                
                for met_col in metabolite_cols:
                    if met_col in metabolite_name_to_idx:
                        m_idx = metabolite_name_to_idx[met_col]
                        flux_prob_val = float(row[met_col]) # Original signed probability
                        current_original_flux_vector[m_idx] = flux_prob_val
                
                original_metabolite_flux = current_original_flux_vector
                metabolite_interaction_prob_target = torch.abs(current_original_flux_vector)
            elif hasattr(data, 'sample_id'): # This means metabolite_name_to_idx was empty or None
                if self.stage == "supervised" and not hasattr(self, '_debug_no_met_map_printed'):
                    print(f"DEBUG _add_target_data (Supervised Stage - Test Sim Data Sample ID: {data.sample_id if hasattr(data, 'sample_id') else 'Unknown'}):")
                    print(f"  Metabolite_name_to_idx was empty or None. metabolite_interaction_prob_target will be zeros(0).")
                    self._debug_no_met_map_printed = True

        data.microbe_presence = microbe_presence_target 
        data.microbe_abundance = microbe_abundance_target # Now raw normalized abundance
        
        # Store both for clarity or future use if original signed flux is needed for other metrics
        data.original_metabolite_flux = original_metabolite_flux 
        data.metabolite_interaction_prob_target = metabolite_interaction_prob_target # Target for new flux head
        # Set data.metabolite_flux to the original signed flux values
        data.metabolite_flux = original_metabolite_flux 

        # --- Prepare data for Rank Hinge Loss ---
        # Blueprint: "max(0, margin - (ŷ_i-ŷ_j)) over ordered non-zero pairs, margin 0.1"
        # This implies target is always 1 if pair is (i,j) where true_i > true_j.
        rank_indices_list = []
        rank_targets_list = []
        
        present_microbe_indices = [idx for idx, abundance in true_abundances_for_ranking.items() if abundance > 0]
        
        if len(present_microbe_indices) >= 2:
            # Create all unique pairs of present microbes
            from itertools import combinations
            for idx_i, idx_j in combinations(present_microbe_indices, 2):
                true_i = true_abundances_for_ranking[idx_i]
                true_j = true_abundances_for_ranking[idx_j]
                
                if true_i > true_j:
                    rank_indices_list.append([idx_i, idx_j])
                    rank_targets_list.append(1.0) # Target = 1 means pred_i should be > pred_j
                elif true_j > true_i:
                    rank_indices_list.append([idx_j, idx_i]) # Order matters for MarginRankingLoss with target 1
                    rank_targets_list.append(1.0)
                # If true_i == true_j, we don't add them as there's no preference.

        if rank_indices_list:
            data.rank_indices = torch.tensor(rank_indices_list, dtype=torch.long)
            data.rank_targets = torch.tensor(rank_targets_list, dtype=torch.float)
        else:
            # Create empty tensors if no valid pairs
            data.rank_indices = torch.empty((0, 2), dtype=torch.long)
            data.rank_targets = torch.empty(0, dtype=torch.float)
        
        # --- Conditional Internal Debug Logging Block STARTS (for final checks & counter increment) ---
        # (Removed DataModule Internal debug logging for final checks)
        # --- Conditional Internal Debug Logging Block ENDS ---
        
        return data
    
    def prune_inactive_edges(self, data: HeteroData) -> HeteroData:
        # 1) figure out which microbes really _are_ in this sample:
        pres_mask = data.microbe_presence > 0  # boolean mask, size [num_microbes]

        # 2) which metabolites actually show up (prod or cons)?
        if hasattr(data, 'metabolite_interaction_prob_target'):
            met_mask = data.metabolite_interaction_prob_target > 0
        else:
            met_mask = torch.zeros(data.num_nodes_dict['metabolite'], dtype=torch.bool, device=data.device if hasattr(data, 'device') else torch.device('cpu'))

        # 3) which pathways are hit by _present_ microbes?
        #    look at your has‐pathway edges
        path_mask = torch.zeros(data.num_nodes_dict['pathway'], dtype=torch.bool, device=data.device if hasattr(data, 'device') else torch.device('cpu'))
        if ('microbe','has','pathway') in data.edge_index_dict:
            src, dst = data['microbe','has','pathway'].edge_index
            # only keep those edges where the microbe is present:
            keep_e = pres_mask[src]
            # mark the destination pathways
            path_mask[dst[keep_e]] = True

        # now loop over every edge‐type, mask away any edges
        # whose src or dst is “inactive”
        def make_mask(etype):
            src, dst = data[etype].edge_index
            if etype[0] == 'microbe':
                m_mask = pres_mask[src]
            elif etype[0] == 'pathway':
                m_mask = path_mask[src]
            else:  # metabolite
                m_mask = met_mask[src]

            if etype[2] == 'microbe':
                n_mask = pres_mask[dst]
            elif etype[2] == 'pathway':
                n_mask = path_mask[dst]
            else:
                n_mask = met_mask[dst]

            return m_mask & n_mask

        for etype, eidx in list(data.edge_index_dict.items()):
            mask = make_mask(etype)
            data[etype].edge_index = eidx[:, mask]
            if hasattr(data[etype], 'edge_attr'):
                data[etype].edge_attr = data[etype].edge_attr[mask]

        return data


    
    def setup(self, stage=None):
        """Setup datasets based on stage"""
        # Gather all unique bacteria IDs first, this populates self.all_unique_bacteria_ids_str
        if not self.all_unique_bacteria_ids_str:
            self._gather_all_bacteria_ids()

        # Calculate static metabolite fingerprints if not already done
        if not self.static_metabolite_fingerprints: 
            self._calculate_static_metabolite_fingerprints()
        
        # Create training graph dataset if not already created
        if self.graph_dataset is None:
            self.graph_dataset = self._create_graphs()
            # Apply filtering to each graph based on stage
            filtered_graphs = []
            for graph_idx, graph in enumerate(self.graph_dataset): 
                filtered_graph = self._filter_edges_for_stage(graph)
                filtered_graph = self.prune_inactive_edges(filtered_graph)
                filtered_graphs.append(filtered_graph)
            
            self.graph_dataset = filtered_graphs
        
        # Set up separate test data (now always used)
        test_graphs_all_types = self._create_test_graphs()
        
        # Filter edges on test graphs based on stage
        filtered_test_graphs_all_types = []
        for graph in test_graphs_all_types:
            filtered_graph = self._filter_edges_for_stage(graph)
            filtered_graph = self.prune_inactive_edges(filtered_graph)
            filtered_test_graphs_all_types.append(filtered_graph)
            
        # Set up datasets
        if self.train_dataset is None and self.val_dataset is None and self.test_dataset is None:
            # Filter training data based on stage
            if self.stage == 'ssl':
                self.train_dataset = self.graph_dataset
                if self.train_dataset:
                    # Removed DEBUG SSL print statements for brevity in this edit
                    pass # Original debug prints were here
            elif self.stage == 'supervised':
                # For supervised learning, use only simulation data from the main graph_dataset (training files)
                self.train_dataset = [g for g in self.graph_dataset if hasattr(g, 'is_experimental') and not g.is_experimental[0]]
                print(f"Supervised stage: Using {len(self.train_dataset)} simulation graphs for training (from training files)")
            elif self.stage in ['finetune', 'inference']:
                # For fine-tuning, use only experimental data from the main graph_dataset (training files)
                self.train_dataset = [g for g in self.graph_dataset if hasattr(g, 'is_experimental') and g.is_experimental[0]]
                print(f"{self.stage.capitalize()} stage: Using {len(self.train_dataset)} experimental graphs for training (from training files)")
            
            # Validation and testing ALWAYS use the dedicated test files, filtered by type based on stage
            if self.stage == 'supervised':
                self.val_dataset = [g for g in filtered_test_graphs_all_types if hasattr(g, 'is_experimental') and not g.is_experimental[0]]
                self.test_dataset = [g for g in filtered_test_graphs_all_types if hasattr(g, 'is_experimental') and not g.is_experimental[0]]
                print(f"Supervised stage: Using {len(self.val_dataset)} SIMULATION test graphs for validation (from test files)")
                print(f"Supervised stage: Using {len(self.test_dataset)} SIMULATION test graphs for testing (from test files)")
            elif self.stage in ['finetune', 'inference']:
                self.val_dataset = [g for g in filtered_test_graphs_all_types if hasattr(g, 'is_experimental') and g.is_experimental[0]]
                self.test_dataset = [g for g in filtered_test_graphs_all_types if hasattr(g, 'is_experimental') and not g.is_experimental[0]]
                print(f"{self.stage.capitalize()} stage: Using {len(self.val_dataset)} EXPERIMENTAL test graphs for validation (from test files)")
                print(f"{self.stage.capitalize()} stage: Using {len(self.test_dataset)} EXPERIMENTAL test graphs for testing (from test files)")
            elif self.stage == 'ssl':
                 self.val_dataset = filtered_test_graphs_all_types
                 self.test_dataset = filtered_test_graphs_all_types
                 print(f"SSL stage: Using {len(self.val_dataset)} (all types) test graphs for validation/testing (from test files)")
            else:
                print(f"Warning: Unknown stage '{self.stage}' for val/test data split. Defaulting to all test data.")
                self.val_dataset = filtered_test_graphs_all_types
                self.test_dataset = filtered_test_graphs_all_types
            
            # Removed the 'else' block for splitting training data, as self.use_test_data is effectively always True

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
        
        if self.microbe_feature_dim is None:
            print("Warning: microbe_feature_dim is None in get_node_features. Attempting to setup data module again.")
            # Ensure fingerprint calculation (which sets microbe_feature_dim) is triggered if needed
            if not self.static_metabolite_fingerprints:
                 self._calculate_static_metabolite_fingerprints() # Call directly if fingerprints not ready
            
            # Re-call _create_bacteria_features to set microbe_feature_dim if it wasn't set by _calculate_static_metabolite_fingerprints
            # This requires a dummy list of bacteria_ids. This path is unlikely if setup() works correctly.
            if self.microbe_feature_dim is None: 
                print("Trying to determine microbe_feature_dim by dummy feature creation...")
                # This part is tricky as _create_bacteria_features needs all_bacteria_ids
                # For now, rely on setup() to have populated microbe_feature_dim via _calculate_static_metabolite_fingerprints
                # and subsequent call in _create_graphs -> _create_bacteria_features
                pass # Avoid complex dummy creation here, should be set by normal setup flow

            if self.microbe_feature_dim is None:
                 raise ValueError("microbe_feature_dim could not be determined. Check data paths and fingerprint calculation.")

        return {
            'microbe': self.microbe_feature_dim,
            'pathway': self.pathway_node_embedding_dim, 
            'metabolite': self.metabolite_node_embedding_dim 
        }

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
        exp_data, exp_bacteria_ids, _ = self._load_test_experimental_data()
        sim_data, sim_bacteria_ids, _ = self._load_test_simulation_data() # Test sim data
        
        # Consolidate all unique bacteria IDs from test data sources
        # self.all_unique_bacteria_ids_str should already be populated by setup() from ALL data sources
        # For safety, we can re-ensure test bacteria are covered, but features should use the global list.
        # For now, assume self.all_unique_bacteria_ids_str from main setup is sufficient and used by _create_bacteria_features.
        # If not, _gather_all_bacteria_ids needs to be robustly called first in setup.
        
        # Use the globally defined bacteria features and mapping
        # These are based on self.all_unique_bacteria_ids_str populated in setup()
        if not self.all_unique_bacteria_ids_str: self._gather_all_bacteria_ids()
        bacteria_features, bacteria_id_to_idx = self._create_bacteria_features(self.all_unique_bacteria_ids_str)
        
        # Use the globally defined metabolite features and mapping
        # self.metabolite_list and self.num_global_metabolites are set by _calculate_static_metabolite_fingerprints
        # _create_metabolite_features uses self.metabolite_list
        if not self.metabolite_list: # Should have been set by _calculate_static_metabolite_fingerprints in setup
            print("CRITICAL WARNING: self.metabolite_list is empty in _create_test_graphs. Fingerprints might not have run or found metabolites.")
            # Attempt a fallback using test sim data, though less ideal
            if sim_data is not None and not sim_data.empty:
                non_metabolite_cols = ['bacteria1', 'bacteria2', 'bacteria1_biomass', 'bacteria2_biomass']
                self.metabolite_list = sorted([col for col in sim_data.columns if col not in non_metabolite_cols])
                print(f"Fallback: Derived metabolite_list from test sim_data, count: {len(self.metabolite_list)}")
            else:
                self.metabolite_list = [] # Ensure it's an empty list
        
        # This uses the (hopefully globally set) self.metabolite_list
        # to create features and the definitive metabolite_name_to_idx map
        global_metabolite_features, global_metabolite_name_to_idx = self._create_metabolite_features()
        
        interaction_edge_dict, interaction_attr_dict = ({}, {})
        if sim_data is not None and not sim_data.empty and global_metabolite_name_to_idx:
            # _create_interaction_edges uses the passed metabolite_name_to_idx to find relevant columns in sim_data
            interaction_edge_dict, interaction_attr_dict = self._create_interaction_edges(sim_data, bacteria_id_to_idx, global_metabolite_name_to_idx)

        pathway_edge_dict, pathway_attr_dict, pathway_names = self._create_pathway_edges(self.all_unique_bacteria_ids_str)
        pathway_features = self._create_pathway_features(pathway_names)
        # pathway_name_to_idx = {name: idx for idx, name in enumerate(pathway_names)} # Not attached to graph data anymore
        
        similar_to_edges, similar_to_weights = self._create_bacteria_similarity_edges(bacteria_features)
        
        graphs = []
        
        # Process experimental data (test set)
        if exp_data is not None and not exp_data.empty:
            for idx, row in exp_data.iterrows():
                data = HeteroData()
                data["microbe"].x = bacteria_features
                data["pathway"].x = pathway_features
                _ = data['metabolite']; data["metabolite"].x = torch.empty((0, self.metabolite_node_embedding_dim), dtype=torch.float32)
                for etype, val in pathway_edge_dict.items(): data[etype].edge_index = val
                for etype, val in pathway_attr_dict.items(): data[etype].edge_attr = val
                
                # Conditionally add similarity edges based on stage
                if similar_to_edges.size(1) > 0:
                    data["microbe", "sim", "microbe"].edge_index = similar_to_edges
                    data["microbe", "sim", "microbe"].edge_attr = similar_to_weights
                
                data.is_experimental = torch.tensor([True]); data.sample_id = f"test_exp_{idx}"
                single_exp_data = pd.DataFrame([row]); single_exp_data.index = [idx]
                data = self._add_target_data(data, single_exp_data, None, bacteria_id_to_idx, global_metabolite_name_to_idx)
                if global_metabolite_name_to_idx: data.metabolite_name_to_idx = global_metabolite_name_to_idx
                graphs.append(data)
        
        # Process test simulation data
        if sim_data is not None and not sim_data.empty:
            for idx, row in sim_data.iterrows():
                data = HeteroData()
                data["microbe"].x = bacteria_features
                data["pathway"].x = pathway_features
                if global_metabolite_features is not None: data["metabolite"].x = global_metabolite_features
                else: _ = data['metabolite']; data["metabolite"].x = torch.empty((0, self.metabolite_node_embedding_dim), dtype=torch.float32)
                
                for etype, val in pathway_edge_dict.items(): data[etype].edge_index = val
                for etype, val in pathway_attr_dict.items(): data[etype].edge_attr = val
                
                # Conditionally add similarity edges based on stage
                if similar_to_edges.size(1) > 0:
                    data["microbe", "sim", "microbe"].edge_index = similar_to_edges
                    data["microbe", "sim", "microbe"].edge_attr = similar_to_weights

                # Create sample-specific interaction edges for this test simulation row
                single_test_sim_row_df = pd.DataFrame([row])
                sample_interaction_edge_dict, sample_interaction_attr_dict = ({}, {})
                if global_metabolite_name_to_idx: # Use global map
                    sample_interaction_edge_dict, sample_interaction_attr_dict = self._create_interaction_edges(
                        single_test_sim_row_df, bacteria_id_to_idx, global_metabolite_name_to_idx
                    )

                if global_metabolite_features is not None and global_metabolite_name_to_idx:
                     for etype, val in sample_interaction_edge_dict.items(): data[etype].edge_index = val
                     for etype, val in sample_interaction_attr_dict.items(): data[etype].edge_attr = val

                data.is_experimental = torch.tensor([False]); data.sample_id = f"test_sim_{idx}"
                data = self._add_target_data(data, None, single_test_sim_row_df, bacteria_id_to_idx, global_metabolite_name_to_idx)
                if global_metabolite_name_to_idx: data.metabolite_name_to_idx = global_metabolite_name_to_idx
                graphs.append(data)
        return graphs
