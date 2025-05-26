import pandas as pd
import torch
import re
import os

# Adjust this import based on your project structure
# Assuming test_data_module.py is at the root, and models is a subdirectory
from models.hetero_gnn.data_module import HeteroGraphDataModule

# --- Configuration ---
# Adjust if your script is elsewhere or data is in a different relative path
DATA_DIR = "data/" 
# STAGE_FOR_TESTING:
# 'ssl': Will process all graph types (exp & sim) with SSL edge rules.
# 'supervised': Will process all, but train_dataset will primarily contain simulation.
# 'finetune': Will process all, but train_dataset will primarily contain experimental.
# dm.graph_dataset after setup() will contain all graphs, filtered by STAGE_FOR_TESTING's edge rules.
STAGE_FOR_TESTING = 'ssl' 

def get_raw_experimental_sample(data_dir, sample_id_str):
    match = re.match(r"exp_(\d+)", sample_id_str)
    if not match:
        print(f"Could not parse experimental sample ID: {sample_id_str}")
        return None
    
    idx = int(match.group(1))
    file_path = os.path.join(data_dir, "train/train_experimental_normalized.csv")
    try:
        # Load only if needed, or cache if called multiple times
        if not hasattr(get_raw_experimental_sample, "df") or get_raw_experimental_sample.df is None:
            print(f"Loading raw experimental data from: {file_path}")
            get_raw_experimental_sample.df = pd.read_csv(file_path)
        return get_raw_experimental_sample.df.iloc[idx]
    except Exception as e:
        print(f"Error loading raw experimental sample {idx} from {file_path}: {e}")
        get_raw_experimental_sample.df = None # Reset cache on error
        return None
get_raw_experimental_sample.df = None # Initialize cache

def get_raw_simulation_sample(data_dir, sample_id_str):
    match = re.match(r"sim_(\d+)", sample_id_str)
    if not match:
        print(f"Could not parse simulation sample ID: {sample_id_str}")
        return None
        
    idx = int(match.group(1))
    file_path = os.path.join(data_dir, "train/train_simulations_corrected.csv")
    try:
        if not hasattr(get_raw_simulation_sample, "df") or get_raw_simulation_sample.df is None:
            print(f"Loading raw simulation data from: {file_path}")
            get_raw_simulation_sample.df = pd.read_csv(file_path)
        return get_raw_simulation_sample.df.iloc[idx]
    except Exception as e:
        print(f"Error loading raw simulation sample {idx} from {file_path}: {e}")
        get_raw_simulation_sample.df = None # Reset cache on error
        return None
get_raw_simulation_sample.df = None # Initialize cache

def print_processed_sample_details(processed_graph, raw_sample, sample_type, dm_object):
    print(f"\\n--- First Processed {sample_type.upper()} Sample ---")
    print(f"Sample ID: {processed_graph.sample_id}")
    print("Raw Data:")
    if raw_sample is not None:
        print(raw_sample)
    else:
        print("Could not load raw sample.")
    
    print("\\nGraph Summary:")
    print(f"  Total number of nodes: {processed_graph.num_nodes}")
    print(f"  Total number of edges: {processed_graph.num_edges}")
    for node_type in processed_graph.node_types:
        print(f"  Number of '{node_type}' nodes: {processed_graph[node_type].num_nodes}")
    
    print("\\nProcessed HeteroData (keys):")
    print(list(processed_graph.to_dict().keys()))
    
    print("\\\\nNode Details:")
    for node_type, node_store in processed_graph.node_items():
        print(f"  Node Type: {node_type}")
        for key, value in node_store.items():
            print(f"    {key}:")
            if isinstance(value, torch.Tensor):
                print(f"      Shape: {value.shape}")
                if value.numel() > 0:
                    if node_type == 'microbe' and key == 'x':
                        # Make sure dm_object has the dimension attributes
                        esm_dim = getattr(dm_object, 'esm_dim', None)
                        pathway_dim = getattr(dm_object, 'microbe_pathway_score_dim', None)
                        fingerprint_dim = getattr(dm_object, 'num_global_metabolites', None)

                        if esm_dim is not None and pathway_dim is not None and fingerprint_dim is not None:
                            total_expected_dim = esm_dim + pathway_dim + fingerprint_dim
                            print(f"        ESM dim: {esm_dim}, Pathway_score_dim: {pathway_dim}, Fingerprint_dim: {fingerprint_dim} (Total: {total_expected_dim})")
                            
                            if value.shape[1] == total_expected_dim: # Check if actual dim matches expected
                                print(f"        First microbe, first 5 ESM values: {value[0, :esm_dim].flatten()[:5]}")
                                print(f"        First microbe, first 5 Pathway Score values: {value[0, esm_dim:esm_dim+pathway_dim].flatten()[:5]}")
                                print(f"        First microbe, first 5 Fingerprint values: {value[0, esm_dim+pathway_dim:esm_dim+pathway_dim+fingerprint_dim].flatten()[:5]}")
                            else:
                                print(f"        WARNING: Microbe feature dimension mismatch. Actual: {value.shape[1]}, Expected: {total_expected_dim}. Printing generic first 5.")
                                print(f"        First 5 values (flat): {value.flatten()[:5]}")
                        else:
                            print("        Dimension attributes (esm_dim, microbe_pathway_score_dim, num_global_metabolites) not found on dm_object. Printing generic first 5.")
                            print(f"        First 5 values (flat): {value.flatten()[:5]}")
                    elif value.numel() <= 20: # Arbitrary limit to avoid huge prints for other tensors
                        print(f"      Values: {value}")
                    else: # Generic printing for other tensors
                        print(f"      First 5 values (flat): {value.flatten()[:5]}")
                else:
                    print("      Tensor is empty.")
            else:
                print(f"      Value: {value}")

    print("\\\\nEdge Details:")
    for edge_type, edge_store in processed_graph.edge_items():
        print(f"  Edge Type: {edge_type}")
        for key, value in edge_store.items():
            print(f"    {key}:")
            if isinstance(value, torch.Tensor):
                print(f"      Shape: {value.shape}")
                 # Print first few elements if tensor is not too large
                if value.numel() > 0 and value.numel() <= 20: # Arbitrary limit to avoid huge prints
                    print(f"      Values: {value}")
                elif value.numel() > 0:
                    # For edge_index, it's usually [2, num_edges]
                    if key == 'edge_index' and value.ndim == 2 and value.shape[0] == 2:
                         print(f"      First 5 edges: {value[:,:5]}")
                    else:
                        print(f"      First 5 values: {value.flatten()[:5]}")
            else:
                print(f"      Value: {value}")

    print("\\\\nRelevant Processed Attributes:")
    if hasattr(processed_graph, 'microbe_presence'):
        print(f"  Microbe Presence (sum): {processed_graph.microbe_presence.sum().item()}")
        print(f"  Microbe Presence (shape): {processed_graph.microbe_presence.shape}")
    if hasattr(processed_graph, 'microbe_abundance'):
        print(f"  Microbe Abundance (sum): {processed_graph.microbe_abundance.sum().item()}")
        print(f"  Microbe Abundance (shape): {processed_graph.microbe_abundance.shape}")
    if hasattr(processed_graph, 'metabolite_flux'):
        print(f"  Metabolite Flux (sum): {processed_graph.metabolite_flux.sum().item()}")
        print(f"  Metabolite Flux (shape): {processed_graph.metabolite_flux.shape}")
        if sample_type == "simulation":
             # Try to get the first metabolite name from dm_object.metabolite_list if available
            first_met_name = None
            if hasattr(dm_object, 'metabolite_list') and dm_object.metabolite_list:
                first_met_name = dm_object.metabolite_list[0]
                print(f"  (Using '{first_met_name}' as example metabolite for flux check based on dm.metabolite_list[0])")

            if first_met_name and hasattr(processed_graph, 'metabolite_name_to_idx') and \
               first_met_name in processed_graph.metabolite_name_to_idx:
                try:
                    met_idx = processed_graph.metabolite_name_to_idx[first_met_name]
                    flux_val = processed_graph.metabolite_flux[met_idx].item()
                    print(f"  Flux for '{first_met_name}' (idx {met_idx}): {flux_val}")
                except Exception as e:
                    print(f"  Could not get flux for '{first_met_name}': {e}")
            else:
                print(f"  Could not check specific flux for '{first_met_name}'. It might not be in this graph's metabolite_name_to_idx or dm.metabolite_list not set.")

    # Check for any metabolite name as a direct attribute (using dm_object.metabolite_list)
    print("\\nChecking for any metabolite name from dm.metabolite_list as a direct attribute or key:")
    if hasattr(dm_object, 'metabolite_list') and dm_object.metabolite_list:
        found_met_attr = False
        for met_name_to_check in dm_object.metabolite_list:
            if hasattr(processed_graph, met_name_to_check):
                print(f"  WARNING: Metabolite '{met_name_to_check}' IS a direct attribute on the processed {sample_type} graph.")
                found_met_attr = True
            if met_name_to_check in processed_graph.keys():
                # This checks for PyG keys (node/edge stores), not arbitrary attributes.
                # Metabolite names should NOT be top-level store keys.
                # We are interested if a metabolite name is a key that is NOT a store.
                if not isinstance(processed_graph[met_name_to_check], (torch_geometric.data.storage.NodeStorage, torch_geometric.data.storage.EdgeStorage)):
                    print(f"  WARNING: Metabolite '{met_name_to_check}' IS a non-store direct key on the processed {sample_type} graph.")
                    found_met_attr = True # Re-using flag, concept is similar violation
        if not found_met_attr:
            print(f"  No metabolite names from dm.metabolite_list found as direct attributes or problematic keys on the processed {sample_type} graph.")
    else:
        print("  dm.metabolite_list not available or empty; cannot perform detailed metabolite attribute check.")


def main():
    torch.set_printoptions(linewidth=120, sci_mode=False)
    pd.set_option('display.width', 120)
    pd.set_option('display.max_columns', 15)


    print(f"--- Initializing HeteroGraphDataModule for stage: {STAGE_FOR_TESTING} ---")
    dm = HeteroGraphDataModule(
        data_dir=DATA_DIR,
        batch_size=1, 
        stage=STAGE_FOR_TESTING,
        sample_fraction=1.0, 
        use_test_data=False # Focus on training data processing
    )

    print("\\n--- Running DataModule setup() ---")
    dm.setup() 
    print("--- DataModule setup() finished ---")

    # dm.graph_dataset contains all graphs (exp and sim from training files), 
    # each filtered according to STAGE_FOR_TESTING's edge rules by _filter_edges_for_stage.
    
    dataset_to_search = dm.graph_dataset
    if not dataset_to_search:
        print("ERROR: dm.graph_dataset is empty after setup. Cannot proceed.")
        return

    print(f"\\n--- Inspecting dm.graph_dataset (total items: {len(dataset_to_search)}) ---")

    # Find and print first experimental sample
    first_exp_processed = None
    raw_exp_sample = None
    for i, data_point in enumerate(dataset_to_search):
        if hasattr(data_point, 'is_experimental') and data_point.is_experimental.item():
            first_exp_processed = data_point
            print(f"Found first processed experimental sample with ID: {first_exp_processed.sample_id} (original index {i} in dm.graph_dataset)")
            raw_exp_sample = get_raw_experimental_sample(DATA_DIR, first_exp_processed.sample_id)
            break
    
    if first_exp_processed:
        print_processed_sample_details(first_exp_processed, raw_exp_sample, "experimental", dm)
    else:
        print("\\nNo experimental samples found in dm.graph_dataset for the current configuration.")

    # Find and print first simulation sample
    first_sim_processed = None
    raw_sim_sample = None
    for i, data_point in enumerate(dataset_to_search):
        if hasattr(data_point, 'is_experimental') and not data_point.is_experimental.item():
            first_sim_processed = data_point
            print(f"Found first processed simulation sample with ID: {first_sim_processed.sample_id} (original index {i} in dm.graph_dataset)")
            raw_sim_sample = get_raw_simulation_sample(DATA_DIR, first_sim_processed.sample_id)
            break
            
    if first_sim_processed:
        print_processed_sample_details(first_sim_processed, raw_sim_sample, "simulation", dm)
    else:
        print("\\nNo simulation samples found in dm.graph_dataset for the current configuration.")

    print("\\n--- Test script finished ---")

if __name__ == "__main__":
    # Need to import torch_geometric for the isinstance check if it's not already globally available
    # However, HeteroGraphDataModule itself imports it, so it should be fine.
    # For clarity, if this script were standalone without running the main model, an explicit
    # import torch_geometric might be needed at the top for the isinstance check.
    # For now, assuming it's run in an environment where torch_geometric is accessible.
    try:
        import torch_geometric
    except ImportError:
        print("WARNING: torch_geometric not found. Some checks might not be as precise.")
        # Define dummy classes if needed for the script to run without torch_geometric for some reason
        class DummyNodeStorage: pass
        class DummyEdgeStorage: pass
        if 'torch_geometric' not in globals(): # Check if already defined
            torch_geometric = type('torch_geometric', (), {'data': type('data', (), {'storage': type('storage', (), {
                'NodeStorage': DummyNodeStorage,
                'EdgeStorage': DummyEdgeStorage
            })})})


    main() 