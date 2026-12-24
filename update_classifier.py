import os
import pandas as pd
import torch
from tqdm import tqdm
import numpy as np
from torch_geometric.loader import DataLoader
from sklearn.model_selection import train_test_split

def load_all_conversations_from_subfolders(dataset_folder='./dataset', max_files=None):
    """
    Load all CSV files from the dataset folder's subfolders (sensitive and nonsensitive)
    
    Args:
        dataset_folder: Path to the main dataset folder containing sensitive and nonsensitive subfolders
        max_files: Maximum number of files to load per category (None for all files)
        
    Returns:
        List of conversation DataFrames with their filenames
    """
    # Create the dataset folder if it doesn't exist
    if not os.path.exists(dataset_folder):
        os.makedirs(dataset_folder)
        print(f"Created dataset folder at {dataset_folder}")
        print("Please run process_conversations.py to populate it.")
        return []
    
    # Define subfolders
    sensitive_folder = os.path.join(dataset_folder, "sensitive")
    nonsensitive_folder = os.path.join(dataset_folder, "nonsensitive")
    
    # Check if the subfolders exist
    if not os.path.exists(sensitive_folder) or not os.path.exists(nonsensitive_folder):
        print(f"Missing subfolders in {dataset_folder}. Please run process_conversations.py first.")
        return []
    
    # Get all CSV files in both folders
    sensitive_files = [f for f in os.listdir(sensitive_folder) if f.endswith('.csv')]
    nonsensitive_files = [f for f in os.listdir(nonsensitive_folder) if f.endswith('.csv')]
    
    print(f"Found {len(sensitive_files)} sensitive and {len(nonsensitive_files)} non-sensitive CSV files")
    
    # Limit the number of files if specified
    if max_files is not None:
        sensitive_files = sensitive_files[:max_files]
        nonsensitive_files = nonsensitive_files[:max_files]
        print(f"Using {len(sensitive_files)} files per category for processing")
    
    # Load each file
    conversations = []
    
    # Load sensitive files
    print("Loading sensitive files...")
    for filename in tqdm(sensitive_files, desc="Loading sensitive files"):
        try:
            filepath = os.path.join(sensitive_folder, filename)
            df = pd.read_csv(filepath)
            conversations.append((filename, df))
        except Exception as e:
            print(f"Error loading {filename}: {e}")
    
    # Load non-sensitive files
    print("Loading non-sensitive files...")
    for filename in tqdm(nonsensitive_files, desc="Loading non-sensitive files"):
        try:
            filepath = os.path.join(nonsensitive_folder, filename)
            df = pd.read_csv(filepath)
            conversations.append((filename, df))
        except Exception as e:
            print(f"Error loading {filename}: {e}")
    
    print(f"Successfully loaded {len(conversations)} conversation files")
    return conversations

def create_dataset_from_subfolders(dataset_folder='./dataset', embedding_dim=768, max_files=None):
    """
    Load conversations from the sensitive and nonsensitive subfolders and create a graph dataset
    
    Args:
        dataset_folder: Path to the main dataset folder
        embedding_dim: Dimension of text embeddings
        max_files: Maximum number of files to load per category (None for all files)
        
    Returns:
        List of PyTorch Geometric Data objects
    """
    # Load all conversations from the subfolders
    conversations = load_all_conversations_from_subfolders(dataset_folder, max_files)
    
    if not conversations:
        print("No conversations loaded. Cannot create dataset.")
        return []
    
    # For this implementation, we assume that the dataset is already balanced
    # since we did that in process_conversations.py
    # We'll shuffle the data to mix sensitive and non-sensitive samples
    np.random.shuffle(conversations)
    
    print(f"Creating graph dataset from {len(conversations)} conversations...")
    
    # Import the enhanced_conversation_to_graph function here to avoid circular imports
    # The function should be defined in your main classifier file
    try:
        from covid19_twitter_gnn_classifier import enhanced_conversation_to_graph
    except ImportError:
        print("Error: Could not import enhanced_conversation_to_graph function.")
        print("Please make sure covid19_twitter_gnn_classifier.py is in the same directory.")
        return []
    
    # Convert conversations to graphs
    graphs = []
    for filename, df in tqdm(conversations, desc="Creating graphs"):
        try:
            # Check if possibly_sensitive column exists
            if 'possibly_sensitive' not in df.columns:
                print(f"Warning: {filename} does not have a 'possibly_sensitive' column. Skipping...")
                continue
                
            graph = enhanced_conversation_to_graph(df, embedding_dim)
            graphs.append(graph)
        except Exception as e:
            print(f"Error creating graph for {filename}: {e}")
    
    print(f"Created {len(graphs)} graph objects")
    return graphs

def update_main_classifier():
    """
    This function modifies the covid19_twitter_gnn_classifier.py file to use the new load_all_conversations_from_subfolders
    function instead of the original load_all_conversations function.
    
    Note: This should be executed after process_conversations.py has been run to create
    the dataset subfolders.
    """
    # Instructions for manual update
    print("=== Manual Update Instructions ===")
    print("To update your covid19_twitter_gnn_classifier.py or notebook, replace:")
    print("\nconversations = load_all_conversations(dataset_folder='./dataset', max_files=None)")
    print("\nWith:")
    print("\nfrom update_classifier import load_all_conversations_from_subfolders")
    print("conversations = load_all_conversations_from_subfolders(dataset_folder='./dataset', max_files=None)")
    print("\nOr alternatively:")
    print("\nfrom update_classifier import create_dataset_from_subfolders")
    print("graph_dataset = create_dataset_from_subfolders(dataset_folder='./dataset', embedding_dim=768, max_files=None)")
    print("\nThis will use the balanced dataset from both sensitive and non-sensitive subfolders.")
    
if __name__ == "__main__":
    print("This script provides functions to load data from the processed dataset subfolders.")
    print("Import these functions in your main classifier script or notebook.")
    update_main_classifier() 