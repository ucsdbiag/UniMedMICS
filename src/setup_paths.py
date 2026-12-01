"""
Path setup helper for agentic-seg pipeline scripts.

This module sets up sys.path to prioritize local source code over pip-installed packages.
Add this to the top of any script that needs to import from local codebases.
"""
import os
import sys
from pathlib import Path

# Base directory containing all codebases
_BASE_DIR = Path('/playpen-raid1/soumitri')

# Codebase paths
_CODEBASE_PATHS = {
    'nnInteractive': _BASE_DIR / 'autoprompt3dmedseg' / 'nnInteractive',
    'BiomedParseV2': _BASE_DIR / 'autoprompt3dmedseg' / 'BiomedParseV2',
    'anatomix': _BASE_DIR / 'autoprompt3dmedseg' / 'agentic-seg' / 'anatomix',
    'ICL' : _BASE_DIR / 'InContextSeg' / 'Weak-ICL',
    'Neuroverse3D' : _BASE_DIR / 'InContextSeg' / 'Neuroverse3D',
    # Add more codebases here as needed
    # 'OtherCodebase': _BASE_DIR / 'OtherCodebase',
}

def setup_paths(codebases=None, verbose=False):
    """
    Add local codebase paths to sys.path, prioritizing them over pip-installed packages.
    
    Args:
        codebases: List of codebase names to add. If None, adds all available codebases.
                  Options: 'nnInteractive', 'BiomedParseV2', etc.
        verbose: If True, print messages about path setup. Default: False.
    """
    if codebases is None:
        codebases = list(_CODEBASE_PATHS.keys())
    
    for codebase in codebases:
        if codebase not in _CODEBASE_PATHS:
            raise ValueError(f"Unknown codebase: {codebase}. Available: {list(_CODEBASE_PATHS.keys())}")
        
        path = str(_CODEBASE_PATHS[codebase].resolve())
        
        if not os.path.exists(path):
            print(f"Warning: Codebase path does not exist: {path}")
            continue
        
        if path not in sys.path:
            # Insert at the beginning to ensure it takes precedence
            sys.path.insert(0, path)
            if verbose:
                print(f"Added {codebase} to sys.path: {path}")
        else:
            # Move to front if already in path
            sys.path.remove(path)
            sys.path.insert(0, path)
            if verbose:
                print(f"Moved {codebase} to front of sys.path: {path}")


def get_codebase_path(codebase):
    """
    Get the absolute path to a codebase directory.
    
    Args:
        codebase: Name of the codebase (e.g., 'nnInteractive', 'BiomedParseV2')
    
    Returns:
        Path object to the codebase directory
    """
    if codebase not in _CODEBASE_PATHS:
        raise ValueError(f"Unknown codebase: {codebase}. Available: {list(_CODEBASE_PATHS.keys())}")
    
    return _CODEBASE_PATHS[codebase].resolve()

