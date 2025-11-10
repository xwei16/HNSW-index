#!/usr/bin/env python3
"""
Part 1: HNSW vs LSH Comparison on TEXMEX SIFT1M Dataset

This script compares the performance of Hierarchical Navigable Small Worlds (HNSW) 
and Locality Sensitive Hashing (LSH) for approximate nearest neighbor (ANN) search.

Uses TEXMEX dataset format with pre-computed ground truth:
- Base vectors: .fvecs format
- Query vectors: .fvecs format  
- Ground truth: .ivecs format (pre-computed k=100 nearest neighbors)

Requirements:
- HNSW: M=32, efSearch in [10, 50, 100, 200]
- LSH: nbits in [32, 64, 512, 768]
- Measure 1-Recall@1 and QPS (queries per second)
- Plot QPS vs 1-Recall@1 with parameter annotations
- Generate analysis report

Usage:
    python part1.py                    # Full dataset
    python part1.py --subset 10000    # Subset for testing
"""

import os
import time
import argparse
import requests
import numpy as np
import faiss
import matplotlib.pyplot as plt
import csv
from typing import List, Dict, Tuple
import struct

# TEXMEX Dataset configuration
TEXMEX_BASE_URL = "http://corpus-texmex.irisa.fr/"
SIFT1M_BASE_URL = f"{TEXMEX_BASE_URL}sift/sift.tar.gz"

# Alternative URLs for TEXMEX datasets
ALTERNATIVE_URLS = [
    "http://corpus-texmex.irisa.fr/sift/sift.tar.gz",
    "https://corpus-texmex.irisa.fr/sift/sift.tar.gz",
    "http://ann-benchmarks.com/sift-128-euclidean.hdf5"  # Fallback to HDF5 format
]

# File names for TEXMEX SIFT1M dataset
BASE_FILE = "sift_base.fvecs"      # 1M base vectors
QUERY_FILE = "sift_query.fvecs"    # 10K query vectors  
GT_FILE = "sift_groundtruth.ivecs" # Ground truth (k=100)

def download_texmex_dataset() -> bool:
    """
    Download and extract TEXMEX SIFT1M dataset.
    
    Returns:
        True if TEXMEX format files are available, False if fallback to HDF5
    """
    import tarfile
    
    # Try to download TEXMEX format
    if not os.path.exists("sift.tar.gz"):
        print("Downloading TEXMEX SIFT1M dataset...")
        
        for url in ALTERNATIVE_URLS[:2]:  # Try TEXMEX URLs first
            try:
                print(f"Trying URL: {url}")
                response = requests.get(url, timeout=30)
                
                # Check if we got HTML instead of binary data
                if response.content.startswith(b'<!DOCTYPE') or response.content.startswith(b'<html'):
                    print(f"Got HTML response from {url}, trying next URL...")
                    continue
                
                with open("sift.tar.gz", 'wb') as f:
                    f.write(response.content)
                print("Download completed")
                break
                
            except Exception as e:
                print(f"Failed to download from {url}: {e}")
                continue
        else:
            print("Failed to download TEXMEX format, will use HDF5 fallback")
            return False
    
    # Try to extract TEXMEX files
    if os.path.exists("sift.tar.gz"):
        try:
            if not os.path.exists(BASE_FILE):
                print("Extracting dataset...")
                with tarfile.open("sift.tar.gz", 'r:gz') as tar:
                    tar.extractall()
                print("Extraction completed")
            
            # Check if all required files exist
            required_files = [BASE_FILE, QUERY_FILE, GT_FILE]
            for file in required_files:
                if not os.path.exists(file):
                    print(f"Required file {file} not found after extraction")
                    return False
            
            print("TEXMEX format files found successfully")
            return True
            
        except Exception as e:
            print(f"Failed to extract TEXMEX files: {e}")
            return False
    
    return False

def read_fvecs(filename: str) -> np.ndarray:
    """
    Read .fvecs file format (TEXMEX format).
    
    Format: Each vector is stored as:
    - 4 bytes: dimension (int)
    - dimension * 4 bytes: vector components (float)
    
    Args:
        filename: Path to .fvecs file
    
    Returns:
        numpy array of shape (n_vectors, dimension)
    """
    print(f"Reading {filename}...")
    vectors = []
    
    with open(filename, 'rb') as f:
        while True:
            # Read dimension
            dim_bytes = f.read(4)
            if not dim_bytes:
                break
            
            dim = struct.unpack('<i', dim_bytes)[0]
            
            # Read vector components
            vector_bytes = f.read(dim * 4)
            if len(vector_bytes) != dim * 4:
                break
            
            vector = struct.unpack(f'<{dim}f', vector_bytes)
            vectors.append(vector)
    
    print(f"Read {len(vectors)} vectors of dimension {len(vectors[0]) if vectors else 0}")
    return np.array(vectors, dtype=np.float32)

def read_ivecs(filename: str) -> np.ndarray:
    """
    Read .ivecs file format (TEXMEX ground truth format).
    
    Format: Each vector is stored as:
    - 4 bytes: dimension (int) 
    - dimension * 4 bytes: vector indices (int)
    
    Args:
        filename: Path to .ivecs file
    
    Returns:
        numpy array of shape (n_queries, k_neighbors)
    """
    print(f"Reading {filename}...")
    vectors = []
    
    with open(filename, 'rb') as f:
        while True:
            # Read dimension (k)
            dim_bytes = f.read(4)
            if not dim_bytes:
                break
            
            dim = struct.unpack('<i', dim_bytes)[0]
            
            # Read vector indices
            vector_bytes = f.read(dim * 4)
            if len(vector_bytes) != dim * 4:
                break
            
            vector = struct.unpack(f'<{dim}i', vector_bytes)
            vectors.append(vector)
    
    print(f"Read {len(vectors)} ground truth vectors of dimension {len(vectors[0]) if vectors else 0}")
    return np.array(vectors, dtype=np.int32)

def load_hdf5_data(subset_db: int = None, subset_q: int = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Load SIFT1M dataset from HDF5 format (fallback).
    
    Args:
        subset_db: Number of database vectors to use (for testing)
        subset_q: Number of query vectors to use (for testing)
    
    Returns:
        Tuple of (database_vectors, query_vectors, ground_truth)
    """
    import h5py
    
    hdf5_file = "sift-128-euclidean.hdf5"
    
    # Download HDF5 file if needed
    if not os.path.exists(hdf5_file):
        print("Downloading HDF5 dataset...")
        response = requests.get(ALTERNATIVE_URLS[2], timeout=60)
        with open(hdf5_file, 'wb') as f:
            f.write(response.content)
        print("HDF5 download completed")
    
    print(f"Loading data from {hdf5_file}...")
    with h5py.File(hdf5_file, "r") as f:
        xb = f["train"][:]   # Database vectors
        xq = f["test"][:]    # Query vectors
    
    # Apply subset if specified
    if subset_db is not None and subset_db < xb.shape[0]:
        xb = xb[:subset_db].copy()
        print(f"Using subset: {subset_db} database vectors")
    
    if subset_q is not None and subset_q < xq.shape[0]:
        xq = xq[:subset_q].copy()
        print(f"Using subset: {subset_q} query vectors")
    
    # Compute ground truth using exhaustive search
    print("Computing ground truth with exhaustive search...")
    d = xb.shape[1]
    index_flat = faiss.IndexFlatL2(d)
    index_flat.add(xb)
    
    start_time = time.time()
    _, I_gt = index_flat.search(xq, 1)
    end_time = time.time()
    
    print(f"Ground truth computation completed in {end_time - start_time:.2f} seconds")
    
    # Convert to format compatible with TEXMEX ground truth
    gt = I_gt.reshape(-1, 1)  # Shape (n_queries, 1)
    
    print(f"Loaded database shape: {xb.shape}, query shape: {xq.shape}, ground truth shape: {gt.shape}")
    return xb.astype(np.float32), xq.astype(np.float32), gt

def load_texmex_data(subset_db: int = None, subset_q: int = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Load TEXMEX SIFT1M dataset with HDF5 fallback.
    
    Args:
        subset_db: Number of database vectors to use (for testing)
        subset_q: Number of query vectors to use (for testing)
    
    Returns:
        Tuple of (database_vectors, query_vectors, ground_truth)
    """
    # Try to download and use TEXMEX format first
    if download_texmex_dataset():
        print("Using TEXMEX format...")
        
        # Load base vectors (database)
        xb = read_fvecs(BASE_FILE)
        
        # Load query vectors
        xq = read_fvecs(QUERY_FILE)
        
        # Load ground truth
        gt = read_ivecs(GT_FILE)
        
        # Apply subset if specified
        if subset_db is not None and subset_db < xb.shape[0]:
            xb = xb[:subset_db].copy()
            print(f"Using subset: {subset_db} database vectors")
        
        if subset_q is not None and subset_q < xq.shape[0]:
            xq = xq[:subset_q].copy()
            gt = gt[:subset_q].copy()
            print(f"Using subset: {subset_q} query vectors")
        
        print(f"Loaded database shape: {xb.shape}, query shape: {xq.shape}, ground truth shape: {gt.shape}")
        return xb, xq, gt
    
    else:
        print("Falling back to HDF5 format...")
        return load_hdf5_data(subset_db, subset_q)

def extract_ground_truth_1nn(gt: np.ndarray) -> np.ndarray:
    """
    Extract 1-nearest neighbor from TEXMEX ground truth.
    
    Args:
        gt: Ground truth array of shape (n_queries, k_neighbors)
    
    Returns:
        Array of 1-nearest neighbor indices
    """
    # TEXMEX ground truth is already sorted by distance
    # First column contains the nearest neighbor indices
    return gt[:, 0]

def evaluate_hnsw(xb: np.ndarray, xq: np.ndarray, I_gt: np.ndarray, 
                  M: int = 32, efConstruction: int = 200, 
                  efSearch_list: List[int] = [10, 50, 100, 200]) -> List[Dict]:
    """
    Evaluate HNSW performance with different efSearch values.
    
    Args:
        xb: Database vectors
        xq: Query vectors
        I_gt: Ground truth nearest neighbor indices
        M: HNSW parameter M (number of bi-directional links)
        efConstruction: HNSW construction parameter
        efSearch_list: List of efSearch values to test
    
    Returns:
        List of result dictionaries
    """
    print(f"\n=== HNSW Evaluation (M={M}, efConstruction={efConstruction}) ===")
    
    d = xb.shape[1]
    results = []
    
    # Build HNSW index once
    print("Building HNSW index...")
    index = faiss.IndexHNSWFlat(d, M)
    index.hnsw.efConstruction = efConstruction
    
    build_start = time.time()
    index.add(xb)
    build_end = time.time()
    print(f"HNSW index built in {build_end - build_start:.2f} seconds")
    
    # Test different efSearch values
    for efSearch in efSearch_list:
        print(f"Testing efSearch = {efSearch}...")
        
        # Set efSearch parameter
        index.hnsw.efSearch = efSearch
        
        # Perform search
        search_start = time.time()
        _, I_pred = index.search(xq, 1)
        search_end = time.time()
        
        # Calculate metrics
        search_time = search_end - search_start
        qps = xq.shape[0] / search_time if search_time > 0 else float('inf')
        
        # Calculate 1-Recall@1
        correct_predictions = (I_pred.ravel() == I_gt)
        recall_at_1 = correct_predictions.mean()
        
        result = {
            'method': 'HNSW',
            'M': M,
            'efSearch': efSearch,
            'recall_at_1': recall_at_1,
            'qps': qps,
            'search_time': search_time
        }
        results.append(result)
        
        print(f"  efSearch={efSearch}: Recall@1={recall_at_1:.4f}, QPS={qps:.2f}")
    
    return results

def evaluate_lsh(xb: np.ndarray, xq: np.ndarray, I_gt: np.ndarray,
                 nbits_list: List[int] = [32, 64, 512, 768]) -> List[Dict]:
    """
    Evaluate LSH performance with different nbits values.
    
    Args:
        xb: Database vectors
        xq: Query vectors
        I_gt: Ground truth nearest neighbor indices
        nbits_list: List of nbits values to test
    
    Returns:
        List of result dictionaries
    """
    print(f"\n=== LSH Evaluation ===")
    
    d = xb.shape[1]
    results = []
    
    # Test different nbits values
    for nbits in nbits_list:
        print(f"Testing nbits = {nbits}...")
        
        # Build LSH index
        build_start = time.time()
        index = faiss.IndexLSH(d, nbits)
        index.add(xb)
        build_end = time.time()
        
        # Perform search
        search_start = time.time()
        _, I_pred = index.search(xq, 1)
        search_end = time.time()
        
        # Calculate metrics
        search_time = search_end - search_start
        qps = xq.shape[0] / search_time if search_time > 0 else float('inf')
        
        # Calculate 1-Recall@1
        correct_predictions = (I_pred.ravel() == I_gt)
        recall_at_1 = correct_predictions.mean()
        
        result = {
            'method': 'LSH',
            'nbits': nbits,
            'recall_at_1': recall_at_1,
            'qps': qps,
            'search_time': search_time,
            'build_time': build_end - build_start
        }
        results.append(result)
        
        print(f"  nbits={nbits}: Recall@1={recall_at_1:.4f}, QPS={qps:.2f}")
    
    return results

def plot_results(all_results: List[Dict], output_file: str = "qps_vs_recall.png") -> None:
    """
    Create QPS vs Recall@1 plot with parameter annotations.
    
    Args:
        all_results: List of result dictionaries
        output_file: Output filename for the plot
    """
    print(f"\n=== Creating QPS vs Recall@1 Plot ===")
    
    # Separate HNSW and LSH results
    hnsw_results = [r for r in all_results if r['method'] == 'HNSW']
    lsh_results = [r for r in all_results if r['method'] == 'LSH']
    
    # Create the plot
    plt.figure(figsize=(12, 8))
    
    # Plot HNSW results
    if hnsw_results:
        hnsw_sorted = sorted(hnsw_results, key=lambda x: x['efSearch'])
        hnsw_recalls = [r['recall_at_1'] for r in hnsw_sorted]
        hnsw_qps = [r['qps'] for r in hnsw_sorted]
        
        plt.plot(hnsw_recalls, hnsw_qps, 'o-', linewidth=2, markersize=8, 
                label='HNSW (M=32)', color='blue')
        
        # Annotate HNSW points
        for r in hnsw_sorted:
            plt.annotate(f'ef={r["efSearch"]}', 
                        (r['recall_at_1'], r['qps']),
                        xytext=(5, 5), textcoords='offset points',
                        fontsize=10, ha='left')
    
    # Plot LSH results
    if lsh_results:
        lsh_sorted = sorted(lsh_results, key=lambda x: x['nbits'])
        lsh_recalls = [r['recall_at_1'] for r in lsh_sorted]
        lsh_qps = [r['qps'] for r in lsh_sorted]
        
        plt.plot(lsh_recalls, lsh_qps, 's-', linewidth=2, markersize=8,
                label='LSH', color='red')
        
        # Annotate LSH points
        for r in lsh_sorted:
            plt.annotate(f'nbits={r["nbits"]}', 
                        (r['recall_at_1'], r['qps']),
                        xytext=(5, 5), textcoords='offset points',
                        fontsize=10, ha='left')
    
    # Customize the plot
    plt.xlabel('1-Recall@1', fontsize=12)
    plt.ylabel('QPS (Queries Per Second)', fontsize=12)
    plt.title('HNSW vs LSH: QPS vs 1-Recall@1 on SIFT1M Dataset', fontsize=14)
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    # Save the plot
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"Plot saved as {output_file}")
    plt.show()

def save_results_csv(all_results: List[Dict], filename: str = "results.csv") -> None:
    """
    Save results to CSV file.
    
    Args:
        all_results: List of result dictionaries
        filename: Output CSV filename
    """
    if not all_results:
        return
    
    # Get all unique fieldnames from all results
    fieldnames = set()
    for result in all_results:
        fieldnames.update(result.keys())
    fieldnames = sorted(list(fieldnames))
    
    with open(filename, 'w', newline='') as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_results)
    
    print(f"Results saved to {filename}")

def generate_analysis_report(all_results: List[Dict]) -> str:
    """
    Generate a comprehensive analysis report.
    
    Args:
        all_results: List of result dictionaries
    
    Returns:
        Analysis report string
    """
    hnsw_results = [r for r in all_results if r['method'] == 'HNSW']
    lsh_results = [r for r in all_results if r['method'] == 'LSH']
    
    report = []
    report.append("=" * 60)
    report.append("HNSW vs LSH Performance Analysis Report")
    report.append("=" * 60)
    report.append("")
    
    # HNSW Analysis
    if hnsw_results:
        report.append("HNSW Analysis:")
        report.append("-" * 20)
        hnsw_sorted = sorted(hnsw_results, key=lambda x: x['efSearch'])
        
        for r in hnsw_sorted:
            report.append(f"efSearch={r['efSearch']:3d}: Recall@1={r['recall_at_1']:.4f}, QPS={r['qps']:8.2f}")
        
        report.append("")
        report.append("HNSW efSearch Impact:")
        report.append("- Higher efSearch values generally improve recall but reduce QPS")
        report.append("- efSearch controls the search width in the graph")
        report.append("- Trade-off between accuracy and speed")
        report.append("")
    
    # LSH Analysis
    if lsh_results:
        report.append("LSH Analysis:")
        report.append("-" * 20)
        lsh_sorted = sorted(lsh_results, key=lambda x: x['nbits'])
        
        for r in lsh_sorted:
            report.append(f"nbits={r['nbits']:3d}: Recall@1={r['recall_at_1']:.4f}, QPS={r['qps']:8.2f}")
        
        report.append("")
        report.append("LSH nbits Impact:")
        report.append("- Higher nbits generally improve recall but may reduce QPS")
        report.append("- nbits controls the hash length and collision probability")
        report.append("- More bits = more precise hashing = better recall")
        report.append("")
    
    # Comparison
    report.append("Algorithm Comparison:")
    report.append("-" * 25)
    
    if hnsw_results and lsh_results:
        best_hnsw_recall = max(r['recall_at_1'] for r in hnsw_results)
        best_lsh_recall = max(r['recall_at_1'] for r in lsh_results)
        best_hnsw_qps = max(r['qps'] for r in hnsw_results)
        best_lsh_qps = max(r['qps'] for r in lsh_results)
        
        report.append(f"Best Recall@1: HNSW={best_hnsw_recall:.4f}, LSH={best_lsh_recall:.4f}")
        report.append(f"Best QPS: HNSW={best_hnsw_qps:.2f}, LSH={best_lsh_qps:.2f}")
        
        if best_hnsw_recall > best_lsh_recall:
            report.append("HNSW achieves higher maximum recall")
        else:
            report.append("LSH achieves higher maximum recall")
        
        if best_hnsw_qps > best_lsh_qps:
            report.append("HNSW achieves higher maximum QPS")
        else:
            report.append("LSH achieves higher maximum QPS")
    
    report.append("")
    report.append("Key Insights:")
    report.append("- Both algorithms show clear speed-accuracy trade-offs")
    report.append("- Parameter tuning is crucial for optimal performance")
    report.append("- Choice depends on application requirements (speed vs accuracy)")
    
    return "\n".join(report)

def main():
    """Main function to run the HNSW vs LSH comparison."""
    parser = argparse.ArgumentParser(description='Compare HNSW vs LSH on TEXMEX SIFT1M dataset')
    parser.add_argument('--subset', type=int, default=None,
                       help='Use subset of data for testing (database vectors)')
    parser.add_argument('--output', type=str, default='results',
                       help='Output filename prefix')
    
    args = parser.parse_args()
    
    print("HNSW vs LSH Comparison on TEXMEX SIFT1M Dataset")
    print("=" * 55)
    
    # Load TEXMEX data
    subset_q = None
    if args.subset:
        subset_q = max(1000, args.subset // 100)  # Keep some queries for testing
    
    xb, xq, gt = load_texmex_data(subset_db=args.subset, subset_q=subset_q)
    
    # Extract 1-nearest neighbor ground truth
    I_gt = extract_ground_truth_1nn(gt)
    
    # Run evaluations
    all_results = []
    
    # HNSW evaluation
    hnsw_results = evaluate_hnsw(xb, xq, I_gt, M=32, efSearch_list=[10, 50, 100, 200])
    all_results.extend(hnsw_results)
    
    # LSH evaluation
    lsh_results = evaluate_lsh(xb, xq, I_gt, nbits_list=[32, 64, 512, 768])
    all_results.extend(lsh_results)
    
    # Generate outputs
    plot_results(all_results, f"{args.output}_plot.png")
    save_results_csv(all_results, f"{args.output}.csv")
    
    # Generate and save analysis report
    report = generate_analysis_report(all_results)
    print("\n" + report)
    
    with open(f"{args.output}_analysis.txt", 'w') as f:
        f.write(report)
    
    print(f"\nAnalysis report saved to {args.output}_analysis.txt")
    print("Comparison completed successfully!")

if __name__ == "__main__":
    main()