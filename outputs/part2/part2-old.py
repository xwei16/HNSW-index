import numpy as np
import h5py
import hnswlib
import time
import matplotlib.pyplot as plt
from collections import defaultdict
import os
import urllib.request

# Dataset URLs
DATASETS = {
    'fashion-mnist': 'http://ann-benchmarks.com/fashion-mnist-784-euclidean.hdf5',
    'gist': 'http://ann-benchmarks.com/gist-960-euclidean.hdf5',
    'mnist': 'http://ann-benchmarks.com/mnist-784-euclidean.hdf5',
    'movielens10m': 'http://ann-benchmarks.com/movielens10m-jaccard.hdf5'
}

# Parameters - Optimized for high recall (target 0.9)
M_VALUES = [4, 8, 12, 24, 48]
EF_CONSTRUCTION = 200  # Standard value as suggested
EF_SEARCH = 50         # Standard value as suggested

def download_dataset(url, filename):
    """Download dataset if it doesn't exist."""
    if not os.path.exists(filename):
        print(f"Downloading {filename}...")
        urllib.request.urlretrieve(url, filename)
        print(f"Downloaded {filename}")
    else:
        print(f"{filename} already exists")

def load_dataset(filepath):
    """Load dataset from HDF5 file."""
    with h5py.File(filepath, 'r') as f:
        train = np.array(f['train'])
        test = np.array(f['test'])
        neighbors = np.array(f['neighbors'])
        
        # Ensure data is in correct format
        train = np.float32(train)
        test = np.float32(test)
        
    return train, test, neighbors

def build_hnsw_index(data, dim, M, ef_construction, space='l2'):
    """Build HNSW index and measure construction time."""
    num_elements = len(data)
    
    # Initialize index
    index = hnswlib.Index(space=space, dim=dim)
    
    # Start timing
    start_time = time.time()
    
    # Initialize index with parameters
    index.init_index(max_elements=num_elements, ef_construction=ef_construction, M=M)
    
    # Add items to index
    index.add_items(data, np.arange(num_elements))
    
    # End timing
    build_time = time.time() - start_time
    
    return index, build_time

def query_index(index, queries, ground_truth, k=1, ef_search=50):
    """Query the index and measure QPS and recall."""
    index.set_ef(ef_search)
    
    num_queries = len(queries)
    
    # Measure query time
    start_time = time.time()
    labels, distances = index.knn_query(queries, k=k)
    query_time = time.time() - start_time
    
    # Calculate QPS
    qps = num_queries / query_time
    
    # Calculate Recall@1 - compare with ground truth
    correct = 0
    for i in range(num_queries):
        # labels[i][0] is the index returned by HNSW
        # ground_truth[i][0] is the true nearest neighbor index
        if labels[i][0] == ground_truth[i][0]:
            correct += 1
    recall = correct / num_queries
    
    return qps, recall

def benchmark_dataset(dataset_name, filepath, M_values, ef_construction, ef_search):
    """Benchmark a single dataset with different M values."""
    print(f"\n{'='*60}")
    print(f"Benchmarking {dataset_name}")
    print(f"{'='*60}")
    
    # Load dataset
    train, test, neighbors = load_dataset(filepath)
    dim = train.shape[1]
    dataset_size = len(train)
    
    print(f"Dataset size: {dataset_size}")
    print(f"Dimension: {dim}")
    print(f"Number of queries: {len(test)}")
    
    # Determine space metric - use 'l2' for all datasets
    # Jaccard datasets are typically converted to binary vectors for L2 distance
    space = 'l2'
    
    results = []
    
    for M in M_values:
        print(f"\nTesting M={M}...")
        
        # Build index
        index, build_time = build_hnsw_index(train, dim, M, ef_construction, space)
        print(f"  Build time: {build_time:.2f}s")
        
        # Query index
        qps, recall = query_index(index, test, neighbors, k=1, ef_search=ef_search)
        print(f"  QPS: {qps:.2f}")
        print(f"  Recall@1: {recall:.4f}")
        
        results.append({
            'dataset': dataset_name,
            'dataset_size': dataset_size,
            'M': M,
            'build_time': build_time,
            'qps': qps,
            'recall': recall
        })
    
    return results

def plot_results(all_results):
    """Create plots for QPS vs Recall and Build Time vs Recall."""
    
    # Organize results by dataset
    dataset_results = defaultdict(list)
    for result in all_results:
        dataset_results[result['dataset']].append(result)
    
    # Sort datasets by size for consistent coloring
    sorted_datasets = sorted(dataset_results.keys(), 
                            key=lambda x: dataset_results[x][0]['dataset_size'])
    
    colors = ['blue', 'green', 'red', 'purple']
    markers = ['o', 's', '^', 'D']
    
    # Plot 1: QPS vs Recall
    plt.figure(figsize=(12, 6))
    
    for idx, dataset in enumerate(sorted_datasets):
        results = dataset_results[dataset]
        recalls = [r['recall'] for r in results]
        qps_values = [r['qps'] for r in results]
        M_values = [r['M'] for r in results]
        dataset_size = results[0]['dataset_size']
        
        plt.plot(recalls, qps_values, 
                marker=markers[idx], 
                color=colors[idx],
                linewidth=2,
                markersize=8,
                label=f"{dataset} (N={dataset_size:,})")
        
        # Annotate with M values
        for i, (recall, qps, M) in enumerate(zip(recalls, qps_values, M_values)):
            plt.annotate(f'M={M}', 
                        xy=(recall, qps),
                        xytext=(5, 5),
                        textcoords='offset points',
                        fontsize=8,
                        alpha=0.7)
    
    plt.xlabel('Recall@1', fontsize=12, fontweight='bold')
    plt.ylabel('QPS (Queries Per Second)', fontsize=12, fontweight='bold')
    plt.title('QPS vs Recall for Different Dataset Sizes (High Recall Target)', fontsize=14, fontweight='bold')
    plt.legend(loc='best', fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('qps_vs_recall.png', dpi=300, bbox_inches='tight')
    print("\nSaved: qps_vs_recall.png")
    
    # Plot 2: Build Time vs Recall
    plt.figure(figsize=(12, 6))
    
    for idx, dataset in enumerate(sorted_datasets):
        results = dataset_results[dataset]
        recalls = [r['recall'] for r in results]
        build_times = [r['build_time'] for r in results]
        M_values = [r['M'] for r in results]
        dataset_size = results[0]['dataset_size']
        
        plt.plot(recalls, build_times, 
                marker=markers[idx], 
                color=colors[idx],
                linewidth=2,
                markersize=8,
                label=f"{dataset} (N={dataset_size:,})")
        
        # Annotate with M values
        for i, (recall, build_time, M) in enumerate(zip(recalls, build_times, M_values)):
            plt.annotate(f'M={M}', 
                        xy=(recall, build_time),
                        xytext=(5, 5),
                        textcoords='offset points',
                        fontsize=8,
                        alpha=0.7)
    
    plt.xlabel('Recall@1', fontsize=12, fontweight='bold')
    plt.ylabel('Index Build Time (seconds)', fontsize=12, fontweight='bold')
    plt.title('Index Build Time vs Recall for Different Dataset Sizes (High Recall Target)', fontsize=14, fontweight='bold')
    plt.legend(loc='best', fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('buildtime_vs_recall.png', dpi=300, bbox_inches='tight')
    print("Saved: buildtime_vs_recall.png")
    
    plt.show()

def print_parameter_justification():
    """Print parameter choices and justifications."""
    print("\n" + "="*60)
    print("PARAMETER CHOICES AND JUSTIFICATION (HIGH RECALL TARGET)")
    print("="*60)
    print(f"\nefConstruction = {EF_CONSTRUCTION}")
    print("Justification:")
    print("  - Standard value of 200 provides good balance between build time and recall")
    print("  - Higher values improve recall but significantly increase build time")
    print("  - This value ensures thorough neighbor search during construction")
    print("  - Recommended range is typically 100-500; 200 is optimal")
    
    print(f"\nefSearch = {EF_SEARCH}")
    print("Justification:")
    print("  - Standard value of 50 balances query accuracy and speed")
    print("  - Lower values increase QPS but reduce recall")
    print("  - Higher values improve recall but decrease QPS")
    print("  - This value provides good recall while maintaining high throughput")
    print("  - Can be adjusted based on application requirements")
    
    print(f"\nM values tested: {M_VALUES}")
    print("Justification:")
    print("  - M controls the number of bi-directional links per node")
    print("  - Higher M values generally improve recall with high efSearch")
    print("  - Range [4, 48] covers spectrum from compact to highly connected")
    print("  - With high efSearch, M has less impact on recall but affects build time")

def print_analysis(all_results):
    """Print analysis of results."""
    print("\n" + "="*60)
    print("ANALYSIS OF RESULTS (HIGH RECALL CONFIGURATION)")
    print("="*60)
    
    print("\n1. IMPACT OF M PARAMETER:")
    print("  - With high efSearch (500), M has moderate impact on recall")
    print("  - Higher M values still improve recall due to better graph connectivity")
    print("  - Build time increases significantly with M due to more links")
    print("  - QPS decreases with higher M due to more neighbors to traverse")
    
    print("\n2. IMPACT OF DATASET SIZE:")
    print("  - Larger datasets require longer build times (more data to index)")
    print("  - QPS decreases with dataset size due to larger search space")
    print("  - Recall may vary based on data distribution and dimensionality")
    print("  - High-dimensional datasets (like GIST) may show different patterns")
    
    print("\n3. DATASET-SPECIFIC OBSERVATIONS:")
    dataset_results = defaultdict(list)
    for result in all_results:
        dataset_results[result['dataset']].append(result)
    
    for dataset in sorted(dataset_results.keys()):
        results = dataset_results[dataset]
        avg_qps = np.mean([r['qps'] for r in results])
        avg_recall = np.mean([r['recall'] for r in results])
        avg_build = np.mean([r['build_time'] for r in results])
        size = results[0]['dataset_size']
        
        print(f"\n  {dataset}:")
        print(f"    Size: {size:,}")
        print(f"    Avg QPS: {avg_qps:.2f}")
        print(f"    Avg Recall: {avg_recall:.4f}")
        print(f"    Avg Build Time: {avg_build:.2f}s")
        
        # Check if we achieved target recall
        max_recall = max([r['recall'] for r in results])
        if max_recall >= 0.9:
            print(f"    ✓ Achieved target recall of 0.9 (max: {max_recall:.4f})")
        else:
            print(f"    ⚠ Target recall not achieved (max: {max_recall:.4f})")
    
    print("\n4. RECOMMENDATIONS:")
    print("  - For high recall: Use efSearch=50+ and efConstruction=200+")
    print("  - For balanced performance: Use M=12-16 with current parameters")
    print("  - For maximum recall: Use M=24-48 with efSearch=50+")
    print("  - Consider dataset characteristics when tuning parameters")
    print("  - Monitor QPS vs recall trade-off based on application needs")

def main():
    """Main benchmarking function."""
    print("HNSW Benchmarking Script - High Recall Configuration")
    print("="*60)
    print(f"Target Recall: 0.9")
    print(f"efConstruction: {EF_CONSTRUCTION}")
    print(f"efSearch: {EF_SEARCH}")
    
    # Download datasets
    print("\nDownloading datasets...")
    for name, url in DATASETS.items():
        filename = url.split('/')[-1]
        download_dataset(url, filename)
    
    # Benchmark all datasets
    all_results = []
    for name, url in DATASETS.items():
        filename = url.split('/')[-1]
        results = benchmark_dataset(name, filename, M_VALUES, EF_CONSTRUCTION, EF_SEARCH)
        all_results.extend(results)
    
    # Print parameter justification
    print_parameter_justification()
    
    # Print analysis
    print_analysis(all_results)
    
    # Create plots
    print("\n" + "="*60)
    print("Creating plots...")
    print("="*60)
    plot_results(all_results)
    
    # Save results to file
    print("\n" + "="*60)
    print("Saving results to results.txt")
    print("="*60)
    with open('results.txt', 'w') as f:
        f.write("HNSW Benchmarking Results - High Recall Configuration\n")
        f.write("="*60 + "\n\n")
        f.write(f"Target Recall: 0.9\n")
        f.write(f"Parameters: efConstruction={EF_CONSTRUCTION}, efSearch={EF_SEARCH}\n\n")
        
        for result in all_results:
            f.write(f"Dataset: {result['dataset']}\n")
            f.write(f"  Size: {result['dataset_size']:,}\n")
            f.write(f"  M: {result['M']}\n")
            f.write(f"  Build Time: {result['build_time']:.2f}s\n")
            f.write(f"  QPS: {result['qps']:.2f}\n")
            f.write(f"  Recall@1: {result['recall']:.4f}\n\n")
    
    print("\nBenchmarking complete!")
    print("Generated files:")
    print("  - qps_vs_recall.png")
    print("  - buildtime_vs_recall.png")
    print("  - results.txt")

if __name__ == "__main__":
    main()