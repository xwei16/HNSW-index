import os
import time
import numpy as np
import h5py
import faiss
import matplotlib.pyplot as plt

# ============================================================
# Configuration
# ============================================================
M_VALUES = [4, 8, 12, 24, 48]
EF_CONSTRUCTION = 200
EF_SEARCH = 50


# ============================================================
# Data Loading
# ============================================================
def load_dataset(hdf5_path: str, max_train_size=10000):
    """
    Loads Kosarak dataset from HDF5 file.
    Format: CSR sparse format where size_train/size_test contain row lengths,
    and train/test contain the column indices.
    
    Args:
        max_train_size: Maximum number of training vectors to use (to limit memory)
    """
    print(f"📂 Loading Kosarak data from {hdf5_path}...")
    
    with h5py.File(hdf5_path, 'r') as f:
        # Load sparse data
        train_lengths = np.array(f['size_train'])
        test_lengths = np.array(f['size_test'])
        train_indices = np.array(f['train'])
        test_indices = np.array(f['test'])
        
        num_train = len(train_lengths)
        num_test = len(test_lengths)
        
        print(f"✅ Full dataset - Train: {num_train} vectors, Test: {num_test} vectors")
    
    # Subsample training set if needed
    if num_train > max_train_size:
        print(f"⚠️  Subsampling train set to {max_train_size} vectors to manage memory")
        # Calculate cumulative offsets to know where to slice
        train_cumsum = np.cumsum(train_lengths[:max_train_size])
        train_lengths = train_lengths[:max_train_size]
        train_indices = train_indices[:train_cumsum[-1]]
        num_train = max_train_size
    
    print(f"   Using {num_train} train vectors, {num_test} test vectors")
    print(f"   Train indices total: {len(train_indices)}")
    print(f"   Test indices total: {len(test_indices)}")
    
    # Determine dimension (max feature index + 1)
    max_feature = max(train_indices.max(), test_indices.max()) + 1
    print(f"   Detected dimension: {max_feature}")
    
    # Estimate memory usage
    memory_mb = (num_train * max_feature * 4) / (1024**2)
    print(f"   Estimated memory for train: {memory_mb:.1f} MB")
    
    test_memory_mb = (num_test * max_feature * 4) / (1024**2)
    print(f"   Estimated memory for test: {test_memory_mb:.1f} MB")
    print(f"   Total estimated: {memory_mb + test_memory_mb:.1f} MB")
    
    if memory_mb + test_memory_mb > 5000:
        print(f"❌ Dense representation would use {memory_mb + test_memory_mb:.1f} MB (>5GB)")
        print(f"   Consider reducing max_train_size further")
        return None, None
    
    # Convert to dense format
    print(f"\n🔄 Converting to dense format...")
    
    # Build train vectors
    train_dense = np.zeros((num_train, max_feature), dtype=np.float32)
    offset = 0
    for i in range(num_train):
        length = train_lengths[i]
        indices = train_indices[offset:offset + length]
        train_dense[i, indices] = 1.0
        offset += length
        if (i + 1) % 2000 == 0:
            print(f"   Processed {i + 1}/{num_train} train vectors...")
    
    # Build test vectors
    test_dense = np.zeros((num_test, max_feature), dtype=np.float32)
    offset = 0
    for i in range(num_test):
        length = test_lengths[i]
        indices = test_indices[offset:offset + length]
        test_dense[i, indices] = 1.0
    
    print(f"✅ Converted to dense format")
    print(f"   Train shape: {train_dense.shape}")
    print(f"   Test shape: {test_dense.shape}")
    
    # Diagnostics
    print(f"\n🔍 DIAGNOSTICS:")
    print(f"   Train mean L2 norm: {np.mean(np.linalg.norm(train_dense, axis=1)):.4f}")
    print(f"   Test mean L2 norm: {np.mean(np.linalg.norm(test_dense, axis=1)):.4f}")
    print(f"   Train avg sparsity: {np.mean(np.sum(train_dense > 0, axis=1)):.2f} non-zeros per vector")
    print(f"   Test avg sparsity: {np.mean(np.sum(test_dense > 0, axis=1)):.2f} non-zeros per vector")
    
    return train_dense, test_dense


# ============================================================
# Ground Truth and Index Building
# ============================================================
def create_ground_truth(train_vectors, query_vectors, k=1):
    """Compute exact nearest neighbors using brute-force search."""
    print(f"🔍 Computing ground truth...")
    index = faiss.IndexFlatL2(train_vectors.shape[1])
    index.add(train_vectors)
    _, gt = index.search(query_vectors, k)
    return gt


def build_hnsw_index(train_vectors, M, ef_construction, ef_search):
    """Build FAISS HNSW index with given parameters."""
    dim = train_vectors.shape[1]
    index = faiss.IndexHNSWFlat(dim, M)
    index.hnsw.efConstruction = ef_construction
    index.hnsw.efSearch = ef_search
    
    start = time.time()
    index.add(train_vectors)
    build_time = time.time() - start
    
    return index, build_time


# ============================================================
# Evaluation
# ============================================================
def compute_recall(predicted, ground_truth):
    """
    Compute 1-Recall@1: Proportion of queries where the exact nearest neighbor
    (ground_truth[i][0]) appears as the top-1 result (predicted[i][0]).
    """
    matches = sum(predicted[i, 0] == ground_truth[i, 0] for i in range(len(ground_truth)))
    return matches / len(ground_truth)


def evaluate_index(index, query_vectors, ground_truth):
    """Search and compute recall + QPS."""
    start = time.time()
    _, I = index.search(query_vectors, 1)
    elapsed = time.time() - start
    qps = len(query_vectors) / elapsed
    recall = compute_recall(I, ground_truth)
    return qps, recall


# ============================================================
# Benchmark
# ============================================================
def benchmark_hnsw(hdf5_path):
    """Benchmark FAISS HNSW index on Kosarak dataset."""
    train, test = load_dataset(hdf5_path)
    
    # Use subset of test set as queries
    queries = test[:min(10000, len(test))]
    print(f"\n📝 Using {len(queries)} queries from test set")
    
    # Compute ground truth
    gt = create_ground_truth(train, queries, k=1)
    
    results = []
    for M in M_VALUES:
        print(f"\n⚙️  Evaluating M={M}")
        
        # Build index with fixed parameters
        index, build_time = build_hnsw_index(train, M, EF_CONSTRUCTION, EF_SEARCH)
        
        # Evaluate
        qps, recall = evaluate_index(index, queries, gt)
        
        print(f"   Build={build_time:.2f}s | QPS={qps:.2f} | Recall@1={recall:.4f}")
        
        results.append({
            "M": M,
            "build_time": build_time,
            "qps": qps,
            "recall": recall
        })
    
    return results, train.shape[0], train.shape[1], len(queries)


# ============================================================
# Visualization
# ============================================================
def create_visualization(results):
    """Plot comprehensive benchmark results."""
    Ms = [r['M'] for r in results]
    recalls = [r['recall'] for r in results]
    qps_values = [r['qps'] for r in results]
    build_times = [r['build_time'] for r in results]
    
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
    
    # Plot 1: Build Time vs M
    ax1.plot(Ms, build_times, 'bo-', linewidth=2, markersize=8)
    ax1.set_xlabel('M (Number of Connections)')
    ax1.set_ylabel('Build Time (seconds)')
    ax1.set_title('HNSW Build Time vs M Parameter')
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Recall vs M
    ax2.plot(Ms, recalls, 'ro-', linewidth=2, markersize=8)
    ax2.set_xlabel('M (Number of Connections)')
    ax2.set_ylabel('1-Recall@1')
    ax2.set_title('HNSW Recall vs M Parameter')
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim([0, 1.05])
    
    # Plot 3: QPS vs M
    ax3.plot(Ms, qps_values, 'go-', linewidth=2, markersize=8)
    ax3.set_xlabel('M (Number of Connections)')
    ax3.set_ylabel('Queries Per Second (QPS)')
    ax3.set_title('HNSW QPS vs M Parameter')
    ax3.grid(True, alpha=0.3)
    ax3.set_yscale('log')
    
    # Plot 4: QPS vs Recall Trade-off
    scatter = ax4.scatter(recalls, qps_values, c=Ms, cmap='viridis', s=150, alpha=0.7)
    cbar = plt.colorbar(scatter, ax=ax4)
    cbar.set_label('M Value')
    
    for recall, qps, M in zip(recalls, qps_values, Ms):
        ax4.annotate(f'M={M}', (recall, qps), 
                    xytext=(5, 5), textcoords='offset points', fontsize=9)
    
    ax4.set_xlabel('1-Recall@1')
    ax4.set_ylabel('Queries Per Second (QPS)')
    ax4.set_title('HNSW QPS vs Recall Trade-off')
    ax4.grid(True, alpha=0.3)
    ax4.set_yscale('log')
    
    plt.tight_layout()
    plt.savefig("kosarak_hnsw_benchmark.png", dpi=300, bbox_inches='tight')
    print("\n📈 Saved visualization: kosarak_hnsw_benchmark.png")


# ============================================================
# Summary & Main
# ============================================================
def print_summary(results, dataset_size, dimension, num_queries):
    """Print formatted benchmark summary matching the expected format."""
    print(f"\n{'='*60}")
    print("Benchmarking kosarak-jaccard")
    print(f"{'='*60}")
    print(f"Dataset size: {dataset_size}")
    print(f"Dimension: {dimension}")
    print(f"Number of queries: {num_queries}")
    
    for r in results:
        print(f"\nTesting M={r['M']}...")
        print(f"  Build time: {r['build_time']:.2f}s")
        print(f"  QPS: {r['qps']:.2f}")
        print(f"  Recall@1: {r['recall']:.4f}")


def main():
    hdf5_path = "kosarak-jaccard.hdf5"

    if not os.path.exists(hdf5_path):
        print(f"❌ Dataset file not found: {hdf5_path}")
        print(f"   Expected: kosarak-jaccard.hdf5 in current directory")
        return

    results, dataset_size, dimension, num_queries = benchmark_hnsw(hdf5_path)
    create_visualization(results)
    print_summary(results, dataset_size, dimension, num_queries)


if __name__ == "__main__":
    main()