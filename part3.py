import os
import shutil
import time
import numpy as np
import faiss
import h5py
import pandas as pd
import matplotlib.pyplot as plt
from typing import List, Dict, Tuple

# Try to import diskannpy - handle gracefully if not available
try:
    import diskannpy
    DISKANN_AVAILABLE = True
except ImportError:
    print("Warning: diskannpy not available. DiskANN functionality will be limited.")
    DISKANN_AVAILABLE = False


# ==============================================================
# 1. Load SIFT1M dataset
# ==============================================================

def load_sift_dataset(path="sift-128-euclidean.hdf5"):
    with h5py.File(path, "r") as f:
        xb = f["train"][:].astype("float32")
        xq = f["test"][:].astype("float32")
        gt = f["neighbors"][:, 0].astype(np.int64)
    print(f"Loaded dataset: train={xb.shape}, test={xq.shape}")
    return xb, xq, gt


# ==============================================================
# 2. HNSW evaluation (vary both M and efSearch)
# ==============================================================

def evaluate_hnsw_multi(xb, xq, gt, M_values=[8, 16, 32], efS_values=[50, 100, 200]):
    results = []
    dim = xb.shape[1]
    for M in M_values:
        index = faiss.IndexHNSWFlat(dim, M)
        index.hnsw.efConstruction = 200
        print(f"\nBuilding HNSW index (M={M}) ...")
        index.add(xb)
        for efS in efS_values:
            index.hnsw.efSearch = efS
            start = time.time()
            _, I_pred = index.search(xq, 1)
            elapsed = time.time() - start
            latency = elapsed / len(xq)
            correct_predictions = (I_pred.ravel() == gt)
            recall_at_1 = correct_predictions.mean()
            results.append({
                "Algorithm": "HNSW",
                "M": M,
                "efSearch": efS,
                "Recall@1": recall_at_1,
                "Latency": latency,
            })
            print(f"HNSW (M={M}, ef={efS}) -> Recall={recall_at_1:.4f}, Lat={latency*1e3:.3f} ms/q")
    return results


# ==============================================================
# 3. DiskANN evaluation (vary both R and Lsearch)
# ==============================================================

def build_diskann_index(xb, index_dir, R, complexity, search_mem_gb, build_mem_gb):
    """Build DiskANN index with specified parameters"""
    if not DISKANN_AVAILABLE:
        print("DiskANN not available. Skipping index build.")
        return
    
    if os.path.exists(index_dir):
        shutil.rmtree(index_dir)
    os.makedirs(index_dir, exist_ok=True)
    print(f"\nBuilding DiskANN (R={R}, complexity={complexity}) ...")
    diskannpy.build_disk_index(
        data=xb,
        distance_metric="l2",
        index_directory=index_dir,
        complexity=complexity,
        graph_degree=R,
        search_memory_maximum=search_mem_gb,
        build_memory_maximum=build_mem_gb,
        num_threads=8,
    )
    print("DiskANN index built.")


def evaluate_diskann_multi(xb, xq, gt, R_values, Lsearch_values):
    """Evaluate DiskANN with varying R and Lsearch parameters"""
    if not DISKANN_AVAILABLE:
        print("DiskANN not available. Skipping DiskANN evaluation.")
        return []
    
    import diskannpy as dap
    results = []

    for R in R_values:
        index_dir = f"diskann_multi_index/R{R}"
        if not os.path.exists(index_dir):
            print(f"Index directory {index_dir} not found.")
            continue

        # Load the static index
        print(f"Loading index from {index_dir}")
        index = dap.StaticDiskIndex(
            distance_metric="l2",
            vector_dtype=np.float32,
            index_directory=index_dir,
            num_threads=8,
            num_nodes_to_cache=10000  # safe, adjustable
        )

        for Ls in Lsearch_values:
            start = time.time()
            all_ids = []
            all_dists = []

            # ---- loop through queries (DiskANN old API only supports 1D input) ----
            for i in range(xq.shape[0]):
                q = xq[i].astype(np.float32)
                ids, dists = index.search(q, 1, Ls)  # single-query search
                all_ids.append(ids[0])
                all_dists.append(dists[0])

            elapsed = time.time() - start
            latency = elapsed / len(xq)

            I = np.array(all_ids).reshape(-1, 1)
            D = np.array(all_dists).reshape(-1, 1)

            # ---- exact recall ----
            # FIX: gt is already 1D, so just use gt (or gt[:])
            recall = np.mean(I[:, 0] == gt)  # Changed from gt[:, 0] to gt

            results.append({
                "Algorithm": "DiskANN",
                "R": R,
                "Lsearch": Ls,
                "Recall@1": recall,
                "Latency": latency
            })

            print(f"R={R}, Ls={Ls}, Recall@1={recall:.4f}, Latency={latency*1e3:.3f} ms/q")

    return results



# ==============================================================
# 4. Plot and save combined results
# ==============================================================

def plot_and_save(results, plot_path="latency_vs_recall_multi.png", csv_path="latency_vs_recall_multi.csv"):
    """Plot latency vs 1-Recall@1 for both HNSW and DiskANN"""
    df = pd.DataFrame(results)
    df['OneMinusRecall'] = 1 - df['Recall@1']  # Calculate 1 - Recall@1
    df.to_csv(csv_path, index=False)
    print(f"\nResults saved to {csv_path}")

    plt.figure(figsize=(12, 8))

    # Plot HNSW
    hnsw_df = df[df["Algorithm"] == "HNSW"].copy()
    if len(hnsw_df) > 0:
        # Sort by Recall@1 for better curve
        hnsw_df = hnsw_df.sort_values('Recall@1')
        plt.plot(hnsw_df["OneMinusRecall"], hnsw_df["Latency"], 'o-', label="HNSW (FAISS)", linewidth=2, markersize=8)
        # Annotate only a few points to avoid clutter
        step = max(1, len(hnsw_df) // 5)
        for i, (_, row) in enumerate(hnsw_df.iterrows()):
            if i % step == 0 or i == len(hnsw_df) - 1:
                plt.text(row["OneMinusRecall"], row["Latency"], 
                        f"M={int(row['M'])},ef={int(row['efSearch'])}", 
                        fontsize=8, alpha=0.7)

    # Plot DiskANN
    disk_df = df[df["Algorithm"] == "DiskANN"].copy()
    if len(disk_df) > 0:
        # Sort by Recall@1 for better curve
        disk_df = disk_df.sort_values('Recall@1')
        plt.plot(disk_df["OneMinusRecall"], disk_df["Latency"], 's-', label="DiskANN", linewidth=2, markersize=8, color='orange')
        # Annotate only a few points to avoid clutter
        step = max(1, len(disk_df) // 5)
        for i, (_, row) in enumerate(disk_df.iterrows()):
            if i % step == 0 or i == len(disk_df) - 1:
                plt.text(row["OneMinusRecall"], row["Latency"], 
                        f"R={int(row['R'])},L={int(row['Lsearch'])}", 
                        fontsize=8, alpha=0.7)

    plt.xlabel("1 - Recall@1", fontsize=12, fontweight='bold')
    plt.ylabel("Latency per query (seconds)", fontsize=12, fontweight='bold')
    plt.title("Latency vs Recall on SIFT1M\n(HNSW vs DiskANN with Varying Parameters)", fontsize=14, fontweight='bold')
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.show()
    print(f"Plot saved as {plot_path}")
    
    # Print summary
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    print("\nHNSW Results:")
    if len(hnsw_df) > 0:
        print(hnsw_df[['M', 'efSearch', 'Recall@1', 'Latency']].to_string(index=False))
    print("\nDiskANN Results:")
    if len(disk_df) > 0:
        print(disk_df[['R', 'Lsearch', 'Recall@1', 'Latency']].to_string(index=False))


# ==============================================================
# 5. Main
# ==============================================================

def main():
    """Main function to run HNSW and DiskANN comparison on SIFT1M"""
    print("="*60)
    print("HNSW vs DiskANN Comparison on SIFT1M")
    print("="*60)
    
    # Load SIFT1M dataset
    xb, xq, gt = load_sift_dataset("sift-128-euclidean.hdf5")
    
    all_results = []
    
    # HNSW: Vary M and efSearch
    print("\n" + "="*60)
    print("Evaluating HNSW (varying M and efSearch)")
    print("="*60)
    hnsw_results = evaluate_hnsw_multi(xb, xq, gt, 
                                       M_values=[8, 16, 32, 48], 
                                       efS_values=[50, 100, 200, 400])
    all_results.extend(hnsw_results)
    
    # DiskANN: Vary R and Lsearch
    # if DISKANN_AVAILABLE:
    #     print("\n" + "="*60)
    #     print("Evaluating DiskANN (varying R and Lsearch)")
    #     print("="*60)
        
    #     # Build DiskANN indices first (for different R values)
    #     R_values = [32, 64, 96]
    #     print("\nBuilding DiskANN indices...")
    #     for R in R_values:
    #         index_dir = f"diskann_multi_index/R{R}"
    #         if not os.path.exists(index_dir):
    #             build_diskann_index(xb, index_dir, R=R, complexity=75, 
    #                                search_mem_gb=1.0, build_mem_gb=2.0)
        
    #     # Evaluate DiskANN
    #     diskann_results = evaluate_diskann_multi(xb, xq, gt, 
    #                                             R_values=R_values, 
    #                                             Lsearch_values=[50, 100, 200])
    #     all_results.extend(diskann_results)
    # else:
    #     print("Skipping DiskANN evaluation (not available)")
    
    # Plot combined results
    print("\n" + "="*60)
    print("Creating combined plot")
    print("="*60)
    plot_and_save(all_results, 
                  plot_path="latency_vs_recall_part3.png", 
                  csv_path="results_part3.csv")
    
    # Print analysis
    print_analysis(all_results)

def print_analysis(results):
    """Print detailed analysis of results"""
    df = pd.DataFrame(results)
    df['OneMinusRecall'] = 1 - df['Recall@1']
    
    print("\n" + "="*60)
    print("DETAILED ANALYSIS")
    print("="*60)
    
    if 'HNSW' in df['Algorithm'].values:
        hnsw_df = df[df['Algorithm'] == 'HNSW']
        print("\n1. HNSW ANALYSIS:")
        print(f"   - M values used: {sorted(hnsw_df['M'].unique())}")
        print(f"   - efSearch values used: {sorted(hnsw_df['efSearch'].unique())}")
        print(f"   - efConstruction: 200 (constant)")
        print("\n   Parameter Impact:")
        for M in sorted(hnsw_df['M'].unique()):
            M_df = hnsw_df[hnsw_df['M'] == M]
            print(f"     M={M}: Recall range [{M_df['Recall@1'].min():.4f}, {M_df['Recall@1'].max():.4f}], "
                  f"Latency range [{M_df['Latency'].min()*1e3:.3f}, {M_df['Latency'].max()*1e3:.3f}] ms")
    
    if 'DiskANN' in df['Algorithm'].values:
        disk_df = df[df['Algorithm'] == 'DiskANN']
        print("\n2. DiskANN ANALYSIS:")
        print(f"   - R (graph degree) values used: {sorted(disk_df['R'].unique())}")
        print(f"   - Lsearch (complexity) values used: {sorted(disk_df['Lsearch'].unique())}")
        print(f"   - Complexity: 75 (constant)")
        print(f"   - Search memory: 1.0 GB (constant)")
        print(f"   - Build memory: 2.0 GB (constant)")
        print("\n   Parameter Impact:")
        for R in sorted(disk_df['R'].unique()):
            R_df = disk_df[disk_df['R'] == R]
            print(f"     R={R}: Recall range [{R_df['Recall@1'].min():.4f}, {R_df['Recall@1'].max():.4f}], "
                  f"Latency range [{R_df['Latency'].min()*1e3:.3f}, {R_df['Latency'].max()*1e3:.3f}] ms")
    
    print("\n3. COMPARISON:")
    if 'HNSW' in df['Algorithm'].values and 'DiskANN' in df['Algorithm'].values:
        hnsw_df = df[df['Algorithm'] == 'HNSW']
        disk_df = df[df['Algorithm'] == 'DiskANN']
        
        print("   - HNSW generally provides:")
        print("     * Faster query times (in-memory)")
        print("     * More predictable latency")
        print("     * Better for small to medium datasets")
        
        print("   - DiskANN provides:")
        print("     * Better scalability for very large datasets")
        print("     * More memory efficient")
        print("     * Can handle datasets that don't fit in RAM")
    
    print("\n4. RECOMMENDATIONS:")
    print("   - Use HNSW when: Dataset fits in memory, low latency is critical")
    print("   - Use DiskANN when: Dataset is very large, memory is limited")
    print("   - Trade-off: DiskANN uses disk I/O which adds latency but enables larger datasets")


if __name__ == "__main__":
    main()
