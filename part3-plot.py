import os
import shutil
import time
import numpy as np
import faiss
import h5py
import pandas as pd
import matplotlib.pyplot as plt
from typing import List, Dict, Tuple


def plot_combined(plot_path="combined_latency_vs_recall.png", 
                  hnsw_csv="part3/hnsw_results_part3.csv",
                  diskann_csv="part3/ann_results_part3.csv"):
    """Plot latency vs Recall@1 for both HNSW and DiskANN on the same graph"""
    
    # Read data
    hnsw_df = pd.read_csv(hnsw_csv)
    disk_df = pd.read_csv(diskann_csv)
    
    # Create figure with even more space
    fig, ax = plt.subplots(figsize=(20, 12))
    
    # Sort by Recall@1 for better curves
    hnsw_df = hnsw_df.sort_values('Recall@1').reset_index(drop=True)
    disk_df = disk_df.sort_values('Recall@1').reset_index(drop=True)
    
    # Plot HNSW
    ax.plot(hnsw_df["Recall@1"], hnsw_df["Latency"], 'o-', 
             label="HNSW (FAISS)", linewidth=2, markersize=8, color='blue', zorder=3)
    
    # Plot DiskANN
    ax.plot(disk_df["Recall@1"], disk_df["Latency"], 's-', 
             label="DiskANN", linewidth=2, markersize=8, color='orange', zorder=3)
    
    # Calculate data ranges
    y_min = min(hnsw_df["Latency"].min(), disk_df["Latency"].min())
    y_max = max(hnsw_df["Latency"].max(), disk_df["Latency"].max())
    y_range = y_max - y_min
    
    # Annotate HNSW points - create distinct vertical layers
    num_hnsw = len(hnsw_df)
    for i, (_, row) in enumerate(hnsw_df.iterrows()):
        # Create 4 layers below the line
        layer = i % 4
        y_offset = -25 - (layer * 18)  # Stack labels in layers
        x_offset = 10 + (layer * 3)    # Slight horizontal offset per layer
        
        ax.annotate(f"M={int(row['M'])},ef={int(row['efSearch'])}", 
                    xy=(row["Recall@1"], row["Latency"]),
                    xytext=(x_offset, y_offset),
                    textcoords='offset points',
                    fontsize=6.5, color='blue',
                    bbox=dict(boxstyle='round,pad=0.25', facecolor='white', 
                             edgecolor='blue', alpha=0.9, linewidth=0.5),
                    arrowprops=dict(arrowstyle='->', color='blue', lw=0.5, alpha=0.6),
                    ha='left', va='top', zorder=4)
    
    # Annotate DiskANN points - create distinct vertical layers
    num_disk = len(disk_df)
    for i, (_, row) in enumerate(disk_df.iterrows()):
        # Separate by latency regions
        if row["Latency"] > 0.02:  # High latency region
            # Create layers above the line
            layer = i % 3
            y_offset = 25 + (layer * 18)
            x_offset = -10 - (layer * 3)
            ha = 'right'
        elif row["Latency"] > 0.009:  # Medium latency region
            # Create layers to the right
            layer = i % 3
            y_offset = 10 + (layer * 15) - 22
            x_offset = 25 + (layer * 5)
            ha = 'left'
        else:  # Low latency region (close to HNSW)
            # Create layers above with more spacing
            layer = i % 4
            y_offset = 30 + (layer * 18)
            x_offset = -10 - (layer * 3)
            ha = 'right'
        
        ax.annotate(f"R={int(row['R'])},L={int(row['Lsearch'])}", 
                    xy=(row["Recall@1"], row["Latency"]),
                    xytext=(x_offset, y_offset),
                    textcoords='offset points',
                    fontsize=6.5, color='darkorange',
                    bbox=dict(boxstyle='round,pad=0.25', facecolor='white', 
                             edgecolor='darkorange', alpha=0.9, linewidth=0.5),
                    arrowprops=dict(arrowstyle='->', color='darkorange', lw=0.5, alpha=0.6),
                    ha=ha, va='bottom' if y_offset > 0 else 'top', zorder=4)
    
    ax.set_xlabel("Recall@1", fontsize=14, fontweight='bold')
    ax.set_ylabel("Latency per query (seconds)", fontsize=14, fontweight='bold')
    ax.set_title("Latency vs Recall@1 on SIFT1M\n(HNSW vs DiskANN with Varying Parameters)", 
              fontsize=16, fontweight='bold', pad=20)
    ax.legend(fontsize=13, loc='upper left')
    ax.grid(True, alpha=0.3, zorder=1)
    
    # Expand y-axis to accommodate labels
    y_margin = y_range * 0.3
    ax.set_ylim(y_min - y_margin, y_max + y_margin)
    
    # Add x-axis margin
    ax.margins(x=0.08)
    
    plt.tight_layout()
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.show()
    print(f"Combined plot saved as {plot_path}")
    
    # Print summary
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    print("\nHNSW Results:")
    print(hnsw_df[['M', 'efSearch', 'Recall@1', 'Latency']].to_string(index=False))
    print("\nDiskANN Results:")
    print(disk_df[['R', 'Lsearch', 'Recall@1', 'Latency']].to_string(index=False))


# Call the combined function
plot_combined()
# import os
# import shutil
# import time
# import numpy as np
# import faiss
# import h5py
# import pandas as pd
# import matplotlib.pyplot as plt
# from typing import List, Dict, Tuple


# def plot_hnsw(plot_path="hnsw_latency_vs_recall_multi.png", csv_path="part3/hnsw_results_part3.csv"):
#     """Plot latency vs 1-Recall@1 for HNSW"""
#     hnsw_df = pd.read_csv(csv_path)

#     plt.figure(figsize=(12, 8))

#     # Sort by Recall@1 for better curve
#     hnsw_df = hnsw_df.sort_values('Recall@1')
#     plt.plot(hnsw_df["Recall@1"], hnsw_df["Latency"], 'o-', label="HNSW (FAISS)", linewidth=2, markersize=8)
#     # Annotate only a few points to avoid clutter
#     step = max(1, len(hnsw_df) // 5)
#     for i, (_, row) in enumerate(hnsw_df.iterrows()):
#         if i % step == 0 or i == len(hnsw_df) - 1:
#             plt.text(row["Recall@1"], row["Latency"], 
#                     f"M={int(row['M'])},ef={int(row['efSearch'])}", 
#                     fontsize=8, alpha=0.7)


#     plt.xlabel("1-Recall@1", fontsize=12, fontweight='bold')
#     plt.ylabel("Latency per query (seconds)", fontsize=12, fontweight='bold')
#     plt.title("Latency vs 1-Recall@1 on SIFT1M\n(HNSW vs DiskANN with Varying Parameters)", fontsize=14, fontweight='bold')
#     plt.legend(fontsize=10)
#     plt.grid(True, alpha=0.3)
#     plt.tight_layout()
#     plt.savefig(plot_path, dpi=300, bbox_inches='tight')
#     plt.show()
#     print(f"Plot saved as {plot_path}")
    
#     # Print summary
#     print("\n" + "="*60)
#     print("SUMMARY")
#     print("="*60)
#     print("\nHNSW Results:")
#     print(hnsw_df[['M', 'efSearch', 'Recall@1', 'Latency']].to_string(index=False))



# def plot_diskann(plot_path="ann_latency_vs_recall_multi.png", csv_path="part3/ann_results_part3.csv"):
#     """Plot latency vs 1-Recall@1 for DiskANN"""
#     disk_df = pd.read_csv(csv_path)

#     plt.figure(figsize=(12, 8))

#     # Sort by Recall@1 for better curve
#     disk_df = disk_df.sort_values('Recall@1')
#     plt.plot(disk_df["Recall@1"], disk_df["Latency"], 's-', label="DiskANN", linewidth=2, markersize=8, color='orange')
#     # Annotate only a few points to avoid clutter
#     step = max(1, len(disk_df) // 5)
#     for i, (_, row) in enumerate(disk_df.iterrows()):
#         if i % step == 0 or i == len(disk_df) - 1:
#             plt.text(row["Recall@1"], row["Latency"], 
#                     f"R={int(row['R'])},L={int(row['Lsearch'])}", 
#                     fontsize=8, alpha=0.7)

#     plt.xlabel("1-Recall@1", fontsize=12, fontweight='bold')
#     plt.ylabel("Latency per query (seconds)", fontsize=12, fontweight='bold')
#     plt.title("Latency vs Recall on SIFT1M\n(HNSW vs DiskANN with Varying Parameters)", fontsize=14, fontweight='bold')
#     plt.legend(fontsize=10)
#     plt.grid(True, alpha=0.3)
#     plt.tight_layout()
#     plt.savefig(plot_path, dpi=300, bbox_inches='tight')
#     plt.show()
#     print(f"Plot saved as {plot_path}")
    
#     # Print summary
#     print("\n" + "="*60)
#     print("SUMMARY")
#     print("="*60)
#     print("\nDiskANN Results:")
#     print(disk_df[['R', 'Lsearch', 'Recall@1', 'Latency']].to_string(index=False))


# plot_hnsw()
# plot_diskann()