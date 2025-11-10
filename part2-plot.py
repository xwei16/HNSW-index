import re
import matplotlib.pyplot as plt
from collections import defaultdict

def parse_log_file(filename='output.log'):
    """Parse the output.log file and extract benchmark results."""
    all_results = []
    
    with open(filename, 'r') as f:
        content = f.read()
    
    # Split by dataset benchmarking sections
    dataset_sections = re.split(r'={60,}\nBenchmarking (.+?)\n={60,}', content)
    
    # Process each dataset (skip the first element which is the header)
    for i in range(1, len(dataset_sections), 2):
        dataset_name = dataset_sections[i].strip()
        dataset_content = dataset_sections[i + 1]
        
        # Extract dataset size
        size_match = re.search(r'Dataset size: (\d+)', dataset_content)
        if not size_match:
            continue
        dataset_size = int(size_match.group(1))
        
        # Extract results for each M value
        m_sections = re.split(r'Testing M=(\d+)\.\.\.', dataset_content)
        
        for j in range(1, len(m_sections), 2):
            M = int(m_sections[j])
            m_content = m_sections[j + 1]
            
            # Extract build time, QPS, and recall
            build_time_match = re.search(r'Build time: ([\d.]+)s', m_content)
            qps_match = re.search(r'QPS: ([\d.]+)', m_content)
            recall_match = re.search(r'Recall@1: ([\d.]+)', m_content)
            
            if build_time_match and qps_match and recall_match:
                result = {
                    'dataset': dataset_name,
                    'dataset_size': dataset_size,
                    'M': M,
                    'build_time': float(build_time_match.group(1)),
                    'qps': float(qps_match.group(1)),
                    'recall': float(recall_match.group(1))
                }
                all_results.append(result)
    
    return all_results

def plot_results(all_results):
    """Create plots for QPS vs Recall and Build Time vs Recall."""
    
    # Organize results by dataset
    dataset_results = defaultdict(list)
    for result in all_results:
        dataset_results[result['dataset']].append(result)
    
    # Sort results within each dataset by recall
    for dataset in dataset_results:
        dataset_results[dataset].sort(key=lambda x: x['recall'])
    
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
        for recall, qps, M in zip(recalls, qps_values, M_values):
            plt.annotate(f'M={M}', 
                        xy=(recall, qps),
                        xytext=(5, 5),
                        textcoords='offset points',
                        fontsize=8,
                        alpha=0.7)
    
    plt.xlabel('Recall@1', fontsize=12, fontweight='bold')
    plt.ylabel('QPS (Queries Per Second)', fontsize=12, fontweight='bold')
    plt.title('QPS vs Recall for Different Dataset Sizes', fontsize=14, fontweight='bold')
    plt.legend(loc='best', fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('qps_vs_recall.png', dpi=300, bbox_inches='tight')
    print("Saved: qps_vs_recall.png")
    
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
        for recall, build_time, M in zip(recalls, build_times, M_values):
            plt.annotate(f'M={M}', 
                        xy=(recall, build_time),
                        xytext=(5, 5),
                        textcoords='offset points',
                        fontsize=8,
                        alpha=0.7)
    
    plt.xlabel('Recall@1', fontsize=12, fontweight='bold')
    plt.ylabel('Index Build Time (seconds)', fontsize=12, fontweight='bold')
    plt.title('Index Build Time vs Recall for Different Dataset Sizes', fontsize=14, fontweight='bold')
    plt.legend(loc='best', fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('buildtime_vs_recall.png', dpi=300, bbox_inches='tight')
    print("Saved: buildtime_vs_recall.png")
    
    plt.show()

def print_summary(all_results):
    """Print a summary of the results."""
    print("\n" + "="*60)
    print("BENCHMARK RESULTS SUMMARY")
    print("="*60)
    
    dataset_results = defaultdict(list)
    for result in all_results:
        dataset_results[result['dataset']].append(result)
    
    for dataset in sorted(dataset_results.keys()):
        results = dataset_results[dataset]
        print(f"\n{dataset}:")
        print(f"  Dataset size: {results[0]['dataset_size']:,}")
        print(f"  Results by M:")
        
        for result in sorted(results, key=lambda x: x['M']):
            print(f"    M={result['M']:2d}: "
                  f"Recall={result['recall']:.4f}, "
                  f"QPS={result['qps']:>10,.2f}, "
                  f"Build Time={result['build_time']:>8.2f}s")

def main():
    """Main function to parse log and create plots."""
    print("Parsing output.log...")
    all_results = parse_log_file('part2/output.log')
    
    if not all_results:
        print("Error: No results found in output.log")
        return
    
    print(f"Found {len(all_results)} benchmark results")
    
    # Print summary
    print_summary(all_results)
    
    # Create plots
    print("\n" + "="*60)
    print("Creating plots...")
    print("="*60)
    plot_results(all_results)
    
    print("\nGenerated files:")
    print("  - qps_vs_recall.png")
    print("  - buildtime_vs_recall.png")

if __name__ == "__main__":
    main()