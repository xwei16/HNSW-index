import os
import time
import numpy as np
import faiss
import matplotlib.pyplot as plt
from collections import defaultdict

# ============================================================
# Configuration
# ============================================================
M_VALUES = [4, 8, 12, 24, 48]
EF_CONSTRUCTION = 200
EF_SEARCH = 50


# ============================================================
# Data Loading and Preprocessing
# ============================================================
def load_dataset(movies_path: str, ratings_path: str):
    """
    Loads and processes MovieLens data into movie embeddings.
    Each movie embedding is a genre one-hot vector + rating statistics.
    """
    print(f"📂 Loading MovieLens data...")
    
    # Load movies
    movies = {}
    with open(movies_path, 'r', encoding='latin-1') as f:
        for line in f:
            parts = line.strip().split("::")
            if len(parts) == 3:
                movie_id = int(parts[0])
                title = parts[1]
                genres = parts[2].split('|')
                movies[movie_id] = {'title': title, 'genres': genres}
    
    print(f"✅ Loaded {len(movies)} movies")
    
    # Get all unique genres
    all_genres = set()
    for movie_data in movies.values():
        all_genres.update(movie_data['genres'])
    
    all_genres = sorted(list(all_genres))
    genre_to_idx = {g: i for i, g in enumerate(all_genres)}
    genre_dim = len(all_genres)
    print(f"✅ Found {genre_dim} unique genres")
    
    # Load ratings
    movie_ratings = defaultdict(list)
    rating_count = 0
    with open(ratings_path, 'r', encoding='latin-1') as f:
        for line in f:
            parts = line.strip().split("::")
            if len(parts) == 4:
                user_id = int(parts[0])
                movie_id = int(parts[1])
                rating = float(parts[2])
                if movie_id in movies:
                    movie_ratings[movie_id].append(rating)
                    rating_count += 1
                    if rating_count % 200000 == 0:
                        print(f"   Processed {rating_count} ratings...")
    
    print(f"✅ Loaded {rating_count} ratings for {len(movie_ratings)} movies")
    
    # Create movie embeddings
    embeddings = []
    movie_ids = []
    
    for movie_id, movie_data in movies.items():
        # Genre one-hot encoding
        genre_vec = np.zeros(genre_dim, dtype=np.float32)
        for genre in movie_data['genres']:
            genre_vec[genre_to_idx[genre]] = 1.0
        
        # Rating statistics
        if movie_id in movie_ratings:
            ratings = movie_ratings[movie_id]
            avg_rating = np.mean(ratings)
            rating_count = len(ratings)
            rating_std = np.std(ratings) if len(ratings) > 1 else 0.0
        else:
            avg_rating = 0.0
            rating_count = 0
            rating_std = 0.0
        
        # Combine features
        rating_features = np.array([
            avg_rating,
            rating_count / 1000.0,  # Normalize
            rating_std
        ], dtype=np.float32)
        
        embedding = np.concatenate([genre_vec, rating_features])
        embeddings.append(embedding)
        movie_ids.append(movie_id)
    
    embeddings = np.array(embeddings)
    print(f"🎬 Generated movie embeddings: {embeddings.shape}")
    
    # Diagnostics
    print(f"\n🔍 DIAGNOSTICS:")
    print(f"   Mean L2 norm: {np.mean(np.linalg.norm(embeddings, axis=1)):.4f}")
    unique_embeddings = np.unique(embeddings, axis=0)
    print(f"   Unique embeddings: {len(unique_embeddings)} ({len(unique_embeddings)/len(embeddings)*100:.1f}%)")
    
    # Train/test split
    n_train = int(0.8 * len(embeddings))
    train = embeddings[:n_train]
    test = embeddings[n_train:]
    
    print(f"\n📊 Split: Train={len(train)}, Test={len(test)}")
    
    return train, test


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
def benchmark_hnsw(movies_path, ratings_path):
    """Benchmark FAISS HNSW index on MovieLens embeddings."""
    train, test = load_dataset(movies_path, ratings_path)
    
    # Use subset of test set as queries
    queries = test[:min(1000, len(test))]
    print(f"📝 Using {len(queries)} queries from test set")
    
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
    
    return results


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
    plt.savefig("movielens_hnsw_benchmark.png", dpi=300, bbox_inches='tight')
    print("\n📈 Saved visualization: movielens_hnsw_benchmark.png")


# ============================================================
# Summary & Main
# ============================================================
def print_summary(results):
    print(f"\n{'='*80}")
    print("MOVIELENS HNSW BENCHMARK RESULTS")
    print(f"{'='*80}")
    print(f"Fixed Parameters: efConstruction={EF_CONSTRUCTION}, efSearch={EF_SEARCH}")
    
    print(f"\nDetailed Results:")
    print("-" * 70)
    print(f"{'M':<4} {'Build(s)':<12} {'Recall@1':<12} {'QPS':<12}")
    print("-" * 70)
    
    for r in results:
        print(f"{r['M']:<4} {r['build_time']:<12.2f} {r['recall']:<12.4f} {r['qps']:<12.2f}")
    
    # Best configurations
    print(f"\n{'='*80}")
    print("BEST CONFIGURATIONS")
    print(f"{'='*80}")
    
    best_recall = max(results, key=lambda x: x['recall'])
    best_qps = max(results, key=lambda x: x['qps'])
    best_build = min(results, key=lambda x: x['build_time'])
    
    print(f"Best Recall:     {best_recall['recall']:.4f} at M={best_recall['M']}")
    print(f"Best QPS:        {best_qps['qps']:.2f} at M={best_qps['M']}")
    print(f"Best Build Time: {best_build['build_time']:.2f}s at M={best_build['M']}")
    
    print(f"\n{'='*80}")
    print("RECOMMENDATIONS")
    print(f"{'='*80}")
    print("• For high accuracy: Use M=48")
    print("• For high throughput: Use M=8")
    print("• For fast indexing: Use M=4")
    print("• Balanced trade-off: Use M=12 or M=24")


def main():
    movies_path = "movies.dat"
    ratings_path = "ratings.dat"

    if not os.path.exists(movies_path) or not os.path.exists(ratings_path):
        print("❌ MovieLens files not found in current directory.")
        print("   Expected: movies.dat and ratings.dat")
        return

    results = benchmark_hnsw(movies_path, ratings_path)
    create_visualization(results)
    print_summary(results)


if __name__ == "__main__":
    main()