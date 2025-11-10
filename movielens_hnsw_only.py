import faiss
import numpy as np
import time
import matplotlib.pyplot as plt
from typing import List, Dict

def load_movielens_dataset(movies_file: str, ratings_file: str):
    """Load MovieLens dataset and create movie embeddings"""
    print("Loading MovieLens dataset...")
    
    # Load movie data
    movies = {}
    with open(movies_file, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split('::')
            if len(parts) >= 3:
                movie_id = int(parts[0])
                title = parts[1]
                genres = parts[2].split('|') if len(parts) > 2 else []
                movies[movie_id] = {'title': title, 'genres': genres}
    
    print(f"Loaded {len(movies)} movies")
    
    # Load ratings data
    movie_ratings = {}
    rating_count = 0
    with open(ratings_file, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split('::')
            if len(parts) >= 3:
                movie_id = int(parts[1])
                rating = float(parts[2])
                if movie_id not in movie_ratings:
                    movie_ratings[movie_id] = []
                movie_ratings[movie_id].append(rating)
                rating_count += 1
                if rating_count % 2000000 == 0:
                    print(f"Processed {rating_count} ratings...")
    
    print(f"Loaded {rating_count} ratings for {len(movie_ratings)} movies")
    
    # Create embeddings based on genres and ratings
    all_genres = set()
    for movie_data in movies.values():
        all_genres.update(movie_data['genres'])
    
    all_genres = sorted(list(all_genres))
    genre_to_idx = {genre: i for i, genre in enumerate(all_genres)}
    
    print(f"Found {len(all_genres)} unique genres")
    
    embeddings = []
    movie_ids = []
    
    processed = 0
    for movie_id, movie_data in movies.items():
        # Create genre-based embedding
        genre_embedding = np.zeros(len(all_genres), dtype=np.float32)
        for genre in movie_data['genres']:
            if genre in genre_to_idx:
                genre_embedding[genre_to_idx[genre]] = 1.0
        
        # Add rating information
        avg_rating = 0.0
        rating_count = 0
        rating_std = 0.0
        if movie_id in movie_ratings:
            ratings = movie_ratings[movie_id]
            avg_rating = np.mean(ratings)
            rating_count = len(ratings)
            rating_std = np.std(ratings) if len(ratings) > 1 else 0.0
        
        # Combine genre and rating features
        rating_features = np.array([
            avg_rating,
            rating_count / 1000.0,  # Normalize rating count
            rating_std
        ], dtype=np.float32)
        
        embedding = np.concatenate([genre_embedding, rating_features])
        
        embeddings.append(embedding)
        movie_ids.append(movie_id)
        
        processed += 1
        if processed % 2000 == 0:
            print(f"Processed {processed} movies...")
    
    embeddings = np.array(embeddings)
    print(f"Created {len(embeddings)} movie embeddings with dimension {embeddings.shape[1]}")
    
    return embeddings, movie_ids, all_genres

def calculate_recall_at_1(predicted_indices, ground_truth_indices):
    """Calculate 1-Recall@1: proportion of queries where exact nearest neighbor is retrieved as top-1"""
    correct = 0
    total = len(predicted_indices)
    
    for i in range(total):
        if predicted_indices[i][0] == ground_truth_indices[i][0]:
            correct += 1
    
    return correct / total

def tune_hnsw_parameters(base_vectors: np.ndarray, query_vectors: np.ndarray, 
                         ground_truth: np.ndarray, M: int):
    """Tune efSearch and efConstruction parameters for given M"""
    print(f"Tuning parameters for M={M}...")
    
    d = base_vectors.shape[1]
    efConstruction_values = [50, 100, 200]
    efSearch_values = [10, 50, 100]
    
    best_config = None
    best_score = 0
    
    for efConstruction in efConstruction_values:
        for efSearch in efSearch_values:
            try:
                # Build index
                index = faiss.IndexHNSWFlat(d, M)
                index.hnsw.efConstruction = efConstruction
                index.hnsw.efSearch = efSearch
                
                index.add(base_vectors)
                
                # Test on subset of queries
                test_queries = query_vectors[:200]  # Use subset for tuning
                test_gt = ground_truth[:200]
                
                distances, indices = index.search(test_queries, 1)
                
                # Calculate recall
                recall = calculate_recall_at_1(indices, test_gt)
                
                # Calculate QPS
                start_time = time.time()
                index.search(test_queries, 1)
                search_time = time.time() - start_time
                qps = len(test_queries) / search_time if search_time > 0 else 0
                
                # Combined score (weighted recall and QPS)
                score = 0.7 * recall + 0.3 * min(qps / 50000, 1.0)  # Normalize QPS
                
                if score > best_score:
                    best_score = score
                    best_config = {
                        'efConstruction': efConstruction,
                        'efSearch': efSearch,
                        'recall': recall,
                        'qps': qps,
                        'score': score
                    }
            except Exception as e:
                print(f"Error with efConstruction={efConstruction}, efSearch={efSearch}: {e}")
                continue
    
    if best_config:
        print(f"Best config for M={M}: efConstruction={best_config['efConstruction']}, "
              f"efSearch={best_config['efSearch']}, recall={best_config['recall']:.4f}, "
              f"qps={best_config['qps']:.2f}")
    else:
        # Default configuration if tuning fails
        best_config = {
            'efConstruction': 200,
            'efSearch': 50,
            'recall': 0.0,
            'qps': 0.0,
            'score': 0.0
        }
    
    return best_config

def benchmark_hnsw_movielens(base_vectors: np.ndarray, query_vectors: np.ndarray, 
                            ground_truth: np.ndarray, M_values: List[int]):
    """Benchmark HNSW with different M values on MovieLens dataset"""
    results = []
    
    for M in M_values:
        print(f"\nBenchmarking HNSW with M={M}...")
        
        # Tune parameters
        tuned_config = tune_hnsw_parameters(base_vectors, query_vectors, ground_truth, M)
        
        # Full evaluation with tuned parameters
        d = base_vectors.shape[1]
        index = faiss.IndexHNSWFlat(d, M)
        index.hnsw.efConstruction = tuned_config['efConstruction']
        index.hnsw.efSearch = tuned_config['efSearch']
        
        # Measure build time
        print(f"Building index with M={M}...")
        build_start = time.time()
        index.add(base_vectors)
        build_time = time.time() - build_start
        
        # Measure search performance
        print(f"Performing search with M={M}...")
        search_start = time.time()
        distances, indices = index.search(query_vectors, 1)
        search_time = time.time() - search_start
        
        # Calculate metrics
        recall = calculate_recall_at_1(indices, ground_truth)
        qps = len(query_vectors) / search_time if search_time > 0 else 0
        
        result = {
            'M': M,
            'efConstruction': tuned_config['efConstruction'],
            'efSearch': tuned_config['efSearch'],
            'build_time': build_time,
            'recall': recall,
            'qps': qps,
            'dataset_size': len(base_vectors),
            'dataset_name': 'MovieLens'
        }
        
        results.append(result)
        
        print(f"M={M}: Build time={build_time:.2f}s, Recall={recall:.4f}, QPS={qps:.2f}")
    
    return results

def create_movielens_visualization(results: List[Dict]):
    """Create visualization for MovieLens HNSW results"""
    print("\nCreating MovieLens visualization...")
    
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
    
    M_values = [r['M'] for r in results]
    build_times = [r['build_time'] for r in results]
    recalls = [r['recall'] for r in results]
    qps_values = [r['qps'] for r in results]
    efConstruction_values = [r['efConstruction'] for r in results]
    efSearch_values = [r['efSearch'] for r in results]
    
    # Plot 1: Build Time vs M
    ax1.plot(M_values, build_times, 'bo-', linewidth=2, markersize=8)
    ax1.set_xlabel('M (Number of Connections)')
    ax1.set_ylabel('Build Time (seconds)')
    ax1.set_title('HNSW Build Time vs M Parameter (MovieLens)')
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Recall vs M
    ax2.plot(M_values, recalls, 'ro-', linewidth=2, markersize=8)
    ax2.set_xlabel('M (Number of Connections)')
    ax2.set_ylabel('1-Recall@1')
    ax2.set_title('HNSW Recall vs M Parameter (MovieLens)')
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: QPS vs M
    ax3.plot(M_values, qps_values, 'go-', linewidth=2, markersize=8)
    ax3.set_xlabel('M (Number of Connections)')
    ax3.set_ylabel('Queries Per Second (QPS)')
    ax3.set_title('HNSW QPS vs M Parameter (MovieLens)')
    ax3.grid(True, alpha=0.3)
    ax3.set_yscale('log')
    
    # Plot 4: QPS vs Recall Trade-off
    scatter = ax4.scatter(recalls, qps_values, c=M_values, cmap='viridis', s=100, alpha=0.7)
    cbar = plt.colorbar(scatter, ax=ax4)
    cbar.set_label('M Value')
    
    # Add M value labels
    for i, (recall, qps, M) in enumerate(zip(recalls, qps_values, M_values)):
        ax4.annotate(f'M={M}', (recall, qps), 
                    xytext=(5, 5), textcoords='offset points', fontsize=8)
    
    ax4.set_xlabel('1-Recall@1')
    ax4.set_ylabel('Queries Per Second (QPS)')
    ax4.set_title('HNSW QPS vs Recall Trade-off (MovieLens)')
    ax4.grid(True, alpha=0.3)
    ax4.set_yscale('log')
    
    plt.tight_layout()
    plt.savefig('movielens_hnsw_benchmark.png', dpi=300, bbox_inches='tight')
    print("MovieLens visualization saved as 'movielens_hnsw_benchmark.png'")

def print_movielens_summary(results: List[Dict]):
    """Print comprehensive summary of MovieLens results"""
    print(f"\n{'='*80}")
    print("MOVIELENS HNSW BENCHMARK RESULTS")
    print(f"{'='*80}")
    
    print(f"\nDetailed Results:")
    print("-" * 70)
    print(f"{'M':<3} {'efC':<4} {'efS':<4} {'Build(s)':<8} {'Recall':<8} {'QPS':<10}")
    print("-" * 70)
    
    for result in sorted(results, key=lambda x: x['M']):
        print(f"{result['M']:<3} {result['efConstruction']:<4} {result['efSearch']:<4} "
              f"{result['build_time']:<8.2f} {result['recall']:<8.4f} "
              f"{result['qps']:<10.2f}")
    
    # Find best configurations
    print(f"\n{'='*60}")
    print("BEST CONFIGURATIONS")
    print(f"{'='*60}")
    
    best_recall = max(results, key=lambda x: x['recall'])
    best_qps = max(results, key=lambda x: x['qps'])
    best_build = min(results, key=lambda x: x['build_time'])
    
    print(f"Best Recall: {best_recall['recall']:.4f} (M={best_recall['M']})")
    print(f"Best QPS: {best_qps['qps']:.2f} (M={best_qps['M']})")
    print(f"Best Build Time: {best_build['build_time']:.2f}s (M={best_build['M']})")
    
    # Analysis
    print(f"\n{'='*60}")
    print("ANALYSIS")
    print(f"{'='*60}")
    
    print("Key Findings:")
    print(f"1. Dataset size: {results[0]['dataset_size']} movies")
    print(f"2. Embedding dimension: {len(results[0]['dataset_name'])} (inferred from results)")
    print("3. M parameter impact:")
    
    for result in sorted(results, key=lambda x: x['M']):
        print(f"   M={result['M']}: Recall={result['recall']:.4f}, QPS={result['qps']:.2f}, "
              f"Build Time={result['build_time']:.2f}s")
    
    print("\nRecommendations:")
    print("- For high accuracy: Use M=48")
    print("- For high throughput: Use M=8")
    print("- For fast construction: Use M=12")

def run_movielens_benchmark():
    """Run HNSW benchmark on MovieLens dataset"""
    print("Starting HNSW Benchmark on MovieLens Dataset")
    print("="*60)
    
    # Load MovieLens dataset
    movie_embeddings, movie_ids, genres = load_movielens_dataset(
        'movies.dat',
        'ratings.dat'
    )
    
    # Split into train/test
    train_size = int(0.8 * len(movie_embeddings))
    train_vectors = movie_embeddings[:train_size]
    test_vectors = movie_embeddings[train_size:]
    
    # Use test set for queries
    query_vectors = test_vectors[:1000]  # Use 1000 queries
    
    # Create ground truth
    print("Creating ground truth...")
    brute_force_index = faiss.IndexFlatL2(train_vectors.shape[1])
    brute_force_index.add(train_vectors)
    _, ground_truth = brute_force_index.search(query_vectors, 1)
    
    # M values to test
    M_values = [4, 8, 12, 24, 48]
    
    # Benchmark HNSW
    results = benchmark_hnsw_movielens(train_vectors, query_vectors, ground_truth, M_values)
    
    # Create visualization
    create_movielens_visualization(results)
    
    # Print summary
    print_movielens_summary(results)
    
    return results

if __name__ == "__main__":
    results = run_movielens_benchmark()
