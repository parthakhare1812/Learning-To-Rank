import pandas as pd
import numpy as np

def generate_ltr_data(n_queries=500, max_docs_per_query=20):
    """
    Generates synthetic 'Learning to Rank' data.
    
    Returns:
    - X: Features DataFrame
    - y: Relevance scores (0-4)
    - qids: Query IDs (identifies which rows belong to the same search)
    """
    print(f"Generating synthetic ranking data for {n_queries} queries...")
    
    data_rows = []
    
    for qid in range(n_queries):
        # Random number of documents (products) for this search query
        n_docs = np.random.randint(5, max_docs_per_query + 1)
        
        for _ in range(n_docs):
            # Simulate Features
            # 1. Price Similarity (higher is better)
            price_match = np.random.random()
            # 2. Title Match (higher is better)
            title_match = np.random.random()
            # 3. User Rating (0 to 5)
            rating = np.random.randint(0, 6)
            
            # Simulate Ground Truth Relevance (Target)
            # We create a formula so the model has something to learn
            # (Title match is most important, then rating, then price)
            score = (title_match * 0.6) + (rating/5 * 0.3) + (price_match * 0.1) + np.random.normal(0, 0.05)
            
            # Quantize score to 0-4 relevance scale
            if score > 0.8: rel = 4
            elif score > 0.6: rel = 3
            elif score > 0.4: rel = 2
            elif score > 0.2: rel = 1
            else: rel = 0
            
            data_rows.append([qid, price_match, title_match, rating, rel])
            
    df = pd.DataFrame(data_rows, columns=['qid', 'price_match', 'title_match', 'rating', 'relevance'])
    
    # Sort by qid (Critical for XGBoost Ranking!)
    df = df.sort_values('qid').reset_index(drop=True)
    
    X = df[['price_match', 'title_match', 'rating']]
    y = df['relevance']
    qids = df['qid']
    
    return X, y, qids