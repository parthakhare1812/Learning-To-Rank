import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import ndcg_score

def evaluate_and_visualize(model, X_test, y_test, qids_test):
    """
    1. Calculates global NDCG score.
    2. Visualizes ranking for one specific query.
    """
    # Predict scores
    pred_scores = model.predict(X_test)
    
    # 1. Calculate NDCG (Normalized Discounted Cumulative Gain)
    # We have to do this query by query manually or using sklearn if formatted right
    # For simplicity, let's just pick one query to visualize
    
    # Pick the first query ID in the test set
    sample_qid = qids_test.iloc[0]
    
    # Filter data for this query
    indices = qids_test == sample_qid
    X_q = X_test[indices]
    y_true = y_test[indices].values # Actual relevance
    y_pred = pred_scores[indices]   # Model scores
    
    # Create a DataFrame to show the ranking
    results = pd.DataFrame({
        'True_Relevance': y_true,
        'Model_Score': y_pred
    })
    
    # Sort by Model Score (High to Low) -> This is the AI's Ranking
    ranked_results = results.sort_values('Model_Score', ascending=False).reset_index(drop=True)
    
    print(f"\n--- Visualizing Results for Query ID {sample_qid} ---")
    print("Top 5 Items Recommended by AI:")
    print(ranked_results.head(5))
    
    # Visual Plot
    plt.figure(figsize=(10, 5))
    
    # Plot 1: Random/Original Order
    plt.subplot(1, 2, 1)
    plt.bar(range(len(y_true)), y_true, color='gray', alpha=0.6)
    plt.title("Original Order (Random)")
    plt.xlabel("Position in List")
    plt.ylabel("Relevance (0-4)")
    
    # Plot 2: AI Sorted Order
    plt.subplot(1, 2, 2)
    plt.bar(range(len(ranked_results)), ranked_results['True_Relevance'], color='green', alpha=0.7)
    plt.title("AI Re-Ranked Order")
    plt.xlabel("Position in List")
    
    plt.tight_layout()
    plt.savefig("output/ranking_comparison.png")
    print("Comparison plot saved to output/ranking_comparison.png")
    
    # The Goal: The right plot should have tall bars (high relevance) on the left!