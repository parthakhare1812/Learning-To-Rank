import sys
import os
import pandas as pd
from sklearn.model_selection import train_test_split

sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.data_gen import generate_ltr_data
from src.ranker_model import SearchRanker
from src.evaluator import evaluate_and_visualize

def main():
    if not os.path.exists('output'):
        os.makedirs('output')

    # 1. Generate Data
    # 1000 queries, max 20 products per query
    X, y, qids = generate_ltr_data(n_queries=1000)
    
    # 2. Split Data
    # Splitting LTR data is tricky! You cannot split rows randomly.
    # You must split by Query ID (User A's search must be fully in Train or fully in Test).
    unique_qids = qids.unique()
    train_qids, test_qids = train_test_split(unique_qids, test_size=0.2, random_state=42)
    
    # Boolean masking to split the actual rows
    train_mask = qids.isin(train_qids)
    test_mask = qids.isin(test_qids)
    
    X_train, y_train = X[train_mask], y[train_mask]
    qids_train = qids[train_mask]
    
    X_test, y_test = X[test_mask], y[test_mask]
    qids_test = qids[test_mask]
    
    print(f"Train Groups: {len(train_qids)}, Test Groups: {len(test_qids)}")
    
    # 3. Train Model
    ranker = SearchRanker()
    ranker.fit(X_train, y_train, qids_train)
    
    # 4. Evaluate
    evaluate_and_visualize(ranker, X_test, y_test, qids_test)

if __name__ == "__main__":
    main()