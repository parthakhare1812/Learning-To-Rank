import xgboost as xgb
import numpy as np

class SearchRanker:
    def __init__(self):
        # rank:ndcg -> Optimize Normalized Discounted Cumulative Gain
        # rank:pairwise -> Optimize pair swapping
        self.model = xgb.XGBRanker(  
            objective='rank:ndcg',
            learning_rate=0.1,
            gamma=1.0,
            min_child_weight=0.1,
            max_depth=6,
            n_estimators=100,
            tree_method="hist", # Faster
            random_state=42
        )
        
    def fit(self, X, y, qids):
        """
        Trains the ranker.
        CRITICAL: We must convert qids (1,1,1,2,2) into group sizes (3, 2).
        """
        # Count how many docs are in each query
        # qids must be sorted!
        unique_qids, group_counts = np.unique(qids, return_counts=True)
        
        print("Training XGBRanker...")
        # We pass 'group' to fit()
        self.model.fit(
            X, y,
            group=group_counts,
            verbose=True
        )
        print("Training complete.")
        
    def predict(self, X):
        """
        Returns relevance scores. 
        We sort the items based on these scores to get the final rank.
        """
        return self.model.predict(X)