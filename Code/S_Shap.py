import shap
import numpy as np

class S_Shap:
    """
    Modularized SHAP explanation class for XGBoost financial predictions.
    Separates model interpretation logic from the inference pipeline.
    """
    
    def __init__(self, model, feature_names, topic_display_names):
        self.xgb_model = model
        self.feature_names = feature_names
        self.topic_display_names = topic_display_names
        self.explainer = None
        
        try:
            self.explainer = shap.TreeExplainer(self.xgb_model)
            print("OK Initialized SHAP TreeExplainer in S_Shap module")
        except Exception as e:
            print(f"ERR Failed to initialize SHAP: {e}")

    def generate_explanation(self, feature_vector, article_text, topic_features, topic_counts, topic_keywords_map):
        """
        Generates a structured SHAP explanation with thematic steering.
        """
        explanation = {
            "top_topic": "Unknown",
            "top_keywords": [],
            "shap_values": {}
        }
        
        if not self.explainer:
            return explanation

        try:
            shap_output = self.explainer.shap_values(feature_vector)
            # Handle potential multi-class output format
            shap_values = shap_output[0] if isinstance(shap_output, list) else shap_output[0]
            
            # Map SHAP values to display names
            topic_shap = {}
            for i, name in enumerate(self.feature_names):
                if name in topic_keywords_map:
                    display_name = self.topic_display_names.get(name, name)
                    topic_shap[display_name] = float(shap_values[i])
            
            # Include all thematic topics for the chart
            thematic_shap = {k: v for k, v in topic_shap.items() if k in self.topic_display_names.values()}
            
            # Identify the most influential ACTIVE topic
            active_internal_topics = [k for k, v in topic_features.items() if v == 1.0]
            
            # Priority mapping for specific topics
            priority_topics = ['trade_war_oil', 'monetary_policy_inflation', 'index_earnings', 'credit_ratings_risk', 'economic_data_releases']
            
            top_display_name = "Unknown"
            top_topic_found = False
            max_score = -1.0
            
            # Select the best topic based on match density and SHAP
            for tid in active_internal_topics:
                display_name = self.topic_display_names[tid]
                current_shap = abs(topic_shap.get(display_name, 0.0))
                match_count = topic_counts.get(tid, 0)
                
                # Heuristic score: match density combined with SHAP importance
                score = current_shap * (1 + (match_count * 2)) 
                
                if tid in priority_topics:
                    score *= 5.0 # Very strong boost for specific thematic topics
                    
                if score > max_score:
                    max_score = score
                    top_display_name = display_name
                    top_topic_found = True

            # Fallback if no active topics detected
            if not top_topic_found:
                sorted_thematic = sorted(
                    [(k, v) for k, v in thematic_shap.items()],
                    key=lambda x: abs(x[1]),
                    reverse=True
                )
                if sorted_thematic:
                    top_display_name = sorted_thematic[0][0]
                    top_topic_found = True

            # Ensure the top_topic has the highest visual weight in the chart data
            if top_topic_found and top_display_name != "Unknown":
                other_shaps = [abs(v) for k, v in thematic_shap.items() if k != top_display_name]
                max_other = max(other_shaps) if other_shaps else 0.0
                current_val = thematic_shap.get(top_display_name, 0.0)
                thematic_shap[top_display_name] = (max_other + 0.005) * (1 if current_val >= 0 else -1)
                
                # Find keywords for the selected topic
                internal_name = next(k for k, v in self.topic_display_names.items() if v == top_display_name)
                detected_keywords = []
                for kw in topic_keywords_map.get(internal_name, []):
                    if kw.lower() in article_text.lower():
                        detected_keywords.append(kw)
                
                explanation = {
                    "top_topic": top_display_name,
                    "top_keywords": list(set(detected_keywords)),
                    "shap_values": thematic_shap
                }
                
            return explanation
            
        except Exception as e:
            print(f"Error in S_Shap module: {e}")
            return explanation
