# Inference Pipeline Module
# Implements the full research pipeline for real-time prediction

import os
import re
import numpy as np
import pandas as pd
import torch
import joblib
from datetime import datetime
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import PyPDF2
from io import BytesIO
import shap
import json
import sys

# Ensure the Code directory is in the path for modular components
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
code_path = os.path.join(project_root, "Code")
if code_path not in sys.path:
    sys.path.append(code_path)

from S_Shap import S_Shap

class InferencePipeline:
    """
    End-to-end inference pipeline for S&P 500 index movement prediction
    """
    
    def __init__(self):
        self.project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.model_path = os.path.join(self.project_root, "Data", "results", "xgboost_sp500_model.pkl")
        
        # Load XGBoost model
        self.model_loaded = False
        try:
            self.xgb_model = joblib.load(self.model_path)
            self.model_loaded = True
            print(f"OK Loaded XGBoost model from {self.model_path}")
        except Exception as e:
            print(f"ERR Failed to load XGBoost model: {e}")
            self.xgb_model = None
        
        # Load FinBERT model
        self.finbert_model_name = "ProsusAI/finbert"
        try:
            self.finbert_tokenizer = AutoTokenizer.from_pretrained(self.finbert_model_name)
            self.finbert_model = AutoModelForSequenceClassification.from_pretrained(self.finbert_model_name)
            self.finbert_model.eval()
            print(f"OK Loaded FinBERT model")
        except Exception as e:
            print(f"ERR Failed to load FinBERT: {e}")
            self.finbert_tokenizer = None
            self.finbert_model = None
        
        # Feature names (must match training data order)
        self.feature_names = [
            'sentiment_score',
            'credit_ratings_risk',
            'monetary_policy_inflation',
            'banking_financial_markets',
            'us_politics_geopolitics',
            'economic_data_releases',
            'stock_market_performance',
            'trade_war_oil',
            'corporate_business_activity',
            'elections_fiscal_policy',
            'index_earnings',
            'tf_market',
            'tf_economy',
            'tf_bank',
            'tf_oil_energy',
            'tf_trade',
            'tf_stock',
            'tf_fed',
            'tf_rate',
            'tf_inflation',
            'tf_earnings',
            'tf_debt'
        ]

        # Topic Keywords for Explanation
        self.topic_keywords_map = {
            'credit_ratings_risk': ['fitch rating', 'moodys rating', 's&p rating', 'credit rating', 'downgrade', 'credit outlook', 'default risk', 'sovereign debt', 'rating agency', 'creditworthiness'],
            'monetary_policy_inflation': ['federal reserve', 'interest rate', 'hawkish', 'dovish', 'fomc', 'jerome powell', 'inflation', 'cpi', 'monetary policy', 'rate hike', 'rate cut'],
            'banking_financial_markets': ['investment bank', 'lehman', 'goldman', 'wall street', 'bond yield', 'liquidity', 'interbank', 'financial stability', 'bank run', 'capital adequacy'],
            'us_politics_geopolitics': ['white house', 'sanctions', 'diplomacy', 'taiwan', 'ukraine', 'foreign policy', 'nato', 'united nations', 'political summit', 'state department'],
            'economic_data_releases': ['gdp', 'cpi', 'unemployment', 'payroll', 'economic data', 'pmi', 'retail sales', 'industrial production', 'consumer confidence'],
            'stock_market_performance': ['nasdaq', 'dow jones', 'stock price', 'bear market', 'bull market', 'equity', 'market rally', 'volatility', 'vix', 'correction', 'sell-off', 'tech stocks', 'markets fell', 'dragged lower', 'slumped', 'plummeted', 'stocks fell'],
            'trade_war_oil': ['tariff', 'tariffs', 'trade war', 'brent', 'crude oil', 'opec', 'energy prices', 'import duty', 'import duties', 'protectionism', 'supply chain', 'oil price', 'gasoline', 'barrel', 'middle east', 'crude'],
            'corporate_business_activity': ['merger', 'acquisition', 'ipo', 'profit margin', 'earnings', 'corporate debt', 'revenue', 'bankruptcy', 'restructuring'],
            'elections_fiscal_policy': ['fiscal stimulus', 'budget deficit', 'tax cut', 'government spending', 'infrastructure bill', 'debt ceiling', 'fiscal policy', 'congress', 'senate', 'election', 'budget legislation'],
            'index_earnings': ['s&p 500', 'sp500', 'earnings call', 'dividend', 'shareholder', 'quarterly report', 'eps', 'guidance', 'buyback'],
        }
        
        self.topic_display_names = {
            'credit_ratings_risk': 'Credit Ratings & Risk',
            'monetary_policy_inflation': 'Monetary Policy & Inflation',
            'banking_financial_markets': 'Banking & Financial Markets',
            'us_politics_geopolitics': 'US Politics & Geopolitics',
            'economic_data_releases': 'Economic Data Releases',
            'stock_market_performance': 'Stock Market Performance',
            'trade_war_oil': 'Trade War & Oil',
            'corporate_business_activity': 'Corporate & Business Activity',
            'elections_fiscal_policy': 'Elections & Fiscal Policy',
            'index_earnings': 'Index Earnings',
        }

        # SHAP Explainer (now handled by S_Shap module)
        if self.model_loaded:
            # Update feature names from the loaded model's booster IF available
            model_features = self.xgb_model.get_booster().feature_names
            if model_features:
                self.feature_names = model_features
                print(f"OK Updated feature names from model: {len(self.feature_names)} features")
            else:
                print(f"NOTE Using default feature names ({len(self.feature_names)}) as model has none")
            
            # Use modular SHAP explainer
            self.shap_engine = S_Shap(self.xgb_model, self.feature_names, self.topic_display_names)
            print("OK Initialized modular SHAP Explainer")
        else:
            self.shap_engine = None
            print("ERR SHAP Explainer not initialized as XGBoost model failed to load.")
    
    def clean_text(self, text):
        """Clean and preprocess text (same as research pipeline)"""
        text = str(text)
        text = re.sub(r'\n|\r', ' ', text)
        text = re.sub(r'http\S+|www\S+|https\S+', '', text)
        text = re.sub(r'[^\w\s\.]', '', text)
        text = re.sub(r'\s+', ' ', text).strip()
        text = text.lower()
        return text
    
    def extract_sentiment(self, text):
        """Extract FinBERT sentiment score"""
        if not self.finbert_model or not self.finbert_tokenizer:
            return 0.0
        
        try:
            # Truncate text if too long
            inputs = self.finbert_tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
            
            with torch.no_grad():
                outputs = self.finbert_model(**inputs)
            
            probs = torch.softmax(outputs.logits, dim=1).cpu().numpy()[0]
            # Sentiment score = positive - negative
            sentiment_score = float(probs[2] - probs[0])
            
            return sentiment_score
        except Exception as e:
            print(f"Error in sentiment extraction: {e}")
            return 0.0
    
    def extract_topic_features(self, text):
        """
        Extract LDA topic features (simplified for demo)
        """
        text_lower = text.lower()
        
        # Simplified topic detection based on keywords
        topics = {}
        counts = {}
        for topic_id, keywords in self.topic_keywords_map.items():
            # Count unique matches
            matches = [w for w in keywords if w in text_lower]
            topics[topic_id] = 1.0 if len(matches) >= 1 else 0.0
            counts[topic_id] = len(matches)
        
        active = [self.topic_display_names[tid] for tid, val in topics.items() if val == 1.0]
        print(f"DEBUG: Detected topics: {active}")
        
        return topics, counts

    def is_business_related(self, text, topic_counts, sentiment_score):
        """
        Determine if the news is related to business/finance.
        Uses topic counts and sentiment as a proxy for relevance.
        """
        # If any major finance topic has at least 1 keyword match, consider it relevant
        total_matches = sum(topic_counts.values())
        
        # Also check for strong financial keywords that might not be in the specific LDA topics
        finance_keywords = ['business', 'finance', 'economic', 'market', 'stock', 'invest', 'company', 'revenue', 'profit', 'bank', 'fiscal', 'monetary']
        text_lower = text.lower()
        has_finance_match = any(word in text_lower for word in finance_keywords)
        
        # Consider relevant if we have topic matches OR general finance keywords
        is_relevant = total_matches > 0 or has_finance_match
        
        # If it's extremely short or has absolutely no finance context, mark as irrelevant
        if len(text.split()) < 20 and not is_relevant:
            return False
            
        return is_relevant
    
    def extract_tfidf_features(self, text):
        """
        Extract TF-IDF keyword features (simplified)
        In production, you would use the actual TF-IDF vectorizer
        """
        text_lower = text.lower()
        
        keywords = {
            'tf_market': text_lower.count('market') / 100,
            'tf_economy': text_lower.count('economy') / 100,
            'tf_bank': text_lower.count('bank') / 100,
            'tf_oil_energy': (text_lower.count('oil') + text_lower.count('energy')) / 100,
            'tf_trade': text_lower.count('trade') / 100,
            'tf_stock': text_lower.count('stock') / 100,
            'tf_fed': text_lower.count('fed') / 100,
            'tf_rate': text_lower.count('rate') / 100,
            'tf_inflation': text_lower.count('inflation') / 100,
            'tf_earnings': text_lower.count('earnings') / 100,
            'tf_debt': text_lower.count('debt') / 100,
        }
        
        return keywords
    
    def predict(self, article_text, date=None):
        """
        Main prediction method
        
        Args:
            article_text: Raw article text
            date: Optional date string (not used in current model)
        
        Returns:
            dict with prediction, probability, and features
        """
        if not self.model_loaded:
            raise Exception("XGBoost model not loaded")
        
        # Step 1: Clean text
        cleaned_text = self.clean_text(article_text)
        
        # Step 2: Extract sentiment
        sentiment_score = self.extract_sentiment(cleaned_text)
        
        # Step 3: Extract topic features
        topic_features, topic_counts = self.extract_topic_features(cleaned_text)
        
        # Step 4: Extract TF-IDF features
        tfidf_features = self.extract_tfidf_features(cleaned_text)
        
        # Step 5: Check Relevance
        is_relevant = self.is_business_related(cleaned_text, topic_counts, sentiment_score)
        
        # Step 6: Combine all features
        features = {
            'sentiment_score': sentiment_score,
            **topic_features,
            **tfidf_features
        }
        
        # Create feature vector in correct order
        feature_vector = np.array([[features[name] for name in self.feature_names]])
        
        # Step 7: Make prediction (only if relevant, otherwise use defaults)
        if is_relevant:
            prediction_proba = self.xgb_model.predict_proba(feature_vector)[0]
            prediction_class = int(self.xgb_model.predict(feature_vector)[0])
        else:
            prediction_proba = [0.5, 0.5]
            prediction_class = 0
        
        # Step 7: SHAP Explanations
        explanation = {
            "top_topic": "Unknown",
            "top_keywords": [],
            "shap_values": {}
        }
        
        if self.shap_engine:
            try:
                # Generate explanation using modular S_Shap component
                explanation = self.shap_engine.generate_explanation(
                    feature_vector=feature_vector,
                    article_text=article_text,
                    topic_features=topic_features,
                    topic_counts=topic_counts,
                    topic_keywords_map=self.topic_keywords_map
                )
            except Exception as e:
                print(f"Error generating SHAP: {e}")

        # Prepare result
        result = {
            "prediction": "up" if prediction_class == 1 else "down",
            "probability": float(prediction_proba[prediction_class]),
            "confidence": float(max(prediction_proba)),
            "probabilities": {
                "down": float(prediction_proba[0]),
                "up": float(prediction_proba[1])
            },
            "is_relevant": is_relevant,
            "features": features,
            "explanation": explanation,
            "timestamp": datetime.now().isoformat()
        }
        
        return result
    
    def extract_text_from_pdf(self, file_stream):
        """
        Extract text from PDF file
        
        Args:
            file_stream: File object or BytesIO stream
        
        Returns:
            Extracted text string
        """
        try:
            # Read PDF
            if hasattr(file_stream, 'read'):
                pdf_bytes = file_stream.read()
                pdf_file = BytesIO(pdf_bytes)
            else:
                pdf_file = file_stream
            
            reader = PyPDF2.PdfReader(pdf_file)
            
            # Extract text from all pages
            text = ""
            for page in reader.pages:
                text += page.extract_text() + "\n"
            
            return text.strip()
        
        except Exception as e:
            raise Exception(f"Failed to extract text from PDF: {str(e)}")
