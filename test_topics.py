
import sys
import os

# Add parent directory to path to import InferencePipeline
sys.path.append(os.path.join(os.getcwd(), 'backend'))

try:
    from inference_pipeline import InferencePipeline
except ImportError:
    # If that fails, try relative to the script location
    sys.path.append(os.path.dirname(os.path.abspath(__file__)))
    from inference_pipeline import InferencePipeline

def test_pipeline():
    pipeline = InferencePipeline()
    
    test_cases = [
        ("Fitch downgraded the US credit rating today due to fiscal concerns.", "Credit Ratings & Risk"),
        ("The Federal Reserve is expected to hike interest rates in the next FOMC meeting.", "Monetary Policy & Inflation"),
        ("Wall Street investment banks are monitoring bond yields closely for liquidity risks.", "Banking & Financial Markets"),
        ("The White House announced new sanctions on foreign entities today.", "US Politics & Geopolitics"),
        ("GDP growth slowed in the third quarter according to the latest economic data release.", "Economic Data Releases"),
        ("The Nasdaq entered a bear market as stock prices continued to slide.", "Stock Market Performance"),
        ("Crude oil prices spiked after OPEC announced production cuts amid the ongoing trade war.", "Trade War & Oil"),
        ("Tech giant announces merger and acquisition plans after reaching record profit margins.", "Corporate & Business Activity"),
        ("Congress debated the fiscal stimulus package and its impact on the budget deficit.", "Elections & Fiscal Policy"),
        ("The S&P 500 hit a new high following positive earnings calls from major tech firms.", "Index Earnings"),
    ]
    
    print("\n--- Topic Detection Test ---\n")
    pass_count = 0
    
    for text, expected_topic in test_cases:
        result = pipeline.predict(text)
        detected_topic = result['explanation']['top_topic']
        keywords = result['explanation']['top_keywords']
        
    with open("test_results_detailed.txt", "w", encoding="utf-8") as f:
        f.write("\n--- Topic Detection Test ---\n\n")
        pass_count = 0
        
        for text, expected_topic in test_cases:
            result = pipeline.predict(text)
            detected_topic = result['explanation']['top_topic']
            keywords = result['explanation']['top_keywords']
            
            status = "PASS" if detected_topic == expected_topic else "FAIL"
            if status == "PASS": pass_count += 1
            
            f.write(f"Text: {text[:50]}...\n")
            f.write(f"Expected: {expected_topic}\n")
            f.write(f"Detected: {detected_topic}\n")
            f.write(f"Keywords: {keywords}\n")
            f.write(f"Status:   {status}\n")
            f.write("-" * 30 + "\n")
        
        f.write(f"\nSummary: {pass_count}/{len(test_cases)} Passed\n")
    
    print(f"\nSummary: {pass_count}/{len(test_cases)} Passed. See test_results_detailed.txt for details.")

if __name__ == "__main__":
    test_pipeline()
