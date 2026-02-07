import React from "react";
import "./PredictionIndicator.css";

type PredictionType = "up" | "down" | null;

interface PredictionResult {
  prediction: PredictionType;
  probability?: number;
  confidence?: number;
  probabilities?: {
    up: number;
    down: number;
  };
  is_relevant?: boolean;
  explanation?: {
    top_topic: string;
    top_keywords: string[];
    shap_values: Record<string, number>;
  };
}

interface PredictionIndicatorProps {
  prediction: PredictionResult | null;
  isLoading: boolean;
}

const PredictionIndicator: React.FC<PredictionIndicatorProps> = ({
  prediction,
  isLoading,
}) => {
  const predictionType = prediction?.prediction || null;

  return (
    <div className="prediction-section animate-fade-in-up">
      <h2 className="prediction-title">Market Movement Prediction</h2>

      {isLoading && (
        <div className="loading-indicator">
          <div className="loading-spinner"></div>
          <p>Analyzing article with AI models...</p>
        </div>
      )}

      {/* {!isLoading && prediction && (
        <div className="prediction-result">
          <div className="confidence-display">
            <span className="confidence-label">Confidence:</span>
            <span className="confidence-value">
              {(prediction.confidence! * 100).toFixed(1)}%
            </span>
          </div>
          <div className="probabilities">
            <div className="prob-bar">
              <span>
                UP: {(prediction.probabilities!.up * 100).toFixed(1)}%
              </span>
              <div className="bar">
                <div
                  className="bar-fill bar-up"
                  style={{ width: `${prediction.probabilities!.up * 100}%` }}
                ></div>
              </div>
            </div>
            <div className="prob-bar">
              <span>
                DOWN: {(prediction.probabilities!.down * 100).toFixed(1)}%
              </span>
              <div className="bar">
                <div
                  className="bar-fill bar-down"
                  style={{ width: `${prediction.probabilities!.down * 100}%` }}
                ></div>
              </div>
            </div>
          </div>
        </div>
      )} */}

      {(!prediction || prediction.is_relevant !== false) && (
        <div className="bulbs-container">
          <div
            className={`bulb-wrapper ${predictionType === "up" ? "active" : "inactive"}`}
          >
            <div
              className={`bulb bulb-green ${predictionType === "up" ? "glow-green" : ""}`}
            >
              <div className="bulb-inner">
                <svg
                  width="80"
                  height="80"
                  viewBox="0 0 24 24"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="2"
                >
                  <polyline points="18 15 12 9 6 15" />
                </svg>
              </div>
            </div>
            <p className="bulb-label">Index Movement: UP</p>
            <div className="bulb-status">
              {predictionType === "up" && (
                <span className="status-badge status-active">ACTIVE</span>
              )}
            </div>
          </div>

          <div
            className={`bulb-wrapper ${predictionType === "down" ? "active" : "inactive"}`}
          >
            <div
              className={`bulb bulb-red ${predictionType === "down" ? "glow-red" : ""}`}
            >
              <div className="bulb-inner">
                <svg
                  width="80"
                  height="80"
                  viewBox="0 0 24 24"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="2"
                >
                  <polyline points="6 9 12 15 18 9" />
                </svg>
              </div>
            </div>
            <p className="bulb-label">Index Movement: DOWN</p>
            <div className="bulb-status">
              {predictionType === "down" && (
                <span className="status-badge status-active">ACTIVE</span>
              )}
            </div>
          </div>
        </div>
      )}


      {!isLoading &&
        prediction &&
        prediction.is_relevant !== false &&
        prediction.explanation && (
          <div className="explanation-section animate-fade-in">
            <h3 className="explanation-subtitle">Thematic Impact Analysis</h3>
            <div className="shap-chart">
              {Object.entries(prediction.explanation.shap_values)
                .sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]))
                .map(([topic, value]) => {
                  const isTopTopic = topic === prediction.explanation?.top_topic;
                  return (
                    <div
                      key={topic}
                      className={`shap-row ${isTopTopic ? "top-row" : ""}`}
                    >
                      <div className="shap-label">{topic}</div>
                      <div className="shap-bar-container">
                        <div
                          className={`shap-bar ${isTopTopic ? "importance-top" : "importance"}`}
                          style={{
                            width: `${Math.min(Math.abs(value) * 100, 100)}%`,
                            marginLeft: "0",
                          }}
                        ></div>
                        <div className="shap-value">
                          {Math.abs(value).toFixed(3)}
                        </div>
                      </div>
                    </div>
                  );
                })}
            </div>

            <div className="explanation-card">
              <div className="explanation-icon">
                <svg
                  width="24"
                  height="24"
                  viewBox="0 0 24 24"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="2"
                >
                  <circle cx="12" cy="12" r="10" />
                  <line x1="12" y1="16" x2="12" y2="12" />
                  <line x1="12" y1="8" x2="12.01" y2="8" />
                </svg>
              </div>
              <p className="explanation-text">
                This prediction was influenced by{" "}
                <span className="highlight-topic">
                  {prediction.explanation.top_topic}
                </span>
                , specifically because of the keywords:{" "}
                {prediction.explanation.top_keywords.map((kw, i) => (
                  <React.Fragment key={kw}>
                    <span className="highlight-keyword">'{kw}'</span>
                    {i < (prediction.explanation?.top_keywords?.length || 0) - 1
                      ? ", "
                      : ""}
                  </React.Fragment>
                ))}{" "}
                found in the text.
              </p>
            </div>
          </div>
        )}
    </div>
  );
};

export default PredictionIndicator;
