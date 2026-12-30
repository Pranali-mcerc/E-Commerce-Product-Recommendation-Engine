import { useEffect, useState } from "react";

import {
  Search,
  ShoppingBag,
  Sparkles,
  Activity,
  Package,
  BrainCircuit,
  RefreshCw,
  Zap,
  TrendingUp,
  Database
} from "lucide-react";

import "./App.css";

const API = "http://127.0.0.1:8000";

function App() {
  const [productId, setProductId] = useState("P00001");
  const [recommendations, setRecommendations] = useState([]);
  const [loading, setLoading] = useState(false);
  const [coldStart, setColdStart] = useState(false);
  const [error, setError] = useState("");
  const [apiStatus, setApiStatus] = useState("Checking");

  useEffect(() => {
    checkAPI();
    loadRecommendations("P00001", false);
  }, []);

  const checkAPI = async () => {
    try {
      const response = await fetch(`${API}/health`);

      if (!response.ok) throw new Error();

      setApiStatus("Connected");
    } catch {
      setApiStatus("Disconnected");
    }
  };

  const loadRecommendations = async (
    id = productId,
    isCold = coldStart
  ) => {
    if (!id.trim()) {
      setError("Please enter a valid Product ID.");
      return;
    }

    setLoading(true);
    setError("");
    setRecommendations([]);

    try {
      const endpoint = isCold
        ? `${API}/recommendations/${id}/cold-start`
        : `${API}/recommendations/${id}`;

      const response = await fetch(endpoint);

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.detail || "Unable to fetch recommendations.");
      }

      setRecommendations(data.recommendations || []);
    } catch (err) {
      setError(err.message || "Backend connection failed.");
    } finally {
      setLoading(false);
    }
  };

  const handleSearch = (e) => {
    e.preventDefault();
    loadRecommendations(productId, coldStart);
  };

  const formatPrice = (price) => {
    return new Intl.NumberFormat("en-IN", {
      style: "currency",
      currency: "INR",
      maximumFractionDigits: 0
    }).format(price);
  };

  const sourceClass = (source) => {
    if (source === "Collaborative") return "collaborative";
    if (source === "Content") return "content";
    return "both";
  };

  return (
    <div className="app">

      <aside className="sidebar">

        <div className="brand">
          <div className="brand-icon">
            <ShoppingBag size={25} />
          </div>

          <div>
            <h2>RecoMind</h2>
            <span>AI RECOMMENDATION</span>
          </div>
        </div>

        <div className="side-label">WORKSPACE</div>

        <div className="nav-item active">
          <Activity size={19} />
          Dashboard
        </div>

        <div className="nav-item">
          <Package size={19} />
          Product Discovery
        </div>

        <div className="nav-item">
          <BrainCircuit size={19} />
          AI Engine
        </div>

        <div className="sidebar-bottom">
          <div className="system-card">
            <span className="status-dot"></span>
            <div>
              <strong>System Status</strong>
              <p>{apiStatus}</p>
            </div>
          </div>

          <p className="version">VERSION 2.0.0</p>
        </div>

      </aside>

      <main className="main">

        <header className="topbar">
          <div>
            <span className="breadcrumb">WORKSPACE / DASHBOARD</span>
            <h1>Recommendation Dashboard</h1>
          </div>

          <div className="top-status">
            <span className="status-dot"></span>
            AI Engine {apiStatus}
          </div>
        </header>

        <section className="welcome">
          <div>
            <span className="eyebrow">
              <Sparkles size={15} /> INTELLIGENT DISCOVERY
            </span>

            <h2>
              Discover products
              <br />
              <span>you'll love.</span>
            </h2>

            <p>
              AI-powered product recommendations using
              Collaborative Filtering and Content-Based Intelligence.
            </p>
          </div>

          <div className="welcome-graphic">
            <div className="graphic-circle">
              <BrainCircuit size={75} />
            </div>
            <div className="floating-icon icon-one">
              <Sparkles size={22} />
            </div>
            <div className="floating-icon icon-two">
              <TrendingUp size={22} />
            </div>
          </div>
        </section>

        <section className="stats">

          <div className="stat-card">
            <div className="stat-icon purple">
              <Database size={22} />
            </div>
            <div>
              <p>Product Catalog</p>
              <h3>5,000</h3>
              <span>Available products</span>
            </div>
          </div>

          <div className="stat-card">
            <div className="stat-icon blue">
              <BrainCircuit size={22} />
            </div>
            <div>
              <p>Recommendation Models</p>
              <h3>3</h3>
              <span>CF + Content + Hybrid</span>
            </div>
          </div>

          <div className="stat-card">
            <div className="stat-icon orange">
              <Zap size={22} />
            </div>
            <div>
              <p>Cold-Start Products</p>
              <h3>50</h3>
              <span>Content fallback enabled</span>
            </div>
          </div>

          <div className="stat-card">
            <div className="stat-icon green">
              <Activity size={22} />
            </div>
            <div>
              <p>Cold-Start Tests</p>
              <h3>50/50</h3>
              <span>All tests passed</span>
            </div>
          </div>

        </section>

        <section className="search-section">

          <div className="section-heading">
            <div>
              <h2>Find Recommendations</h2>
              <p>Enter a product ID to discover similar products.</p>
            </div>
          </div>

          <form onSubmit={handleSearch} className="search-form">

            <div className="input-wrapper">
              <Search size={20} />

              <input
                type="text"
                placeholder="Enter Product ID (e.g. P00001)"
                value={productId}
                onChange={(e) => setProductId(e.target.value.toUpperCase())}
              />
            </div>

            <button type="submit" disabled={loading}>
              {loading ? (
                <RefreshCw size={18} className="spin" />
              ) : (
                <Search size={18} />
              )}
              {loading ? "Searching..." : "Find Products"}
            </button>

          </form>

          <div className="mode-selector">

            <span>Recommendation Mode:</span>

            <button
              className={!coldStart ? "mode active-mode" : "mode"}
              onClick={() => setColdStart(false)}
              type="button"
            >
              Hybrid
            </button>

            <button
              className={coldStart ? "mode active-mode" : "mode"}
              onClick={() => setColdStart(true)}
              type="button"
            >
              Cold-Start
            </button>

          </div>

        </section>

        {error && (
          <div className="error-box">
            {error}
          </div>
        )}

        <section className="results-section">

          <div className="results-heading">
            <div>
              <h2>Recommended Products</h2>
              <p>
                {recommendations.length} products discovered
              </p>
            </div>

            <span className="result-badge">
              <Sparkles size={15} />
              AI POWERED
            </span>
          </div>

          {loading && (
            <div className="loading">
              <RefreshCw className="spin" size={30} />
              <p>Finding the best products for you...</p>
            </div>
          )}

          {!loading && recommendations.length === 0 && !error && (
            <div className="empty">
              <Package size={40} />
              <p>Search a product to see recommendations.</p>
            </div>
          )}

          <div className="product-grid">

            {recommendations.map((product, index) => (

              <div className="product-card" key={product.item_id}>

                <div className="product-visual">
                  <span className="rank">#{index + 1}</span>

                  <div className="product-placeholder">
                    <ShoppingBag size={43} />
                  </div>

                  <span className="source-badge">
                    {product.recommendation_source}
                  </span>
                </div>

                <div className="product-info">

                  <span className="category">
                    {product.category}
                  </span>

                  <h3>{product.title}</h3>

                  <p className="product-brand">
                    Brand: {product.brand}
                  </p>

                  <div className="price-row">
                    <strong>{formatPrice(product.price)}</strong>
                    <span>{product.item_id}</span>
                  </div>

                  <div className="score-heading">
                    <span>Hybrid Match Score</span>
                    <strong>
                      {(product.hybrid_score * 100).toFixed(1)}%
                    </strong>
                  </div>

                  <div className="score-bar">
                    <div
                      className="score-fill"
                      style={{
                        width: `${Math.min(
                          product.hybrid_score * 100,
                          100
                        )}%`
                      }}
                    ></div>
                  </div>

                  <div className="model-scores">
                    <span>
                      CF: {(product.collaborative_score * 100).toFixed(0)}%
                    </span>

                    <span>
                      Content: {(product.content_score * 100).toFixed(0)}%
                    </span>
                  </div>

                </div>

              </div>

            ))}

          </div>

        </section>

        <footer>
          <p>
            RecoMind © 2026 | E-Commerce Product Recommendation Engine V2
          </p>

          <span>
            Built with Python, LightGBM, FastAPI & React
          </span>
        </footer>

      </main>

    </div>
  );
}

export default App;