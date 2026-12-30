\# 🛍️ E-Commerce Product Recommendation Engine V2



An intelligent hybrid recommendation system that combines \*\*Collaborative Filtering, Content-Based Filtering, and Machine Learning\*\* to recommend relevant products for e-commerce users.



\## 🚀 Project Overview



This project builds an end-to-end product recommendation platform with a React frontend and FastAPI backend.



It supports:

\- Hybrid product recommendations.

\- Collaborative Filtering.

\- Content-Based Filtering using TF-IDF.

\- Cold-start product recommendations.

\- Product similarity scoring.

\- Interactive recommendation dashboard.



\## 🧰 Tech Stack



\*\*Frontend\*\*

\- React.js

\- Vite

\- JavaScript

\- CSS

\- Lucide React



\*\*Backend\*\*

\- Python

\- FastAPI

\- Uvicorn



\*\*Machine Learning\*\*

\- Pandas

\- NumPy

\- Scikit-learn

\- TF-IDF

\- Collaborative Filtering

\- LightGBM



\## 🧠 Recommendation Approach



\### 1. Collaborative Filtering

Uses historical user-item interactions to identify similar products.



\### 2. Content-Based Filtering

Uses product attributes and TF-IDF vectorization to calculate product similarity.



\### 3. Hybrid Recommendation

Combines collaborative and content-based recommendation scores using weighted fusion.



\### 4. Cold-Start Handling

Uses content-based recommendations for products without historical interaction data.



\## 📊 Dataset



The V2 dataset contains:

\- 5,000 products

\- 1,000 users

\- 50,000 simulated interaction events

\- 50 reserved cold-start products



The dataset is synthetically generated for project development and evaluation.



\## ✨ Key Features



\- Interactive recommendation dashboard.

\- Hybrid and Cold-Start modes.

\- Product ID-based search.

\- Recommendation source information.

\- Similarity and hybrid scores.

\- REST API integration.

\- Separate recommendation model evaluation.



\## 🏗️ Project Structure



```text

ecommerce-recommendation-engine/

│

├── data/

│   └── v2/

│

├── models/

│   └── v2/

│

├── reports/

│   └── v2/

│

├── src/

│   ├── api/

│   ├── data/

│   ├── features/

│   ├── recommendation/

│   ├── ranking/

│   └── evaluation/

│

├── frontend/

│   ├── src/

│   └── package.json

│

├── scripts/

├── requirements.txt

└── README.md

```



\## ⚙️ Installation and Setup



\### Backend



```bash

git clone <YOUR\_REPOSITORY\_URL>

cd ecommerce-recommendation-engine



python -m venv venv

```



Activate environment on Windows:



```powershell

.\\venv\\Scripts\\Activate.ps1

```



Install dependencies:



```bash

pip install -r requirements.txt

```



Start backend:



```bash

uvicorn src.api.main:app --reload

```



Backend URL:



`http://127.0.0.1:8000`



API documentation:



`http://127.0.0.1:8000/docs`



\### Frontend



Open another terminal:



```bash

cd frontend

npm install

npm run dev

```



Frontend URL:



`http://localhost:5173`



\## 🔗 API Endpoints



| Method | Endpoint | Description |

|---|---|---|

| GET | `/` | API welcome |

| GET | `/health` | Backend health |

| GET | `/products` | Get products |

| GET | `/products/{item\_id}` | Product details |

| GET | `/recommendations/{item\_id}` | Hybrid recommendations |

| GET | `/recommendations/{item\_id}/cold-start` | Cold-start recommendations |



\## 🧪 Testing



The project includes:

\- Dataset validation.

\- Data preprocessing.

\- Recommendation model testing.

\- Hybrid recommendation evaluation.

\- Cold-start evaluation.



Cold-start testing successfully validated all 50 reserved products, with 10 recommendations returned per product.



\## 📈 Evaluation



The hybrid evaluation compares collaborative, content-based, and hybrid candidate generation using a temporal data split.



The evaluation measures candidate recall, precision, recall, NDCG, MAP, and hit rate.



Results are based on a synthetically generated dataset and an item-to-item evaluation setup. They should not be interpreted as production or real-world user performance.



\## 🔮 Future Improvements



\- Personalized user-level recommendations.

\- Improved ranking and score calibration.

\- Recommendation diversity.

\- Real-world e-commerce dataset integration.

\- User authentication and interaction tracking.

\- Cloud deployment.



\## 👩‍💻 Author



\*\*Pranali Golesar\*\*



Artificial Intelligence \& Data Science



GitHub: \[Pranali-mcerc](https://github.com/Pranali-mcerc)



\---



⭐ If you find this project interesting, consider giving it a star!

