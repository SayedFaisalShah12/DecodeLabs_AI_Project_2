# DecodeLabs AI Project 2 – Iris Species Predictor

---

## 🎯 Project Overview

This repository implements a **machine‑learning pipeline** that trains a `RandomForestClassifier` on the classic **Iris dataset** and serves the model through a **Streamlit web UI**.  Users can interactively adjust the four flower measurements (sepal length/width, petal length/width) and obtain an instant species prediction.

The project was built with production‑ready practices in mind:
- Clean folder structure
- Model serialization using `joblib`
- Dependency management via `requirements.txt`
- Premium, glass‑morphism styling in Streamlit

---

## 📂 Repository Structure

```
DecodeLabs_AI_Project_2/
├─ model/                 # Serialized model (model.pkl)
├─ streamlit_app.py       # Streamlit UI (entry point)
├─ train.py               # Model training & evaluation script
├─ requirements.txt       # Python dependencies
├─ instruction.md         # Project instructions (generated earlier)
└─ README.md              # 📄 THIS FILE
```

> **Note**: The legacy Flask implementation (`app.py` and associated template/CSS) has been removed as Streamlit now provides the full UI.

---

## 🛠️ Installation

1. **Clone the repository** (or copy the folder to your local workspace).
2. **Create a virtual environment** (recommended):
   ```bash
   python -m venv venv
   venv\Scripts\activate   # Windows
   # or: source venv/bin/activate  # Unix/macOS
   ```
3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
   The file includes:
   - `streamlit>=1.30`
   - `scikit-learn`
   - `pandas`
   - `numpy`
   - `joblib`

---

## 🚂 Training the Model

Run the training script to (re‑)train the classifier and generate a fresh model file:
```bash
python train.py
```
The script:
- Loads the Iris dataset
- Splits it into train/test
- Trains a `RandomForestClassifier`
- Prints accuracy & a full classification report
- Saves the model to `model/model.pkl`

Sample output:
```
Accuracy: 0.9
...
Model saved to E:\DecodeLab\AI\Projects\DecodeLabs_AI_Project_2\model\model.pkl
```

---

## 🌐 Running the Streamlit Web App

Launch the interactive UI with a single command:
```bash
streamlit run streamlit_app.py
```
Open the URL displayed in the terminal (typically `http://localhost:8501`).

### UI Features
- **Premium dark‑mode gradient** with custom CSS for a glass‑morphism feel.
- **Sliders** for each Iris measurement (range 0‑10 cm).
- **Predict** button that displays the predicted species with a badge.
- **Probability bar chart** visualising model confidence for all three classes.
- Model accuracy badge (`0.90`) shown for reference.

---

## 📦 Packaging & Deployment (Optional)

To share the app publicly, you can deploy to:
- **Streamlit Community Cloud** – push the repo to GitHub and connect the repo in Streamlit.
- **Docker** – create a lightweight container:
  ```dockerfile
  FROM python:3.12-slim
  WORKDIR /app
  COPY . .
  RUN pip install -r requirements.txt
  EXPOSE 8501
  CMD ["streamlit", "run", "streamlit_app.py", "--server.port", "8501"]
  ```
  Build & run:
  ```bash
  docker build -t iris-predictor .
  docker run -p 8501:8501 iris-predictor
  ```

---

## 🤝 Contributing

Feel free to open issues or submit pull requests for:
- Model improvements (different algorithms, hyper‑parameter tuning)
- UI enhancements (themes, additional visualizations)
- CI/CD pipelines for automated testing & deployment

---

## 📜 License

This project is released under the **MIT License** – see the `LICENSE` file for details.

---

*Happy predicting!* 🎉
