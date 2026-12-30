# Emotion Predictor API

A text-based emotion classification application powered by a **Bidirectional Gated Recurrent Unit (BiGRU)** deep learning model. The project uses TensorFlow/Keras for inference, FastAPI for serving predictions, and SQLite for storing prediction history.

<p align="center">
  <a href="https://emotion-prediction-22ez.onrender.com/">
    <img src="https://img.shields.io/badge/Live%20Demo-Try%20the%20App-brightgreen?style=for-the-badge" alt="Open live demo"/>
  </a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12+-blue?logo=python" alt="Python"/>
  <img src="https://img.shields.io/badge/TensorFlow-Keras-orange?logo=tensorflow" alt="TensorFlow"/>
  <img src="https://img.shields.io/badge/FastAPI-REST%20API-009688?logo=fastapi" alt="FastAPI"/>
  <img src="https://img.shields.io/badge/Database-SQLite-blue?logo=sqlite" alt="SQLite"/>
</p>

## Project Overview

The application accepts text, preprocesses it, and passes the resulting token sequence to a trained BiGRU model. It returns the predicted emotion, its confidence score, and probability scores for all six emotion classes.

The model and tokenizer are loaded once when the FastAPI application starts. A lightweight web interface in the `static/` directory lets users submit text through a browser. Prediction records are stored in an SQLite database, with the history capped at 500 records.

**Reported model performance:** 92.1% test accuracy.

## Key Features

- BiGRU-based deep learning model for text emotion classification.
- Six emotion classes: sadness, joy, love, anger, fear, and surprise.
- FastAPI REST API with Pydantic request and response models.
- Browser-based interface for submitting text and viewing predictions.
- Confidence score and probability distribution for each prediction.
- Configurable minimum-confidence threshold with an `uncertain` fallback.
- SQLite-backed prediction history.
- Endpoints for checking application health and managing prediction history.
- Automatic model and tokenizer loading during application startup.

## Supported Emotions

| Emotion | Description |
|---|---|
| Sadness | Sadness or disappointment |
| Joy | Happiness or excitement |
| Love | Affection or emotional attachment |
| Anger | Frustration or irritation |
| Fear | Worry or apprehension |
| Surprise | An unexpected reaction |

## Model Architecture

The project uses a Bidirectional GRU network to classify text into six emotion categories.

- Architecture: Bidirectional GRU (BiGRU)
- Framework: TensorFlow / Keras
- Vocabulary: 15,000 words
- Maximum sequence length: 50 tokens by default
- Output classes: 6
- Reported test accuracy: 92.1%

At application startup, FastAPI's lifespan handler loads the Keras model and serialized tokenizer. For each prediction, the application preprocesses the input, converts it to a token sequence, pads or truncates it, and runs model inference.

## Text Preprocessing

The current preprocessing function:

1. Converts the input to lowercase.
2. Removes apostrophes.
3. Replaces non-alphanumeric characters with spaces.
4. Normalizes repeated whitespace and trims the result.

The input schema accepts text between 1 and 2,000 characters.

## Confidence Threshold

The default minimum confidence threshold is `0.3`. It can be changed using the `MIN_CONFIDENCE` environment variable.

- If the highest class probability is at least the threshold, the corresponding emotion is returned.
- If the highest class probability is below the threshold, the predicted emotion is returned as `uncertain`.

The confidence value remains the highest probability produced by the model.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Deep Learning | TensorFlow, Keras |
| Model Architecture | BiGRU |
| Backend Framework | FastAPI |
| Data Validation | Pydantic |
| Database | SQLite |
| Numerical Processing | NumPy |
| Tokenization | Keras Tokenizer |
| Frontend | HTML, CSS, JavaScript |
| Server | Uvicorn |

## Prerequisites

- Python 3.12 or later
- Git
- pip
- A virtual environment (recommended)

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/mukeshkumr/Emotion-Prediction.git
cd Emotion-Prediction
```

### 2. Create and activate a virtual environment

**Windows:**

```bash
python -m venv .venv
.venv\Scripts\activate
```

**macOS / Linux:**

```bash
python -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Check model artifacts

The application expects these files to be available:

```text
artifacts/
├── BiGRU_Model.keras
└── tokenizer.pkl
```

If either file is missing, the model cannot be loaded. Make sure both artifacts are available before starting the server.

## Environment Configuration

The application loads optional settings from a `.env` file in the project root.

Create a `.env` file if you want to override the default values:

```env
MODEL_PATH=artifacts/BiGRU_Model.keras
TOKENIZER_PATH=artifacts/tokenizer.pkl
MAX_SEQ_LENGTH=50
MIN_CONFIDENCE=0.3
```

All four settings are optional. The values shown match the defaults defined in `main.py`.

## Running the Application

From the project root, with the virtual environment activated, run:

```bash
uvicorn main:app --reload
```

The application will be available at:

```text
http://127.0.0.1:8000
```

### Interactive API Documentation

FastAPI automatically generates API documentation:

- Swagger UI: `http://127.0.0.1:8000/docs`
- ReDoc: `http://127.0.0.1:8000/redoc`

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Serves the web interface |
| GET | `/health` | Reports server status and model-loading state |
| GET | `/v1/models` | Returns the local model listing |
| POST | `/predict` | Predicts an emotion from text |
| GET | `/history` | Retrieves prediction history |
| DELETE | `/history` | Clears prediction history |

### 1. Predict Emotion

**Endpoint:** `POST /predict`

**Request:**

```json
{
  "text": "I feel so happy and excited"
}
```

**Example Response:**

```json
{
  "text": "I feel so happy and excited",
  "predicted_emotion": "joy",
  "confidence": 0.93,
  "all_probabilites": {
    "sadness": 0.01,
    "joy": 0.93,
    "love": 0.02,
    "anger": 0.01,
    "fear": 0.01,
    "surprise": 0.02
  }
}
```

The probability values above are illustrative. The response field is spelled `all_probabilites` in the current API implementation.

### 2. Health Check

**Endpoint:** `GET /health`

**Example Response:**

```json
{
  "status": "Server is running",
  "model_loaded": true
}
```

### 3. Model Information

**Endpoint:** `GET /v1/models`

Returns information about the locally available model.

### 4. Prediction History

**Endpoint:** `GET /history`

The endpoint accepts optional pagination query parameters:

- `limit`: Maximum number of records to retrieve (default: 50).
- `offset`: Number of records to skip (default: 0).

Example:

```text
http://127.0.0.1:8000/history?limit=10&offset=0
```

### 5. Clear Prediction History

**Endpoint:** `DELETE /history`

Deletes all saved prediction records from the SQLite database.

## Use the API with cURL

```bash
curl -X POST "http://127.0.0.1:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{"text":"I feel so happy and excited"}'
```

Check application health:

```bash
curl "http://127.0.0.1:8000/health"
```

## Project Structure

```text
Emotion-Prediction/
├── artifacts/
│   ├── BiGRU_Model.keras
│   └── tokenizer.pkl
├── static/
│   ├── index.html
│   ├── script.js
│   └── style.css
├── main.py
├── database.py
├── requirements.txt
├── pyproject.toml
└── README.md
```

The structure above highlights the main application files and required model artifacts.

## Additional Notes

- The model and tokenizer must be available at the configured paths before the application starts.
- Prediction history is stored locally in SQLite.
- The history cleanup logic retains up to 500 records.
- The live demo is hosted separately; availability may depend on the hosting service.

## Contributing

Contributions and suggestions are welcome.

1. Fork the repository.
2. Create a feature branch: `git checkout -b feature/your-feature`.
3. Make and test your changes.
4. Commit your changes: `git commit -m "Describe your change"`.
5. Push the branch and open a pull request.
