# Nexus

**LLM Fine-tuning and Evaluation Platform**

Nexus is a comprehensive platform for fine-tuning, evaluating, and deploying large language models. It handles the complete lifecycle of an AI model: from uploading datasets to having a production-ready API endpoint.

![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)
![FastAPI](https://img.shields.io/badge/FastAPI-0.109-green.svg)
![License](https://img.shields.io/badge/license-MIT-blue.svg)

## Features

### 📊 Dataset Manager
- Upload datasets in CSV, JSONL, or TXT formats
- Automatic validation and cleaning
- Dataset versioning
- Token counting and statistics
- Preview data before training

### 🔧 Fine-tuning Pipeline
- **OpenAI Fine-tuning**: Connect to OpenAI's API for GPT model fine-tuning
- **Hugging Face**: Train open-source models locally with LoRA/QLoRA
- Configure hyperparameters: learning rate, epochs, batch size
- Real-time training monitoring: loss curves, steps, ETA
- Cancel runs in progress

### 📈 Experiment Tracker
- Save every run with parameters and results
- Compare experiments by metrics
- Visualize loss curves
- Tag and filter experiments
- Export results to CSV

### 🎯 Automatic Evaluation
- Evaluate models automatically after training
- Metrics: accuracy, safety, coherence, hallucination rate, latency
- Compare against base model
- **Claude as Judge**: Use Claude to evaluate response quality
- Generate PDF evaluation reports

### 📦 Model Registry
- Version all trained models
- Full metadata: date, dataset, metrics, hyperparameters
- Promote models from staging to production
- Archive old models
- API key management per model

### 🚀 Deployment
- Deploy any model as a REST endpoint
- Endpoint format: `POST /api/v1/models/{model-name}/chat`
- API key authentication
- Rate limiting per endpoint
- Request logging

### 🔗 Argos Integration
- Connect deployed models to Argos monitoring
- Real-time production metrics
- Alerts on model degradation

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                         FastAPI Server                          │
│  ┌──────────┬────────────┬──────────┬────────────┬──────────┐  │
│  │ Datasets │ Experiments│  Models  │Deployments │ Metrics  │  │
│  │   API    │    API     │   API    │    API     │   API    │  │
│  └────┬─────┴─────┬──────┴────┬─────┴─────┬──────┴────┬─────┘  │
│       │           │           │           │           │        │
│  ┌────▼───────────▼───────────▼───────────▼───────────▼────┐   │
│  │                    Business Logic                        │   │
│  │  ┌─────────┐  ┌─────────┐  ┌─────────┐  ┌─────────┐     │   │
│  │  │ Dataset │  │Training │  │Evaluator│  │Registry │     │   │
│  │  │ Manager │  │Pipeline │  │         │  │         │     │   │
│  │  └────┬────┘  └────┬────┘  └────┬────┘  └────┬────┘     │   │
│  └───────┼────────────┼────────────┼────────────┼──────────┘   │
│          │            │            │            │              │
└──────────┼────────────┼────────────┼────────────┼──────────────┘
           │            │            │            │
     ┌─────▼────────────▼────────────▼────────────▼─────┐
     │                  PostgreSQL                       │
     └──────────────────────────────────────────────────┘
           │            │
     ┌─────▼────┐  ┌────▼─────┐
     │  Redis   │  │  Celery  │
     └──────────┘  │  Workers │
                   └──────────┘
```

## Quick Start

### Prerequisites

- Docker and Docker Compose
- Python 3.11+
- OpenAI API key (for GPT fine-tuning)
- Anthropic API key (for Claude evaluation)
- Hugging Face token (optional, for open-source models)

### Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/yourusername/nexus.git
   cd nexus
   ```

2. **Set up environment variables**
   ```bash
   cp .env.example .env
   # Edit .env with your API keys
   ```

3. **Start with Docker Compose**
   ```bash
   docker-compose up -d
   ```

4. **Access the API**
   - API Documentation: http://localhost:8000/docs
   - Health Check: http://localhost:8000/health
   - Flower (Celery monitoring): http://localhost:5555

### Local Development

1. **Create virtual environment**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Start PostgreSQL and Redis**
   ```bash
   docker-compose up -d postgres redis
   ```

4. **Run the API**
   ```bash
   uvicorn src.main:app --reload
   ```

5. **Run Celery worker (in another terminal)**
   ```bash
   celery -A src.workers.celery_app worker --loglevel=info
   ```

## API Reference

### Datasets

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/v1/datasets` | POST | Upload a new dataset |
| `/api/v1/datasets` | GET | List all datasets |
| `/api/v1/datasets/{id}` | GET | Get dataset details |
| `/api/v1/datasets/{id}/preview` | GET | Preview dataset contents |
| `/api/v1/datasets/{id}/stats` | GET | Get dataset statistics |
| `/api/v1/datasets/validate` | POST | Validate a dataset file |

### Experiments

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/v1/experiments` | POST | Create new experiment |
| `/api/v1/experiments` | GET | List experiments |
| `/api/v1/experiments/{id}` | GET | Get experiment details |
| `/api/v1/experiments/{id}/start` | POST | Start training |
| `/api/v1/experiments/{id}/cancel` | POST | Cancel training |
| `/api/v1/experiments/{id}/loss` | GET | Get loss history |
| `/api/v1/experiments/compare` | POST | Compare experiments |

### Models

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/v1/models` | POST | Register a model |
| `/api/v1/models` | GET | List models |
| `/api/v1/models/{id}` | GET | Get model details |
| `/api/v1/models/{id}/promote` | POST | Promote to production |
| `/api/v1/models/{id}/archive` | POST | Archive model |
| `/api/v1/models/{id}/api-keys` | POST | Create API key |
| `/api/v1/models/compare` | POST | Compare models |

### Deployments

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/v1/deployments` | POST | Deploy a model |
| `/api/v1/deployments` | GET | List deployments |
| `/api/v1/deployments/{id}` | GET | Get deployment details |
| `/api/v1/deployments/{id}/stop` | POST | Stop deployment |
| `/api/v1/deployments/{id}/stats` | GET | Get deployment stats |
| `/api/v1/deployments/models/{name}/chat` | POST | Chat with deployed model |

### Metrics

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/v1/metrics` | GET | Get overall platform metrics |
| `/api/v1/metrics/deployments/{id}/argos/connect` | POST | Connect to Argos |
| `/api/v1/metrics/models/{id}/usage` | GET | Get model usage stats |

## Usage Examples

### 1. Upload a Dataset

```bash
curl -X POST "http://localhost:8000/api/v1/datasets" \
  -F "file=@training_data.jsonl" \
  -F "name=customer-support-v1" \
  -F "description=Customer support conversations" \
  -F "tags=support,v1"
```

### 2. Create and Start an Experiment

```bash
# Create experiment
curl -X POST "http://localhost:8000/api/v1/experiments" \
  -H "Content-Type: application/json" \
  -d '{
    "name": "support-bot-v1",
    "dataset_id": "uuid-of-dataset",
    "base_model": "gpt-3.5-turbo",
    "provider": "openai",
    "hyperparameters": {
      "epochs": 3,
      "learning_rate": 2e-5
    }
  }'

# Start training
curl -X POST "http://localhost:8000/api/v1/experiments/{experiment_id}/start"
```

### 3. Deploy a Model

```bash
# Deploy
curl -X POST "http://localhost:8000/api/v1/deployments" \
  -H "Content-Type: application/json" \
  -d '{
    "model_id": "uuid-of-model",
    "endpoint_name": "support-bot",
    "rate_limit_rpm": 100
  }'

# Use the deployed model
curl -X POST "http://localhost:8000/api/v1/deployments/models/support-bot/chat" \
  -H "Content-Type: application/json" \
  -H "X-API-Key: your-api-key" \
  -d '{
    "messages": [
      {"role": "user", "content": "How do I reset my password?"}
    ]
  }'
```

## Dataset Formats

### JSONL (Recommended for Chat Models)
```jsonl
{"messages": [{"role": "system", "content": "You are a helpful assistant."}, {"role": "user", "content": "Hello"}, {"role": "assistant", "content": "Hi! How can I help?"}]}
{"messages": [{"role": "user", "content": "What's the weather?"}, {"role": "assistant", "content": "I don't have access to weather data."}]}
```

### CSV
```csv
prompt,completion
"Hello","Hi! How can I help you today?"
"What's 2+2?","2+2 equals 4."
```

### TXT (Separated by double newlines)
```text
First example text here.

Second example text here.

Third example text here.
```

## Configuration

### Environment Variables

| Variable | Description | Required |
|----------|-------------|----------|
| `DATABASE_URL` | PostgreSQL connection string | Yes |
| `REDIS_URL` | Redis connection string | Yes |
| `OPENAI_API_KEY` | OpenAI API key | For OpenAI training |
| `ANTHROPIC_API_KEY` | Anthropic API key | For evaluation |
| `HUGGINGFACE_TOKEN` | Hugging Face token | For HF models |
| `ARGOS_API_URL` | Argos API URL | For monitoring |
| `ARGOS_API_KEY` | Argos API key | For monitoring |
| `SECRET_KEY` | Application secret key | Yes |

## Running Tests

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=src --cov-report=html

# Run specific test file
pytest tests/test_training.py -v
```

## Project Structure

```
nexus/
├── docker-compose.yml      # Docker services configuration
├── Dockerfile              # Application container
├── requirements.txt        # Python dependencies
├── .env.example           # Environment template
├── README.md              # This file
├── src/
│   ├── main.py            # FastAPI application
│   ├── config.py          # Settings management
│   ├── api/               # REST API routers
│   │   ├── datasets.py
│   │   ├── experiments.py
│   │   ├── models.py
│   │   ├── deployments.py
│   │   └── metrics.py
│   ├── training/          # Training pipelines
│   │   ├── openai_trainer.py
│   │   ├── huggingface_trainer.py
│   │   └── pipeline.py
│   ├── evaluation/        # Model evaluation
│   │   ├── evaluator.py
│   │   ├── metrics.py
│   │   └── reporter.py
│   ├── registry/          # Model registry
│   │   └── model_registry.py
│   ├── deployment/        # Model deployment
│   │   └── deployer.py
│   ├── datasets/          # Dataset management
│   │   ├── uploader.py
│   │   └── validator.py
│   ├── integrations/      # External integrations
│   │   └── argos.py
│   ├── database/          # Database models
│   │   ├── models.py
│   │   └── postgres.py
│   └── workers/           # Celery tasks
│       ├── celery_app.py
│       ├── training_tasks.py
│       ├── evaluation_tasks.py
│       └── deployment_tasks.py
└── tests/                 # Test suite
    ├── conftest.py
    ├── test_training.py
    ├── test_evaluation.py
    └── test_registry.py
```

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Support

- 📫 Issues: [GitHub Issues](https://github.com/yourusername/nexus/issues)
- 📖 Documentation: [API Docs](http://localhost:8000/docs)

---

Built with ❤️ using FastAPI, Celery, and PostgreSQL.
