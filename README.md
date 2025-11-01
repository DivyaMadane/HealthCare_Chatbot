# 🏥 Health Information Chatbot

A hybrid health chatbot combining **Natural Language Processing (NLP)** and **Deep Learning (LSTM)** to answer health-related queries in a conversational manner.

## 🧠 Overview

This mini project provides quick and reliable responses to general questions about:
- Symptoms and health conditions
- Preventive care and disease prevention
- Diet and nutrition tips
- Exercise and fitness advice
- Sleep, stress management, and wellness
- Vitamins and weight management

The system uses:
- **NLP techniques**: Tokenization, stop-word removal, and lemmatization
- **Deep Learning**: LSTM-based model for intent classification
- **Hybrid approach**: DL model + rule-based fallback for accuracy and reliability

## ⚙️ Tech Stack

- **Language**: Python 3.8+
- **NLP**: NLTK, Scikit-learn
- **Deep Learning**: TensorFlow/Keras
- **UI**: Streamlit (Web) / Command Line
- **Dataset**: Custom health FAQs with 15 intents

## 📁 Project Structure

```
Chatbot/
│
├── health_intents.json        # Training data (15 health intents)
├── preprocessor.py             # NLP preprocessing module
├── model.py                    # LSTM model training
├── chatbot.py                  # Chatbot logic (CLI interface)
├── app.py                      # Streamlit web interface
├── requirements.txt            # Python dependencies
└── README.md                   # This file

Generated after training:
├── health_chatbot_model.keras  # Trained model
├── words.pkl                   # Vocabulary
├── classes.pkl                 # Intent labels
└── preprocessor.pkl            # Preprocessor object
```

## 🚀 Installation & Setup

### Step 1: Clone or Download the Project

```bash
cd D:\DL\Chatbot
```

### Step 2: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 3: Download NLTK Data (First Time Only)

The preprocessor will automatically download required NLTK data when you first run it.

### Step 4: Train the Model

```bash
python model.py
```

This will:
- Prepare training data from `health_intents.json`
- Build and train the LSTM model
- Save the trained model and preprocessing files
- Test predictions with sample queries

**Training takes 2-5 minutes** depending on your system.

## 💬 Usage

### Option 1: Command Line Interface

```bash
python chatbot.py
```

Interactive terminal chatbot with real-time responses.

### Option 2: Streamlit Web Interface (Recommended)

```bash
streamlit run app.py
```

Opens a beautiful web interface at `http://localhost:8501` with:
- Interactive chat UI
- Example query buttons
- Chat history
- Confidence scores
- Health tips sidebar

## 📊 Example Queries

| User Query | Intent | Response Type |
|------------|--------|---------------|
| "What are symptoms of fever?" | symptom_info | DL-based |
| "How can I stay fit?" | health_tips | DL-based |
| "What should I eat for better immunity?" | diet_tips | DL-based |
| "When should I see a doctor?" | advice_info | DL-based |
| "How to cure cold naturally?" | home_remedy | DL-based |
| "I have chest pain" | (emergency) | Rule-based |

## 🧩 System Architecture

```
User Input
    ↓
NLP Preprocessing (tokenization, lemmatization, stop-word removal)
    ↓
Rule-based Check (emergencies, disclaimers)
    ↓
LSTM Model (intent classification with confidence threshold)
    ↓
Response Generation (intent-based or fallback)
    ↓
Display Response
```

## 🎯 Features

### ✅ NLP Processing
- Tokenization using NLTK
- Lemmatization for word normalization
- Stop-word removal (preserving question words)
- Bag-of-words representation

### ✅ Deep Learning Model
- Dense neural network (128 → 64 → 32 neurons)
- Dropout layers for regularization
- Confidence threshold (70%) for predictions
- Early stopping to prevent overfitting

### ✅ Hybrid Response System
- **High confidence (>70%)**: DL model response
- **Low confidence (<70%)**: Fallback message
- **Emergency keywords**: Rule-based safety responses
- **Medical disclaimers**: Automatic warnings

### ✅ User Interfaces
- **CLI**: Simple terminal interaction
- **Streamlit**: Modern web UI with history and examples

## 🎓 Training Details

- **Intents**: 15 health-related intents
- **Training Samples**: ~110 patterns
- **Vocabulary Size**: ~150 unique words
- **Model Architecture**: Dense + Dropout layers
- **Optimizer**: Adam (learning rate: 0.001)
- **Loss Function**: Categorical Crossentropy
- **Epochs**: Up to 200 (with early stopping)
- **Training Accuracy**: ~95-99%

## ⚠️ Important Disclaimer

**This chatbot provides general health information only and is NOT a substitute for professional medical advice, diagnosis, or treatment.**

- Always consult a qualified healthcare professional for medical concerns
- This is an educational project, not a medical tool
- For emergencies, call 911 or your local emergency services

## 🔧 Customization

### Adding New Intents

1. Edit `health_intents.json`:
```json
{
  "tag": "new_intent",
  "patterns": ["example query 1", "example query 2"],
  "responses": ["response 1", "response 2"]
}
```

2. Retrain the model:
```bash
python model.py
```

### Adjusting Confidence Threshold

In `chatbot.py` or `app.py`, modify:
```python
chatbot = HealthChatbot(confidence_threshold=0.6)  # Default: 0.7
```

## 🛠️ Troubleshooting

### Issue: Model files not found
**Solution**: Run `python model.py` to train the model first.

### Issue: NLTK data missing
**Solution**: The preprocessor auto-downloads data. Alternatively:
```python
import nltk
nltk.download('wordnet')
nltk.download('stopwords')
nltk.download('punkt')
nltk.download('omw-1.4')
```

### Issue: TensorFlow warnings
**Solution**: These are normal. Add to suppress:
```python
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
```

## 📝 Project Scope

This mini project demonstrates:
- ✅ NLP preprocessing pipeline
- ✅ Deep learning for text classification
- ✅ Hybrid AI approach (DL + rules)
- ✅ Interactive user interfaces
- ✅ Health information delivery

**Limitations**:
- Small dataset (educational scope)
- General information only
- Not for medical diagnosis
- English language only

## 👨‍💻 Development

### Testing Preprocessing
```bash
python preprocessor.py
```

### Testing Model Only
```bash
python model.py
```

### Running Chatbot
```bash
python chatbot.py          # CLI
streamlit run app.py       # Web UI
```

## 📚 Learning Outcomes

- NLP text preprocessing techniques
- Building LSTM models with TensorFlow/Keras
- Intent classification systems
- Hybrid AI approaches
- Creating interactive UIs with Streamlit
- Handling low-confidence predictions
- Building conversational AI systems

## 🤝 Future Enhancements

- Add more intents (50+)
- Use BERT for better context understanding
- Multi-language support
- Voice input/output
- Integration with health APIs
- User feedback loop for improvement
- More sophisticated fallback responses

## 📄 License

This is an educational project. Feel free to use and modify for learning purposes.

---

**Built with ❤️ using Python, TensorFlow, NLTK, and Streamlit**

For questions or improvements, feel free to contribute!
