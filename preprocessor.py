import re
import json
import pickle
import numpy as np
import nltk
from nltk.stem import WordNetLemmatizer
from nltk.corpus import stopwords

# Download required NLTK data
try:
    nltk.data.find('corpora/wordnet.zip')
except LookupError:
    nltk.download('wordnet', quiet=True)

try:
    nltk.data.find('corpora/stopwords.zip')
except LookupError:
    nltk.download('stopwords', quiet=True)

try:
    nltk.data.find('corpora/omw-1.4.zip')
except LookupError:
    nltk.download('omw-1.4', quiet=True)

try:
    nltk.data.find('tokenizers/punkt.zip')
except LookupError:
    nltk.download('punkt', quiet=True)


class HealthChatbotPreprocessor:
    """
    NLP Preprocessor for Health Chatbot
    Handles tokenization, lemmatization, stop-word removal, and text cleaning
    """
    
    def __init__(self):
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words('english'))
        # Keep important question words for health queries
        self.stop_words -= {'what', 'when', 'where', 'who', 'why', 'how', 'should', 'can'}
        
    def clean_text(self, text):
        """
        Clean and normalize text
        """
        # Convert to lowercase
        text = text.lower()
        # Remove special characters and digits
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        # Remove extra whitespaces
        text = re.sub(r'\s+', ' ', text).strip()
        return text
    
    def tokenize(self, text):
        """
        Tokenize text into words
        """
        return nltk.word_tokenize(text)
    
    def remove_stopwords(self, tokens):
        """
        Remove stop words from tokens
        """
        return [token for token in tokens if token not in self.stop_words]
    
    def lemmatize(self, tokens):
        """
        Lemmatize tokens to their base form
        """
        return [self.lemmatizer.lemmatize(token) for token in tokens]
    
    def preprocess(self, text):
        """
        Complete preprocessing pipeline
        """
        # Clean text
        cleaned_text = self.clean_text(text)
        # Tokenize
        tokens = self.tokenize(cleaned_text)
        # Remove stopwords
        tokens = self.remove_stopwords(tokens)
        # Lemmatize
        tokens = self.lemmatize(tokens)
        return tokens
    
    def preprocess_to_string(self, text):
        """
        Preprocess and return as string
        """
        tokens = self.preprocess(text)
        return ' '.join(tokens)


def load_intents(file_path='health_intents.json'):
    """
    Load intents from JSON file
    """
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return data


def prepare_training_data(intents_file='health_intents.json'):
    """
    Prepare training data from intents JSON
    Returns:
        - words: list of unique words
        - classes: list of intent tags
        - documents: list of (pattern_words, intent_tag)
    """
    preprocessor = HealthChatbotPreprocessor()
    data = load_intents(intents_file)
    
    words = []
    classes = []
    documents = []
    
    # Process each intent
    for intent in data['intents']:
        tag = intent['tag']
        if tag not in classes:
            classes.append(tag)
        
        # Process each pattern
        for pattern in intent['patterns']:
            # Preprocess pattern
            tokens = preprocessor.preprocess(pattern)
            words.extend(tokens)
            # Add to documents
            documents.append((tokens, tag))
    
    # Remove duplicates and sort
    words = sorted(set(words))
    classes = sorted(set(classes))
    
    return words, classes, documents, preprocessor


def create_training_arrays(words, classes, documents):
    """
    Create training arrays for the model
    Returns:
        - X_train: input features (bag of words)
        - y_train: output labels (one-hot encoded intents)
    """
    training = []
    output_empty = [0] * len(classes)
    
    # Create bag of words for each document
    for doc in documents:
        bag = []
        word_patterns = doc[0]
        
        # Create bag of words
        for word in words:
            bag.append(1 if word in word_patterns else 0)
        
        # Create output row
        output_row = list(output_empty)
        output_row[classes.index(doc[1])] = 1
        
        training.append([bag, output_row])
    
    # Shuffle and convert to numpy arrays
    np.random.shuffle(training)
    training = np.array(training, dtype=object)
    
    X_train = np.array(list(training[:, 0]))
    y_train = np.array(list(training[:, 1]))
    
    return X_train, y_train


def save_preprocessing_data(words, classes, preprocessor, 
                            words_file='words.pkl', 
                            classes_file='classes.pkl',
                            preprocessor_file='preprocessor.pkl'):
    """
    Save preprocessing data for later use
    """
    with open(words_file, 'wb') as f:
        pickle.dump(words, f)
    
    with open(classes_file, 'wb') as f:
        pickle.dump(classes, f)
    
    with open(preprocessor_file, 'wb') as f:
        pickle.dump(preprocessor, f)


def load_preprocessing_data(words_file='words.pkl', 
                            classes_file='classes.pkl',
                            preprocessor_file='preprocessor.pkl'):
    """
    Load saved preprocessing data
    """
    with open(words_file, 'rb') as f:
        words = pickle.load(f)
    
    with open(classes_file, 'rb') as f:
        classes = pickle.load(f)
    
    with open(preprocessor_file, 'rb') as f:
        preprocessor = pickle.load(f)
    
    return words, classes, preprocessor


if __name__ == "__main__":
    # Test preprocessing
    print("Testing NLP Preprocessor...")
    
    # Prepare training data
    words, classes, documents, preprocessor = prepare_training_data()
    
    print(f"\nTotal Words: {len(words)}")
    print(f"Total Classes: {len(classes)}")
    print(f"Total Documents: {len(documents)}")
    
    print(f"\nClasses (Intents): {classes}")
    
    # Create training arrays
    X_train, y_train = create_training_arrays(words, classes, documents)
    print(f"\nTraining Data Shape: {X_train.shape}")
    print(f"Training Labels Shape: {y_train.shape}")
    
    # Save preprocessing data
    save_preprocessing_data(words, classes, preprocessor)
    print("\n✓ Preprocessing data saved successfully!")
    
    # Test preprocessing on sample text
    sample_text = "What are the symptoms of fever?"
    processed = preprocessor.preprocess(sample_text)
    print(f"\nSample Text: '{sample_text}'")
    print(f"Processed: {processed}")
