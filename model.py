import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Dense, LSTM, Embedding, Dropout, Bidirectional
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from preprocessor import prepare_training_data, create_training_arrays, save_preprocessing_data
import pickle
import warnings
warnings.filterwarnings('ignore')


class HealthChatbotModel:
    """
    LSTM-based Deep Learning Model for Intent Classification
    """
    
    def __init__(self, input_dim, output_dim):
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.model = None
        
    def build_model(self):
        """
        Build LSTM model architecture
        """
        model = Sequential([
            Dense(128, input_shape=(self.input_dim,), activation='relu'),
            Dropout(0.5),
            Dense(64, activation='relu'),
            Dropout(0.5),
            Dense(32, activation='relu'),
            Dropout(0.3),
            Dense(self.output_dim, activation='softmax')
        ])
        
        # Compile model
        model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        self.model = model
        return model
    
    def train(self, X_train, y_train, epochs=200, batch_size=8, validation_split=0.1):
        """
        Train the model
        """
        if self.model is None:
            self.build_model()
        
        # Callbacks
        early_stopping = EarlyStopping(
            monitor='loss',
            patience=20,
            restore_best_weights=True,
            verbose=0
        )
        
        checkpoint = ModelCheckpoint(
            'best_model.keras',
            monitor='loss',
            save_best_only=True,
            verbose=0
        )
        
        # Train model
        history = self.model.fit(
            X_train, 
            y_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=validation_split,
            callbacks=[early_stopping, checkpoint],
            verbose=1
        )
        
        return history
    
    def predict(self, input_data, threshold=0.7):
        """
        Predict intent with confidence threshold
        Returns: (predicted_class_index, confidence)
        """
        prediction = self.model.predict(input_data, verbose=0)[0]
        max_confidence = np.max(prediction)
        predicted_class = np.argmax(prediction)
        
        # Return prediction only if confidence is above threshold
        if max_confidence >= threshold:
            return predicted_class, max_confidence
        else:
            return None, max_confidence
    
    def save_model(self, filepath='health_chatbot_model.keras'):
        """
        Save trained model
        """
        self.model.save(filepath)
        print(f"✓ Model saved to {filepath}")
    
    def load_model(self, filepath='health_chatbot_model.keras'):
        """
        Load trained model
        """
        self.model = load_model(filepath)
        print(f"✓ Model loaded from {filepath}")


def train_health_chatbot():
    """
    Complete training pipeline for health chatbot
    """
    print("=" * 60)
    print("HEALTH CHATBOT - TRAINING PIPELINE")
    print("=" * 60)
    
    # Step 1: Prepare training data
    print("\n[1/4] Preparing training data...")
    words, classes, documents, preprocessor = prepare_training_data()
    X_train, y_train = create_training_arrays(words, classes, documents)
    
    print(f"  - Total unique words: {len(words)}")
    print(f"  - Total intents: {len(classes)}")
    print(f"  - Training samples: {len(X_train)}")
    print(f"  - Input dimension: {X_train.shape[1]}")
    print(f"  - Output dimension: {y_train.shape[1]}")
    
    # Step 2: Save preprocessing data
    print("\n[2/4] Saving preprocessing data...")
    save_preprocessing_data(words, classes, preprocessor)
    print("  ✓ Preprocessing data saved")
    
    # Step 3: Build and train model
    print("\n[3/4] Building and training LSTM model...")
    model = HealthChatbotModel(input_dim=len(words), output_dim=len(classes))
    model.build_model()
    
    print("\nModel Architecture:")
    model.model.summary()
    
    print("\nTraining model (this may take a few minutes)...")
    history = model.train(X_train, y_train, epochs=200, batch_size=8)
    
    # Step 4: Evaluate and save model
    print("\n[4/4] Evaluating and saving model...")
    loss, accuracy = model.model.evaluate(X_train, y_train, verbose=0)
    print(f"  - Final Training Loss: {loss:.4f}")
    print(f"  - Final Training Accuracy: {accuracy*100:.2f}%")
    
    model.save_model('health_chatbot_model.keras')
    
    print("\n" + "=" * 60)
    print("TRAINING COMPLETE!")
    print("=" * 60)
    print("\nGenerated files:")
    print("  ✓ health_chatbot_model.keras")
    print("  ✓ words.pkl")
    print("  ✓ classes.pkl")
    print("  ✓ preprocessor.pkl")
    print("\nYou can now run the chatbot using chatbot.py")
    
    return model, words, classes, preprocessor


def test_model_prediction():
    """
    Test the trained model with sample queries
    """
    print("\n" + "=" * 60)
    print("TESTING MODEL PREDICTIONS")
    print("=" * 60)
    
    # Load preprocessing data
    with open('words.pkl', 'rb') as f:
        words = pickle.load(f)
    with open('classes.pkl', 'rb') as f:
        classes = pickle.load(f)
    with open('preprocessor.pkl', 'rb') as f:
        preprocessor = pickle.load(f)
    
    # Load model
    model = HealthChatbotModel(input_dim=len(words), output_dim=len(classes))
    model.load_model('health_chatbot_model.keras')
    
    # Test queries
    test_queries = [
        "What are symptoms of fever?",
        "How can I stay fit?",
        "What should I eat for better immunity?",
        "When should I see a doctor?",
        "How to cure cold naturally?"
    ]
    
    print("\nTest Queries:")
    for query in test_queries:
        # Preprocess query
        tokens = preprocessor.preprocess(query)
        
        # Create bag of words
        bag = [1 if word in tokens else 0 for word in words]
        input_data = np.array([bag])
        
        # Predict
        predicted_class, confidence = model.predict(input_data)
        
        if predicted_class is not None:
            intent = classes[predicted_class]
            print(f"\nQuery: '{query}'")
            print(f"  → Intent: {intent} (Confidence: {confidence*100:.2f}%)")
        else:
            print(f"\nQuery: '{query}'")
            print(f"  → Intent: Unknown (Confidence too low: {confidence*100:.2f}%)")


if __name__ == "__main__":
    # Train the model
    train_health_chatbot()
    
    # Test predictions
    test_model_prediction()
