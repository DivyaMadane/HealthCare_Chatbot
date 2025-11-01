import numpy as np
import pickle
import json
import random
from model import HealthChatbotModel
from preprocessor import HealthChatbotPreprocessor


class HealthChatbot:
    """
    Hybrid Health Chatbot combining Deep Learning and Rule-based NLP
    """
    
    def __init__(self, model_path='health_chatbot_model.keras', 
                 intents_path='health_intents.json',
                 words_path='words.pkl',
                 classes_path='classes.pkl',
                 preprocessor_path='preprocessor.pkl',
                 confidence_threshold=0.6):
        
        self.confidence_threshold = confidence_threshold
        
        # Load preprocessing data
        with open(words_path, 'rb') as f:
            self.words = pickle.load(f)
        
        with open(classes_path, 'rb') as f:
            self.classes = pickle.load(f)
        
        with open(preprocessor_path, 'rb') as f:
            self.preprocessor = pickle.load(f)
        
        # Load intents
        with open(intents_path, 'r', encoding='utf-8') as f:
            self.intents_data = json.load(f)
        
        # Load model
        self.model = HealthChatbotModel(input_dim=len(self.words), output_dim=len(self.classes))
        self.model.load_model(model_path)
        
        print("✓ Health Chatbot initialized successfully!\n")
    
    def bag_of_words(self, text):
        """
        Convert text to bag of words representation
        """
        tokens = self.preprocessor.preprocess(text)
        bag = [1 if word in tokens else 0 for word in self.words]
        return np.array([bag])
    
    def predict_intent(self, text):
        """
        Predict intent using the DL model
        Returns: (intent_tag, confidence)
        """
        # Create bag of words
        input_data = self.bag_of_words(text)
        
        # Predict using model
        predicted_class, confidence = self.model.predict(input_data, threshold=self.confidence_threshold)
        
        if predicted_class is not None:
            intent_tag = self.classes[predicted_class]
            return intent_tag, confidence
        else:
            return None, confidence
    
    def get_response(self, intent_tag):
        """
        Get response for a given intent from intents data
        """
        for intent in self.intents_data['intents']:
            if intent['tag'] == intent_tag:
                return random.choice(intent['responses'])
        return None
    
    def fallback_response(self):
        """
        Fallback response when model confidence is low
        """
        fallback_messages = [
            "🤔 I'm not sure about that specific question. I can help with topics like diet, exercise, symptoms, sleep, stress management, or general wellness. What would you like to know?",
            "💭 I didn't quite understand that. Could you rephrase? I'm great at answering questions about nutrition, fitness, disease prevention, and healthy living.",
            "😊 Hmm, that's outside my expertise. I specialize in health topics like symptoms, diet tips, exercise advice, hygiene, and mental wellness. Ask me about any of these!",
            "🩺 I'm not confident about that query. Try asking about common health concerns like immunity, weight management, sleep quality, or first aid basics."
        ]
        return random.choice(fallback_messages)
    
    def rule_based_response(self, text):
        """
        Simple rule-based fallback for common patterns
        """
        text_lower = text.lower()
        
        # Emergency keywords
        emergency_keywords = ['emergency', 'urgent', 'severe pain', 'chest pain', 'bleeding', 'unconscious', 
                              'heart attack', 'stroke', 'can\'t breathe', 'suicide', 'overdose']
        if any(keyword in text_lower for keyword in emergency_keywords):
            return "🚨 This sounds like an emergency! Please call emergency services (911 or your local emergency number) or visit the nearest hospital immediately. Don't delay!"
        
        # Medical advice disclaimer
        if any(word in text_lower for word in ['diagnose', 'diagnosis', 'prescribe', 'prescription', 'medication', 'medicine', 'drug']):
            return "⚠️ I cannot provide medical diagnosis or prescribe medication. Please consult a qualified healthcare professional for proper medical advice and treatment."
        
        # Simple greetings (backup)
        if text_lower in ['hi', 'hello', 'hey']:
            return "👋 Hello! I'm your health assistant. How can I help you today?"
        
        return None
    
    def chat(self, user_input):
        """
        Main chat function - hybrid approach
        """
        # Check rule-based responses first
        rule_response = self.rule_based_response(user_input)
        if rule_response:
            return rule_response, "rule_based", 1.0
        
        # Try DL-based intent prediction
        intent_tag, confidence = self.predict_intent(user_input)
        
        if intent_tag is not None:
            # DL model is confident
            response = self.get_response(intent_tag)
            return response, intent_tag, confidence
        else:
            # Low confidence - use fallback
            response = self.fallback_response()
            return response, "fallback", confidence
    
    def get_chat_info(self, user_input):
        """
        Get detailed chat information including intent and confidence
        """
        response, source, confidence = self.chat(user_input)
        
        info = {
            "user_input": user_input,
            "response": response,
            "intent": source,
            "confidence": confidence
        }
        
        return info


def interactive_chat():
    """
    Interactive command-line chatbot
    """
    print("=" * 70)
    print("           🏥 HEALTH INFORMATION CHATBOT 🏥")
    print("=" * 70)
    print("\nWelcome! I'm your health assistant powered by NLP and Deep Learning.")
    print("I can answer questions about:")
    print("  • Symptoms and health conditions")
    print("  • Diet and nutrition tips")
    print("  • Exercise and fitness advice")
    print("  • Disease prevention")
    print("  • General health tips")
    print("\n⚠️  DISCLAIMER: I provide general information only, not medical advice.")
    print("For medical concerns, please consult a healthcare professional.")
    print("\nType 'quit', 'exit', or 'bye' to end the conversation.")
    print("=" * 70)
    
    # Initialize chatbot
    try:
        chatbot = HealthChatbot()
    except FileNotFoundError:
        print("\n❌ Error: Model files not found!")
        print("Please run 'python model.py' first to train the model.")
        return
    
    # Chat loop
    while True:
        user_input = input("\nYou: ").strip()
        
        if not user_input:
            continue
        
        # Check exit commands
        if user_input.lower() in ['quit', 'exit', 'bye', 'goodbye']:
            print("\nBot: Goodbye! Stay healthy and take care! 👋")
            break
        
        # Get response
        info = chatbot.get_chat_info(user_input)
        
        # Display response
        print(f"\nBot: {info['response']}")
        
        # Show confidence for debugging (optional)
        if info['intent'] not in ['rule_based', 'fallback']:
            print(f"     [Intent: {info['intent']} | Confidence: {info['confidence']*100:.1f}%]")


if __name__ == "__main__":
    interactive_chat()
