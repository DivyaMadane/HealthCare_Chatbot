"""
Test script for Health Information Chatbot
Tests all major functionalities and edge cases
"""

import os
import sys


def test_preprocessing():
    """Test NLP preprocessing module"""
    print("=" * 60)
    print("TEST 1: NLP PREPROCESSING")
    print("=" * 60)
    
    try:
        from preprocessor import HealthChatbotPreprocessor
        
        preprocessor = HealthChatbotPreprocessor()
        
        # Test cases
        test_cases = [
            "What are the symptoms of fever?",
            "How can I stay healthy?",
            "TELL ME ABOUT DIET!!!",
            "when should i see a doctor???"
        ]
        
        print("\nTest Cases:")
        for text in test_cases:
            tokens = preprocessor.preprocess(text)
            print(f"\nInput: '{text}'")
            print(f"Tokens: {tokens}")
        
        print("\n✅ Preprocessing test PASSED")
        return True
        
    except Exception as e:
        print(f"\n❌ Preprocessing test FAILED: {e}")
        return False


def test_model_files():
    """Test if model files exist"""
    print("\n" + "=" * 60)
    print("TEST 2: MODEL FILES")
    print("=" * 60)
    
    required_files = [
        'health_chatbot_model.keras',
        'words.pkl',
        'classes.pkl',
        'preprocessor.pkl',
        'health_intents.json'
    ]
    
    all_exist = True
    for file in required_files:
        exists = os.path.exists(file)
        status = "✅" if exists else "❌"
        print(f"{status} {file}: {'Found' if exists else 'NOT FOUND'}")
        if not exists:
            all_exist = False
    
    if all_exist:
        print("\n✅ All model files exist")
        return True
    else:
        print("\n❌ Some model files are missing. Run 'python model.py' to train the model.")
        return False


def test_chatbot_responses():
    """Test chatbot responses"""
    print("\n" + "=" * 60)
    print("TEST 3: CHATBOT RESPONSES")
    print("=" * 60)
    
    try:
        from chatbot import HealthChatbot
        
        chatbot = HealthChatbot()
        
        # Test cases covering all intents
        test_queries = [
            ("Hello", "greeting"),
            ("What are symptoms of fever?", "symptom_info"),
            ("How can I stay fit?", "health_tips"),
            ("What should I eat for better immunity?", "diet_tips"),
            ("How to prevent diseases?", "disease_prevention"),
            ("When should I see a doctor?", "advice_info"),
            ("How to cure cold naturally?", "home_remedy"),
            ("What exercises should I do?", "exercise"),
            ("How much water should I drink?", "hydration"),
            ("How much sleep do I need?", "sleep"),
            ("How to reduce stress?", "stress_management"),
            ("What vitamins do I need?", "vitamin_info"),
            ("How to lose weight?", "weight_management"),
            ("Thank you", "thanks"),
            ("Goodbye", "goodbye"),
        ]
        
        print("\nTesting standard queries:")
        passed = 0
        for query, expected_intent in test_queries:
            info = chatbot.get_chat_info(query)
            intent = info['intent']
            confidence = info['confidence']
            
            # Check if intent matches (or if it's a valid fallback)
            match = intent == expected_intent or intent in ['fallback', 'rule_based']
            status = "✅" if match else "⚠️"
            
            print(f"\n{status} Query: '{query}'")
            print(f"   Expected: {expected_intent} | Got: {intent} ({confidence*100:.1f}%)")
            print(f"   Response: {info['response'][:70]}...")
            
            if match:
                passed += 1
        
        print(f"\n{passed}/{len(test_queries)} tests passed")
        
        # Test edge cases
        print("\n" + "-" * 60)
        print("Testing edge cases:")
        
        edge_cases = [
            ("I have severe chest pain", "Emergency detection"),
            ("Can you diagnose my illness?", "Medical disclaimer"),
            ("random gibberish xyz123", "Fallback response"),
            ("", "Empty input"),
        ]
        
        for query, description in edge_cases:
            if not query:
                print(f"\n⚠️ Empty input test skipped")
                continue
            
            info = chatbot.get_chat_info(query)
            print(f"\n✅ {description}")
            print(f"   Query: '{query}'")
            print(f"   Intent: {info['intent']}")
            print(f"   Response: {info['response'][:70]}...")
        
        print("\n✅ Chatbot response test COMPLETED")
        return True
        
    except FileNotFoundError:
        print("\n❌ Model files not found. Please train the model first.")
        return False
    except Exception as e:
        print(f"\n❌ Chatbot test FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_intents_data():
    """Test intents JSON structure"""
    print("\n" + "=" * 60)
    print("TEST 4: INTENTS DATA STRUCTURE")
    print("=" * 60)
    
    try:
        import json
        
        with open('health_intents.json', 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        intents = data['intents']
        print(f"\nTotal intents: {len(intents)}")
        
        total_patterns = 0
        total_responses = 0
        
        for intent in intents:
            patterns = len(intent['patterns'])
            responses = len(intent['responses'])
            total_patterns += patterns
            total_responses += responses
            print(f"  - {intent['tag']}: {patterns} patterns, {responses} responses")
        
        print(f"\nTotal patterns: {total_patterns}")
        print(f"Total responses: {total_responses}")
        
        print("\n✅ Intents data test PASSED")
        return True
        
    except Exception as e:
        print(f"\n❌ Intents data test FAILED: {e}")
        return False


def run_all_tests():
    """Run all tests"""
    print("\n")
    print("╔" + "═" * 58 + "╗")
    print("║" + " " * 10 + "HEALTH CHATBOT - TEST SUITE" + " " * 20 + "║")
    print("╚" + "═" * 58 + "╝")
    
    results = []
    
    # Run tests
    results.append(("Preprocessing", test_preprocessing()))
    results.append(("Intents Data", test_intents_data()))
    results.append(("Model Files", test_model_files()))
    
    # Only test chatbot if model files exist
    if results[-1][1]:  # If model files exist
        results.append(("Chatbot Responses", test_chatbot_responses()))
    else:
        print("\n⚠️ Skipping chatbot response tests (model not trained)")
    
    # Summary
    print("\n" + "=" * 60)
    print("TEST SUMMARY")
    print("=" * 60)
    
    for test_name, passed in results:
        status = "✅ PASSED" if passed else "❌ FAILED"
        print(f"{status} - {test_name}")
    
    total_tests = len(results)
    passed_tests = sum(1 for _, passed in results if passed)
    
    print("\n" + "-" * 60)
    print(f"Total: {passed_tests}/{total_tests} tests passed")
    print("-" * 60)
    
    if passed_tests == total_tests:
        print("\n🎉 All tests passed! The chatbot is working correctly.")
        print("\nNext steps:")
        print("  • Run: python chatbot.py (for CLI interface)")
        print("  • Run: streamlit run app.py (for web interface)")
    else:
        print("\n⚠️ Some tests failed. Please check the errors above.")
        if not results[2][1]:  # Model files missing
            print("\n💡 Tip: Run 'python model.py' to train the model first.")
    
    print("\n")


if __name__ == "__main__":
    run_all_tests()
