import streamlit as st
import numpy as np
from chatbot import HealthChatbot
import time


# Page configuration
st.set_page_config(
    page_title="HealthBot AI Assistant",
    page_icon="💊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for modern chat UI
st.markdown("""
    <style>
    /* Main theme */
    .main {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    }
    
    /* Chat container */
    .chat-container {
        background: white;
        border-radius: 20px;
        padding: 20px;
        box-shadow: 0 10px 40px rgba(0,0,0,0.1);
        max-width: 800px;
        margin: 0 auto;
    }
    
    /* User message bubble */
    .user-message {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 12px 18px;
        border-radius: 18px 18px 5px 18px;
        margin: 8px 0;
        margin-left: auto;
        max-width: 70%;
        float: right;
        clear: both;
        box-shadow: 0 2px 10px rgba(102, 126, 234, 0.3);
        font-size: 15px;
        line-height: 1.5;
    }
    
    /* Bot message bubble */
    .bot-message {
        background: #f8f9fa;
        color: #333;
        padding: 12px 18px;
        border-radius: 18px 18px 18px 5px;
        margin: 8px 0;
        margin-right: auto;
        max-width: 70%;
        float: left;
        clear: both;
        box-shadow: 0 2px 10px rgba(0,0,0,0.1);
        font-size: 15px;
        line-height: 1.6;
    }
    
    /* Warning message bubble */
    .warning-message {
        background: #fff3e0;
        color: #e65100;
        padding: 12px 18px;
        border-radius: 18px 18px 18px 5px;
        border-left: 4px solid #ff9800;
        margin: 8px 0;
        margin-right: auto;
        max-width: 70%;
        float: left;
        clear: both;
        font-size: 15px;
        line-height: 1.6;
    }
    
    /* Clear floats */
    .message-wrapper::after {
        content: "";
        display: table;
        clear: both;
    }
    
    /* Header styling */
    .header-title {
        background: white;
        padding: 20px;
        border-radius: 15px;
        text-align: center;
        margin-bottom: 20px;
        box-shadow: 0 5px 20px rgba(0,0,0,0.1);
    }
    
    /* Button styling */
    .stButton > button {
        border-radius: 20px;
        border: none;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 8px 20px;
        font-weight: 500;
        transition: transform 0.2s;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 5px 15px rgba(102, 126, 234, 0.4);
    }
    
    /* Sidebar */
    [data-testid="stSidebar"] {
        background: white;
    }
    
    /* Chat input */
    .stChatInput {
        border-radius: 25px;
    }
    
    /* Hide technical details by default */
    .technical-info {
        font-size: 11px;
        color: #999;
        margin-top: 5px;
    }
    </style>
    """, unsafe_allow_html=True)


@st.cache_resource
def load_chatbot():
    """Load chatbot model (cached for performance)"""
    try:
        chatbot = HealthChatbot()
        return chatbot, None
    except FileNotFoundError as e:
        return None, "Model files not found. Please train the model first by running: python model.py"
    except Exception as e:
        return None, f"Error loading chatbot: {str(e)}"


def display_message(message, is_user=False, intent=None, confidence=None):
    """Display chat message with modern bubble styling"""
    if is_user:
        st.markdown(f"""
            <div class="message-wrapper">
                <div class="user-message">
                    {message}
                </div>
            </div>
            """, unsafe_allow_html=True)
    else:
        message_class = "warning-message" if "⚠️" in message else "bot-message"
        
        st.markdown(f"""
            <div class="message-wrapper">
                <div class="{message_class}">
                    💊 {message}
                </div>
            </div>
            """, unsafe_allow_html=True)


def main():
    # Header
    st.markdown("""
        <div class="header-title">
            <h1 style="margin:0; color: #667eea;">💊 HealthBot AI</h1>
            <p style="margin:5px 0 0 0; color: #666;">Your friendly health assistant powered by AI</p>
        </div>
    """, unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.markdown("### 👋 Welcome!")
        st.write("""
        I'm here to help answer your health questions using natural language understanding and AI.
        """)
        
        st.markdown("### 💬 I can help with:")
        topics = [
            "🌡️ Symptoms & Conditions",
            "🥗 Diet & Nutrition",
            "💪 Exercise & Fitness",
            "🛡️ Disease Prevention",
            "💤 Sleep & Wellness",
            "🧘 Stress Management",
            "💊 Vitamins & Supplements",
            "⚖️ Weight Management"
        ]
        for topic in topics:
            st.markdown(f"• {topic}")
        
        st.markdown("---")
        
        st.markdown("### ⚠️ Important Note")
        st.info("""
        I provide general health information only. For medical advice, diagnosis, or treatment, 
        please consult a qualified healthcare professional.
        """)
        
        st.markdown("---")
        
        if st.button("🔄 Clear Chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()
    
    # Load chatbot
    chatbot, error = load_chatbot()
    
    if error:
        st.error(f"❌ {error}")
        st.info("💡 To train the model, run: `python model.py` in your terminal")
        return
    
    # Initialize chat history
    if "messages" not in st.session_state:
        st.session_state.messages = []
        # Add welcome message
        st.session_state.messages.append({
            "role": "bot",
            "content": "Hi there! 👋 I'm HealthBot, your AI health assistant. Ask me anything about health, wellness, symptoms, diet, exercise, or lifestyle tips. How can I help you today?",
            "intent": "greeting",
            "confidence": 1.0
        })
    
    # Chat messages container
    st.markdown('<div class="chat-container">', unsafe_allow_html=True)
    
    # Display chat history
    for message in st.session_state.messages:
        if message["role"] == "user":
            display_message(message["content"], is_user=True)
        else:
            display_message(
                message["content"], 
                is_user=False, 
                intent=message.get("intent"), 
                confidence=message.get("confidence")
            )
    
    st.markdown('</div>', unsafe_allow_html=True)
    
    # Example queries - only show if user hasn't asked anything yet (only welcome message exists)
    # Count user messages (excluding the initial bot welcome message)
    user_message_count = sum(1 for msg in st.session_state.messages if msg["role"] == "user")
    
    if user_message_count == 0:
        st.markdown("---")
        st.markdown("#### 💡 Quick Questions")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            if st.button("🌡️ Fever symptoms", use_container_width=True):
                st.session_state.example_query = "What are symptoms of fever?"
        
        with col2:
            if st.button("🥗 Immune diet", use_container_width=True):
                st.session_state.example_query = "What should I eat for better immunity?"
        
        with col3:
            if st.button("💪 Stay fit", use_container_width=True):
                st.session_state.example_query = "How can I stay fit?"
        
        with col4:
            if st.button("💤 Better sleep", use_container_width=True):
                st.session_state.example_query = "How much sleep do I need?"
        
        col5, col6, col7, col8 = st.columns(4)
        
        with col5:
            if st.button("🏠 Home remedies", use_container_width=True):
                st.session_state.example_query = "How to cure cold naturally?"
        
        with col6:
            if st.button("👨‍⚕️ See doctor?", use_container_width=True):
                st.session_state.example_query = "When should I see a doctor?"
        
        with col7:
            if st.button("🧘 Reduce stress", use_container_width=True):
                st.session_state.example_query = "How to reduce stress?"
        
        with col8:
            if st.button("💧 Hydration", use_container_width=True):
                st.session_state.example_query = "How much water should I drink?"
        
        st.markdown("---")
    
    # Handle example query button clicks
    if "example_query" in st.session_state:
        user_input = st.session_state.example_query
        del st.session_state.example_query
        
        # Add user message
        st.session_state.messages.append({"role": "user", "content": user_input})
        
        # Get bot response
        with st.spinner("Thinking..."):
            info = chatbot.get_chat_info(user_input)
        
        # Add bot response
        st.session_state.messages.append({
            "role": "bot",
            "content": info["response"],
            "intent": info["intent"],
            "confidence": info["confidence"]
        })
        
        st.rerun()
    
    # Chat input
    user_input = st.chat_input("Type your health question here...")
    
    if user_input:
        # Add user message
        st.session_state.messages.append({"role": "user", "content": user_input})
        
        # Get bot response
        with st.spinner("Thinking..."):
            info = chatbot.get_chat_info(user_input)
        
        # Add bot response
        st.session_state.messages.append({
            "role": "bot",
            "content": info["response"],
            "intent": info["intent"],
            "confidence": info["confidence"]
        })
        
        st.rerun()
    
    # Footer
    st.markdown("---")
    st.markdown("""
        <div style='text-align: center; color: white; font-size: 0.85em; padding: 20px;'>
            <p style='margin: 5px;'><b>HealthBot AI</b> • Powered by Deep Learning & NLP</p>
            <p style='margin: 5px;'>💡 For informational purposes only • Not a substitute for medical advice</p>
        </div>
        """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
