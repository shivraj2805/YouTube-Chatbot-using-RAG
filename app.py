"""
Streamlit UI for RAG YouTube Chatbot
This app allows users to input a YouTube URL and ask questions about the video content.
"""

import os
import streamlit as st
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings, HuggingFaceEndpoint, ChatHuggingFace
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_community.document_loaders import YoutubeLoader
from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Verify HuggingFace API Token is loaded
if not os.getenv('HUGGINGFACEHUB_API_TOKEN'):
    st.error("⚠️ HUGGINGFACEHUB_API_TOKEN not found in .env file!")
    st.stop()

# Page configuration
st.set_page_config(
    page_title="YouTube Chatbot",
    page_icon="🎥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for enhanced UI with advanced styling
st.markdown("""
<style>
    /* Import Google Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;600;700;800&display=swap');
    
    /* Global styling */
    * {
        font-family: 'Poppins', sans-serif;
    }
    
    /* Main container background */
    .main {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
    }
    
    /* Main title styling with animation */
    .main-title {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 50%, #f093fb 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        font-size: 3.5rem;
        font-weight: 800;
        text-align: center;
        margin-bottom: 0.5rem;
        animation: gradientShift 3s ease infinite;
        background-size: 200% 200%;
        letter-spacing: -1px;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.1);
    }
    
    @keyframes gradientShift {
        0% { background-position: 0% 50%; }
        50% { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
    }
    
    /* Subtitle styling with pulse */
    .subtitle {
        text-align: center;
        color: #555;
        font-size: 1.3rem;
        margin-bottom: 2rem;
        font-weight: 300;
        animation: pulse 2s ease-in-out infinite;
    }
    
    @keyframes pulse {
        0%, 100% { opacity: 1; }
        50% { opacity: 0.8; }
    }
    
    /* Sidebar styling with glassmorphism */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, rgba(255,255,255,0.95) 0%, rgba(240,242,245,0.95) 100%);
        backdrop-filter: blur(10px);
        border-right: 1px solid rgba(255,255,255,0.3);
    }
    
    [data-testid="stSidebar"] > div:first-child {
        background: transparent;
    }
    
    /* Enhanced Button styling */
    .stButton > button {
        border-radius: 12px;
        font-weight: 600;
        transition: all 0.4s cubic-bezier(0.4, 0, 0.2, 1);
        border: 2px solid transparent;
        position: relative;
        overflow: hidden;
    }
    
    .stButton > button::before {
        content: '';
        position: absolute;
        top: 50%;
        left: 50%;
        width: 0;
        height: 0;
        border-radius: 50%;
        background: rgba(255,255,255,0.3);
        transform: translate(-50%, -50%);
        transition: width 0.6s, height 0.6s;
    }
    
    .stButton > button:hover::before {
        width: 300px;
        height: 300px;
    }
    
    .stButton > button:hover {
        transform: translateY(-3px) scale(1.02);
        box-shadow: 0 8px 25px rgba(102, 126, 234, 0.4);
        border-color: rgba(102, 126, 234, 0.5);
    }
    
    .stButton > button:active {
        transform: translateY(-1px) scale(0.98);
    }
    
    /* Chat message styling with glassmorphism */
    .stChatMessage {
        border-radius: 18px;
        padding: 1.2rem;
        margin: 0.8rem 0;
        background: rgba(255, 255, 255, 0.8);
        backdrop-filter: blur(10px);
        border: 1px solid rgba(255, 255, 255, 0.3);
        box-shadow: 0 4px 15px rgba(0,0,0,0.05);
        transition: transform 0.3s ease;
    }
    
    .stChatMessage:hover {
        transform: translateX(5px);
        box-shadow: 0 6px 20px rgba(0,0,0,0.1);
    }
    
    /* User message special styling */
    [data-testid="stChatMessageContent"]:has(> div[data-testid="user"]) {
        background: linear-gradient(135deg, #667eea15 0%, #764ba215 100%);
    }
    
    /* Success/Error/Warning boxes with icons */
    .stSuccess, .stError, .stWarning, .stInfo {
        border-radius: 12px;
        padding: 1.2rem;
        border-left: 5px solid;
        animation: slideIn 0.4s ease;
    }
    
    @keyframes slideIn {
        from { transform: translateX(-20px); opacity: 0; }
        to { transform: translateX(0); opacity: 1; }
    }
    
    /* Glass card styling */
    .info-card {
        background: rgba(255, 255, 255, 0.9);
        border-radius: 20px;
        padding: 2rem;
        box-shadow: 0 8px 32px rgba(0,0,0,0.1);
        backdrop-filter: blur(10px);
        border: 1px solid rgba(255, 255, 255, 0.3);
        margin: 1rem 0;
        transition: transform 0.3s ease, box-shadow 0.3s ease;
    }
    
    .info-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 12px 40px rgba(0,0,0,0.15);
    }
    
    /* Video info card with gradient animation */
    .video-info {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 50%, #f093fb 100%);
        color: white;
        border-radius: 20px;
        padding: 1.5rem;
        margin: 0.8rem 0;
        box-shadow: 0 10px 30px rgba(102, 126, 234, 0.3);
        animation: gradientAnimation 5s ease infinite;
        background-size: 200% 200%;
    }
    
    @keyframes gradientAnimation {
        0% { background-position: 0% 50%; }
        50% { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
    }
    
    /* Metric styling with hover effect */
    [data-testid="stMetricValue"] {
        font-size: 2.2rem;
        font-weight: 700;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        transition: transform 0.3s ease;
    }
    
    [data-testid="stMetric"]:hover [data-testid="stMetricValue"] {
        transform: scale(1.1);
    }
    
    /* Enhanced Progress bar */
    .stProgress > div > div {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 50%, #f093fb 100%);
        border-radius: 10px;
        animation: progressShine 2s linear infinite;
        background-size: 200% 100%;
    }
    
    @keyframes progressShine {
        0% { background-position: -200% 0; }
        100% { background-position: 200% 0; }
    }
    
    /* Input fields with focus effect */
    .stTextInput > div > div > input {
        border-radius: 12px;
        border: 2px solid #e0e0e0;
        transition: all 0.3s ease;
        padding: 0.75rem 1rem;
    }
    
    .stTextInput > div > div > input:focus {
        border-color: #667eea;
        box-shadow: 0 0 0 3px rgba(102, 126, 234, 0.1);
        transform: scale(1.02);
    }
    
    /* Feature card with hover effect */
    .feature-card {
        background: linear-gradient(135deg, rgba(255,255,255,0.9) 0%, rgba(248,249,250,0.9) 100%);
        border-left: 5px solid #667eea;
        border-radius: 15px;
        padding: 1.5rem;
        margin: 0.8rem 0;
        box-shadow: 0 4px 15px rgba(0,0,0,0.08);
        transition: all 0.4s cubic-bezier(0.4, 0, 0.2, 1);
        backdrop-filter: blur(10px);
    }
    
    .feature-card:hover {
        transform: translateX(10px) scale(1.02);
        box-shadow: 0 8px 30px rgba(102, 126, 234, 0.2);
        border-left-color: #764ba2;
    }
    
    .feature-card h3 {
        color: #667eea;
        margin-bottom: 1rem;
        font-weight: 700;
    }
    
    .feature-card ul, .feature-card ol {
        margin: 0;
        padding-left: 1.5rem;
    }
    
    .feature-card li {
        margin: 0.5rem 0;
        color: #333;
    }
    
    /* Animations */
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(30px); }
        to { opacity: 1; transform: translateY(0); }
    }
    
    .fade-in {
        animation: fadeIn 0.6s cubic-bezier(0.4, 0, 0.2, 1);
    }
    
    @keyframes float {
        0%, 100% { transform: translateY(0px); }
        50% { transform: translateY(-10px); }
    }
    
    .float-animation {
        animation: float 3s ease-in-out infinite;
    }
    
    /* Divider styling */
    hr {
        border: none;
        height: 2px;
        background: linear-gradient(90deg, transparent, #667eea, transparent);
        margin: 2rem 0;
    }
    
    /* Chat input styling */
    .stChatInputContainer {
        border-top: 2px solid rgba(102, 126, 234, 0.1);
        padding-top: 1rem;
    }
    
    /* Spinner customization */
    .stSpinner > div {
        border-top-color: #667eea !important;
    }
    
    /* Scrollbar styling */
    ::-webkit-scrollbar {
        width: 10px;
        height: 10px;
    }
    
    ::-webkit-scrollbar-track {
        background: #f1f1f1;
        border-radius: 10px;
    }
    
    ::-webkit-scrollbar-thumb {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 10px;
    }
    
    ::-webkit-scrollbar-thumb:hover {
        background: linear-gradient(135deg, #764ba2 0%, #667eea 100%);
    }
    
    /* Status badge */
    .status-badge {
        display: inline-block;
        padding: 0.3rem 0.8rem;
        border-radius: 20px;
        font-size: 0.85rem;
        font-weight: 600;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        box-shadow: 0 4px 10px rgba(102, 126, 234, 0.3);
        animation: pulse 2s ease-in-out infinite;
    }
    
    /* Loading animation */
    @keyframes rotate {
        from { transform: rotate(0deg); }
        to { transform: rotate(360deg); }
    }
    
    .loading-spinner {
        display: inline-block;
        width: 20px;
        height: 20px;
        border: 3px solid rgba(102, 126, 234, 0.3);
        border-top-color: #667eea;
        border-radius: 50%;
        animation: rotate 1s linear infinite;
    }
    
    /* Welcome container */
    .welcome-container {
        padding: 2rem;
        text-align: center;
    }
    
    /* Icon pulse */
    .icon-pulse {
        display: inline-block;
        animation: iconPulse 1.5s ease-in-out infinite;
    }
    
    @keyframes iconPulse {
        0%, 100% { transform: scale(1); }
        50% { transform: scale(1.1); }
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'chain' not in st.session_state:
    st.session_state.chain = None
if 'current_url' not in st.session_state:
    st.session_state.current_url = None
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []
if 'video_info' not in st.session_state:
    st.session_state.video_info = None


def validate_youtube_url(url):
    """Validate if the URL is a valid YouTube URL."""
    import re
    youtube_regex = r'(https?://)?(www\.)?(youtube|youtu|youtube-nocookie)\.(com|be)/(watch\?v=|embed/|v/|.+\?v=)?([^&=%\?]{11})'
    match = re.match(youtube_regex, url)
    return bool(match)


def format_docs(retrieved_docs):
    """Format retrieved documents into a single context string."""
    return "\n\n".join(doc.page_content for doc in retrieved_docs)


def process_youtube_url(youtube_url):
    """Process YouTube URL and create RAG chain."""
    try:
        with st.spinner("Loading YouTube transcript..."):
            # Load YouTube transcript
            try:
                loader = YoutubeLoader.from_youtube_url(
                    youtube_url,
                    add_video_info=False,  # Set to False to avoid pytube issues
                    language=["en", "hi", "es", "fr", "de", "pt", "it", "ja", "ko"]
                )
                docs = loader.load()
            except Exception as e:
                st.error(f"❌ Could not load transcript. Make sure the video has captions/subtitles available.")
                st.info("💡 Tips:\n- The video must have captions/subtitles enabled\n- Try another video with auto-generated or manual captions")
                return None
            
            if not docs or not docs[0].page_content:
                st.error("❌ No transcript found. This video might not have captions available.")
                return None
            
            transcript = docs[0].page_content
            
            # Store basic video info
            st.session_state.video_info = {
                'title': 'YouTube Video',
                'author': 'Unknown',
                'length': 0
            }
            
            st.success(f"✅ Loaded transcript: {len(transcript)} characters")

        with st.spinner("Splitting text into chunks..."):
            # Text splitting - use larger chunks for long videos
            chunk_size = 1500 if len(transcript) > 100000 else 1000
            splitter = RecursiveCharacterTextSplitter(
                chunk_size=chunk_size,
                chunk_overlap=200
            )
            chunks = splitter.create_documents([transcript])
            st.success(f"✅ Created {len(chunks)} chunks")
            
            # Warn for very long videos
            if len(chunks) > 1000:
                st.warning(f"⚠️ This is a very long video ({len(chunks)} chunks). Processing may take 3-5 minutes. Please be patient...")

        # Create embeddings with progress bar
        st.info("⏳ Creating embeddings... This may take a few minutes for long videos.")
        progress_bar = st.progress(0)
        progress_text = st.empty()
        
        progress_text.text("Loading embedding model...")
        progress_bar.progress(10)
        
        # Create embeddings
        embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-mpnet-base-v2",
            model_kwargs={'device': 'cpu'},
            encode_kwargs={'normalize_embeddings': True, 'batch_size': 32}
        )
        
        progress_text.text(f"Processing {len(chunks)} chunks...")
        progress_bar.progress(30)
        
        # Create vector store
        vector_store = FAISS.from_documents(chunks, embeddings)
        
        progress_bar.progress(100)
        progress_text.text("✅ Embeddings created successfully!")
        st.success(f"✅ Vector store created with {len(vector_store.docstore._dict)} documents")

        with st.spinner("Setting up retriever..."):
            # Setup retriever
            retriever = vector_store.as_retriever(
                search_type="similarity",
                search_kwargs={"k": 4}
            )

        with st.spinner("Initializing LLM..."):
            # Initialize LLM
            llm_base = HuggingFaceEndpoint(
                repo_id="HuggingFaceH4/zephyr-7b-beta",
                temperature=0.2,
                max_new_tokens=512,
                huggingfacehub_api_token=os.environ.get("HUGGINGFACEHUB_API_TOKEN")
            )
            llm = ChatHuggingFace(llm=llm_base)

        # Create prompt template
        prompt = PromptTemplate(
            template="""
You are a helpful assistant.
Answer ONLY from the provided transcript context.
If the context is insufficient, just say you don't know.

{context}
Question: {question}
""",
            input_variables=['context', 'question']
        )

        # Build RAG chain
        parallel_chain = RunnableParallel({
            'context': retriever | RunnableLambda(format_docs),
            'question': RunnablePassthrough()
        })
        
        parser = StrOutputParser()
        chain = parallel_chain | prompt | llm | parser
        
        st.success("✅ RAG chain is ready! You can now ask questions.")
        return chain
        
    except Exception as e:
        st.error(f"Error processing YouTube URL: {str(e)}")
        return None


def main():
    # Header with enhanced styling and animations
    st.markdown('''
    <div class="float-animation">
        <h1 class="main-title">🎥 YouTube Chatbot with RAG</h1>
    </div>
    <p class="subtitle">✨ Ask questions about any YouTube video using AI-powered intelligence ✨</p>
    <div style="text-align: center; margin-bottom: 2rem;">
        <span class="status-badge">🚀 Powered by Advanced RAG Technology</span>
    </div>
    ''', unsafe_allow_html=True)
    
    # Sidebar with enhanced design
    with st.sidebar:
        st.markdown('''
        <div style="text-align: center; padding: 1rem 0;">
            <h2 style="margin: 0; color: #667eea;">
                <span class="icon-pulse">🎬</span> Video Control Panel
            </h2>
        </div>
        ''', unsafe_allow_html=True)
        st.markdown("---")
        
        youtube_url = st.text_input(
            "🔗 YouTube URL",
            placeholder="https://www.youtube.com/watch?v=...",
            key="youtube_url_input",
            help="Paste any YouTube video URL here"
        )
        
        # Quick example URLs
        with st.expander("📌 Try Example Videos", expanded=False):
            st.markdown("""
            <div style="font-size: 0.85rem; line-height: 1.8;">
                <p>🎓 <strong>Educational:</strong></p>
                <p style="margin-left: 1rem; color: #666;">Science, tutorials, lectures</p>
                <p>🎬 <strong>Entertainment:</strong></p>
                <p style="margin-left: 1rem; color: #666;">Reviews, vlogs, interviews</p>
                <p>📊 <strong>Business:</strong></p>
                <p style="margin-left: 1rem; color: #666;">Presentations, talks</p>
            </div>
            """, unsafe_allow_html=True)
        
        st.markdown("<div style='margin: 1rem 0;'></div>", unsafe_allow_html=True)
        
        process_button = st.button(
            "🚀 Process Video", 
            type="primary", 
            use_container_width=True,
            help="Click to analyze the video and start chatting!"
        )
        
        if process_button:
            if youtube_url:
                if not validate_youtube_url(youtube_url):
                    st.error("❌ Invalid YouTube URL. Please enter a valid URL.")
                    st.info("Example: https://www.youtube.com/watch?v=dQw4w9WgXcQ")
                elif youtube_url != st.session_state.current_url:
                    # Clear chat history when new URL is processed
                    st.session_state.chat_history = []
                    st.session_state.current_url = youtube_url
                    st.session_state.chain = process_youtube_url(youtube_url)
            else:
                st.warning("⚠️ Please enter a YouTube URL first!")
        
        st.markdown("---")
        
        # Display video info with enhanced styling
        if st.session_state.video_info:
            st.markdown('''
            <div style="text-align: center; margin: 0.5rem 0;">
                <h3 style="color: #667eea; margin: 0;">
                    <span class="icon-pulse">📊</span> Video Details
                </h3>
            </div>
            ''', unsafe_allow_html=True)
            
            st.markdown("""
            <div class="video-info">
                <div style="text-align: center; margin-bottom: 1rem;">
                    <span style="font-size: 2rem;">🎥</span>
                </div>
                <p style="margin: 0.5rem 0; font-size: 0.95rem;">📝 <strong>Title:</strong> {}</p>
                <p style="margin: 0.5rem 0; font-size: 0.95rem;">👤 <strong>Author:</strong> {}</p>
                {}
                <div style="text-align: center; margin-top: 1rem;">
                    <span style="background: rgba(255,255,255,0.2); padding: 0.3rem 0.8rem; border-radius: 15px; font-size: 0.85rem;">
                        ✅ Ready to Chat
                    </span>
                </div>
            </div>
            """.format(
                st.session_state.video_info['title'],
                st.session_state.video_info['author'],
                f"<p style='margin: 0.5rem 0; font-size: 0.95rem;'>⏱️ <strong>Duration:</strong> {st.session_state.video_info['length'] // 60} minutes</p>" if st.session_state.video_info['length'] else ""
            ), unsafe_allow_html=True)
        
        st.markdown("---")
        st.markdown("### ⚙️ Actions")
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Clear chat button
            if st.button("🗑️ Clear Chat", use_container_width=True, help="Clear chat history"):
                st.session_state.chat_history = []
                st.rerun()
        
        with col2:
            # Reset button
            if st.button("🔄 Reset All", use_container_width=True, help="Reset everything"):
                st.session_state.chain = None
                st.session_state.current_url = None
                st.session_state.chat_history = []
                st.session_state.video_info = None
                st.rerun()
        
        # Enhanced Stats section with multiple metrics
        if st.session_state.chat_history:
            st.markdown("---")
            st.markdown('''
            <div style="text-align: center; margin: 0.5rem 0;">
                <h3 style="color: #667eea; margin: 0;">
                    <span class="icon-pulse">📈</span> Session Stats
                </h3>
            </div>
            ''', unsafe_allow_html=True)
            
            col1, col2 = st.columns(2)
            with col1:
                st.metric(
                    "💬 Messages", 
                    len(st.session_state.chat_history),
                    delta="Active",
                    delta_color="normal"
                )
            with col2:
                st.metric(
                    "🎯 Status",
                    "Live",
                    delta="Online",
                    delta_color="normal"
                )
        
        # Enhanced Footer
        st.markdown("---")
        st.markdown("""
        <div style="text-align: center; padding: 1rem 0;">
            <div style="margin-bottom: 0.5rem;">
                <span style="font-size: 1.5rem; margin: 0 0.3rem;">🤖</span>
                <span style="font-size: 1.5rem; margin: 0 0.3rem;">⚡</span>
                <span style="font-size: 1.5rem; margin: 0 0.3rem;">🚀</span>
            </div>
            <p style="color: #667eea; font-weight: 600; margin: 0.3rem 0; font-size: 0.9rem;">
                Powered by Advanced AI
            </p>
            <p style="color: #999; font-size: 0.8rem; margin: 0.3rem 0;">
                Made with ❤️ using Streamlit + LangChain
            </p>
            <div style="margin-top: 0.8rem;">
                <span style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); 
                             padding: 0.2rem 0.6rem; 
                             border-radius: 12px; 
                             color: white; 
                             font-size: 0.75rem;
                             font-weight: 600;">
                    v2.0 Enhanced
                </span>
            </div>
        </div>
        """, unsafe_allow_html=True)
    
    # Main content area
    if st.session_state.chain is None:
        # Welcome screen with enhanced design
        st.markdown('''
        <div class="welcome-container fade-in">
            <div style="background: linear-gradient(135deg, rgba(102, 126, 234, 0.1) 0%, rgba(118, 75, 162, 0.1) 100%);
                        border-radius: 20px;
                        padding: 2rem;
                        margin: 1rem auto;
                        max-width: 800px;
                        border: 2px dashed #667eea;">
                <p style="font-size: 1.2rem; color: #667eea; margin: 0;">
                    <span class="icon-pulse" style="font-size: 2rem;">👈</span><br>
                    <strong>Get Started!</strong><br>
                    <span style="font-size: 0.95rem; color: #666;">
                        Enter a YouTube URL in the sidebar and click 'Process Video'
                    </span>
                </p>
            </div>
        </div>
        ''', unsafe_allow_html=True)
        
        st.markdown("<br>", unsafe_allow_html=True)
        
        # Features section
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("""
            <div class="feature-card">
                <h3>📖 How to use:</h3>
                <ol style="line-height: 2;">
                    <li>🔗 Enter a YouTube URL in the sidebar</li>
                    <li>🚀 Click 'Process Video' to analyze</li>
                    <li>💬 Ask questions in the chat</li>
                    <li>🤖 Get AI-powered answers instantly</li>
                </ol>
            </div>
            """, unsafe_allow_html=True)
            
            st.markdown("""
            <div class="feature-card">
                <h3>✨ Features:</h3>
                <ul style="line-height: 2;">
                    <li>🎯 Context-aware responses</li>
                    <li>🚀 Fast processing with RAG</li>
                    <li>💾 Chat history tracking</li>
                    <li>🌐 Multi-language support</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown("""
            <div class="feature-card">
                <h3>💡 Example questions:</h3>
                <ul style="line-height: 2;">
                    <li>📝 Can you summarize the video?</li>
                    <li>🎯 What are the main topics discussed?</li>
                    <li>🔍 What did the speaker say about [topic]?</li>
                    <li>👥 Who are the people mentioned?</li>
                    <li>📊 What are the key statistics shared?</li>
                    <li>💭 What's the conclusion of the video?</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)
            
            st.markdown("""
            <div class="feature-card">
                <h3>⚡ Pro Tips:</h3>
                <ul style="line-height: 2;">
                    <li>📺 Works best with videos that have captions</li>
                    <li>🎬 Longer videos may take 2-3 minutes to process</li>
                    <li>🔄 Use 'Clear Chat' to start a new conversation</li>
                    <li>🎨 Ask follow-up questions for deeper insights</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)
    else:
        # Display chat interface with enhanced styling
        st.markdown("<div class='fade-in'>", unsafe_allow_html=True)
        
        # Chat header with enhanced stats
        st.markdown('''
        <div style="background: linear-gradient(135deg, rgba(102, 126, 234, 0.1) 0%, rgba(118, 75, 162, 0.1) 100%);
                    border-radius: 20px;
                    padding: 1.5rem;
                    margin-bottom: 1.5rem;
                    border: 1px solid rgba(102, 126, 234, 0.2);">
            <h2 style="text-align: center; color: #667eea; margin: 0;">
                <span class="icon-pulse">💬</span> Chat with the Video
            </h2>
            <p style="text-align: center; color: #666; margin: 0.5rem 0 0 0; font-size: 0.9rem;">
                Ask anything about the video content • Get instant AI-powered answers
            </p>
        </div>
        ''', unsafe_allow_html=True)
        
        # Metrics row
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric(
                "📹 Video Status", 
                "Ready",
                delta="Loaded",
                delta_color="normal"
            )
        with col2:
            st.metric(
                "💭 Questions", 
                len(st.session_state.chat_history),
                delta="Asked" if st.session_state.chat_history else "Start"
            )
        with col3:
            st.metric(
                "🤖 AI Model",
                "Active",
                delta="Online"
            )
        with col4:
            st.metric(
                "⚡ Response",
                "Fast",
                delta="<2s avg"
            )
        
        st.markdown("---")
        
        # Chat container
        chat_container = st.container()
        
        with chat_container:
            if not st.session_state.chat_history:
                st.markdown('''
                <div class="info-card" style="text-align: center;">
                    <div style="font-size: 3rem; margin-bottom: 1rem;">
                        <span class="icon-pulse">🎯</span>
                    </div>
                    <h3 style="color: #667eea; margin-bottom: 1rem;">Ready to Start!</h3>
                    <p style="color: #666; margin-bottom: 1.5rem;">
                        Ask your first question about the video below
                    </p>
                    <div style="display: flex; flex-wrap: wrap; justify-content: center; gap: 0.5rem;">
                        <span style="background: #f0f0f0; padding: 0.5rem 1rem; border-radius: 20px; font-size: 0.85rem;">
                            💡 "Summarize this video"
                        </span>
                        <span style="background: #f0f0f0; padding: 0.5rem 1rem; border-radius: 20px; font-size: 0.85rem;">
                            🎯 "What are the main points?"
                        </span>
                        <span style="background: #f0f0f0; padding: 0.5rem 1rem; border-radius: 20px; font-size: 0.85rem;">
                            🔍 "Tell me about [topic]"
                        </span>
                    </div>
                </div>
                ''', unsafe_allow_html=True)
            
            for i, (question, answer) in enumerate(st.session_state.chat_history):
                with st.chat_message("user", avatar="👤"):
                    st.write(question)
                with st.chat_message("assistant", avatar="🤖"):
                    st.write(answer)
        
        st.markdown("</div>", unsafe_allow_html=True)
        
        # Question input with placeholder
        user_question = st.chat_input(
            "💭 Ask a question about the video...",
            key="chat_input"
        )
        
        if user_question:
            # Add user message to chat history
            with st.chat_message("user"):
                st.write(user_question)
            
            # Get response from chain
            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    try:
                        response = st.session_state.chain.invoke(user_question)
                        st.write(response)
                        
                        # Add to chat history
                        st.session_state.chat_history.append((user_question, response))
                    except Exception as e:
                        error_msg = f"Error generating response: {str(e)}"
                        st.error(error_msg)
                        st.session_state.chat_history.append((user_question, error_msg))


if __name__ == "__main__":
    main()
