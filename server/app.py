"""
Flask API for RAG YouTube Chatbot
This API allows clients to process YouTube URLs and ask questions about video content.
"""

import os
import re
from flask import Flask, request, jsonify
from flask_cors import CORS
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
    raise ValueError("⚠️ HUGGINGFACEHUB_API_TOKEN not found in .env file!")

# Initialize Flask app
app = Flask(__name__)
CORS(app)  # Enable CORS for React frontend

# Store chains in memory (in production, use Redis or similar)
video_chains = {}
video_info = {}

def validate_youtube_url(url):
    """Validate if the URL is a valid YouTube URL."""
    youtube_regex = r'(https?://)?(www\.)?(youtube|youtu|youtube-nocookie)\.(com|be)/(watch\?v=|embed/|v/|.+\?v=)?([^&=%\?]{11})'
    match = re.match(youtube_regex, url)
    return bool(match)


def format_docs(retrieved_docs):
    """Format retrieved documents into a single context string."""
    return "\n\n".join(doc.page_content for doc in retrieved_docs)


def process_youtube_url(youtube_url, session_id):
    """Process YouTube URL and create RAG chain."""
    try:
        # Load YouTube transcript
        try:
            loader = YoutubeLoader.from_youtube_url(
                youtube_url,
                add_video_info=False,
                language=["en", "hi", "es", "fr", "de", "pt", "it", "ja", "ko"]
            )
            docs = loader.load()
        except Exception as e:
            return {
                'success': False,
                'error': 'Could not load transcript. Make sure the video has captions/subtitles available.',
                'step': 'loading_transcript'
            }
        
        if not docs or not docs[0].page_content:
            return {
                'success': False,
                'error': 'No transcript found. This video might not have captions available.',
                'step': 'loading_transcript'
            }
        
        transcript = docs[0].page_content
        
        # Store basic video info
        video_info[session_id] = {
            'title': 'YouTube Video',
            'author': 'Unknown',
            'length': len(transcript)
        }

        # Text splitting
        chunk_size = 1500 if len(transcript) > 100000 else 1000
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=200
        )
        chunks = splitter.create_documents([transcript])
        
        # Create embeddings
        embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-mpnet-base-v2",
            model_kwargs={'device': 'cpu'},
            encode_kwargs={'normalize_embeddings': True, 'batch_size': 32}
        )
        
        # Create vector store
        vector_store = FAISS.from_documents(chunks, embeddings)

        # Setup retriever
        retriever = vector_store.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 4}
        )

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
        
        # Store the chain
        video_chains[session_id] = chain
        
        return {
            'success': True,
            'message': 'RAG chain is ready! You can now ask questions.',
            'transcript_length': len(transcript),
            'num_chunks': len(chunks)
        }
        
    except Exception as e:
        return {
            'success': False,
            'error': f'Error processing YouTube URL: {str(e)}',
            'step': 'processing'
        }


@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint."""
    return jsonify({
        'status': 'healthy',
        'message': 'YouTube Chatbot API is running'
    })


@app.route('/api/process', methods=['POST'])
def process_video():
    """Process YouTube URL and create RAG chain."""
    data = request.get_json()
    
    if not data or 'url' not in data:
        return jsonify({
            'success': False,
            'error': 'YouTube URL is required'
        }), 400
    
    youtube_url = data['url']
    session_id = data.get('session_id', 'default')
    
    if not validate_youtube_url(youtube_url):
        return jsonify({
            'success': False,
            'error': 'Invalid YouTube URL format'
        }), 400
    
    result = process_youtube_url(youtube_url, session_id)
    
    if result['success']:
        return jsonify(result), 200
    else:
        return jsonify(result), 400


@app.route('/api/ask', methods=['POST'])
def ask_question():
    """Ask a question about the processed video."""
    data = request.get_json()
    
    if not data or 'question' not in data:
        return jsonify({
            'success': False,
            'error': 'Question is required'
        }), 400
    
    question = data['question']
    session_id = data.get('session_id', 'default')
    
    # Check for greetings
    greetings = ['hi', 'hello', 'hey', 'hii', 'hiii', 'hlo', 'greetings', 
                 'good morning', 'good afternoon', 'good evening']
    if question.lower().strip() in greetings:
        return jsonify({
            'success': True,
            'answer': 'Hello! How can I help you?'
        })
    
    # Check if chain exists for this session
    if session_id not in video_chains:
        return jsonify({
            'success': False,
            'error': 'No video processed yet. Please process a video first.'
        }), 400
    
    try:
        chain = video_chains[session_id]
        response = chain.invoke(question)
        
        return jsonify({
            'success': True,
            'answer': response
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'error': f'Error generating response: {str(e)}'
        }), 500


@app.route('/api/reset', methods=['POST'])
def reset_session():
    """Reset a session by clearing the chain."""
    data = request.get_json()
    session_id = data.get('session_id', 'default') if data else 'default'
    
    if session_id in video_chains:
        del video_chains[session_id]
    if session_id in video_info:
        del video_info[session_id]
    
    return jsonify({
        'success': True,
        'message': 'Session reset successfully'
    })


if __name__ == "__main__":
    print("🚀 Starting YouTube Chatbot API...")
    print("📝 API will be available at: http://localhost:5000")
    print("✅ CORS enabled for frontend communication")
    app.run(debug=True, host='0.0.0.0', port=5000)
