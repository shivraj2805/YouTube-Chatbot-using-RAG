# 🎥 YouTube Chatbot with RAG

A modern web application that allows users to ask questions about YouTube videos using advanced RAG (Retrieval-Augmented Generation) technology.

## 🏗️ Architecture

- **Frontend**: React + Vite
- **Backend**: Flask API
- **AI**: LangChain + HuggingFace + FAISS Vector Store

## 📁 Project Structure

```
├── client/          # React frontend
│   ├── src/
│   │   ├── App.jsx      # Main application component
│   │   ├── App.css      # Application styles
│   │   └── index.css    # Global styles
│   └── package.json
│
├── server/          # Flask backend
│   ├── app.py           # API endpoints and RAG logic
│   ├── requirements.txt # Python dependencies
│   └── .env            # Environment variables (create this)
│
└── README.md
```

## 🚀 Setup Instructions

### Prerequisites

- Python 3.8+
- Node.js 16+
- HuggingFace API Token ([Get one here](https://huggingface.co/settings/tokens))

### Backend Setup

1. **Navigate to server directory**
   ```bash
   cd server
   ```

2. **Create virtual environment**
   ```bash
   python -m venv venv
   ```

3. **Activate virtual environment**
   - Windows:
     ```bash
     venv\Scripts\activate
     ```
   - Mac/Linux:
     ```bash
     source venv/bin/activate
     ```

4. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

5. **Create `.env` file in server directory**
   ```env
   HUGGINGFACEHUB_API_TOKEN=your_token_here
   ```

6. **Run the Flask server**
   ```bash
   python app.py
   ```
   
   The API will be available at: `http://localhost:5000`

### Frontend Setup

1. **Navigate to client directory (in a new terminal)**
   ```bash
   cd client
   ```

2. **Install dependencies**
   ```bash
   npm install
   ```

3. **Run the development server**
   ```bash
   npm run dev
   ```
   
   The app will be available at: `http://localhost:5173`

## 🎯 How to Use

1. **Enter YouTube URL**
   - Paste any YouTube video URL in the sidebar
   - The video must have captions/subtitles enabled

2. **Process Video**
   - Click "🚀 Process Video" button
   - Wait for the processing to complete (may take 1-3 minutes)

3. **Ask Questions**
   - Once processing is complete, type your question in the chat
   - Get AI-powered answers based on the video content

4. **Actions**
   - **Clear Chat**: Clear conversation history
   - **Reset All**: Reset everything and start fresh

## 📡 API Endpoints

### Health Check
```
GET /api/health
```

### Process Video
```
POST /api/process
Body: { "url": "youtube_url", "session_id": "optional_session_id" }
```

### Ask Question
```
POST /api/ask
Body: { "question": "your_question", "session_id": "optional_session_id" }
```

### Reset Session
```
POST /api/reset
Body: { "session_id": "optional_session_id" }
```

## 🎨 Features

- ✨ **Beautiful UI**: Modern gradient animations and glassmorphism effects
- 🎯 **Context-Aware**: RAG technology for accurate answers
- 🚀 **Fast Processing**: Optimized embedding and retrieval
- 💾 **Chat History**: Track your conversation
- 🌐 **Multi-Language**: Support for multiple subtitle languages
- 📱 **Responsive**: Works on desktop and mobile

## 🛠️ Tech Stack

### Frontend
- React 19
- Vite
- CSS3 (with animations)

### Backend
- Flask
- LangChain
- HuggingFace Transformers
- FAISS Vector Store
- YouTube Transcript API

## ⚠️ Important Notes

1. **HuggingFace Token**: Required for LLM access
2. **Video Requirements**: Must have captions/subtitles
3. **Processing Time**: Long videos may take 2-3 minutes
4. **Memory**: Large videos require more RAM for embeddings

## 🐛 Troubleshooting

### Backend Issues

**"HUGGINGFACEHUB_API_TOKEN not found"**
- Make sure `.env` file exists in `server/` directory
- Verify token is correctly set in `.env`

**"Could not load transcript"**
- Ensure video has captions/subtitles enabled
- Try another video with auto-generated captions

### Frontend Issues

**"Error connecting to server"**
- Ensure Flask backend is running on port 5000
- Check for CORS errors in browser console
- Verify API_URL in App.jsx matches your backend URL

## 📝 License

MIT License - Feel free to use for personal or commercial projects

## 👨‍💻 Developer

Made with ❤️ by Shivraj

## 🤝 Contributing

Contributions, issues, and feature requests are welcome!

---

**Enjoy using the YouTube Chatbot! 🎉**
