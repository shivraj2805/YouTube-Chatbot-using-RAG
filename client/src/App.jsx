import { useState } from 'react'
import './App.css'

const API_URL = 'http://localhost:5000/api'

function App() {
  const [youtubeUrl, setYoutubeUrl] = useState('')
  const [isProcessing, setIsProcessing] = useState(false)
  const [isChainReady, setIsChainReady] = useState(false)
  const [currentUrl, setCurrentUrl] = useState(null)
  const [chatHistory, setChatHistory] = useState([])
  const [currentQuestion, setCurrentQuestion] = useState('')
  const [isLoading, setIsLoading] = useState(false)
  const [error, setError] = useState(null)
  const [processingStep, setProcessingStep] = useState('')
  const [progress, setProgress] = useState(0)
  const [sessionId] = useState('session_' + Date.now())

  const validateYoutubeUrl = (url) => {
    const youtubeRegex = /^(https?:\/\/)?(www\.)?(youtube|youtu|youtube-nocookie)\.(com|be)\/(watch\?v=|embed\/|v\/|.+\?v=)?([^&=%\?]{11})/
    return youtubeRegex.test(url)
  }

  const processVideo = async () => {
    if (!youtubeUrl) {
      setError('Please enter a YouTube URL first!')
      return
    }

    if (!validateYoutubeUrl(youtubeUrl)) {
      setError('Invalid YouTube URL. Please enter a valid URL.')
      return
    }

    if (youtubeUrl === currentUrl) {
      return
    }

    setIsProcessing(true)
    setError(null)
    setChatHistory([])
    setProgress(0)

    try {
      setProcessingStep('Loading YouTube transcript...')
      setProgress(20)

      const response = await fetch(`${API_URL}/process`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ url: youtubeUrl, session_id: sessionId })
      })

      const data = await response.json()

      if (data.success) {
        setProgress(100)
        setProcessingStep(data.message)
        setIsChainReady(true)
        setCurrentUrl(youtubeUrl)
      } else {
        setError(data.error || 'Failed to process video')
        setProgress(0)
      }
    } catch (err) {
      setError('Error connecting to server: ' + err.message)
      setProgress(0)
    } finally {
      setIsProcessing(false)
    }
  }

  const handleAskQuestion = async (e) => {
    e.preventDefault()
    if (!currentQuestion.trim()) return

    const question = currentQuestion
    setCurrentQuestion('')
    setIsLoading(true)
    setError(null)

    // Add user message immediately
    const newHistory = [...chatHistory, { role: 'user', content: question }]
    setChatHistory(newHistory)

    try {
      const response = await fetch(`${API_URL}/ask`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ question, session_id: sessionId })
      })

      const data = await response.json()

      if (data.success) {
        setChatHistory([...newHistory, { role: 'assistant', content: data.answer }])
      } else {
        setError(data.error || 'Failed to get response')
        setChatHistory([...newHistory, { role: 'assistant', content: 'Error: ' + (data.error || 'Unknown error') }])
      }
    } catch (err) {
      setError('Error connecting to server: ' + err.message)
      setChatHistory([...newHistory, { role: 'assistant', content: 'Error: ' + err.message }])
    } finally {
      setIsLoading(false)
    }
  }

  const clearChat = () => {
    setChatHistory([])
  }

  const resetAll = async () => {
    try {
      await fetch(`${API_URL}/reset`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ session_id: sessionId })
      })
    } catch (err) {
      console.error('Error resetting session:', err)
    }

    setIsChainReady(false)
    setCurrentUrl(null)
    setChatHistory([])
    setYoutubeUrl('')
    setError(null)
    setProgress(0)
    setProcessingStep('')
  }

  return (
    <div className="app-container">
      {/* Sidebar */}
      <aside className="sidebar">
        <div className="sidebar-header">
          <h2>
            <span className="icon-pulse">🎬</span> Video Control Panel
          </h2>
        </div>
        <hr className="sidebar-divider" />

        <div className="sidebar-content">
          <div className="input-group">
            <label>🔗 YouTube URL</label>
            <input
              type="text"
              placeholder="https://www.youtube.com/watch?v=..."
              value={youtubeUrl}
              onChange={(e) => setYoutubeUrl(e.target.value)}
              className="url-input"
            />
          </div>

          <button
            className="btn btn-primary btn-process"
            onClick={processVideo}
            disabled={isProcessing}
          >
            {isProcessing ? '⏳ Processing...' : '🚀 Process Video'}
          </button>

          {isProcessing && (
            <div className="progress-container">
              <div className="progress-bar">
                <div className="progress-fill" style={{ width: `${progress}%` }}></div>
              </div>
              <p className="progress-text">{processingStep}</p>
            </div>
          )}

          {error && (
            <div className="alert alert-error">
              <span>❌</span> {error}
            </div>
          )}

          <hr className="sidebar-divider" />

          <div className="actions-section">
            <h3>⚙️ Actions</h3>
            <div className="action-buttons">
              <button className="btn btn-secondary" onClick={clearChat}>
                🗑️ Clear Chat
              </button>
              <button className="btn btn-secondary" onClick={resetAll}>
                🔄 Reset All
              </button>
            </div>
          </div>

          {chatHistory.length > 0 && (
            <>
              <hr className="sidebar-divider" />
              <div className="stats-section">
                <h3>
                  <span className="icon-pulse">📈</span> Session Stats
                </h3>
                <div className="stats-grid">
                  <div className="stat-card">
                    <div className="stat-value">{chatHistory.filter(m => m.role === 'user').length}</div>
                    <div className="stat-label">💬 Messages</div>
                  </div>
                  <div className="stat-card">
                    <div className="stat-value">Live</div>
                    <div className="stat-label">🎯 Status</div>
                  </div>
                </div>
              </div>
            </>
          )}
        </div>

        <div className="sidebar-footer">
          <div className="footer-icons">
            <span>🤖</span>
            <span>⚡</span>
            <span>🚀</span>
          </div>
          <p className="footer-title">Powered by Advanced AI</p>
          <p className="footer-subtitle">Made By Shivraj❤️</p>
          <span className="version-badge">v2.0 Enhanced</span>
        </div>
      </aside>

      {/* Main Content */}
      <main className="main-content">
        <header className="app-header">
          <div className="float-animation">
            <h1 className="main-title">🎥 YouTube Chatbot with RAG</h1>
          </div>
          <p className="subtitle">✨ Ask questions about any YouTube video using AI-powered intelligence ✨</p>
          <span className="status-badge">🚀 Powered by Advanced RAG Technology</span>
        </header>

        {!isChainReady ? (
          <div className="welcome-container fade-in">
            <div className="welcome-box">
              <p className="welcome-text">
                <span className="icon-pulse" style={{ fontSize: '2rem' }}>👈</span><br />
                <strong>Get Started!</strong><br />
                <span style={{ fontSize: '0.95rem', color: '#666' }}>
                  Enter a YouTube URL in the sidebar and click 'Process Video'
                </span>
              </p>
            </div>

            <div className="features-grid">
              <div className="feature-card">
                <h3>📖 How to use:</h3>
                <ol>
                  <li>🔗 Enter a YouTube URL in the sidebar</li>
                  <li>🚀 Click 'Process Video' to analyze</li>
                  <li>💬 Ask questions in the chat</li>
                  <li>🤖 Get AI-powered answers instantly</li>
                </ol>
              </div>

              <div className="feature-card">
                <h3>✨ Features:</h3>
                <ul>
                  <li>🎯 Context-aware responses</li>
                  <li>🚀 Fast processing with RAG</li>
                  <li>💾 Chat history tracking</li>
                  <li>🌐 Multi-language support</li>
                </ul>
              </div>

              <div className="feature-card">
                <h3>💡 Example questions:</h3>
                <ul>
                  <li>📝 Can you summarize the video?</li>
                  <li>🎯 What are the main topics discussed?</li>
                  <li>🔍 What did the speaker say about [topic]?</li>
                  <li>👥 Who are the people mentioned?</li>
                  <li>📊 What are the key statistics shared?</li>
                  <li>💭 What's the conclusion of the video?</li>
                </ul>
              </div>

              <div className="feature-card">
                <h3>⚡ Pro Tips:</h3>
                <ul>
                  <li>📺 Works best with videos that have captions</li>
                  <li>🎬 Longer videos may take 2-3 minutes to process</li>
                  <li>🔄 Use 'Clear Chat' to start a new conversation</li>
                  <li>🎨 Ask follow-up questions for deeper insights</li>
                </ul>
              </div>
            </div>
          </div>
        ) : (
          <div className="chat-container fade-in">
            <div className="chat-header">
              <h2>
                <span className="icon-pulse">💬</span> Chat with the Video
              </h2>
              <p>Ask anything about the video content • Get instant AI-powered answers</p>
            </div>

            <div className="metrics-row">
              <div className="metric">
                <div className="metric-label">📹 Video Status</div>
                <div className="metric-value">Ready</div>
                <div className="metric-delta">Loaded</div>
              </div>
              <div className="metric">
                <div className="metric-label">💭 Questions</div>
                <div className="metric-value">{chatHistory.filter(m => m.role === 'user').length}</div>
                <div className="metric-delta">{chatHistory.length > 0 ? 'Asked' : 'Start'}</div>
              </div>
              <div className="metric">
                <div className="metric-label">🤖 AI Model</div>
                <div className="metric-value">Active</div>
                <div className="metric-delta">Online</div>
              </div>
              <div className="metric">
                <div className="metric-label">⚡ Response</div>
                <div className="metric-value">Fast</div>
                <div className="metric-delta">&lt;2s avg</div>
              </div>
            </div>

            <hr className="divider" />

            <div className="chat-messages">
              {chatHistory.length === 0 ? (
                <div className="info-card">
                  <div className="icon-pulse" style={{ fontSize: '3rem', marginBottom: '1rem' }}>🎯</div>
                  <h3 style={{ color: '#667eea', marginBottom: '1rem' }}>Ready to Start!</h3>
                  <p style={{ color: '#666', marginBottom: '1.5rem' }}>
                    Ask your first question about the video below
                  </p>
                  <div className="suggestion-pills">
                    <span className="pill">💡 "Summarize this video"</span>
                    <span className="pill">🎯 "What are the main points?"</span>
                    <span className="pill">🔍 "Tell me about [topic]"</span>
                  </div>
                </div>
              ) : (
                chatHistory.map((msg, idx) => (
                  <div key={idx} className={`chat-message ${msg.role}`}>
                    <div className="message-avatar">
                      {msg.role === 'user' ? '👤' : '🤖'}
                    </div>
                    <div className="message-content">
                      {msg.content}
                    </div>
                  </div>
                ))
              )}
              {isLoading && (
                <div className="chat-message assistant">
                  <div className="message-avatar">🤖</div>
                  <div className="message-content">
                    <div className="typing-indicator">
                      <span></span>
                      <span></span>
                      <span></span>
                    </div>
                  </div>
                </div>
              )}
            </div>

            <form className="chat-input-form" onSubmit={handleAskQuestion}>
              <input
                type="text"
                placeholder="💭 Ask a question about the video..."
                value={currentQuestion}
                onChange={(e) => setCurrentQuestion(e.target.value)}
                className="chat-input"
                disabled={isLoading}
              />
              <button type="submit" className="btn btn-send" disabled={isLoading || !currentQuestion.trim()}>
                📤 Send
              </button>
            </form>
          </div>
        )}
      </main>
    </div>
  )
}

export default App
