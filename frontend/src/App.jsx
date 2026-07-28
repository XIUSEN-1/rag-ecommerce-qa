import React, { useState, useRef, useEffect } from 'react'
import ChatBox from './components/ChatBox'

export default function App() {
  const [sessionId, setSessionId] = useState('')

  useEffect(() => {
    fetch('/api/session', { method: 'POST' })
      .then(r => r.json())
      .then(d => setSessionId(d.session_id))
  }, [])

  return (
    <div className="app-container">
      <header className="app-header">
        <h1>🛒 电商智能知识助手</h1>
        <p className="subtitle">基于 RAG 的知识库问答系统</p>
      </header>
      <main className="app-main">
        {sessionId ? (
          <ChatBox sessionId={sessionId} />
        ) : (
          <div className="loading">正在连接...</div>
        )}
      </main>
    </div>
  )
}
