import React, { useState, useEffect } from 'react'
import ChatBox from './components/ChatBox'

export default function App() {
  const [sessionId, setSessionId] = useState('')

  useEffect(() => {
    fetch('/api/session', { method: 'POST' })
      .then(r => r.json())
      .then(d => setSessionId(d.session_id))
  }, [])

  return (
    <div className="app">
      <header className="topbar">
        <div className="topbar-brand">
          <div className="topbar-logo">✦</div>
          <div className="topbar-info">
            <span className="topbar-name">智能知识助手</span>
            <span className="topbar-sub">电商客服 · RAG 驱动</span>
          </div>
        </div>
        <div className="topbar-right">
          <div className="status-badge">
            <span className="status-dot" />
            在线
          </div>
        </div>
      </header>
      <main className="main">
        {sessionId ? (
          <ChatBox sessionId={sessionId} />
        ) : (
          <div className="connecting">
            <div className="connecting-spinner" />
            <p>正在连接...</p>
          </div>
        )}
      </main>
    </div>
  )
}
