import React, { useState } from 'react'
import { useStreaming } from '../hooks/useStreaming'
import MessageList from './MessageList'
import RetrievalProcess from './RetrievalProcess'
import FeedbackButtons from './FeedbackButtons'

export default function ChatBox({ sessionId }) {
  const [input, setInput] = useState('')
  const { messages, streamingContent, isLoading, sources, send } = useStreaming(sessionId)
  const [showRetrieval, setShowRetrieval] = useState(false)

  const handleSubmit = (e) => {
    e.preventDefault()
    if (!input.trim() || isLoading) return
    send(input)
    setInput('')
  }

  const suggestions = [
    '退货运费谁出？',
    '7天无理由是什么意思？',
    '发货后多久能到？',
    '怎么申请退款？'
  ]

  return (
    <div className="chatbox">
      <MessageList
        messages={messages}
        streamingContent={streamingContent}
        sources={sources}
        showRetrieval={showRetrieval}
        setShowRetrieval={setShowRetrieval}
        isLoading={isLoading}
      />

      {sources && showRetrieval && (
        <RetrievalProcess sources={sources} />
      )}

      {messages.length === 1 && !isLoading && (
        <div className="suggestions">
          {suggestions.map((text, i) => (
            <button key={i} className="suggestion-btn" onClick={() => send(text)}>
              {text}
            </button>
          ))}
        </div>
      )}

      {sources && !showRetrieval && (
        <div className="source-toggle">
          <button onClick={() => setShowRetrieval(true)}>
            📖 查看检索过程
          </button>
        </div>
      )}

      <FeedbackButtons
        sessionId={sessionId}
        messages={messages}
        streamingContent={streamingContent}
      />

      <form className="input-area" onSubmit={handleSubmit}>
        <input
          type="text"
          value={input}
          onChange={e => setInput(e.target.value)}
          placeholder="输入你的问题..."
          disabled={isLoading}
          className="chat-input"
        />
        <button
          type="submit"
          disabled={isLoading || !input.trim()}
          className="send-btn"
        >
          {isLoading ? '...' : '发送'}
        </button>
      </form>
    </div>
  )
}
