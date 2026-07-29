import React, { useState, useRef, useCallback } from 'react'
import { useStreaming } from '../hooks/useStreaming'
import MessageList from './MessageList'
import FeedbackButtons from './FeedbackButtons'

export default function ChatBox({ sessionId }) {
  const [input, setInput] = useState('')
  const { messages, streamingContent, isLoading, sources, isFallback, send, cancel } = useStreaming(sessionId)
  const textareaRef = useRef(null)

  const handleSubmit = (e) => {
    e.preventDefault()
    if (!input.trim() || isLoading) return
    send(input)
    setInput('')
    // Reset textarea height
    if (textareaRef.current) {
      textareaRef.current.style.height = 'auto'
    }
  }

  const handleKeyDown = (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault()
      handleSubmit(e)
    }
  }

  // Auto-grow textarea
  const handleInput = useCallback((e) => {
    setInput(e.target.value)
    const el = e.target
    el.style.height = 'auto'
    el.style.height = Math.min(el.scrollHeight, 120) + 'px'
  }, [])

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
        isLoading={isLoading}
      />

      <FeedbackButtons
        sessionId={sessionId}
        messages={messages}
        streamingContent={streamingContent}
        isFallback={isFallback}
      />

      {!isLoading && messages.length === 1 && (
        <div className="suggestions">
          {suggestions.map((text, i) => (
            <button key={i} className="suggestion-btn" onClick={() => send(text)}>
              {text}
            </button>
          ))}
        </div>
      )}

      <form className="input-area" onSubmit={handleSubmit}>
        <textarea
          ref={textareaRef}
          className="chat-textarea"
          value={input}
          onChange={handleInput}
          onKeyDown={handleKeyDown}
          placeholder="有什么问题尽管问我～ (Shift+Enter换行)"
          disabled={isLoading}
          rows={1}
        />
        <button
          type="submit"
          disabled={isLoading || !input.trim()}
          className="send-btn"
          onClick={isLoading ? (e) => { e.preventDefault(); cancel() } : undefined}
          title={isLoading ? '停止生成' : '发送'}
        >
          {isLoading ? (
            <div className="send-spinner" />
          ) : (
            <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round">
              <path d="M22 2L11 13" />
              <path d="M22 2L15 22L11 13L2 9L22 2Z" />
            </svg>
          )}
        </button>
      </form>
    </div>
  )
}
