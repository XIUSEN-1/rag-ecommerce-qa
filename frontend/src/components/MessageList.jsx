import React, { useEffect, useRef } from 'react'
import MessageItem from './MessageItem'
import StreamingText from './StreamingText'

export default function MessageList({ messages, streamingContent, isLoading }) {
  const bottomRef = useRef(null)

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages, streamingContent])

  const hasMessages = messages.length > 1 || messages[0]?.role !== 'assistant'

  return (
    <div className="message-list">
      {!hasMessages && !isLoading && (
        <div className="welcome">
          <div className="welcome-icon">✦</div>
          <h2>你好！有什么可以帮你？</h2>
          <p>我是电商知识助手，可以回答关于退换货、物流、商品等问题</p>
          <div className="welcome-features">
            <span className="welcome-feature">📦 退换货政策</span>
            <span className="welcome-feature">🚚 物流查询</span>
            <span className="welcome-feature">📋 商品咨询</span>
            <span className="welcome-feature">💡 售后指引</span>
          </div>
        </div>
      )}

      {hasMessages && messages.map((msg, i) => (
        <MessageItem key={i} message={msg} />
      ))}

      {isLoading && streamingContent && (
        <div className="message assistant">
          <div className="avatar ai-avatar">🤖</div>
          <div className="bubble">
            <StreamingText text={streamingContent} />
          </div>
        </div>
      )}

      {isLoading && !streamingContent && (
        <div className="message assistant">
          <div className="avatar ai-avatar">🤖</div>
          <div className="bubble">
            <div className="typing-indicator">
              <span /><span /><span />
            </div>
          </div>
        </div>
      )}

      <div ref={bottomRef} />
    </div>
  )
}
