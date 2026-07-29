import React from 'react'

/**
 * 点赞/点踩反馈按钮
 *
 * 使用后端返回的真实 message_id，而非内容切片。
 * 同时支持初始欢迎消息（无 message_id）的反馈。
 */
export default function FeedbackButtons({ sessionId, messages, streamingContent, isFallback }) {
  const [voted, setVoted] = React.useState({})

  // 非兜底时不显示反馈按钮
  if (!isFallback) return null

  const handleFeedback = async (messageId, feedback) => {
    if (!messageId || voted[messageId]) return
    try {
      await fetch('/api/feedback', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          session_id: sessionId,
          message_id: messageId,
          feedback,
        }),
      })
      setVoted(prev => ({ ...prev, [messageId]: feedback }))
    } catch (e) {
      console.error('Feedback error:', e)
    }
  }

  // 找到最后一条 assistant 消息（排除正在流式的）
  const lastAssistantMsg = [...messages].reverse().find(
    m => m.role === 'assistant' && m.message_id
  )
  if (!lastAssistantMsg || streamingContent) return null

  const msgId = lastAssistantMsg.message_id
  const isVoted = voted[msgId]

  return (
    <div className="feedback-buttons">
      <span className="feedback-label">这个回答有帮助吗？</span>
      <button
        className={`feedback-btn ${isVoted === 'up' ? 'active' : ''}`}
        onClick={() => handleFeedback(msgId, 'up')}
        disabled={!!isVoted}
      >
        👍 有用
      </button>
      <button
        className={`feedback-btn ${isVoted === 'down' ? 'active' : ''}`}
        onClick={() => handleFeedback(msgId, 'down')}
        disabled={!!isVoted}
      >
        👎 没用
      </button>
    </div>
  )
}
