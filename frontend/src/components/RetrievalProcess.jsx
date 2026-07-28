import React from 'react'
import SourcePanel from './SourcePanel'

export default function RetrievalProcess({ sources }) {
  if (!sources || sources.length === 0) return null

  return (
    <div className="retrieval-process">
      <h4>🔍 检索过程</h4>
      <p className="retrieval-summary">
        检索到 {sources.length} 条相关知识：
      </p>
      {sources.map((src, i) => (
        <div key={i} className="retrieval-item">
          <span className={`score-dot ${src.score > 0.8 ? 'high' : src.score > 0.6 ? 'mid' : 'low'}`}>
          </span>
          <span className="retrieval-score">
            {(src.score * 100).toFixed(0)}%
          </span>
          <span className="retrieval-label">
            {src.score > 0.8 ? '✅ (采用)' :
             src.score > 0.6 ? '📄 (参考)' : '❌ (已过滤)'}
          </span>
          <SourcePanel source={src} />
        </div>
      ))}
    </div>
  )
}
