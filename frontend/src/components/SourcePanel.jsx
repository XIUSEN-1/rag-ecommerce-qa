import React from 'react'

export default function SourcePanel({ source }) {
  const [expanded, setExpanded] = React.useState(false)

  if (!source) return null

  return (
    <div className="source-panel">
      <div className="source-header" onClick={() => setExpanded(!expanded)}>
        <span className="source-badge">[{source.parent_id}]</span>
        <span className="source-title">
          {source.source_doc?.split('/').pop() || 'Unknown'}
        </span>
        <span className="source-score">
          相关度: {(source.score * 100).toFixed(0)}%
        </span>
        <span className="expand-icon">{expanded ? '▼' : '▶'}</span>
      </div>
      {expanded && (
        <div className="source-body">
          <p>{source.content}</p>
        </div>
      )}
    </div>
  )
}
