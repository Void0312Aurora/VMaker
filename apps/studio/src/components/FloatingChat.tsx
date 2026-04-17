import { Fragment, useCallback, useEffect, useMemo, useRef, useState } from 'react'
import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'

import { fetchVlmConfig, streamVlmChat } from '../lib/api'
import type {
  ProjectBundle,
  StreamingToolCall,
  VLMChatMessage,
  VLMConfig,
  VLMToolTrace,
} from '../types'

type ToolRun = {
  id: string
  prompt: string
  assistantMessageIndex: number
  traces: VLMToolTrace[]
}

interface FloatingChatProps {
  bundle: ProjectBundle | null
  onBundleUpdate: (bundle: ProjectBundle) => Promise<void>
}

function summarizeToolRun(run: ToolRun): string {
  if (run.traces.length === 0) {
    return 'No tool calls'
  }
  const names = run.traces.map((trace) => trace.tool_name)
  if (names.length <= 2) {
    return names.join(' · ')
  }
  return `${names.slice(0, 2).join(' · ')} +${names.length - 2}`
}

function MarkdownBlock({ content }: { content: string }) {
  return (
    <div className="chat-message-content markdown-content">
      <ReactMarkdown remarkPlugins={[remarkGfm]}>{content}</ReactMarkdown>
    </div>
  )
}

function ToolRunMarker({
  run,
  pending = false,
  onOpen,
  pendingLabel,
}: {
  run: ToolRun
  pending?: boolean
  onOpen: (runId: string) => void
  pendingLabel?: string
}) {
  return (
    <button
      type="button"
      className={`chat-tool-marker ${pending ? 'pending' : ''}`}
      onClick={() => onOpen(run.id)}
    >
      <span className="chat-tool-marker-kicker">{pending ? 'Tool Running' : 'Tool Calls'}</span>
      <span className="chat-tool-marker-summary">
        {pendingLabel || summarizeToolRun(run)}
      </span>
      <span className="chat-tool-marker-meta">
        {run.traces.length} call{run.traces.length === 1 ? '' : 's'} · click for details
      </span>
    </button>
  )
}

export function FloatingChat({ bundle, onBundleUpdate }: FloatingChatProps) {
  const [open, setOpen] = useState(false)
  const [toolPanelOpen, setToolPanelOpen] = useState(false)
  const [selectedToolRunId, setSelectedToolRunId] = useState<string | null>(null)
  const [messages, setMessages] = useState<VLMChatMessage[]>([])
  const [toolRuns, setToolRuns] = useState<ToolRun[]>([])
  const [input, setInput] = useState('')
  const [config, setConfig] = useState<VLMConfig | null>(null)
  const [loadingConfig, setLoadingConfig] = useState(false)
  const [sending, setSending] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const [streamingText, setStreamingText] = useState('')
  const [activeToolCall, setActiveToolCall] = useState<StreamingToolCall | null>(null)
  const [streamingToolArgs, setStreamingToolArgs] = useState('')
  const [streamingRun, setStreamingRun] = useState<ToolRun | null>(null)

  const bodyRef = useRef<HTMLDivElement | null>(null)
  const abortControllerRef = useRef<AbortController | null>(null)

  useEffect(() => {
    setLoadingConfig(true)
    void fetchVlmConfig()
      .then((next) => {
        setConfig(next)
      })
      .catch((nextError) => {
        setError(nextError instanceof Error ? nextError.message : 'Failed to load VLM config.')
      })
      .finally(() => {
        setLoadingConfig(false)
      })
  }, [])

  useEffect(() => {
    if (!bodyRef.current) return
    bodyRef.current.scrollTop = bodyRef.current.scrollHeight
  }, [messages, streamingText, streamingRun, open])

  const systemContext = useMemo(() => {
    if (!bundle) return ''
    return [
      `Current workspace goal: ${bundle.intent.narrative_goal}`,
      `Current actor pose preset: ${bundle.keyframe.actor.humanoid_pose.preset}`,
      `Current actor rotation: ${bundle.keyframe.actor.rotation_3d.join(', ')}`,
    ].join('\n')
  }, [bundle])

  const toolRunsByMessageIndex = useMemo(() => {
    const mapping = new Map<number, ToolRun[]>()
    for (const run of toolRuns) {
      const bucket = mapping.get(run.assistantMessageIndex)
      if (bucket) {
        bucket.push(run)
      } else {
        mapping.set(run.assistantMessageIndex, [run])
      }
    }
    return mapping
  }, [toolRuns])

  const orderedToolRuns = useMemo(() => {
    const reversed = [...toolRuns].reverse()
    if (!selectedToolRunId) {
      return reversed
    }
    const selectedIndex = reversed.findIndex((run) => run.id === selectedToolRunId)
    if (selectedIndex <= 0) {
      return reversed
    }
    const [selected] = reversed.splice(selectedIndex, 1)
    return [selected, ...reversed]
  }, [toolRuns, selectedToolRunId])

  const openToolPanel = useCallback((runId?: string) => {
    if (runId) {
      setSelectedToolRunId(runId)
    }
    setToolPanelOpen(true)
  }, [])

  const handleSend = useCallback(async () => {
    const prompt = input.trim()
    if (!prompt || sending || !bundle) return

    const nextUserMessage: VLMChatMessage = { role: 'user', content: prompt }
    const nextMessages = [...messages, nextUserMessage]
    const currentRunId = `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`

    setMessages(nextMessages)
    setInput('')
    setSending(true)
    setError(null)
    setStreamingText('')
    setActiveToolCall(null)
    setStreamingToolArgs('')
    setStreamingRun(null)

    abortControllerRef.current = new AbortController()

    let accumulatedText = ''
    let latestBundle: ProjectBundle | null = null
    let currentToolCall: StreamingToolCall | null = null
    let currentRun: ToolRun | null = null
    const currentTraces: VLMToolTrace[] = []

    try {
      await streamVlmChat(
        bundle,
        [
          {
            role: 'system',
            content: [
              'You are the VLM copilot for a single-character pose editing workspace.',
              'Keep answers concise and operational.',
              systemContext,
            ]
              .filter(Boolean)
              .join('\n'),
          },
          ...nextMessages,
        ],
        (event) => {
          switch (event.event_type) {
            case 'text_delta': {
              const text = event.data.text as string
              accumulatedText += text
              setStreamingText(accumulatedText)
              break
            }

            case 'tool_call_start': {
              currentToolCall = {
                id: event.data.tool_call_id as string,
                name: event.data.tool_name as string,
                arguments: '',
                index: event.data.index as number,
              }
              if (!currentRun) {
                currentRun = {
                  id: currentRunId,
                  prompt,
                  assistantMessageIndex: nextMessages.length,
                  traces: [],
                }
              }
              setActiveToolCall(currentToolCall)
              setStreamingToolArgs('')
              setStreamingRun({ ...currentRun })
              break
            }

            case 'tool_call_args': {
              const argsDelta = event.data.args_delta as string
              setStreamingToolArgs((prev) => prev + argsDelta)
              if (currentToolCall) {
                currentToolCall = {
                  ...currentToolCall,
                  arguments: currentToolCall.arguments + argsDelta,
                }
                setActiveToolCall(currentToolCall)
              }
              break
            }

            case 'tool_call_end': {
              const finalizedArguments =
                (event.data.arguments as string | undefined) ?? currentToolCall?.arguments ?? '{}'
              const finalizedName =
                (event.data.tool_name as string | undefined) ?? currentToolCall?.name ?? 'unknown_tool'

              let trace: VLMToolTrace
              try {
                trace = {
                  tool_name: finalizedName,
                  arguments: JSON.parse(finalizedArguments || '{}'),
                  output: {},
                }
              } catch {
                trace = {
                  tool_name: finalizedName,
                  arguments: { _raw: finalizedArguments },
                  output: {},
                }
              }
              currentTraces.push(trace)
              if (!currentRun) {
                currentRun = {
                  id: currentRunId,
                  prompt,
                  assistantMessageIndex: nextMessages.length,
                  traces: [],
                }
              }
              currentRun = {
                ...currentRun,
                traces: [...currentTraces],
              }
              setStreamingRun(currentRun)
              currentToolCall = null
              setActiveToolCall(null)
              setStreamingToolArgs('')
              break
            }

            case 'tool_result': {
              const output = event.data.output as Record<string, unknown>
              const toolName = event.data.tool_name as string
              const traceIndex = currentTraces.findIndex(
                (trace) => trace.tool_name === toolName && Object.keys(trace.output).length === 0,
              )
              if (traceIndex >= 0) {
                currentTraces[traceIndex].output = output
                if (currentRun) {
                  currentRun = {
                    ...currentRun,
                    traces: [...currentTraces],
                  }
                  setStreamingRun(currentRun)
                }
              }
              break
            }

            case 'bundle_update': {
              latestBundle = event.data.bundle as ProjectBundle
              break
            }

            case 'done': {
              if (event.data.bundle) {
                latestBundle = event.data.bundle as ProjectBundle
              }
              if (event.data.content) {
                accumulatedText = event.data.content as string
                setStreamingText(accumulatedText)
              }
              break
            }

            case 'error': {
              setError(event.data.message as string)
              break
            }
          }
        },
        abortControllerRef.current.signal,
      )

      if (accumulatedText) {
        setMessages((current) => [...current, { role: 'assistant', content: accumulatedText }])
      }

      if (latestBundle) {
        await onBundleUpdate(latestBundle)
      }

      if (currentTraces.length > 0) {
        const finalRun: ToolRun = {
          id: currentRunId,
          prompt,
          assistantMessageIndex: accumulatedText ? nextMessages.length : nextMessages.length - 1,
          traces: [...currentTraces],
        }
        setToolRuns((current) => [...current, finalRun])
        setSelectedToolRunId(currentRunId)
      }

      setStreamingText('')
      setStreamingRun(null)
    } catch (nextError) {
      setError(nextError instanceof Error ? nextError.message : 'VLM chat request failed.')
    } finally {
      setSending(false)
      abortControllerRef.current = null
    }
  }, [bundle, input, messages, onBundleUpdate, sending, systemContext])

  return (
    <div className="floating-chat-shell">
      {open ? (
        <div className="floating-chat-windows">
          {toolPanelOpen ? (
            <section className="floating-tool-panel">
              <header className="floating-tool-header">
                <div>
                  <h2>Tool Calls</h2>
                  <p>{toolRuns.reduce((total, run) => total + run.traces.length, 0)} calls total</p>
                </div>
                <button
                  className="floating-tool-toggle"
                  onClick={() => setToolPanelOpen(false)}
                  aria-label="Hide tool calls"
                  title="Hide tool calls"
                >
                  ×
                </button>
              </header>
              {orderedToolRuns.length === 0 ? (
                <div className="floating-chat-tool-log-empty">No tool calls yet.</div>
              ) : (
                <div className="floating-chat-tool-log-body">
                  {orderedToolRuns.map((run, index) => (
                    <details
                      key={run.id}
                      className={`tool-run ${run.id === selectedToolRunId ? 'selected' : ''}`}
                      open={index === 0}
                    >
                      <summary className="tool-run-header">
                        <span>{run.prompt}</span>
                        <span>{run.traces.length} call{run.traces.length === 1 ? '' : 's'}</span>
                      </summary>
                      <div className="tool-run-traces">
                        {run.traces.map((trace, traceIndex) => (
                          <article key={`${run.id}-${trace.tool_name}-${traceIndex}`} className="tool-trace-card">
                            <div className="tool-trace-name">{trace.tool_name}</div>
                            <div className="tool-trace-section">
                              <span>Arguments</span>
                              <pre>{JSON.stringify(trace.arguments, null, 2)}</pre>
                            </div>
                            <div className="tool-trace-section">
                              <span>Output</span>
                              <pre>{JSON.stringify(trace.output, null, 2)}</pre>
                            </div>
                          </article>
                        ))}
                      </div>
                    </details>
                  ))}
                </div>
              )}
            </section>
          ) : null}

          <section className="floating-chat-panel">
            <header className="floating-chat-header">
              <div>
                <h2>VLM Chat</h2>
                <p>
                  {config?.model || 'unconfigured'} · {config?.source_section || 'config'}
                </p>
              </div>
              <div className="floating-chat-header-actions">
                <button
                  className="floating-tool-toggle"
                  onClick={() => setToolPanelOpen((current) => !current)}
                  aria-label={toolPanelOpen ? 'Hide tool calls' : 'Show tool calls'}
                  title={toolPanelOpen ? 'Hide tool calls' : 'Show tool calls'}
                >
                  Tools
                </button>
                <button className="floating-chat-close" onClick={() => setOpen(false)}>
                  ×
                </button>
              </div>
            </header>

            <div className="floating-chat-meta">
              {loadingConfig ? <span>Loading config…</span> : null}
              {config ? (
                <span>
                  {config.backend} · {config.base_url || 'default base URL'} · key{' '}
                  {config.api_key_configured ? 'configured' : 'missing'}
                </span>
              ) : null}
            </div>

            <div className="floating-chat-body" ref={bodyRef}>
              {messages.length === 0 && !streamingText && !activeToolCall ? (
                <div className="floating-chat-empty">
                  Ask for pose guidance, motion phrasing, prompt refinement, or editing advice.
                </div>
              ) : (
                <>
                  {messages.map((message, index) => (
                    <Fragment key={`${message.role}-${index}`}>
                      <article className={`chat-message ${message.role}`}>
                        <div className="chat-message-role">{message.role}</div>
                        <MarkdownBlock content={message.content} />
                      </article>
                      {(toolRunsByMessageIndex.get(index) ?? []).map((run) => (
                        <ToolRunMarker key={run.id} run={run} onOpen={openToolPanel} />
                      ))}
                    </Fragment>
                  ))}

                  {streamingText && sending ? (
                    <article className="chat-message assistant streaming">
                      <div className="chat-message-role">assistant</div>
                      <MarkdownBlock content={streamingText} />
                      <span className="streaming-cursor">▌</span>
                    </article>
                  ) : null}

                  {streamingRun ? (
                    <ToolRunMarker
                      run={streamingRun}
                      pending={Boolean(activeToolCall)}
                      pendingLabel={activeToolCall?.name}
                      onOpen={openToolPanel}
                    />
                  ) : null}
                </>
              )}
            </div>

            {error ? <div className="floating-chat-error">{error}</div> : null}

            <footer className="floating-chat-input">
              <textarea
                value={input}
                onChange={(event) => setInput(event.target.value)}
                placeholder="Talk to the VLM copilot…"
                rows={3}
                onKeyDown={(event) => {
                  if (event.key === 'Enter' && !event.shiftKey) {
                    event.preventDefault()
                    void handleSend()
                  }
                }}
              />
              <button onClick={() => void handleSend()} disabled={sending || !input.trim()}>
                {sending
                  ? activeToolCall
                    ? `Running ${activeToolCall.name}…`
                    : 'Streaming…'
                  : 'Send'}
              </button>
            </footer>
          </section>
        </div>
      ) : null}

      <button
        className={`floating-chat-trigger ${open ? 'open' : ''}`}
        onClick={() => setOpen((current) => !current)}
        aria-label="Toggle VLM chat"
      >
        <span>V</span>
      </button>
    </div>
  )
}
