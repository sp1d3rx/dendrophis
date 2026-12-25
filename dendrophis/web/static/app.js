// Dendrophis Web Observability Interface - Client Logic
(function () {
  let socket = null;
  let sseSource = null;
  let eventCount = 0;
  let trackedFiles = {};
  let fileDetails = {};
  let primerInfo = null;
  let memoryNodesMap = new Map();
  let toolExecutions = [];
  let activeStreamFilter = 'all';
  let streamSearchQuery = '';
  let fileSearchQuery = '';
  let autoScrollPaused = false;
  const streamEntriesById = new Map();

  // DOM Elements
  const statusEl = document.getElementById('connection-status');
  const thoughtStreamEl = document.getElementById('thought-stream');
  const fileInspectorEl = document.getElementById('file-inspector');
  const todoInspectorEl = document.getElementById('todo-inspector');
  const eventCountEl = document.getElementById('event-count-val');
  const fileCountEl = document.getElementById('file-count-badge');
  const todoCountEl = document.getElementById('todo-count-badge');
  const memoryCountEl = document.getElementById('memory-count-badge');
  const timelineCountEl = document.getElementById('timeline-count');
  const timelineListEl = document.getElementById('tool-timeline-list');
  const breakdownListEl = document.getElementById('tool-breakdown-list');
  const activeAgentPillEl = document.getElementById('active-agent-pill');
  const clearBtn = document.getElementById('clear-stream-btn');
  const pauseBtn = document.getElementById('pause-stream-btn');
  const liveBadgeEl = document.getElementById('stream-live-badge');
  const streamSearchInput = document.getElementById('stream-search-input');
  const fileSearchInput = document.getElementById('file-search-input');

  // Header telemetry elements
  const activeModelEl = document.getElementById('active-model-val');
  const contextUsageEl = document.getElementById('context-usage-val');
  const contextBarFillEl = document.getElementById('context-bar-fill');
  const compactionBadgeEl = document.getElementById('compaction-badge');
  const speedValEl = document.getElementById('speed-val');
  const ttftValEl = document.getElementById('ttft-val');
  const tokensValEl = document.getElementById('tokens-val');
  const cacheHitValEl = document.getElementById('cache-hit-val');
  const costValEl = document.getElementById('cost-val');
  const turnCountValEl = document.getElementById('turn-count-val');

  // Sidebar panels (TUI parity: status, model, context, cache, tokens, speed, primer, todo)
  const sidebarStatusDotEl = document.getElementById('sidebar-status-dot');
  const sidebarStatusTextEl = document.getElementById('sidebar-status-text');
  const sidebarStatusDetailEl = document.getElementById('sidebar-status-detail');
  const sidebarModelValEl = document.getElementById('sidebar-model-val');
  const sidebarModelDetailEl = document.getElementById('sidebar-model-detail');
  const sidebarContextPctEl = document.getElementById('sidebar-context-pct');
  const sidebarContextFillEl = document.getElementById('sidebar-context-fill');
  const sidebarContextValEl = document.getElementById('sidebar-context-val');
  const sidebarCompactionValEl = document.getElementById('sidebar-compaction-val');
  const sidebarCachePctEl = document.getElementById('sidebar-cache-pct');
  const sidebarCacheValEl = document.getElementById('sidebar-cache-val');
  const sidebarCacheDetailEl = document.getElementById('sidebar-cache-detail');
  const sidebarTokensValEl = document.getElementById('sidebar-tokens-val');
  const sidebarTokensDetailEl = document.getElementById('sidebar-tokens-detail');
  const sidebarSpeedValEl = document.getElementById('sidebar-speed-val');
  const sidebarSpeedDetailEl = document.getElementById('sidebar-speed-detail');
  const sidebarPrimerCountEl = document.getElementById('sidebar-primer-count');
  const sidebarPrimerValEl = document.getElementById('sidebar-primer-val');
  const sidebarPrimerFilesEl = document.getElementById('sidebar-primer-files');
  const sidebarTodoCountEl = document.getElementById('sidebar-todo-count');
  const sidebarTodoListEl = document.getElementById('sidebar-todo-list');

  // Subagent graph (design doc §4.2) — D3 force layout over SUBAGENT_STATE agents
  const subagentGraphViewEl = document.getElementById('orchestrator-graph-view');
  const subagentTooltipEl = document.getElementById('subagent-tooltip');

  // Inspector Drawer elements
  const drawerEl = document.getElementById('inspector-drawer');
  const drawerBadgeEl = document.getElementById('drawer-badge');
  const drawerTitleEl = document.getElementById('drawer-title');
  const drawerMetaEl = document.getElementById('drawer-meta');
  const drawerBodyEl = document.getElementById('drawer-body');
  const drawerCloseBtn = document.getElementById('drawer-close-btn');

  let hasConnectedBefore = false;
  let wsConnected = false;

  function resetStreamBeforeSnapshot() {
    if (!hasConnectedBefore) {
      hasConnectedBefore = true;
      return;
    }
    if (thoughtStreamEl) {
      thoughtStreamEl.innerHTML = '';
    }
    streamEntriesById.clear();
    // The reconnect snapshot replays event history, which rebuilds the chat
    // conversation from scratch — wipe the stale view first so nothing doubles.
    clearChatPanel();
  }

  // Initialize WebSocket Connection with automatic SSE (/events) fallback
  function connectSSEFallback() {
    if (sseSource) {
      sseSource.close();
      sseSource = null;
    }
    wsConnected = false;
    updateStatus('CONNECTING', false);
    sseSource = new EventSource('/events');

    sseSource.onopen = () => {
      resetStreamBeforeSnapshot();
      updateStatus('CONNECTED', true);
    };

    sseSource.onmessage = (messageEvent) => {
      try {
        const parsedMessage = JSON.parse(messageEvent.data);
        handleTelemetryEvent(parsedMessage);
      } catch (parseError) {
        console.error('Failed to parse SSE message:', parseError);
      }
    };

    sseSource.onerror = () => {
      updateStatus('DISCONNECTED', false);
    };
  }

  function connectWebSocket() {
    const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    const wsUrl = `${protocol}//${window.location.host}/ws`;
    let openedOnce = false;

    updateStatus('CONNECTING', false);
    try {
      socket = new WebSocket(wsUrl);
    } catch (_wsInitErr) {
      connectSSEFallback();
      return;
    }

    socket.onopen = () => {
      openedOnce = true;
      wsConnected = true;
      resetStreamBeforeSnapshot();
      updateStatus('CONNECTED', true);
    };

    socket.onmessage = (messageEvent) => {
      try {
        const parsedMessage = JSON.parse(messageEvent.data);
        handleTelemetryEvent(parsedMessage);
      } catch (parseError) {
        console.error('Failed to parse WebSocket message:', parseError);
      }
    };

    socket.onclose = () => {
      wsConnected = false;
      if (!openedOnce) {
        // Server does not have WebSocket upgrade support or blocked; fall back to HTTP SSE
        connectSSEFallback();
        return;
      }
      updateStatus('DISCONNECTED', false);
      setTimeout(connectWebSocket, 2000);
    };

    socket.onerror = () => {
      socket.close();
    };
  }

  function updateStatus(statusText, isConnected) {
    if (!statusEl) return;
    const textEl = statusEl.querySelector('.status-text');
    if (textEl) textEl.textContent = statusText;
    if (isConnected) {
      statusEl.classList.add('connected');
      if (sidebarActivityState === 'connecting') {
        setSidebarActivity('idle', 'Event stream connected');
      }
    } else {
      statusEl.classList.remove('connected');
      if (statusText === 'DISCONNECTED') {
        setSidebarActivity('disconnected', 'Reconnecting…');
      }
    }
  }

  // Handle Event Routing
  function handleTelemetryEvent(messageObj) {
    eventCount++;
    if (eventCountEl) eventCountEl.textContent = eventCount.toLocaleString();

    const { type, payload, timestamp } = messageObj;

    switch (type) {
      case 'THOUGHT_LOG':
        appendOrUpdateThoughtLog(payload, timestamp);
        handleChatThoughtLog(payload);
        trackSidebarActivityFromThoughtLog(payload);
        break;
      case 'SUBAGENT_STATE':
        updateSubagentGraph(payload);
        break;
      case 'TOOL_TIMELINE':
        updateToolTimeline(payload);
        break;
      case 'MEMORY_RETRIEVAL':
        updateMemoryNebula(payload);
        break;
      case 'FILESYSTEM_CHANGE':
        updateFilesystemInspector(payload);
        break;
      case 'SESSION_STATS':
        updateSessionStats(payload);
        break;
      case 'TOOL_CALL_DELTA':
        handleChatToolCallDelta(payload);
        setSidebarActivity('tool', `Tool call streaming (#${Number(payload.index || 0)})`);
        break;
      case 'TOOL_CALL_DONE':
        handleChatToolCallDone(payload);
        setSidebarActivity('streaming', 'Tool call finished');
        break;
      case 'SCREEN_CLEAR':
        clearChatPanel();
        break;
      case 'ERROR':
        appendChatSystemLine('error', payload.message || 'Unknown error');
        setSidebarActivity('error', payload.message || 'Unknown error');
        break;
      case 'HINT':
        appendChatSystemLine('hint', `${payload.icon || '💡'} ${payload.text || ''}`.trim());
        break;
    }
  }

  // Derive sidebar activity state from THOUGHT_LOG levels and turn markers.
  function trackSidebarActivityFromThoughtLog(payload) {
    if (!payload) return;
    const levelName = payload.level || 'info';
    const fullText = String(payload.text || '');
    if (levelName === 'assistant' || levelName === 'thought') {
      setSidebarActivity('streaming', 'Generating response');
      return;
    }
    if (levelName === 'tool') {
      setSidebarActivity('tool', payload.tool_name ? `Tool: ${payload.tool_name}` : 'Tool call');
      return;
    }
    if (levelName === 'info' && fullText.startsWith('🚀 Turn started')) {
      setSidebarActivity('streaming', 'Turn in progress');
      return;
    }
    if (levelName === 'success' && fullText.startsWith('✅ Turn completed')) {
      setSidebarActivity('idle', 'Turn completed');
      return;
    }
    if (levelName === 'error') {
      setSidebarActivity('error', fullText.slice(0, 60));
    }
  }

  // 0. Header & Session Stats Telemetry
  function updateSessionStats(statsPayload) {
    if (!statsPayload) return;

    if (activeModelEl && statsPayload.model) {
      const shortModel = String(statsPayload.model).split('/').pop();
      activeModelEl.textContent = shortModel;
      activeModelEl.title = statsPayload.model;
    }

    const contextTokens = Number(statsPayload.context_tokens || 0);
    const contextLimit = Number(statsPayload.context_limit || 131072);
    const contextPct = Number(
      statsPayload.context_pct || (contextLimit > 0 ? (contextTokens / contextLimit) * 100 : 0)
    );

    if (contextUsageEl) {
      contextUsageEl.textContent = `${contextTokens.toLocaleString()} / ${contextLimit.toLocaleString()} (${contextPct.toFixed(1)}%)`;
    }
    if (contextBarFillEl) {
      const clampedPct = Math.min(100, Math.max(0, contextPct));
      contextBarFillEl.style.width = `${clampedPct}%`;
      if (clampedPct >= 80) {
        contextBarFillEl.classList.add('warn');
      } else {
        contextBarFillEl.classList.remove('warn');
      }
    }

    const compactionsCount = Number(statsPayload.compactions_count || 0);
    const reclaimedTokens = Number(statsPayload.tokens_reclaimed || 0);
    if (compactionBadgeEl) {
      if (compactionsCount > 0) {
        compactionBadgeEl.classList.remove('hidden');
        compactionBadgeEl.textContent = `${compactionsCount} Compact (-${reclaimedTokens.toLocaleString()})`;
      } else {
        compactionBadgeEl.classList.add('hidden');
      }
    }

    if (speedValEl) {
      const tokPerSec = Number(statsPayload.tokens_per_sec || 0);
      speedValEl.textContent = `${tokPerSec.toFixed(1)} tok/s`;
    }
    if (ttftValEl) {
      const ttftSeconds = Number(statsPayload.time_to_first_token || 0);
      ttftValEl.textContent = ttftSeconds > 0 ? `TTFT: ${ttftSeconds.toFixed(2)}s` : 'TTFT: —';
    }
    if (tokensValEl) {
      const promptTokens = Number(statsPayload.prompt_tokens || 0);
      const completionTokens = Number(statsPayload.completion_tokens || 0);
      tokensValEl.textContent = `${promptTokens.toLocaleString()} in / ${completionTokens.toLocaleString()} out`;
    }
    if (cacheHitValEl) {
      const cachePct = Number(statsPayload.cache_hit_pct || 0);
      const cachedCount = Number(statsPayload.cached_tokens || 0);
      cacheHitValEl.textContent = `Cache: ${cachePct.toFixed(1)}% (${cachedCount.toLocaleString()})`;
    }
    if (costValEl) {
      const costUsd = Number(statsPayload.total_cost_usd || 0);
      costValEl.textContent = `$${costUsd.toFixed(4)}`;
    }
    if (turnCountValEl) {
      const turnCount = Number(statsPayload.turn_count || 0);
      turnCountValEl.textContent = `Turns: ${turnCount}`;
    }

    if (Array.isArray(statsPayload.todos)) {
      renderTodoInspector(statsPayload.todos);
      renderSidebarTodo(statsPayload.todos);
    }

    updateSidebarStats(statsPayload);
  }

  // Sidebar panels fed by SESSION_STATS: cache, context, model, tokens, speed.
  function updateSidebarStats(statsPayload) {
    const contextTokens = Number(statsPayload.context_tokens || 0);
    const contextLimit = Number(statsPayload.context_limit || 0);
    const contextPct = Number(
      statsPayload.context_pct || (contextLimit > 0 ? (contextTokens / contextLimit) * 100 : 0)
    );

    if (sidebarModelValEl && statsPayload.model) {
      const shortModel = String(statsPayload.model).split('/').pop();
      sidebarModelValEl.textContent = shortModel;
      sidebarModelValEl.title = statsPayload.model;
    }
    if (sidebarModelDetailEl) {
      sidebarModelDetailEl.textContent = contextLimit > 0
        ? `Context: ${contextLimit.toLocaleString()} tokens`
        : 'Context: —';
    }

    if (sidebarContextPctEl) sidebarContextPctEl.textContent = `${contextPct.toFixed(1)}%`;
    if (sidebarContextFillEl) {
      const clampedPct = Math.min(100, Math.max(0, contextPct));
      sidebarContextFillEl.style.width = `${clampedPct}%`;
      sidebarContextFillEl.classList.toggle('warn', clampedPct >= 80);
    }
    if (sidebarContextValEl) {
      sidebarContextValEl.textContent = `${contextTokens.toLocaleString()} / ${contextLimit.toLocaleString()} tokens`;
    }
    if (sidebarCompactionValEl) {
      const compactionsCount = Number(statsPayload.compactions_count || 0);
      const reclaimedTokens = Number(statsPayload.tokens_reclaimed || 0);
      sidebarCompactionValEl.textContent = compactionsCount > 0
        ? `Compactions: ${compactionsCount} (-${reclaimedTokens.toLocaleString()} tok)`
        : 'Compactions: 0';
    }

    const promptTokens = Number(statsPayload.prompt_tokens || 0);
    const completionTokens = Number(statsPayload.completion_tokens || 0);
    const cachedTokens = Number(statsPayload.cached_tokens || 0);
    const cachePct = Number(statsPayload.cache_hit_pct || 0);
    if (sidebarCachePctEl) sidebarCachePctEl.textContent = `${cachePct.toFixed(1)}%`;
    if (sidebarCacheValEl) sidebarCacheValEl.textContent = `${cachedTokens.toLocaleString()} cached tokens`;
    if (sidebarCacheDetailEl) {
      const savingsPct = promptTokens > 0 ? (cachedTokens / promptTokens) * 100 : 0;
      sidebarCacheDetailEl.textContent = `Hit rate: ${cachePct.toFixed(1)}% · Savings: ${savingsPct.toFixed(1)}%`;
    }

    const totalTokens = promptTokens + completionTokens;
    if (sidebarTokensValEl) sidebarTokensValEl.textContent = `${totalTokens.toLocaleString()} total`;
    if (sidebarTokensDetailEl) {
      sidebarTokensDetailEl.textContent = `P: ${promptTokens.toLocaleString()} · C: ${completionTokens.toLocaleString()}`;
    }

    const tokPerSec = Number(statsPayload.tokens_per_sec || 0);
    const ttftSeconds = Number(statsPayload.time_to_first_token || 0);
    if (sidebarSpeedValEl) sidebarSpeedValEl.textContent = `${tokPerSec.toFixed(1)} tok/s`;
    if (sidebarSpeedDetailEl) {
      sidebarSpeedDetailEl.textContent = ttftSeconds > 0
        ? `TTFT: ${ttftSeconds.toFixed(2)}s`
        : 'TTFT: —';
    }
  }

  // Sidebar todo panel — compact mirror of the workspace Todos tab.
  function renderSidebarTodo(todosList) {
    if (sidebarTodoCountEl) sidebarTodoCountEl.textContent = String(todosList.length);
    if (!sidebarTodoListEl) return;
    if (todosList.length === 0) {
      sidebarTodoListEl.innerHTML = '<div class="empty-state">No active todo items.</div>';
      return;
    }
    sidebarTodoListEl.innerHTML = '';
    todosList.forEach((todoItem) => {
      const isDone = Boolean(todoItem.completed || todoItem.done);
      const rowEl = document.createElement('div');
      rowEl.className = `sidebar-todo-item ${isDone ? 'completed' : ''}`;
      const checkEl = document.createElement('span');
      checkEl.className = 'sidebar-todo-check';
      checkEl.textContent = isDone ? '☑' : '☐';
      const textEl = document.createElement('span');
      textEl.className = 'sidebar-todo-text';
      textEl.textContent = todoItem.text || todoItem.title || '';
      textEl.title = todoItem.text || todoItem.title || '';
      rowEl.appendChild(checkEl);
      rowEl.appendChild(textEl);
      sidebarTodoListEl.appendChild(rowEl);
    });
  }

  // Sidebar status panel — activity state machine driven by wire events.
  let sidebarActivityState = 'connecting';
  let sidebarActivityDetail = 'Awaiting event stream';

  function setSidebarActivity(state, detail) {
    sidebarActivityState = state;
    if (detail) sidebarActivityDetail = detail;
    renderSidebarStatus();
  }

  function renderSidebarStatus() {
    if (sidebarStatusTextEl) sidebarStatusTextEl.textContent = sidebarActivityState.toUpperCase();
    if (sidebarStatusDetailEl) sidebarStatusDetailEl.textContent = sidebarActivityDetail;
    if (sidebarStatusDotEl) {
      sidebarStatusDotEl.className = `status-dot ${sidebarActivityState}`;
    }
  }

  // 1. Thought & Activity Stream Renderer (with stream_id coalescing & filtering)
  function appendOrUpdateThoughtLog(payload, timestamp) {
    if (!thoughtStreamEl || !payload) return;

    const systemInitMsg = thoughtStreamEl.querySelector('.system-msg');
    if (systemInitMsg) {
      systemInitMsg.remove();
    }

    const levelName = payload.level || 'info';
    const streamId = payload.stream_id || null;
    const hasFullText = typeof payload.text === 'string' && payload.text.length > 0;
    const deltaText = typeof payload.delta === 'string' ? payload.delta : '';
    const entryText = hasFullText ? payload.text : deltaText;
    const timeString = timestamp
      ? new Date(timestamp).toLocaleTimeString()
      : new Date().toLocaleTimeString();

    if (streamId && streamEntriesById.has(streamId)) {
      const existingEntry = streamEntriesById.get(streamId);
      const textSpan = existingEntry.querySelector('.msg-text');
      if (textSpan) {
        if (hasFullText) {
          textSpan.textContent = payload.text;
          existingEntry.dataset.searchText = payload.text.toLowerCase();
        } else if (deltaText) {
          textSpan.textContent += deltaText;
          existingEntry.dataset.searchText = (existingEntry.dataset.searchText || '') + deltaText.toLowerCase();
        }
      }
      applyStreamEntryVisibility(existingEntry);
      if (!autoScrollPaused) {
        thoughtStreamEl.scrollTop = thoughtStreamEl.scrollHeight;
      }
      return;
    }

    const entryEl = document.createElement('div');
    entryEl.className = `log-entry ${levelName}`;
    entryEl.dataset.level = levelName;
    entryEl.dataset.searchText = entryText.toLowerCase();

    const timeSpan = document.createElement('span');
    timeSpan.className = 'timestamp';
    timeSpan.textContent = `[${timeString}]`;

    const levelTag = document.createElement('span');
    levelTag.className = 'tag-pill';
    levelTag.textContent = levelName;

    const textSpan = document.createElement('span');
    textSpan.className = 'msg-text';
    textSpan.textContent = entryText;

    entryEl.appendChild(timeSpan);
    entryEl.appendChild(levelTag);
    entryEl.appendChild(textSpan);

    if (payload.tool_call_id) {
      entryEl.classList.add('clickable');
      entryEl.title = 'Click to inspect tool execution';
      entryEl.addEventListener('click', () => {
        const matchingExec = toolExecutions.find(
          (execItem) => execItem.id === payload.tool_call_id || execItem.name === payload.tool_name
        );
        if (matchingExec) {
          openToolInspector(matchingExec);
        }
      });
    }

    if (streamId) {
      streamEntriesById.set(streamId, entryEl);
    }

    applyStreamEntryVisibility(entryEl);
    thoughtStreamEl.appendChild(entryEl);

    if (!autoScrollPaused) {
      thoughtStreamEl.scrollTop = thoughtStreamEl.scrollHeight;
    }
  }

  function applyStreamEntryVisibility(entryEl) {
    const entryLevel = entryEl.dataset.level || 'info';
    const entryText = entryEl.dataset.searchText || '';

    let matchesFilter = true;
    if (activeStreamFilter !== 'all') {
      if (activeStreamFilter === 'error') {
        matchesFilter = entryLevel === 'error' || entryLevel === 'warning';
      } else {
        matchesFilter = entryLevel === activeStreamFilter;
      }
    }

    const matchesSearch = !streamSearchQuery || entryText.includes(streamSearchQuery);
    if (matchesFilter && matchesSearch) {
      entryEl.classList.remove('hidden');
    } else {
      entryEl.classList.add('hidden');
    }
  }

  function refreshAllStreamVisibility() {
    if (!thoughtStreamEl) return;
    const allEntries = thoughtStreamEl.querySelectorAll('.log-entry');
    allEntries.forEach((entryEl) => applyStreamEntryVisibility(entryEl));
  }

  // Stream Filter Pills, Search, Pause, Clear
  const filterContainer = document.getElementById('stream-filters');
  if (filterContainer) {
    filterContainer.addEventListener('click', (clickEvent) => {
      const buttonEl = clickEvent.target.closest('.filter-pill');
      if (!buttonEl) return;
      filterContainer.querySelectorAll('.filter-pill').forEach((btn) => btn.classList.remove('active'));
      buttonEl.classList.add('active');
      activeStreamFilter = buttonEl.dataset.filter || 'all';
      refreshAllStreamVisibility();
    });
  }

  if (streamSearchInput) {
    streamSearchInput.addEventListener('input', () => {
      streamSearchQuery = streamSearchInput.value.trim().toLowerCase();
      refreshAllStreamVisibility();
    });
  }

  if (pauseBtn) {
    pauseBtn.addEventListener('click', () => {
      autoScrollPaused = !autoScrollPaused;
      pauseBtn.textContent = autoScrollPaused ? '▶️' : '⏸️';
      if (liveBadgeEl) {
        liveBadgeEl.textContent = autoScrollPaused ? 'PAUSED' : 'LIVE';
        liveBadgeEl.classList.toggle('paused', autoScrollPaused);
      }
    });
  }

  if (clearBtn) {
    clearBtn.addEventListener('click', () => {
      if (thoughtStreamEl) thoughtStreamEl.innerHTML = '';
      streamEntriesById.clear();
    });
  }

  // 2. Execution Waterfall & Tool Breakdown
  const orchestratorTabs = document.getElementById('orchestrator-tabs');
  const timelineViewEl = document.getElementById('orchestrator-timeline-view');
  const breakdownViewEl = document.getElementById('orchestrator-breakdown-view');

  if (orchestratorTabs) {
    orchestratorTabs.addEventListener('click', (clickEvent) => {
      const tabBtn = clickEvent.target.closest('.tab-btn');
      if (!tabBtn) return;
      orchestratorTabs.querySelectorAll('.tab-btn').forEach((btn) => btn.classList.remove('active'));
      tabBtn.classList.add('active');
      const selectedTab = tabBtn.dataset.tab;
      timelineViewEl.classList.toggle('hidden', selectedTab !== 'timeline');
      breakdownViewEl.classList.toggle('hidden', selectedTab !== 'breakdown');
      if (subagentGraphViewEl) {
        subagentGraphViewEl.classList.toggle('hidden', selectedTab !== 'graph');
      }
      if (selectedTab === 'graph') renderSubagentGraph();
    });
  }

  function summarizeToolTarget(execItem) {
    if (execItem.description) {
      return String(execItem.description);
    }
    if (!execItem.arguments) {
      return '';
    }
    try {
      const parsedArgs = JSON.parse(execItem.arguments);
      if (parsedArgs && typeof parsedArgs === 'object') {
        const primaryValue =
          parsedArgs.file_path ||
          parsedArgs.path ||
          parsedArgs.command ||
          parsedArgs.pattern ||
          parsedArgs.query ||
          parsedArgs.task ||
          parsedArgs.prompt ||
          parsedArgs.question ||
          parsedArgs.memory_id;
        if (primaryValue) {
          return String(primaryValue);
        }
      }
    } catch (_parseErr) {
      // Fall through to raw string slice
    }
    return String(execItem.arguments).slice(0, 90);
  }

  // Subagent graph state (design doc §4.2): agents keyed by id, plus the
  // persistent D3 force simulation so nodes settle instead of re-jumping.
  const subagentAgentsById = new Map();
  let subagentSimulation = null;
  let subagentGraphInitialized = false;

  function updateSubagentGraph(payload) {
    if (!payload) return;
    const agentsList = Array.isArray(payload.agents) ? payload.agents : [];
    subagentAgentsById.clear();
    agentsList.forEach((agentItem) => {
      if (agentItem && agentItem.id) subagentAgentsById.set(agentItem.id, agentItem);
    });

    if (activeAgentPillEl) {
      const activeNode = agentsList.find(
        (agentItem) => agentItem.status === 'executing' || agentItem.status === 'thinking'
      );
      if (activeNode) {
        activeAgentPillEl.textContent = `${activeNode.name.toUpperCase()}: ${String(
          activeNode.task || 'RUNNING'
        ).slice(0, 28)}`;
      } else {
        activeAgentPillEl.textContent = 'IDLE';
      }
    }

    renderSubagentGraph();
  }

  function subagentNodeRadius(agentDatum) {
    if (agentDatum.kind === 'core') return 15;
    const callBoost = Math.min(5, Number(agentDatum.calls || 0));
    return (agentDatum.kind === 'subagent' ? 10 : 7) + callBoost;
  }

  function subagentNodeColor(agentDatum) {
    if (agentDatum.kind === 'core') return '#38bdf8';
    if (agentDatum.status === 'executing') return '#22c55e';
    if (agentDatum.status === 'thinking') return '#f59e0b';
    if (agentDatum.status === 'error') return '#f43f5e';
    return '#64748b';
  }

  function renderSubagentGraph() {
    const svgEl = document.getElementById('subagent-graph');
    if (!svgEl || typeof d3 === 'undefined') return;

    const svg = d3.select(svgEl);
    const width = svgEl.clientWidth || 480;
    const height = svgEl.clientHeight || 320;

    // Root node plus one node per reported agent; edges follow agent.parent.
    const rootNode = {
      id: 'dendrophis-core',
      name: 'Dendrophis Core',
      kind: 'core',
      status: 'active',
      task: 'Orchestrator',
      calls: 0,
    };
    const nodeArray = [rootNode, ...Array.from(subagentAgentsById.values())];
    const nodeIds = new Set(nodeArray.map((agentDatum) => agentDatum.id));
    const linkArray = nodeArray
      .filter((agentDatum) => agentDatum.id !== rootNode.id)
      .map((agentDatum) => ({
        source: nodeIds.has(agentDatum.parent) ? agentDatum.parent : rootNode.id,
        target: agentDatum.id,
      }));

    if (!subagentGraphInitialized) {
      subagentGraphInitialized = true;
      svg.selectAll('*').remove();
      const linkGroup = svg.append('g').attr('class', 'subagent-links');
      const nodeGroup = svg.append('g').attr('class', 'subagent-nodes');
      subagentSimulation = d3
        .forceSimulation()
        .force(
          'link',
          d3
            .forceLink()
            .id((agentDatum) => agentDatum.id)
            .distance(70)
            .strength(0.6)
        )
        .force('charge', d3.forceManyBody().strength(-220))
        .force('center', d3.forceCenter(width / 2, height / 2))
        .force('collide', d3.forceCollide().radius((agentDatum) => subagentNodeRadius(agentDatum) + 14))
        .on('tick', () => {
          linkGroup
            .selectAll('line')
            .attr('x1', (linkDatum) => linkDatum.source.x)
            .attr('y1', (linkDatum) => linkDatum.source.y)
            .attr('x2', (linkDatum) => linkDatum.target.x)
            .attr('y2', (linkDatum) => linkDatum.target.y);
          nodeGroup
            .selectAll('g.subagent-node')
            .attr('transform', (agentDatum) => `translate(${agentDatum.x},${agentDatum.y})`);
        });
      svg.datum({ linkGroup, nodeGroup });
    }

    const { linkGroup, nodeGroup } = svg.datum();
    subagentSimulation.nodes(nodeArray);
    subagentSimulation.force('link').links(linkArray);
    subagentSimulation.force('center', d3.forceCenter(width / 2, height / 2));
    subagentSimulation.alpha(0.6).restart();

    linkGroup
      .selectAll('line')
      .data(linkArray)
      .join('line')
      .attr('class', 'subagent-link')
      .attr('stroke', 'rgba(148, 163, 184, 0.25)')
      .attr('stroke-width', 1.4);

    const nodeSelection = nodeGroup
      .selectAll('g.subagent-node')
      .data(nodeArray, (agentDatum) => agentDatum.id)
      .join((enterSelection) => {
        const groupEl = enterSelection
          .append('g')
          .attr('class', 'subagent-node')
          .style('cursor', 'pointer');
        groupEl.append('circle').attr('class', 'subagent-node-circle');
        groupEl.append('text').attr('class', 'subagent-node-label').attr('text-anchor', 'middle');
        return groupEl;
      });

    nodeSelection
      .on('mouseenter', (mouseEvent, agentDatum) => {
        if (!subagentTooltipEl) return;
        const callLabel = agentDatum.calls ? ` · ${agentDatum.calls} call(s)` : '';
        subagentTooltipEl.textContent = `${agentDatum.name} [${agentDatum.status}]${callLabel}: ${
          agentDatum.task || '—'
        }`;
        subagentTooltipEl.classList.remove('hidden');
        const boundsEl = subagentGraphViewEl.getBoundingClientRect();
        subagentTooltipEl.style.left = `${Math.min(boundsEl.width - 240, mouseEvent.clientX - boundsEl.left + 12)}px`;
        subagentTooltipEl.style.top = `${Math.max(8, mouseEvent.clientY - boundsEl.top - 10)}px`;
      })
      .on('mouseleave', () => {
        if (subagentTooltipEl) subagentTooltipEl.classList.add('hidden');
      })
      .on('click', (_clickEvent, agentDatum) => {
        openNodeInspector(agentDatum);
      });

    nodeSelection
      .select('circle')
      .attr('r', (agentDatum) => subagentNodeRadius(agentDatum))
      .attr('fill', (agentDatum) => subagentNodeColor(agentDatum))
      .attr('stroke', '#e2e8f0')
      .attr('stroke-width', 1)
      .attr('opacity', 0.9)
      .classed('pulse', (agentDatum) =>
        agentDatum.status === 'executing' || agentDatum.status === 'thinking'
      );

    nodeSelection
      .select('text')
      .text((agentDatum) => String(agentDatum.name).slice(0, 18))
      .attr('y', (agentDatum) => subagentNodeRadius(agentDatum) + 11)
      .attr('fill', '#94a3b8')
      .attr('font-size', '9px')
      .attr('font-family', 'monospace');
  }

  function updateToolTimeline(payload) {
    if (!payload) return;
    if (Array.isArray(payload.executions)) {
      toolExecutions = payload.executions;
    } else if (payload.execution && typeof payload.execution === 'object') {
      const incoming = payload.execution;
      const existingIndex = toolExecutions.findIndex((item) => item.id && item.id === incoming.id);
      if (existingIndex !== -1) {
        toolExecutions[existingIndex] = incoming;
      } else {
        toolExecutions.push(incoming);
        if (toolExecutions.length > 100) {
          toolExecutions.shift();
        }
      }
    } else {
      return;
    }
    if (timelineCountEl) {
      timelineCountEl.textContent = String(toolExecutions.length);
    }

    renderWaterfallList();
    renderBreakdownList();
  }

  function renderWaterfallList() {
    if (!timelineListEl) return;

    if (toolExecutions.length === 0) {
      timelineListEl.innerHTML =
        '<div class="empty-state">No tool or subagent executions recorded yet.</div>';
      return;
    }

    let maxDuration = 0.25;
    toolExecutions.forEach((execItem) => {
      const durVal = Number(execItem.duration_seconds || 0);
      if (durVal > maxDuration) {
        maxDuration = durVal;
      }
    });

    timelineListEl.innerHTML = '';
    const reversedExecutions = [...toolExecutions].reverse();
    reversedExecutions.forEach((execItem) => {
      const statusName = execItem.status || 'running';
      const rowEl = document.createElement('div');
      rowEl.className = `timeline-item ${statusName}`;

      const statusIcon =
        statusName === 'success' ? '✓' : statusName === 'error' ? '✗' : '⚡';
      const hasDuration =
        execItem.duration_seconds !== null && execItem.duration_seconds !== undefined;
      const durationValue = hasDuration ? Number(execItem.duration_seconds) : 0;
      const durationBadge = hasDuration
        ? durationValue < 1
          ? `${Math.round(durationValue * 1000)}ms`
          : `${durationValue.toFixed(2)}s`
        : statusName === 'running'
        ? 'running…'
        : '';

      const topRow = document.createElement('div');
      topRow.className = 'timeline-row-top';

      const mainDiv = document.createElement('div');
      mainDiv.className = 'timeline-main';

      const titleSpan = document.createElement('span');
      titleSpan.className = 'timeline-title';
      titleSpan.textContent = `${statusIcon} ${execItem.name}`;

      const subSpan = document.createElement('span');
      subSpan.className = 'timeline-sub';
      subSpan.textContent = summarizeToolTarget(execItem);

      mainDiv.appendChild(titleSpan);
      mainDiv.appendChild(subSpan);

      const metaDiv = document.createElement('div');
      metaDiv.className = 'timeline-meta';
      if (execItem.diff) {
        const diffBadge = document.createElement('span');
        diffBadge.className = 'file-diff-pill';
        diffBadge.textContent = 'DIFF';
        metaDiv.appendChild(diffBadge);
      }
      const durSpan = document.createElement('span');
      durSpan.textContent = durationBadge;
      metaDiv.appendChild(durSpan);

      topRow.appendChild(mainDiv);
      topRow.appendChild(metaDiv);

      const barTrack = document.createElement('div');
      barTrack.className = 'waterfall-track';

      const barFill = document.createElement('div');
      const widthPct = hasDuration
        ? Math.max(4, Math.min(100, (durationValue / maxDuration) * 100))
        : 25;
      barFill.className = `waterfall-fill ${statusName} ${durationValue >= 2.0 ? 'slow' : ''}`;
      barFill.style.width = `${widthPct}%`;
      barTrack.appendChild(barFill);

      rowEl.appendChild(topRow);
      rowEl.appendChild(barTrack);
      rowEl.addEventListener('click', () => openToolInspector(execItem));
      timelineListEl.appendChild(rowEl);
    });
  }

  function renderBreakdownList() {
    if (!breakdownListEl) return;
    if (toolExecutions.length === 0) {
      breakdownListEl.innerHTML = '<div class="empty-state">No tool metrics aggregated yet.</div>';
      return;
    }

    const statsByName = new Map();
    let maxCalls = 1;
    toolExecutions.forEach((execItem) => {
      const toolName = execItem.name || 'unknown';
      const existing = statsByName.get(toolName) || {
        name: toolName,
        calls: 0,
        errors: 0,
        totalDuration: 0,
        timedCalls: 0,
      };
      existing.calls += 1;
      if (execItem.status === 'error') {
        existing.errors += 1;
      }
      if (execItem.duration_seconds !== null && execItem.duration_seconds !== undefined) {
        existing.totalDuration += Number(execItem.duration_seconds);
        existing.timedCalls += 1;
      }
      if (existing.calls > maxCalls) {
        maxCalls = existing.calls;
      }
      statsByName.set(toolName, existing);
    });

    const sortedStats = Array.from(statsByName.values()).sort(
      (firstStat, secondStat) => secondStat.calls - firstStat.calls
    );

    breakdownListEl.innerHTML = '';
    sortedStats.forEach((statEntry) => {
      const cardEl = document.createElement('div');
      cardEl.className = 'breakdown-card';

      const headerEl = document.createElement('div');
      headerEl.className = 'breakdown-header';

      const nameSpan = document.createElement('span');
      nameSpan.className = 'breakdown-name';
      nameSpan.textContent = statEntry.name;

      const statsSpan = document.createElement('span');
      statsSpan.className = 'breakdown-stats';
      const avgMs =
        statEntry.timedCalls > 0
          ? `${Math.round((statEntry.totalDuration / statEntry.timedCalls) * 1000)}ms avg`
          : '—';
      const errText = statEntry.errors > 0 ? ` · ${statEntry.errors} err` : '';
      statsSpan.textContent = `${statEntry.calls}× calls · ${statEntry.totalDuration.toFixed(
        2
      )}s total (${avgMs})${errText}`;

      headerEl.appendChild(nameSpan);
      headerEl.appendChild(statsSpan);

      const barTrack = document.createElement('div');
      barTrack.className = 'waterfall-track';
      const barFill = document.createElement('div');
      barFill.className = `waterfall-fill ${statEntry.errors > 0 ? 'error' : ''}`;
      barFill.style.width = `${Math.max(6, (statEntry.calls / maxCalls) * 100)}%`;
      barTrack.appendChild(barFill);

      cardEl.appendChild(headerEl);
      cardEl.appendChild(barTrack);
      breakdownListEl.appendChild(cardEl);
    });
  }

  // 3. Memory Nebula Visualization (Deterministic Layout + Tooltip + Inspector)
  function computeDeterministicCoords(nodeIdentifier, indexNumber) {
    let hashNumber = 0;
    const idString = String(nodeIdentifier);
    for (let charIdx = 0; charIdx < idString.length; charIdx++) {
      hashNumber = (hashNumber * 31 + idString.charCodeAt(charIdx)) | 0;
    }
    const goldenAngle = indexNumber * 2.399963229728653 + (hashNumber % 360) * 0.01745;
    const radius = Math.min(115, 22 + Math.sqrt(indexNumber + 1) * 22);
    return {
      coordX: Math.cos(goldenAngle) * radius,
      coordY: Math.sin(goldenAngle) * radius,
    };
  }

  function updateMemoryNebula(payload) {
    if (!payload) return;
    const validActions = ['saved', 'retrieved', 'association', 'primer'];
    if (!validActions.includes(payload.action)) return;

    const memoryId = payload.id || `mem-${memoryNodesMap.size + 1}`;
    const existingNode = memoryNodesMap.get(memoryId);
    const coords = existingNode
      ? { coordX: existingNode.coordX, coordY: existingNode.coordY }
      : computeDeterministicCoords(memoryId, memoryNodesMap.size);

    memoryNodesMap.set(memoryId, {
      id: memoryId,
      content: payload.content || '',
      relevance: Number(payload.relevance || 0.8),
      action: payload.action,
      tags: Array.isArray(payload.tags) ? payload.tags : [],
      coordX: coords.coordX,
      coordY: coords.coordY,
    });

    // Primer panel source: the bridge emits a MEMORY_RETRIEVAL with action
    // "primer" carrying the project name and tracked-file count.
    if (payload.action === 'primer') {
      primerInfo = { content: payload.content || 'Project primer', loadedAt: Date.now() };
      renderSidebarPrimer();
    }

    if (memoryCountEl) {
      memoryCountEl.textContent = `${memoryNodesMap.size} Nodes`;
    }
    renderD3MemoryNebula();
  }

  function renderD3MemoryNebula() {
    if (typeof d3 === 'undefined') return;
    const svg = d3.select('#memory-nebula');
    const tooltipEl = document.getElementById('memory-tooltip');
    if (svg.empty()) return;

    const width = svg.node().clientWidth || 400;
    const height = svg.node().clientHeight || 280;

    svg.selectAll('*').remove();

    const memoryArray = Array.from(memoryNodesMap.values());
    if (memoryArray.length === 0) {
      svg
        .append('text')
        .attr('x', width / 2)
        .attr('y', height / 2)
        .attr('text-anchor', 'middle')
        .attr('fill', '#64748b')
        .attr('font-size', '12px')
        .attr('font-family', 'monospace')
        .text('Awaiting memory retrieval / associations...');
      return;
    }

    const centerGroup = svg
      .append('g')
      .attr('transform', `translate(${width / 2},${height / 2})`);

    // Subtle links from center to memory nodes
    centerGroup
      .selectAll('line')
      .data(memoryArray)
      .enter()
      .append('line')
      .attr('x1', 0)
      .attr('y1', 0)
      .attr('x2', (memDatum) => memDatum.coordX)
      .attr('y2', (memDatum) => memDatum.coordY)
      .attr('stroke', 'rgba(148, 163, 184, 0.14)')
      .attr('stroke-width', 1);

    const nodeGroups = centerGroup
      .selectAll('g')
      .data(memoryArray)
      .enter()
      .append('g')
      .attr('transform', (memDatum) => `translate(${memDatum.coordX},${memDatum.coordY})`)
      .style('cursor', 'pointer')
      .on('mouseenter', (mouseEvent, memDatum) => {
        if (!tooltipEl) return;
        const tagsLabel =
          memDatum.tags && memDatum.tags.length ? ` [${memDatum.tags.join(', ')}]` : '';
        tooltipEl.textContent = `${memDatum.action.toUpperCase()}${tagsLabel}: ${memDatum.content}`;
        tooltipEl.classList.remove('hidden');
        tooltipEl.style.left = `${Math.min(width - 260, mouseEvent.offsetX + 12)}px`;
        tooltipEl.style.top = `${Math.max(10, mouseEvent.offsetY - 10)}px`;
      })
      .on('mouseleave', () => {
        if (tooltipEl) tooltipEl.classList.add('hidden');
      })
      .on('click', (_clickEvent, memDatum) => {
        openMemoryInspector(memDatum);
      });

    nodeGroups
      .append('circle')
      .attr('r', (memDatum) => Math.max(6, memDatum.relevance * 11))
      .attr('fill', (memDatum) => {
        if (memDatum.action === 'saved') return '#38bdf8';
        if (memDatum.action === 'association') return '#f59e0b';
        if (memDatum.action === 'primer') return '#22c55e';
        return '#a855f7';
      })
      .attr('stroke', '#e2e8f0')
      .attr('stroke-width', 1)
      .attr('opacity', 0.88)
      .style('filter', 'drop-shadow(0 0 8px rgba(56, 189, 248, 0.65))');

    nodeGroups
      .append('text')
      .text((memDatum) => String(memDatum.id).slice(0, 12))
      .attr('x', 12)
      .attr('y', 3)
      .attr('fill', '#94a3b8')
      .attr('font-size', '9px')
      .attr('font-family', 'monospace');
  }

  // 4. Filesystem, Diff & Todo Inspector
  const workspaceTabs = document.getElementById('workspace-tabs');
  if (workspaceTabs) {
    workspaceTabs.addEventListener('click', (clickEvent) => {
      const tabBtn = clickEvent.target.closest('.tab-btn');
      if (!tabBtn) return;
      workspaceTabs.querySelectorAll('.tab-btn').forEach((btn) => btn.classList.remove('active'));
      tabBtn.classList.add('active');
      if (tabBtn.dataset.tab === 'todos') {
        fileInspectorEl.classList.add('hidden');
        todoInspectorEl.classList.remove('hidden');
      } else {
        todoInspectorEl.classList.add('hidden');
        fileInspectorEl.classList.remove('hidden');
      }
    });
  }

  if (fileSearchInput) {
    fileSearchInput.addEventListener('input', () => {
      fileSearchQuery = fileSearchInput.value.trim().toLowerCase();
      renderFilesList();
    });
  }

  function updateFilesystemInspector(payload) {
    if (!payload) return;

    if (payload.files) {
      trackedFiles = payload.files;
    } else if (payload.path) {
      trackedFiles[payload.path] = payload.action || 'modified';
    }
    if (payload.details) {
      fileDetails = payload.details;
    } else if (payload.detail && payload.path) {
      fileDetails[payload.path] = payload.detail;
    }

    renderFilesList();
    renderSidebarPrimer();
  }

  // Sidebar primer panel: project primer line + the tracked file manifest.
  function renderSidebarPrimer() {
    const trackedPaths = Object.keys(trackedFiles);
    if (sidebarPrimerCountEl) sidebarPrimerCountEl.textContent = String(trackedPaths.length);
    if (sidebarPrimerValEl) {
      sidebarPrimerValEl.textContent = primerInfo
        ? primerInfo.content
        : trackedPaths.length > 0
          ? `${trackedPaths.length} file(s) tracked`
          : 'No primer loaded';
    }
    if (!sidebarPrimerFilesEl) return;
    sidebarPrimerFilesEl.innerHTML = '';
    trackedPaths.slice(0, 40).forEach((filePath) => {
      const fileEl = document.createElement('div');
      fileEl.className = 'sidebar-primer-file';
      fileEl.textContent = filePath;
      fileEl.title = filePath;
      sidebarPrimerFilesEl.appendChild(fileEl);
    });
    if (trackedPaths.length > 40) {
      const moreEl = document.createElement('div');
      moreEl.className = 'sidebar-primer-file dim';
      moreEl.textContent = `… ${trackedPaths.length - 40} more`;
      sidebarPrimerFilesEl.appendChild(moreEl);
    }
  }

  function renderFilesList() {
    if (!fileInspectorEl) return;
    const allPaths = Object.keys(trackedFiles);
    if (fileCountEl) fileCountEl.textContent = `${allPaths.length} Tracked`;

    const filteredPaths = allPaths.filter(
      (filePath) => !fileSearchQuery || filePath.toLowerCase().includes(fileSearchQuery)
    );

    if (filteredPaths.length === 0) {
      fileInspectorEl.innerHTML = '<div class="empty-state">No matching files tracked.</div>';
      return;
    }

    fileInspectorEl.innerHTML = '';
    filteredPaths.forEach((filePath) => {
      const actionType = trackedFiles[filePath];
      const detailRecord = fileDetails[filePath] || {};
      const itemEl = document.createElement('div');
      itemEl.className = 'file-item';

      const pathSpan = document.createElement('span');
      pathSpan.className = 'file-path';
      pathSpan.textContent = filePath;
      pathSpan.title = filePath;

      const badgesContainer = document.createElement('div');
      badgesContainer.className = 'file-badges';

      if (detailRecord.touch_count && detailRecord.touch_count > 1) {
        const countSpan = document.createElement('span');
        countSpan.className = 'file-touch-count';
        countSpan.textContent = `${detailRecord.touch_count}×`;
        badgesContainer.appendChild(countSpan);
      }

      if (detailRecord.diff) {
        const diffPill = document.createElement('span');
        diffPill.className = 'file-diff-pill';
        diffPill.textContent = 'DIFF';
        badgesContainer.appendChild(diffPill);
      }

      const actSpan = document.createElement('span');
      actSpan.className = `file-action ${actionType}`;
      actSpan.textContent = actionType;
      badgesContainer.appendChild(actSpan);

      itemEl.appendChild(pathSpan);
      itemEl.appendChild(badgesContainer);
      itemEl.addEventListener('click', () => openFileInspector(filePath, actionType, detailRecord));
      fileInspectorEl.appendChild(itemEl);
    });
  }

  function renderTodoInspector(todosList) {
    if (todoCountEl) {
      todoCountEl.textContent = String(todosList.length);
    }
    if (!todoInspectorEl) return;
    if (todosList.length === 0) {
      todoInspectorEl.innerHTML = '<div class="empty-state">No active todo items.</div>';
      return;
    }
    todoInspectorEl.innerHTML = '';
    todosList.forEach((todoItem) => {
      const isDone = Boolean(todoItem.completed || todoItem.done);
      const rowEl = document.createElement('div');
      rowEl.className = `todo-item ${isDone ? 'completed' : ''}`;
      rowEl.textContent = `${isDone ? '☑' : '☐'} ${todoItem.text || todoItem.title || ''}`;
      todoInspectorEl.appendChild(rowEl);
    });
  }

  // 5. Slide-Over Inspector Drawer Helpers
  if (drawerCloseBtn) {
    drawerCloseBtn.addEventListener('click', () => {
      if (drawerEl) drawerEl.classList.add('hidden');
    });
  }

  function formatJsonIfPossible(rawString) {
    if (!rawString) return '';
    try {
      const parsed = JSON.parse(rawString);
      return JSON.stringify(parsed, null, 2);
    } catch (_err) {
      return String(rawString);
    }
  }

  function createColoredDiffBlock(diffString) {
    const preEl = document.createElement('pre');
    preEl.className = 'code-block';
    const diffLines = String(diffString).split('\n');
    diffLines.forEach((lineText) => {
      const lineSpan = document.createElement('span');
      if (lineText.startsWith('+') && !lineText.startsWith('+++')) {
        lineSpan.className = 'diff-line-add';
      } else if (lineText.startsWith('-') && !lineText.startsWith('---')) {
        lineSpan.className = 'diff-line-del';
      } else if (lineText.startsWith('@@')) {
        lineSpan.className = 'diff-line-hunk';
      }
      lineSpan.textContent = lineText + '\n';
      preEl.appendChild(lineSpan);
    });
    return preEl;
  }

  function openToolInspector(execItem) {
    if (!drawerEl) return;
    drawerBadgeEl.textContent = (execItem.kind || 'TOOL').toUpperCase();
    drawerTitleEl.textContent = execItem.name;
    drawerMetaEl.textContent = `Status: ${execItem.status || 'unknown'} | ID: ${execItem.id}${
      execItem.duration_seconds !== null && execItem.duration_seconds !== undefined
        ? ` | Duration: ${execItem.duration_seconds}s`
        : ''
    }`;

    drawerBodyEl.innerHTML = '';

    if (execItem.arguments) {
      const argLabel = document.createElement('div');
      argLabel.className = 'drawer-section-label';
      argLabel.textContent = 'Arguments';
      const argPre = document.createElement('pre');
      argPre.className = 'code-block';
      argPre.textContent = formatJsonIfPossible(execItem.arguments);
      drawerBodyEl.appendChild(argLabel);
      drawerBodyEl.appendChild(argPre);
    }

    if (execItem.diff) {
      const diffLabel = document.createElement('div');
      diffLabel.className = 'drawer-section-label';
      diffLabel.textContent = 'Unified Diff';
      drawerBodyEl.appendChild(diffLabel);
      drawerBodyEl.appendChild(createColoredDiffBlock(execItem.diff));
    }

    if (execItem.output) {
      const outLabel = document.createElement('div');
      outLabel.className = 'drawer-section-label';
      outLabel.textContent = 'Output';
      const outPre = document.createElement('pre');
      outPre.className = 'code-block';
      outPre.textContent = formatJsonIfPossible(execItem.output);
      drawerBodyEl.appendChild(outLabel);
      drawerBodyEl.appendChild(outPre);
    }

    drawerEl.classList.remove('hidden');
  }

  function openFileInspector(filePath, actionType, detailRecord) {
    if (!drawerEl) return;
    drawerBadgeEl.textContent = actionType.toUpperCase();
    drawerTitleEl.textContent = filePath;
    drawerMetaEl.textContent = `Touches: ${detailRecord.touch_count || 1} | Last Tool: ${
      detailRecord.tool_name || 'filesystem'
    }`;

    drawerBodyEl.innerHTML = '';
    if (detailRecord.diff) {
      const diffLabel = document.createElement('div');
      diffLabel.className = 'drawer-section-label';
      diffLabel.textContent = 'Latest Diff';
      drawerBodyEl.appendChild(diffLabel);
      drawerBodyEl.appendChild(createColoredDiffBlock(detailRecord.diff));
    } else {
      const infoBlock = document.createElement('div');
      infoBlock.className = 'code-block';
      infoBlock.textContent = `File ${filePath} was ${actionType} during this session.`;
      drawerBodyEl.appendChild(infoBlock);
    }
    drawerEl.classList.remove('hidden');
  }

  function openMemoryInspector(memDatum) {
    if (!drawerEl) return;
    drawerBadgeEl.textContent = `MEMORY (${memDatum.action.toUpperCase()})`;
    drawerTitleEl.textContent = memDatum.id;
    drawerMetaEl.textContent = `Relevance: ${(memDatum.relevance * 100).toFixed(0)}% | Tags: ${
      memDatum.tags && memDatum.tags.length ? memDatum.tags.join(', ') : 'none'
    }`;

    drawerBodyEl.innerHTML = '';
    const contentBlock = document.createElement('pre');
    contentBlock.className = 'code-block';
    contentBlock.textContent = memDatum.content;
    drawerBodyEl.appendChild(contentBlock);
    drawerEl.classList.remove('hidden');
  }

  function openNodeInspector(nodeDatum) {
    if (!drawerEl) return;
    drawerBadgeEl.textContent = (nodeDatum.kind || 'NODE').toUpperCase();
    drawerTitleEl.textContent = nodeDatum.name;
    drawerMetaEl.textContent = `Status: ${nodeDatum.status} | Calls: ${nodeDatum.calls || 0}`;

    drawerBodyEl.innerHTML = '';
    const taskBlock = document.createElement('pre');
    taskBlock.className = 'code-block';
    taskBlock.textContent = nodeDatum.task || 'Idle';
    drawerBodyEl.appendChild(taskBlock);
    drawerEl.classList.remove('hidden');
  }

  // 6. Chat Console — message list, streaming bubbles, slash commands, input bar
  const chatMessagesEl = document.getElementById('chat-messages');
  const chatInputEl = document.getElementById('chat-input');
  const chatSendBtn = document.getElementById('chat-send-btn');
  const chatInterruptBtn = document.getElementById('chat-interrupt-btn');
  const chatClearBtn = document.getElementById('chat-clear-btn');
  const chatSlashMenuEl = document.getElementById('chat-slash-menu');
  const chatTurnBadgeEl = document.getElementById('chat-turn-badge');

  const SLASH_COMMANDS = [
    { name: '/clear', description: 'Reset session and clear the view' },
    { name: '/reset', description: 'Reset the session' },
    { name: '/compact', description: 'Compact the context window' },
    { name: '/interrupt', description: 'Cancel the in-flight turn' },
    { name: '/model', description: 'Switch model — /model <model-id>' },
  ];

  // stream_id -> { textEl } for live assistant/reasoning bubbles
  const chatStreamsById = new Map();
  // tool_call_id -> tool line element, for in-place result updates
  const chatToolLinesById = new Map();
  // streaming tool-call index -> { lineEl, nameEl, argsEl, statusEl, argumentText }
  const chatToolArgLinesByIndex = new Map();
  let chatFollowing = true;
  let chatStreaming = false;
  let lastLocalUserText = '';
  let slashMenuItems = [];
  let slashMenuIndex = 0;

  function removeChatEmptyState() {
    if (!chatMessagesEl) return;
    const emptyStateEl = chatMessagesEl.querySelector('.chat-empty-state');
    if (emptyStateEl) emptyStateEl.remove();
  }

  function chatScrollToBottom() {
    if (!chatMessagesEl || !chatFollowing) return;
    chatMessagesEl.scrollTop = chatMessagesEl.scrollHeight;
  }

  function createChatMessage(kind) {
    removeChatEmptyState();
    const msgEl = document.createElement('div');
    msgEl.className = `chat-msg ${kind}`;
    const authorEl = document.createElement('div');
    authorEl.className = 'chat-msg-author';
    authorEl.textContent =
      kind === 'user' ? 'YOU' : kind === 'assistant' ? 'DENDROPHIS' : 'SYSTEM';
    const textEl = document.createElement('div');
    textEl.className = 'chat-msg-text';
    msgEl.appendChild(authorEl);
    msgEl.appendChild(textEl);
    chatMessagesEl.appendChild(msgEl);
    chatScrollToBottom();
    return { msgEl, textEl };
  }

  function createChatReasoning() {
    removeChatEmptyState();
    const detailsEl = document.createElement('details');
    detailsEl.className = 'chat-reasoning';
    detailsEl.open = true;
    const summaryEl = document.createElement('summary');
    summaryEl.textContent = '💭 reasoning';
    const textEl = document.createElement('div');
    textEl.className = 'chat-msg-text';
    detailsEl.appendChild(summaryEl);
    detailsEl.appendChild(textEl);
    chatMessagesEl.appendChild(detailsEl);
    chatScrollToBottom();
    return { detailsEl, textEl };
  }

  function createChatToolLine(iconText, toolName) {
    removeChatEmptyState();
    const lineEl = document.createElement('div');
    lineEl.className = 'chat-tool-line';
    const iconEl = document.createElement('span');
    iconEl.className = 'chat-tool-icon';
    iconEl.textContent = iconText;
    const nameEl = document.createElement('span');
    nameEl.className = 'chat-tool-name';
    nameEl.textContent = toolName;
    const argsEl = document.createElement('span');
    argsEl.className = 'chat-tool-args';
    const statusEl = document.createElement('span');
    statusEl.className = 'chat-tool-status';
    statusEl.textContent = 'running';
    lineEl.appendChild(iconEl);
    lineEl.appendChild(nameEl);
    lineEl.appendChild(argsEl);
    lineEl.appendChild(statusEl);
    chatMessagesEl.appendChild(lineEl);
    chatScrollToBottom();
    return { lineEl, iconEl, nameEl, argsEl, statusEl };
  }

  function appendChatSystemLine(variant, textContent) {
    if (!chatMessagesEl || !textContent) return;
    const { msgEl, textEl } = createChatMessage('system');
    if (variant === 'error') {
      msgEl.classList.add('system-error');
      setChatStreaming(false);
    } else if (variant === 'hint') {
      msgEl.classList.add('system-hint');
    }
    textEl.textContent = textContent;
  }

  function setChatStreaming(isStreaming) {
    chatStreaming = isStreaming;
    if (chatTurnBadgeEl) {
      chatTurnBadgeEl.textContent = isStreaming ? 'STREAMING' : 'IDLE';
      chatTurnBadgeEl.classList.toggle('streaming', isStreaming);
    }
    if (chatInterruptBtn) {
      chatInterruptBtn.classList.toggle('hidden', !(isStreaming && wsConnected));
    }
    if (!isStreaming && chatMessagesEl) {
      // Collapse any still-open reasoning bubbles once the turn ends.
      chatMessagesEl.querySelectorAll('details.chat-reasoning[open]').forEach((detailsEl) => {
        detailsEl.open = false;
      });
    }
  }

  function clearChatPanel() {
    if (!chatMessagesEl) return;
    chatMessagesEl.innerHTML = '<div class="chat-empty-state">No messages yet — send a prompt below.</div>';
    chatStreamsById.clear();
    chatToolLinesById.clear();
    chatToolArgLinesByIndex.clear();
    hideSlashMenu();
  }

  // Route one THOUGHT_LOG package into the chat column (user/assistant/reasoning/
  // tool/system lines), coalescing streaming deltas by stream_id like the stream panel.
  function handleChatThoughtLog(payload) {
    if (!chatMessagesEl || !payload) return;
    const levelName = payload.level || 'info';
    const streamId = payload.stream_id || null;
    const hasFullText = typeof payload.text === 'string' && payload.text.length > 0;
    const deltaText = typeof payload.delta === 'string' ? payload.delta : '';
    const fullText = String(payload.text || '');

    if (levelName === 'assistant' || levelName === 'thought') {
      if (streamId && chatStreamsById.has(streamId)) {
        const streamEntry = chatStreamsById.get(streamId);
        if (hasFullText) {
          streamEntry.textEl.textContent = payload.text;
        } else if (deltaText) {
          streamEntry.textEl.textContent += deltaText;
        }
        chatScrollToBottom();
        return;
      }
      if (!hasFullText && !deltaText) return;
      const createdEntry =
        levelName === 'assistant' ? createChatMessage('assistant') : createChatReasoning();
      createdEntry.textEl.textContent = hasFullText ? payload.text : deltaText;
      if (streamId) chatStreamsById.set(streamId, createdEntry);
      return;
    }

    if (levelName === 'user') {
      const displayText = fullText.startsWith('💬 User: ') ? fullText.slice('💬 User: '.length) : fullText;
      if (!displayText) return;
      // Skip the server echo of a message we already rendered optimistically.
      if (displayText === lastLocalUserText) {
        lastLocalUserText = '';
        return;
      }
      createChatMessage('user').textEl.textContent = displayText;
      return;
    }

    if (levelName === 'tool') {
      const toolCallId = payload.tool_call_id || null;
      if (toolCallId && chatToolLinesById.has(toolCallId)) {
        const existingLine = chatToolLinesById.get(toolCallId);
        existingLine.argsEl.textContent = fullText;
        chatScrollToBottom();
        return;
      }
      const toolLine = createChatToolLine('⚡', payload.tool_name || 'tool');
      toolLine.argsEl.textContent = fullText;
      toolLine.statusEl.textContent = '';
      if (toolCallId) chatToolLinesById.set(toolCallId, toolLine);
      return;
    }

    if (levelName === 'info' && fullText.startsWith('🚀 Turn started')) {
      setChatStreaming(true);
      return;
    }
    if (levelName === 'success' && fullText.startsWith('✅ Turn completed')) {
      setChatStreaming(false);
      return;
    }
    if (levelName === 'error') {
      appendChatSystemLine('error', fullText);
      return;
    }
    if (levelName === 'warning') {
      appendChatSystemLine('hint', fullText);
      return;
    }
    appendChatSystemLine('info', fullText);
  }

  // Streaming tool-call argument deltas (TOOL_CALL_DELTA) accumulate into one line.
  function handleChatToolCallDelta(payload) {
    if (!chatMessagesEl || !payload) return;
    const callIndex = Number(payload.index || 0);
    let argEntry = chatToolArgLinesByIndex.get(callIndex);
    if (!argEntry) {
      const toolLine = createChatToolLine('⚙', 'tool call');
      argEntry = {
        lineEl: toolLine.lineEl,
        nameEl: toolLine.nameEl,
        argsEl: toolLine.argsEl,
        statusEl: toolLine.statusEl,
        argumentText: '',
      };
      chatToolArgLinesByIndex.set(callIndex, argEntry);
    }
    argEntry.argumentText += payload.delta || '';
    argEntry.argsEl.textContent = argEntry.argumentText.slice(-240);
    chatScrollToBottom();
  }

  // Completed streaming tool call (TOOL_CALL_DONE) finalizes its line in place.
  function handleChatToolCallDone(payload) {
    if (!chatMessagesEl || !payload) return;
    const callIndex = Number(payload.index || 0);
    const argEntry = chatToolArgLinesByIndex.get(callIndex);
    chatToolArgLinesByIndex.delete(callIndex);
    const toolName = payload.name || 'tool';
    const argumentsText = String(payload.arguments || '');
    if (argEntry) {
      argEntry.nameEl.textContent = toolName;
      argEntry.argsEl.textContent = argumentsText.slice(0, 240);
      argEntry.statusEl.textContent = '✓';
      argEntry.lineEl.classList.add('done');
      if (payload.id) chatToolLinesById.set(payload.id, argEntry.lineEl);
      return;
    }
    const toolLine = createChatToolLine('✓', toolName);
    toolLine.argsEl.textContent = argumentsText.slice(0, 240);
    toolLine.statusEl.textContent = 'done';
    toolLine.lineEl.classList.add('done');
    if (payload.id) chatToolLinesById.set(payload.id, toolLine.lineEl);
  }

  function hideSlashMenu() {
    if (!chatSlashMenuEl) return;
    chatSlashMenuEl.classList.add('hidden');
    chatSlashMenuEl.innerHTML = '';
    slashMenuItems = [];
    slashMenuIndex = 0;
  }

  function renderSlashMenu() {
    if (!chatSlashMenuEl) return;
    chatSlashMenuEl.innerHTML = '';
    slashMenuItems.forEach((commandEntry, itemIndex) => {
      const itemEl = document.createElement('div');
      itemEl.className = `chat-slash-item${itemIndex === slashMenuIndex ? ' selected' : ''}`;
      const nameSpan = document.createElement('span');
      nameSpan.className = 'slash-name';
      nameSpan.textContent = commandEntry.name;
      const descSpan = document.createElement('span');
      descSpan.className = 'slash-desc';
      descSpan.textContent = commandEntry.description;
      itemEl.appendChild(nameSpan);
      itemEl.appendChild(descSpan);
      itemEl.addEventListener('mousedown', (mouseEvent) => {
        mouseEvent.preventDefault();
        applySlashCompletion(commandEntry);
      });
      chatSlashMenuEl.appendChild(itemEl);
    });
    chatSlashMenuEl.classList.remove('hidden');
  }

  function updateSlashMenu() {
    if (!chatInputEl) return;
    const matchResult = chatInputEl.value.match(/^\/([a-zA-Z]*)$/);
    if (!matchResult) {
      hideSlashMenu();
      return;
    }
    const prefixText = matchResult[1].toLowerCase();
    slashMenuItems = SLASH_COMMANDS.filter((commandEntry) =>
      commandEntry.name.slice(1).startsWith(prefixText)
    );
    if (slashMenuItems.length === 0) {
      hideSlashMenu();
      return;
    }
    slashMenuIndex = 0;
    renderSlashMenu();
  }

  function applySlashCompletion(commandEntry) {
    if (!chatInputEl) return;
    chatInputEl.value = commandEntry.name === '/model' ? '/model ' : `${commandEntry.name} `;
    hideSlashMenu();
    chatInputEl.focus();
    autoResizeChatInput();
  }

  function autoResizeChatInput() {
    if (!chatInputEl) return;
    chatInputEl.style.height = 'auto';
    chatInputEl.style.height = `${Math.min(chatInputEl.scrollHeight, 120)}px`;
  }

  function dispatchChatMessage(text, isCommand) {
    const envelope = isCommand ? { type: 'command', text } : { type: 'chat', text };
    if (socket && socket.readyState === WebSocket.OPEN) {
      socket.send(JSON.stringify(envelope));
      return;
    }
    // REST fallback for SSE-only mode or a dropped WebSocket.
    fetch('/api/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text }),
    })
      .then((response) => {
        if (response.ok) return null;
        return response
          .json()
          .catch(() => null)
          .then((errorBody) => {
            throw new Error((errorBody && errorBody.error) || `HTTP ${response.status}`);
          });
      })
      .catch((fetchError) => {
        appendChatSystemLine('error', `Send failed: ${fetchError.message}`);
      });
  }

  function sendChatInput() {
    if (!chatInputEl) return;
    const rawText = chatInputEl.value.trim();
    if (!rawText) return;
    hideSlashMenu();
    const isCommand = rawText.startsWith('/');
    createChatMessage('user').textEl.textContent = rawText;
    lastLocalUserText = isCommand ? '' : rawText;
    chatInputEl.value = '';
    autoResizeChatInput();
    dispatchChatMessage(rawText, isCommand);
    chatInputEl.focus();
  }

  function interruptChatTurn() {
    if (socket && socket.readyState === WebSocket.OPEN) {
      socket.send(JSON.stringify({ type: 'interrupt' }));
    }
  }

  if (chatMessagesEl) {
    chatMessagesEl.addEventListener('scroll', () => {
      const distanceFromBottom =
        chatMessagesEl.scrollHeight - chatMessagesEl.scrollTop - chatMessagesEl.clientHeight;
      chatFollowing = distanceFromBottom < 40;
    });
  }

  if (chatInputEl) {
    chatInputEl.addEventListener('input', () => {
      autoResizeChatInput();
      updateSlashMenu();
    });
    chatInputEl.addEventListener('keydown', (keyEvent) => {
      if (!chatSlashMenuEl.classList.contains('hidden') && slashMenuItems.length > 0) {
        if (keyEvent.key === 'ArrowDown') {
          keyEvent.preventDefault();
          slashMenuIndex = (slashMenuIndex + 1) % slashMenuItems.length;
          renderSlashMenu();
          return;
        }
        if (keyEvent.key === 'ArrowUp') {
          keyEvent.preventDefault();
          slashMenuIndex = (slashMenuIndex - 1 + slashMenuItems.length) % slashMenuItems.length;
          renderSlashMenu();
          return;
        }
        if (keyEvent.key === 'Tab' || keyEvent.key === 'Enter') {
          keyEvent.preventDefault();
          applySlashCompletion(slashMenuItems[slashMenuIndex]);
          return;
        }
        if (keyEvent.key === 'Escape') {
          keyEvent.preventDefault();
          hideSlashMenu();
          return;
        }
      }
      if (keyEvent.key === 'Enter' && !keyEvent.shiftKey) {
        keyEvent.preventDefault();
        sendChatInput();
        return;
      }
      if (keyEvent.key === 'Escape' && chatStreaming) {
        keyEvent.preventDefault();
        interruptChatTurn();
      }
    });
  }

  if (chatSendBtn) {
    chatSendBtn.addEventListener('click', sendChatInput);
  }

  if (chatInterruptBtn) {
    chatInterruptBtn.addEventListener('click', interruptChatTurn);
  }

  if (chatClearBtn) {
    chatClearBtn.addEventListener('click', () => {
      clearChatPanel();
      if (chatInputEl) chatInputEl.focus();
    });
  }

  // Start WebSocket on Load
  window.addEventListener('DOMContentLoaded', () => {
    renderD3MemoryNebula();
    renderSubagentGraphEmptyState();
    connectWebSocket();
    autoResizeChatInput();
  });

  // Placeholder until the first SUBAGENT_STATE snapshot arrives.
  function renderSubagentGraphEmptyState() {
    const svgEl = document.getElementById('subagent-graph');
    if (!svgEl || typeof d3 === 'undefined') return;
    d3.select(svgEl)
      .selectAll('*')
      .remove();
    const width = svgEl.clientWidth || 480;
    const height = svgEl.clientHeight || 320;
    d3.select(svgEl)
      .append('text')
      .attr('x', width / 2)
      .attr('y', height / 2)
      .attr('text-anchor', 'middle')
      .attr('fill', '#64748b')
      .attr('font-size', '12px')
      .attr('font-family', 'monospace')
      .text('Awaiting subagent activity…');
  }
})();
