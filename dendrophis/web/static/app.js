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
  const appSplashEl = document.getElementById('app-splash');
  const splashStatusEl = document.getElementById('splash-status');
  const splashShownAt = performance.now();
  const SPLASH_MIN_MS = 650;
  const SPLASH_MAX_MS = 2400;
  let splashDismissed = false;
  let splashDismissTimerId = null;
  let splashFailsafeTimerId = null;

  function hideAppSplashNow() {
    if (splashDismissed) return;
    splashDismissed = true;
    if (splashDismissTimerId !== null) {
      clearTimeout(splashDismissTimerId);
      splashDismissTimerId = null;
    }
    if (splashFailsafeTimerId !== null) {
      clearTimeout(splashFailsafeTimerId);
      splashFailsafeTimerId = null;
    }
    if (!appSplashEl) return;
    appSplashEl.classList.add('splash-hidden');
    setTimeout(() => {
      if (appSplashEl.parentNode) appSplashEl.remove();
    }, 400);
  }

  function dismissAppSplash(statusText) {
    if (splashDismissed || !appSplashEl) return;
    if (splashStatusEl && statusText) splashStatusEl.textContent = statusText;
    if (splashDismissTimerId !== null) return;
    const elapsedMs = performance.now() - splashShownAt;
    const remainingMs = Math.max(0, SPLASH_MIN_MS - elapsedMs);
    splashDismissTimerId = setTimeout(hideAppSplashNow, remainingMs);
  }

  if (appSplashEl) {
    appSplashEl.addEventListener('click', hideAppSplashNow);
    splashFailsafeTimerId = setTimeout(hideAppSplashNow, SPLASH_MAX_MS);
  }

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
  const modelPickerBtnEl = document.getElementById('model-picker-btn');
  const modelPickerEl = document.getElementById('model-picker');
  const modelPickerSearchEl = document.getElementById('model-picker-search');
  const modelPickerListEl = document.getElementById('model-picker-list');
  const modelPickerStatusEl = document.getElementById('model-picker-status');
  const modelPickerFavBtnEl = document.getElementById('model-picker-fav');
  const modelPickerSwitchBtnEl = document.getElementById('model-picker-switch');
  const modelPickerCancelBtnEl = document.getElementById('model-picker-cancel');
  const modelPickerClearCtxEl = document.getElementById('model-picker-clear-context');
  let allCatalogModels = [];
  let modelPickerModels = [];
  let modelPickerFavorites = new Set();
  let modelPickerActiveModel = '';
  let modelPickerHighlightedId = '';
  let favoriteToggleInFlight = false;
  let favoriteToggleSeq = 0;
  const contextUsageEl = document.getElementById('context-usage-val');
  const contextBarFillEl = document.getElementById('context-bar-fill');
  const compactionBadgeEl = document.getElementById('compaction-badge');
  const speedValEl = document.getElementById('speed-val');
  const ttftValEl = document.getElementById('ttft-val');
  const navbarSpeedSparklineEl = document.getElementById('navbar-speed-sparkline');
  const tokensValEl = document.getElementById('tokens-val');
  const cacheHitValEl = document.getElementById('cache-hit-val');
  const costValEl = document.getElementById('cost-val');
  const turnCountValEl = document.getElementById('turn-count-val');

  // Sidebar panels (TUI parity: status, session, model, context, cache, tokens, speed, cost, tuning, mcp, skills, associations, primer, todo)
  const sidebarStatusDotEl = document.getElementById('sidebar-status-dot');
  const sidebarStatusTextEl = document.getElementById('sidebar-status-text');
  const sidebarStatusDetailEl = document.getElementById('sidebar-status-detail');
  const sidebarSessionValEl = document.getElementById('sidebar-session-val');
  const sidebarSessionDetailEl = document.getElementById('sidebar-session-detail');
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
  const sidebarSpeedAvgEl = document.getElementById('sidebar-speed-avg');
  const sidebarSpeedPeakEl = document.getElementById('sidebar-speed-peak');
  const sidebarSpeedDetailEl = document.getElementById('sidebar-speed-detail');
  const sidebarSpeedSparklineEl = document.getElementById('sidebar-speed-sparkline');

  const MAX_TPS_SAMPLES = 30;
  let clientTpsHistory = [];
  let clientTurnTpsSum = 0;
  let clientTurnTpsSamples = 0;
  let clientSpeedTurnCount = 0;
  let clientAvgTps = 0;
  let serverProvidesAvgTps = false;

  function resetClientTpsAccumulator() {
    clientTpsHistory = [];
    clientTurnTpsSum = 0;
    clientTurnTpsSamples = 0;
    clientSpeedTurnCount = 0;
    clientAvgTps = 0;
    serverProvidesAvgTps = false;
  }
  const sidebarCostValEl = document.getElementById('sidebar-cost-val');
  const sidebarCostDetailEl = document.getElementById('sidebar-cost-detail');
  const sidebarTempValEl = document.getElementById('sidebar-temp-val');
  const sidebarTempDecBtn = document.getElementById('sidebar-temp-dec');
  const sidebarTempIncBtn = document.getElementById('sidebar-temp-inc');
  const sidebarReasoningBtn = document.getElementById('sidebar-reasoning-btn');
  const sidebarReasoningValEl = document.getElementById('sidebar-reasoning-val');
  const sidebarSysinfoOsEl = document.getElementById('sidebar-sysinfo-os');
  const sidebarSysinfoCpuEl = document.getElementById('sidebar-sysinfo-cpu');
  const sidebarSysinfoMemEl = document.getElementById('sidebar-sysinfo-mem');
  const sidebarCpuSparklineEl = document.getElementById('sidebar-cpu-sparkline');
  const sidebarMemSparklineEl = document.getElementById('sidebar-mem-sparkline');
  const sidebarToggleBtn = document.getElementById('sidebar-toggle-btn');
  const chatJumpBottomBtn = document.getElementById('chat-jump-bottom-btn');
  const sidebarMcpCountEl = document.getElementById('sidebar-mcp-count');
  const sidebarMcpValEl = document.getElementById('sidebar-mcp-val');
  const sidebarSkillsCountEl = document.getElementById('sidebar-skills-count');
  const sidebarSkillsListEl = document.getElementById('sidebar-skills-list');
  const sidebarAssocCountEl = document.getElementById('sidebar-assoc-count');
  const sidebarAssocListEl = document.getElementById('sidebar-assoc-list');
  const sidebarPrimerCountEl = document.getElementById('sidebar-primer-count');
  const sidebarPrimerValEl = document.getElementById('sidebar-primer-val');
  const sidebarPrimerFilesEl = document.getElementById('sidebar-primer-files');
  const sidebarTodoCountEl = document.getElementById('sidebar-todo-count');
  const sidebarTodoListEl = document.getElementById('sidebar-todo-list');
  let availableSkills = [];
  let recentAssociations = [];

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
  // Explicit transport state: 'idle' | 'ws_connecting' | 'ws_open' | 'ws_reconnecting' | 'sse_fallback'
  let transportState = 'idle';
  let wsConnected = false;
  let wsReconnectTimerId = null;
  let sseWsUpgradeTimerId = null;
  let wsUpgradeProbeSocket = null;
  const WS_RECONNECT_DELAY_MS = 2000;
  const SSE_WS_UPGRADE_INTERVAL_MS = 15000;

  function isTransportConnected() {
    return transportState === 'ws_open' || transportState === 'sse_fallback';
  }

  function syncChatInterruptVisibility() {
    if (chatInterruptBtn) {
      chatInterruptBtn.classList.toggle('hidden', !(chatStreaming && isTransportConnected()));
    }
  }

  function setTransportState(nextState) {
    transportState = nextState;
    wsConnected = nextState === 'ws_open';
    syncChatInterruptVisibility();
  }

  function detachAndCloseSocket(targetSocket) {
    if (!targetSocket) return;
    targetSocket.onopen = null;
    targetSocket.onmessage = null;
    targetSocket.onclose = null;
    targetSocket.onerror = null;
    try {
      targetSocket.close();
    } catch (_closeError) {
      // Ignore already-closed socket errors.
    }
  }

  function detachAndCloseSse() {
    if (!sseSource) return;
    sseSource.onopen = null;
    sseSource.onmessage = null;
    sseSource.onerror = null;
    try {
      sseSource.close();
    } catch (_closeError) {
      // Ignore already-closed SSE errors.
    }
    sseSource = null;
  }

  function clearTransportTimers() {
    if (wsReconnectTimerId !== null) {
      clearTimeout(wsReconnectTimerId);
      wsReconnectTimerId = null;
    }
    if (sseWsUpgradeTimerId !== null) {
      clearTimeout(sseWsUpgradeTimerId);
      sseWsUpgradeTimerId = null;
    }
    if (wsUpgradeProbeSocket) {
      detachAndCloseSocket(wsUpgradeProbeSocket);
      wsUpgradeProbeSocket = null;
    }
  }

  function scheduleSseWebSocketUpgradeProbe() {
    if (transportState !== 'sse_fallback' || sseWsUpgradeTimerId !== null) return;
    sseWsUpgradeTimerId = setTimeout(() => {
      sseWsUpgradeTimerId = null;
      if (transportState !== 'sse_fallback') return;
      const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
      const wsUrl = `${protocol}//${window.location.host}/ws`;
      let probeSocket;
      try {
        probeSocket = new WebSocket(wsUrl);
      } catch (_probeInitErr) {
        scheduleSseWebSocketUpgradeProbe();
        return;
      }
      wsUpgradeProbeSocket = probeSocket;
      let probeSettled = false;
      const settleProbe = (upgraded) => {
        if (probeSettled) return;
        probeSettled = true;
        if (wsUpgradeProbeSocket === probeSocket) {
          wsUpgradeProbeSocket = null;
        }
        detachAndCloseSocket(probeSocket);
        if (transportState !== 'sse_fallback') return;
        if (upgraded) {
          connectWebSocket();
        } else {
          scheduleSseWebSocketUpgradeProbe();
        }
      };
      probeSocket.onopen = () => settleProbe(true);
      probeSocket.onerror = () => settleProbe(false);
      probeSocket.onclose = () => settleProbe(false);
    }, SSE_WS_UPGRADE_INTERVAL_MS);
  }

  function resetStreamBeforeSnapshot() {
    if (!hasConnectedBefore) {
      hasConnectedBefore = true;
      return;
    }
    if (thoughtStreamEl) {
      thoughtStreamEl.innerHTML = '';
    }
    streamEntriesById.clear();
    activityStreamCharCounts.clear();
    lastPrimerTelemetryText = '';
    memoryNodesMap.clear();
    renderMemoryInsights();
    renderD3MemoryNebula();
    recentAssociations = [];
    renderSidebarAssociations();
    resetClientTpsAccumulator();
    // The reconnect snapshot replays event history, which rebuilds the chat
    // conversation from scratch — wipe the stale view first so nothing doubles.
    clearChatPanel();
  }

  // Initialize WebSocket Connection with automatic SSE (/events) fallback
  function connectSSEFallback() {
    clearTransportTimers();
    if (socket) {
      detachAndCloseSocket(socket);
      socket = null;
    }
    detachAndCloseSse();
    setTransportState('sse_fallback');
    updateStatus('CONNECTING', false);
    const activeSse = new EventSource('/events');
    sseSource = activeSse;

    activeSse.onopen = () => {
      if (sseSource !== activeSse) return;
      resetStreamBeforeSnapshot();
      updateStatus('CONNECTED', true);
      scheduleSseWebSocketUpgradeProbe();
    };

    activeSse.onmessage = (messageEvent) => {
      if (sseSource !== activeSse) return;
      try {
        const parsedMessage = JSON.parse(messageEvent.data);
        handleTelemetryEvent(parsedMessage);
      } catch (parseError) {
        console.error('Failed to parse SSE message:', parseError);
      }
    };

    activeSse.onerror = () => {
      if (sseSource !== activeSse) return;
      updateStatus('DISCONNECTED', false);
    };
  }

  // Browser console-error reporting: window errors and unhandled rejections
  // are shipped to the bridge as client_error messages so the agent can read
  // them via the get_console_errors tool. Queued while the socket is down and
  // flushed on (re)connect.
  const CLIENT_ERROR_QUEUE_MAX = 20;
  const clientErrorQueue = [];

  function sendClientError(entry) {
    if (socket && socket.readyState === WebSocket.OPEN) {
      socket.send(JSON.stringify({ type: 'client_error', ...entry }));
      return;
    }
    clientErrorQueue.push(entry);
    if (clientErrorQueue.length > CLIENT_ERROR_QUEUE_MAX) {
      clientErrorQueue.shift();
    }
  }

  function flushQueuedClientErrors() {
    while (clientErrorQueue.length && socket && socket.readyState === WebSocket.OPEN) {
      const queuedEntry = clientErrorQueue.shift();
      socket.send(JSON.stringify({ type: 'client_error', ...queuedEntry }));
    }
  }

  window.addEventListener('error', (errorEvent) => {
    const errorObject = errorEvent.error || null;
    sendClientError({
      kind: 'error',
      message: String(errorEvent.message || 'Unknown error'),
      source: errorEvent.filename || '',
      line: errorEvent.lineno || 0,
      column: errorEvent.colno || 0,
      stack: (errorObject && errorObject.stack) || '',
    });
  });

  window.addEventListener('unhandledrejection', (rejectionEvent) => {
    const rejectionReason = rejectionEvent.reason;
    sendClientError({
      kind: 'rejection',
      message: (rejectionReason && rejectionReason.message) || String(rejectionReason),
      source: '',
      line: 0,
      column: 0,
      stack: (rejectionReason && rejectionReason.stack) || '',
    });
  });

  // Fetch failures (network errors and non-2xx responses) never reach
  // window.onerror, so wrap fetch to report them too.
  const originalFetch = window.fetch.bind(window);
  window.fetch = async function trackedFetch(input, init) {
    const requestUrl = typeof input === 'string' ? input : (input && input.url) || '';
    try {
      const response = await originalFetch(input, init);
      if (!response.ok) {
        sendClientError({
          kind: 'fetch',
          message: `HTTP ${response.status} on ${requestUrl}`,
          source: requestUrl,
          line: 0,
          column: 0,
          stack: '',
        });
      }
      return response;
    } catch (fetchError) {
      sendClientError({
        kind: 'fetch',
        message: `Fetch failed: ${fetchError.message} on ${requestUrl}`,
        source: requestUrl,
        line: 0,
        column: 0,
        stack: (fetchError && fetchError.stack) || '',
      });
      throw fetchError;
    }
  };

  function connectWebSocket() {
    clearTransportTimers();
    if (socket) {
      detachAndCloseSocket(socket);
      socket = null;
    }
    detachAndCloseSse();
    const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    const wsUrl = `${protocol}//${window.location.host}/ws`;
    let openedOnce = false;

    setTransportState('ws_connecting');
    updateStatus('CONNECTING', false);
    let activeSocket;
    try {
      activeSocket = new WebSocket(wsUrl);
    } catch (_wsInitErr) {
      connectSSEFallback();
      return;
    }
    socket = activeSocket;

    activeSocket.onopen = () => {
      if (socket !== activeSocket) return;
      openedOnce = true;
      setTransportState('ws_open');
      resetStreamBeforeSnapshot();
      updateStatus('CONNECTED', true);
      flushQueuedClientErrors();
    };

    activeSocket.onmessage = (messageEvent) => {
      if (socket !== activeSocket) return;
      try {
        const parsedMessage = JSON.parse(messageEvent.data);
        handleTelemetryEvent(parsedMessage);
      } catch (parseError) {
        console.error('Failed to parse WebSocket message:', parseError);
      }
    };

    activeSocket.onclose = () => {
      if (socket !== activeSocket) return;
      socket = null;
      handleSettingsDisconnectWhileSaving();
      if (!openedOnce) {
        // Server does not have WebSocket upgrade support or transient startup failure;
        // fall back to HTTP SSE and periodically probe for WebSocket upgrade.
        connectSSEFallback();
        return;
      }
      setTransportState('ws_reconnecting');
      updateStatus('DISCONNECTED', false);
      wsReconnectTimerId = setTimeout(() => {
        wsReconnectTimerId = null;
        connectWebSocket();
      }, WS_RECONNECT_DELAY_MS);
    };

    activeSocket.onerror = () => {
      if (socket !== activeSocket) return;
      try {
        activeSocket.close();
      } catch (_closeError) {
        // Ignore close error on failing socket.
      }
    };
  }

  function updateStatus(statusText, isConnected) {
    if (!statusEl) return;
    const textEl = statusEl.querySelector('.status-text');
    if (textEl) textEl.textContent = statusText;
    if (isConnected) {
      statusEl.classList.add('connected');
      dismissAppSplash('Connected');
      if (sidebarActivityState === 'connecting' || sidebarActivityState === 'disconnected') {
        setSidebarActivity(chatStreaming ? 'streaming' : 'idle', 'Event stream connected');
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
        trackUserMessageStatusFromThoughtLog(payload);
        break;
      case 'SUBAGENT_STATE':
        updateSubagentGraph(payload);
        break;
      case 'TOOL_TIMELINE':
        updateToolTimeline(payload);
        break;
      case 'MEMORY_RETRIEVAL':
        updateMemoryNebula(payload);
        logMemoryTelemetry(payload, timestamp);
        break;
      case 'FILESYSTEM_CHANGE':
        updateFilesystemInspector(payload);
        logFilesystemTelemetry(payload, timestamp);
        break;
      case 'SESSION_STATS':
        updateSessionStats(payload);
        break;
      case 'MODELS':
        renderModelSelect(payload);
        break;
      case 'SETTINGS_SCHEMA':
        renderSettingsSchema(payload);
        break;
      case 'SETTINGS_SAVE_RESULT':
        if (payload.error) {
          setSettingsEditorState('dirty');
          settingsSetStatus(`Failed: ${payload.error}`);
        } else {
          // TUI parity: a successful save dismisses the settings screen.
          resetSettingsDraft();
          setSettingsEditorState('closed');
          settingsSetStatus('Saved.');
          if (settingsModalEl) settingsModalEl.classList.add('hidden');
        }
        break;
      case 'SETTINGS_CALIBRATION_DONE':
        settingsCalibrating = false;
        syncCalibrationButtonState();
        if (payload.error) settingsSetStatus(`Calibration failed: ${payload.error}`);
        else if (payload.warning) settingsSetStatus(`${payload.message || 'Calibrated.'} ⚠️ ${payload.warning}`);
        else settingsSetStatus(payload.message || 'Calibrated.');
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
        resetClientTpsAccumulator();
        clearChatPanel();
        break;
      case 'CHAT_HISTORY':
        renderChatHistoryReplay(payload);
        break;
      case 'ERROR':
        appendChatSystemLine('error', payload.message || 'Unknown error');
        appendActivityEntry({
          category: 'error',
          tag: 'ERR',
          text: payload.message || 'Unknown error',
          timestamp,
        });
        setSidebarActivity('error', payload.message || 'Unknown error');
        break;
      case 'HINT':
        appendChatSystemLine('hint', `${payload.icon || '💡'} ${payload.text || ''}`.trim());
        break;
      case 'APPROVAL':
        handleApprovalEvent(payload);
        if (payload && payload.request_id) {
          const rawApprovalPhase = String(payload.phase || '');
          const approvalPhase = APPROVAL_PENDING_PHASES.has(rawApprovalPhase)
            ? 'requested'
            : rawApprovalPhase || 'requested';
          appendActivityEntry({
            category: 'system',
            tag: 'PERM',
            text: `Approval ${approvalPhase}: ${approvalTitle(payload)}`,
            timestamp,
          });
        }
        break;
      case 'SETTINGS':
        updateSidebarTuning(payload && payload.settings);
        break;
      case 'MCP_STATUS':
        updateSidebarMcpStatus(payload);
        break;
      case 'SKILLS':
        updateAvailableSkills(payload);
        break;
      case 'CONFIG_RELOADED': {
        const reloadMessage = payload && payload.external ? 'Config reloaded from disk.' : 'Config reloaded.';
        appendChatSystemLine('hint', reloadMessage);
        appendActivityEntry({
          category: 'system',
          tag: 'CFG',
          text: reloadMessage,
          timestamp,
        });
        break;
      }
      case 'AUTH_FAILED': {
        const authMessage = `Authentication failed for ${(payload && payload.url) || 'endpoint'} — check your API key in Settings.`;
        appendChatSystemLine('error', authMessage);
        appendActivityEntry({
          category: 'error',
          tag: 'AUTH',
          text: authMessage,
          timestamp,
        });
        setSidebarActivity('error', 'Authentication failed');
        break;
      }
      case 'OPEN_MODAL':
        if (payload && payload.modal === 'theme') openThemePicker();
        else if (payload && payload.modal === 'export') exportCurrentSession();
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
    if (levelName === 'info' && (payload.phase === 'turn_start' || fullText.startsWith('🚀 Turn started'))) {
      setSidebarActivity('streaming', 'Turn in progress');
      return;
    }
    if (
      levelName === 'success' &&
      (payload.phase === 'turn_complete' || fullText.startsWith('✅ Turn completed'))
    ) {
      setSidebarActivity('idle', 'Turn completed');
      return;
    }
    if (levelName === 'error') {
      setSidebarActivity('error', fullText.slice(0, 60));
    }
  }

  // 0. Header & Session Stats Telemetry
  function renderSpeedSparkline(svgEl, samplesList, maxSlots) {
    if (!svgEl) return;
    const svgNs = 'http://www.w3.org/2000/svg';
    const rawViewBox = String(svgEl.getAttribute('viewBox') || '0 0 180 28').split(/\s+/).map(Number);
    const chartWidth = rawViewBox[2] || 180;
    const chartHeight = rawViewBox[3] || 28;
    const baseLineY = chartHeight - 1.5;

    while (svgEl.firstChild) svgEl.removeChild(svgEl.firstChild);

    const baselineEl = document.createElementNS(svgNs, 'line');
    baselineEl.setAttribute('x1', '0');
    baselineEl.setAttribute('x2', String(chartWidth));
    baselineEl.setAttribute('y1', String(baseLineY));
    baselineEl.setAttribute('y2', String(baseLineY));
    baselineEl.setAttribute('class', 'sparkline-baseline');
    svgEl.appendChild(baselineEl);

    const validSamples = (Array.isArray(samplesList) ? samplesList : [])
      .map((sampleVal) => Number(sampleVal))
      .filter((sampleVal) => Number.isFinite(sampleVal) && sampleVal > 0)
      .slice(-maxSlots);
    if (validSamples.length === 0) return;

    const maxValue = Math.max(...validSamples, 1);
    const slotGap = maxSlots > 20 ? 1.5 : 1;
    const slotWidth = chartWidth / maxSlots;
    const barWidth = Math.max(1.5, slotWidth - slotGap);
    const startOffset = maxSlots - validSamples.length;
    const usableHeight = Math.max(2, chartHeight - 3);

    validSamples.forEach((sampleVal, sampleIndex) => {
      const barHeight = Math.max(2, (sampleVal / maxValue) * usableHeight);
      const rectEl = document.createElementNS(svgNs, 'rect');
      rectEl.setAttribute('x', (slotWidth * (startOffset + sampleIndex)).toFixed(2));
      rectEl.setAttribute('y', (baseLineY - barHeight).toFixed(2));
      rectEl.setAttribute('width', barWidth.toFixed(2));
      rectEl.setAttribute('height', barHeight.toFixed(2));
      rectEl.setAttribute('rx', '1');
      rectEl.setAttribute(
        'class',
        sampleIndex === validSamples.length - 1 ? 'sparkline-bar latest' : 'sparkline-bar'
      );
      svgEl.appendChild(rectEl);
    });
  }

  function resolveSpeedMetrics(statsPayload) {
    const tokPerSec = Number(statsPayload.tokens_per_sec || 0);
    const ttftSeconds = Number(statsPayload.time_to_first_token || 0);
    let tpsHistory;
    if (Array.isArray(statsPayload.tps_history)) {
      tpsHistory = statsPayload.tps_history
        .map((sampleVal) => Number(sampleVal))
        .filter((sampleVal) => Number.isFinite(sampleVal) && sampleVal > 0)
        .slice(-MAX_TPS_SAMPLES);
      clientTpsHistory = tpsHistory.slice();
    } else {
      if (tokPerSec > 0) {
        clientTpsHistory.push(tokPerSec);
        if (clientTpsHistory.length > MAX_TPS_SAMPLES) {
          clientTpsHistory = clientTpsHistory.slice(-MAX_TPS_SAMPLES);
        }
        clientTurnTpsSum += tokPerSec;
        clientTurnTpsSamples += 1;
      }
      tpsHistory = clientTpsHistory;
    }

    let avgTps;
    if (typeof statsPayload.avg_tokens_per_sec === 'number' && Number.isFinite(statsPayload.avg_tokens_per_sec)) {
      avgTps = statsPayload.avg_tokens_per_sec;
      clientAvgTps = avgTps;
      serverProvidesAvgTps = true;
    } else if (clientAvgTps > 0) {
      avgTps = clientAvgTps;
    } else if (clientTurnTpsSamples > 0) {
      avgTps = clientTurnTpsSum / clientTurnTpsSamples;
    } else {
      avgTps = 0;
    }

    const peakTps = tpsHistory.length > 0 ? Math.max(...tpsHistory) : 0;
    return { tokPerSec, ttftSeconds, tpsHistory, avgTps, peakTps };
  }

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

    const speedMetrics = resolveSpeedMetrics(statsPayload);
    if (speedValEl) {
      speedValEl.textContent = `${speedMetrics.tokPerSec.toFixed(1)} tok/s`;
    }
    if (ttftValEl) {
      const ttftLabel = speedMetrics.ttftSeconds > 0 ? `${speedMetrics.ttftSeconds.toFixed(2)}s` : '—';
      ttftValEl.textContent = `Avg: ${speedMetrics.avgTps.toFixed(1)} · TTFT: ${ttftLabel}`;
    }
    renderSpeedSparkline(navbarSpeedSparklineEl, speedMetrics.tpsHistory, 18);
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

    // Session identity (id + saved file) rides along on every SESSION_STATS
    // broadcast, so the panel self-updates after resume/fork without a
    // dedicated event.
    if (sidebarSessionValEl) {
      const sessionId = String(statsPayload.session_id || '');
      sidebarSessionValEl.textContent = sessionId ? `${sessionId.slice(0, 8)}…` : '—';
      sidebarSessionValEl.title = sessionId || 'No session id reported';
    }
    if (sidebarSessionDetailEl) {
      const sessionFile = String(statsPayload.session_file || '');
      sidebarSessionDetailEl.textContent = sessionFile ? sessionFile.split('/').pop() : 'No session file yet';
      sidebarSessionDetailEl.title = sessionFile || '';
    }

    if (Array.isArray(statsPayload.todos)) {
      renderTodoInspector(statsPayload.todos);
      renderSidebarTodo(statsPayload.todos);
    }

    updateSidebarStats(statsPayload);
  }

  // Model picker popover — TUI ModelSwitcherScreen parity: live search filter,
  // favorites, current-first then favorites-first then id ordering, per-model
  // info (tools / context / price), and clear-conversation-on-switch.
  function setModelPickerStatus(statusText) {
    if (modelPickerStatusEl) modelPickerStatusEl.textContent = statusText;
  }

  function renderModelSelect(payload) {
    if (!payload || !Array.isArray(payload.models)) return;
    allCatalogModels = payload.models.slice();
    modelPickerModels = payload.models.filter((modelEntry) => modelEntry.is_text_generation !== false);
    modelPickerFavorites = new Set(Array.isArray(payload.favorites) ? payload.favorites : []);
    modelPickerActiveModel = payload.active_model || '';
    renderModelPickerList();
    if (settingsModelPickerEl && !settingsModelPickerEl.classList.contains('hidden')) {
      renderSettingsModelPickerList();
    }
  }

  function renderModelPickerList() {
    if (!modelPickerListEl) return;
    const filterText = (modelPickerSearchEl ? modelPickerSearchEl.value : '').trim().toLowerCase();
    const sortedModels = [...modelPickerModels].sort((leftModel, rightModel) => {
      const leftRank = [
        leftModel.id === modelPickerActiveModel ? 0 : 1,
        modelPickerFavorites.has(leftModel.id) ? 0 : 1,
        leftModel.id,
      ];
      const rightRank = [
        rightModel.id === modelPickerActiveModel ? 0 : 1,
        modelPickerFavorites.has(rightModel.id) ? 0 : 1,
        rightModel.id,
      ];
      for (let rankIndex = 0; rankIndex < leftRank.length; rankIndex += 1) {
        if (leftRank[rankIndex] !== rightRank[rankIndex]) return leftRank[rankIndex] < rightRank[rankIndex] ? -1 : 1;
      }
      return 0;
    });
    const visibleModels = sortedModels.filter((modelEntry) => modelEntry.id.toLowerCase().includes(filterText));
    if (!visibleModels.some((modelEntry) => modelEntry.id === modelPickerHighlightedId)) {
      modelPickerHighlightedId = visibleModels.length ? visibleModels[0].id : '';
    }
    modelPickerListEl.innerHTML = '';
    visibleModels.forEach((modelEntry) => {
      const rowEl = document.createElement('button');
      rowEl.type = 'button';
      rowEl.className = 'model-picker-row';
      if (modelEntry.id === modelPickerHighlightedId) rowEl.classList.add('highlighted');
      const contextLabel = modelEntry.context_window
        ? `${Math.round(modelEntry.context_window / 1024)}k ctx`
        : '? ctx';
      const priceLabel = modelEntry.cost_per_1m > 0 ? `$${modelEntry.cost_per_1m.toFixed(2)}/1M` : 'free';
      const toolLabel = modelEntry.supports_tools ? '✓ tools' : '✗ tools';
      const starEl = document.createElement('span');
      starEl.className = 'model-picker-star';
      starEl.textContent = modelPickerFavorites.has(modelEntry.id) ? '★' : '☆';
      const idEl = document.createElement('span');
      idEl.className = 'model-picker-id';
      idEl.textContent = modelEntry.id;
      const metaEl = document.createElement('span');
      metaEl.className = 'model-picker-meta';
      metaEl.textContent = `${
        modelEntry.id === modelPickerActiveModel ? '● current · ' : ''
      }${toolLabel} · ${contextLabel} · ${priceLabel}`;
      rowEl.dataset.modelId = modelEntry.id;
      rowEl.title = modelEntry.id;
      rowEl.append(starEl, idEl, metaEl);
      rowEl.addEventListener('click', (rowClickEvent) => {
        // Stop propagation and toggle highlight in place so the document
        // click-outside listener never closes the popover on row selection.
        rowClickEvent.stopPropagation();
        modelPickerHighlightedId = modelEntry.id;
        modelPickerListEl.querySelectorAll('.model-picker-row').forEach((existingRow) => {
          existingRow.classList.toggle('highlighted', existingRow.dataset.modelId === modelPickerHighlightedId);
        });
        syncModelPickerButtons();
      });
      modelPickerListEl.appendChild(rowEl);
    });
    setModelPickerStatus(
      filterText
        ? `${visibleModels.length} of ${modelPickerModels.length} match "${filterText}"`
        : `${visibleModels.length} text models`
    );
    syncModelPickerButtons();
  }

  function syncModelPickerButtons() {
    if (!modelPickerFavBtnEl || !modelPickerSwitchBtnEl) return;
    const hasHighlight = Boolean(modelPickerHighlightedId);
    const isFavorite = modelPickerFavorites.has(modelPickerHighlightedId);
    modelPickerFavBtnEl.textContent = isFavorite ? '★' : '☆';
    modelPickerFavBtnEl.title = hasHighlight ? (isFavorite ? 'Unfavorite' : 'Favorite') : 'Favorite';
    modelPickerFavBtnEl.disabled = !hasHighlight || favoriteToggleInFlight;
    modelPickerSwitchBtnEl.disabled = !hasHighlight;
  }

  function openModelPicker() {
    if (!modelPickerEl) return;
    if (modelPickerSearchEl) modelPickerSearchEl.value = '';
    modelPickerHighlightedId = modelPickerActiveModel || (modelPickerModels.length ? modelPickerModels[0].id : '');
    modelPickerEl.classList.remove('hidden');
    renderModelPickerList();
    if (modelPickerSearchEl) modelPickerSearchEl.focus();
  }

  function closeModelPicker() {
    if (modelPickerEl) modelPickerEl.classList.add('hidden');
  }

  async function toggleHighlightedFavorite() {
    if (!modelPickerHighlightedId || favoriteToggleInFlight) return;
    const targetModelId = modelPickerHighlightedId;
    const requestSeq = ++favoriteToggleSeq;
    favoriteToggleInFlight = true;
    syncModelPickerButtons();
    syncSettingsModelPickerButtons();
    try {
      const response = await fetch('/api/model-favorite', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ id: targetModelId }),
      });
      const favoriteResult = await response.json();
      if (requestSeq !== favoriteToggleSeq) return;
      if (favoriteResult.error) {
        setModelPickerStatus(favoriteResult.error);
        return;
      }
      modelPickerFavorites = new Set(Array.isArray(favoriteResult.favorites) ? favoriteResult.favorites : []);
      renderModelPickerList();
    } catch (favoriteError) {
      if (requestSeq === favoriteToggleSeq) {
        setModelPickerStatus(`Favorite toggle failed: ${favoriteError.message}`);
      }
    } finally {
      if (requestSeq === favoriteToggleSeq) {
        favoriteToggleInFlight = false;
        syncModelPickerButtons();
        syncSettingsModelPickerButtons();
      }
    }
  }

  function switchToHighlightedModel() {
    const selectedModel = modelPickerHighlightedId;
    if (!selectedModel) return;
    const shouldClearContext = Boolean(modelPickerClearCtxEl && modelPickerClearCtxEl.checked);
    appendChatSystemLine('hint', `Switching model to ${selectedModel}…`);
    if (socket && socket.readyState === WebSocket.OPEN) {
      socket.send(JSON.stringify({ type: 'command', text: `/model ${selectedModel}` }));
      if (shouldClearContext) socket.send(JSON.stringify({ type: 'command', text: '/clear' }));
    } else {
      const postCommand = (commandText) =>
        fetch('/api/chat', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ text: commandText }),
        }).catch((fetchError) => appendChatSystemLine('error', `Model switch failed: ${fetchError.message}`));
      postCommand(`/model ${selectedModel}`).then(() => {
        if (shouldClearContext) postCommand('/clear');
      });
    }
    closeModelPicker();
  }

  if (modelPickerBtnEl) {
    modelPickerBtnEl.addEventListener('click', () => {
      if (modelPickerEl && modelPickerEl.classList.contains('hidden')) openModelPicker();
      else closeModelPicker();
    });
  }
  if (modelPickerSearchEl) modelPickerSearchEl.addEventListener('input', renderModelPickerList);
  if (modelPickerFavBtnEl) modelPickerFavBtnEl.addEventListener('click', toggleHighlightedFavorite);
  if (modelPickerSwitchBtnEl) modelPickerSwitchBtnEl.addEventListener('click', switchToHighlightedModel);
  if (modelPickerCancelBtnEl) modelPickerCancelBtnEl.addEventListener('click', closeModelPicker);
  document.addEventListener('click', (documentClickEvent) => {
    if (!modelPickerEl || modelPickerEl.classList.contains('hidden')) return;
    if (modelPickerEl.contains(documentClickEvent.target)) return;
    if (modelPickerBtnEl && modelPickerBtnEl.contains(documentClickEvent.target)) return;
    closeModelPicker();
  });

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
    const totalTokens = promptTokens + completionTokens;
    const cachePct = Number(statsPayload.cache_hit_pct || 0);
    if (sidebarCachePctEl) sidebarCachePctEl.textContent = `${cachePct.toFixed(1)}%`;
    if (sidebarCacheValEl) sidebarCacheValEl.textContent = `${cachedTokens.toLocaleString()} cached tokens`;
    if (sidebarCacheDetailEl) {
      // Savings = cached share of the whole token volume (prompt + completion);
      // the hit rate above is cached-over-prompt from the server.
      const savingsPct = totalTokens > 0 ? (cachedTokens / totalTokens) * 100 : 0;
      sidebarCacheDetailEl.textContent = `Hit rate: ${cachePct.toFixed(1)}% · Savings: ${savingsPct.toFixed(1)}%`;
    }

    if (sidebarTokensValEl) sidebarTokensValEl.textContent = `${totalTokens.toLocaleString()} total`;
    if (sidebarTokensDetailEl) {
      sidebarTokensDetailEl.textContent = `P: ${promptTokens.toLocaleString()} · C: ${completionTokens.toLocaleString()}`;
    }

    const tokPerSec = Number(statsPayload.tokens_per_sec || 0);
    const ttftSeconds = Number(statsPayload.time_to_first_token || 0);
    const sidebarHistory = Array.isArray(statsPayload.tps_history)
      ? statsPayload.tps_history
      : clientTpsHistory;
    const validSidebarSamples = sidebarHistory
      .map((sampleVal) => Number(sampleVal))
      .filter((sampleVal) => Number.isFinite(sampleVal) && sampleVal > 0);
    const peakTps = validSidebarSamples.length > 0 ? Math.max(...validSidebarSamples) : 0;
    const avgTps =
      typeof statsPayload.avg_tokens_per_sec === 'number' && Number.isFinite(statsPayload.avg_tokens_per_sec)
        ? statsPayload.avg_tokens_per_sec
        : clientAvgTps > 0
          ? clientAvgTps
          : clientTurnTpsSamples > 0
            ? clientTurnTpsSum / clientTurnTpsSamples
            : 0;
    if (sidebarSpeedValEl) sidebarSpeedValEl.textContent = tokPerSec.toFixed(1);
    if (sidebarSpeedAvgEl) sidebarSpeedAvgEl.textContent = avgTps.toFixed(1);
    if (sidebarSpeedDetailEl) sidebarSpeedDetailEl.textContent = `${ttftSeconds.toFixed(2)}s`;
    if (sidebarSpeedPeakEl) {
      sidebarSpeedPeakEl.textContent = peakTps > 0 ? `max ${peakTps.toFixed(1)}` : '';
    }
    renderSpeedSparkline(sidebarSpeedSparklineEl, validSidebarSamples, MAX_TPS_SAMPLES);
    if (sidebarCostValEl) {
      const costUsd = Number(statsPayload.total_cost_usd || 0);
      sidebarCostValEl.textContent = `$${costUsd.toFixed(4)}`;
    }
    if (sidebarCostDetailEl) {
      const turnCount = Number(statsPayload.turn_count || 0);
      sidebarCostDetailEl.textContent = `Turns: ${turnCount}`;
    }
  }

  // Inline quick controls on Sampling sidebar card
  const REASONING_EFFORT_CYCLE = ['default', 'none', 'low', 'medium', 'high'];
  const quickSettingSeq = { temperature: 0, reasoning_effort: 0 };
  let currentTempValue = null;
  let currentReasoningEffort = 'default';

  function sendQuickSetting(settingKey, settingValue, rollbackFn) {
    const requestSeq = (quickSettingSeq[settingKey] || 0) + 1;
    quickSettingSeq[settingKey] = requestSeq;
    const applyRollbackIfLatest = () => {
      if (requestSeq === quickSettingSeq[settingKey] && typeof rollbackFn === 'function') {
        rollbackFn();
      }
    };
    const payloadObj = { type: 'settings', key: settingKey, value: settingValue };
    if (socket && socket.readyState === WebSocket.OPEN) {
      try {
        socket.send(JSON.stringify(payloadObj));
      } catch (sendError) {
        applyRollbackIfLatest();
        appendChatSystemLine('error', `Setting update failed: ${sendError.message}`);
      }
      return;
    }
    fetch('/api/settings', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ key: settingKey, value: settingValue }),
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
      .catch((settingError) => {
        applyRollbackIfLatest();
        appendChatSystemLine('error', `Setting update failed: ${settingError.message}`);
      });
  }

  function updateSidebarTuning(settingsObj) {
    if (!settingsObj) return;
    if (sidebarTempValEl) {
      const tempVal = settingsObj.temperature;
      if (tempVal !== null && tempVal !== undefined && tempVal !== '') {
        const parsedTemp = Number(tempVal);
        currentTempValue = Number.isFinite(parsedTemp) ? parsedTemp : null;
        sidebarTempValEl.textContent = `Temp: ${tempVal}`;
      } else {
        currentTempValue = null;
        sidebarTempValEl.textContent = 'Temp: —';
      }
    }
    if (sidebarReasoningValEl) {
      const effortVal = settingsObj.reasoning_effort;
      currentReasoningEffort = effortVal ? String(effortVal).toLowerCase() : 'default';
      sidebarReasoningValEl.textContent = `Reasoning: ${currentReasoningEffort}`;
    }
  }

  if (sidebarTempDecBtn) {
    sidebarTempDecBtn.addEventListener('click', () => {
      const previousTemp = currentTempValue;
      const previousLabel = sidebarTempValEl ? sidebarTempValEl.textContent : '';
      const baseTemp = currentTempValue !== null ? currentTempValue : 0.7;
      const nextTemp = Math.max(0.0, Math.round((baseTemp - 0.1) * 10) / 10);
      currentTempValue = nextTemp;
      if (sidebarTempValEl) sidebarTempValEl.textContent = `Temp: ${nextTemp.toFixed(1)}`;
      sendQuickSetting('temperature', nextTemp, () => {
        currentTempValue = previousTemp;
        if (sidebarTempValEl) sidebarTempValEl.textContent = previousLabel;
      });
    });
  }
  if (sidebarTempIncBtn) {
    sidebarTempIncBtn.addEventListener('click', () => {
      const previousTemp = currentTempValue;
      const previousLabel = sidebarTempValEl ? sidebarTempValEl.textContent : '';
      const baseTemp = currentTempValue !== null ? currentTempValue : 0.7;
      const nextTemp = Math.min(2.0, Math.round((baseTemp + 0.1) * 10) / 10);
      currentTempValue = nextTemp;
      if (sidebarTempValEl) sidebarTempValEl.textContent = `Temp: ${nextTemp.toFixed(1)}`;
      sendQuickSetting('temperature', nextTemp, () => {
        currentTempValue = previousTemp;
        if (sidebarTempValEl) sidebarTempValEl.textContent = previousLabel;
      });
    });
  }
  if (sidebarReasoningBtn) {
    sidebarReasoningBtn.addEventListener('click', () => {
      const previousEffort = currentReasoningEffort;
      const previousLabel = sidebarReasoningValEl ? sidebarReasoningValEl.textContent : '';
      const currentIndex = REASONING_EFFORT_CYCLE.indexOf(currentReasoningEffort);
      const nextIndex = currentIndex === -1 ? 0 : (currentIndex + 1) % REASONING_EFFORT_CYCLE.length;
      const nextEffort = REASONING_EFFORT_CYCLE[nextIndex];
      currentReasoningEffort = nextEffort;
      if (sidebarReasoningValEl) sidebarReasoningValEl.textContent = `Reasoning: ${nextEffort}`;
      sendQuickSetting('reasoning_effort', nextEffort, () => {
        currentReasoningEffort = previousEffort;
        if (sidebarReasoningValEl) sidebarReasoningValEl.textContent = previousLabel;
      });
    });
  }

  // SysInfo sidebar polling & sparklines (matches TUI SysInfoPanel)
  const MAX_SYSINFO_SAMPLES = 30;
  let sysinfoCpuHistory = [];
  let sysinfoMemHistory = [];
  let sysinfoPollTimerId = null;
  let sysinfoEndpointSupported = true;
  let sysinfoPollInFlight = false;

  function stopSysInfoPolling() {
    sysinfoEndpointSupported = false;
    if (sidebarSysinfoCpuEl) sidebarSysinfoCpuEl.textContent = 'N/A';
    if (sidebarSysinfoMemEl) sidebarSysinfoMemEl.textContent = 'N/A';
    if (sysinfoPollTimerId !== null) {
      clearInterval(sysinfoPollTimerId);
      sysinfoPollTimerId = null;
    }
  }

  function applySysinfoThreshold(sparklineEl, valuePct, warnThreshold, criticalThreshold) {
    if (!sparklineEl) return;
    sparklineEl.classList.remove('warning', 'critical');
    if (valuePct >= criticalThreshold) {
      sparklineEl.classList.add('critical');
    } else if (valuePct >= warnThreshold) {
      sparklineEl.classList.add('warning');
    }
  }

  async function pollSysInfo() {
    if (!sysinfoEndpointSupported || sysinfoPollInFlight || document.visibilityState === 'hidden') return;
    // Skip polling entirely when the SysInfo panel is hidden/disabled.
    const sysinfoPanelEl = document.querySelector('#sidebar > .sidebar-panel[data-panel="sysinfo"]');
    if (sysinfoPanelEl && sysinfoPanelEl.classList.contains('hidden')) return;
    if (!sidebarSysinfoCpuEl && !sidebarSysinfoMemEl) return;
    sysinfoPollInFlight = true;
    try {
      const response = await fetch('/api/sysinfo', { cache: 'no-store' });
      if (response.status === 404) {
        stopSysInfoPolling();
        return;
      }
      if (!response.ok) return;
      const sysinfoData = await response.json();
      if (!sysinfoData.available) {
        stopSysInfoPolling();
        return;
      }
      if (sidebarSysinfoOsEl) {
        sidebarSysinfoOsEl.textContent = String(sysinfoData.system || '').slice(0, 10);
      }
      const cpuPct = Number(sysinfoData.cpu_pct || 0);
      const memAvailMb = Number(sysinfoData.mem_avail_mb || 0);
      const memAvailPct = Number(sysinfoData.mem_avail_pct || 0);
      const memUsedPct = Number(sysinfoData.mem_used_pct || 0);

      if (sidebarSysinfoCpuEl) sidebarSysinfoCpuEl.textContent = `${Math.round(cpuPct)}%`;
      if (sidebarSysinfoMemEl) sidebarSysinfoMemEl.textContent = `${Math.round(memAvailMb).toLocaleString()} MB`;

      sysinfoCpuHistory.push(Math.max(0.5, cpuPct));
      if (sysinfoCpuHistory.length > MAX_SYSINFO_SAMPLES) {
        sysinfoCpuHistory = sysinfoCpuHistory.slice(-MAX_SYSINFO_SAMPLES);
      }
      sysinfoMemHistory.push(Math.max(0.5, memAvailPct));
      if (sysinfoMemHistory.length > MAX_SYSINFO_SAMPLES) {
        sysinfoMemHistory = sysinfoMemHistory.slice(-MAX_SYSINFO_SAMPLES);
      }

      applySysinfoThreshold(sidebarCpuSparklineEl, cpuPct, 70, 90);
      applySysinfoThreshold(sidebarMemSparklineEl, memUsedPct, 80, 95);
      renderSpeedSparkline(sidebarCpuSparklineEl, sysinfoCpuHistory, MAX_SYSINFO_SAMPLES);
      renderSpeedSparkline(sidebarMemSparklineEl, sysinfoMemHistory, MAX_SYSINFO_SAMPLES);
    } catch (_sysinfoError) {
      // Ignore transient network errors during poll.
    } finally {
      sysinfoPollInFlight = false;
    }
  }

  function updateSidebarMcpStatus(mcpPayload) {
    if (!mcpPayload) return;
    const servers = Array.isArray(mcpPayload.connected_servers) ? mcpPayload.connected_servers : [];
    const toolCount = Number(mcpPayload.tool_count || 0);
    if (sidebarMcpCountEl) sidebarMcpCountEl.textContent = String(servers.length);
    if (!sidebarMcpValEl) return;
    if (mcpPayload.success === null || mcpPayload.success === undefined) {
      sidebarMcpValEl.textContent = 'Not synced';
    } else if (mcpPayload.success) {
      sidebarMcpValEl.textContent = `${servers.length} server(s) · ${toolCount} tool(s)`;
    } else {
      sidebarMcpValEl.textContent = `Error: ${mcpPayload.error || 'sync failed'}`;
    }
  }

  function updateAvailableSkills(skillsPayload) {
    const rawSkills = skillsPayload && Array.isArray(skillsPayload.skills) ? skillsPayload.skills : [];
    availableSkills = rawSkills;
    if (sidebarSkillsCountEl) sidebarSkillsCountEl.textContent = String(rawSkills.length);
    if (!sidebarSkillsListEl) return;
    if (rawSkills.length === 0) {
      sidebarSkillsListEl.innerHTML = '<div class="empty-state">No skills loaded.</div>';
      return;
    }
    sidebarSkillsListEl.innerHTML = '';
    rawSkills.forEach((skillEntry) => {
      const chipEl = document.createElement('button');
      chipEl.type = 'button';
      chipEl.className = 'sidebar-skill-chip';
      chipEl.textContent = `/${skillEntry.name}`;
      chipEl.title = skillEntry.description || `Activate /${skillEntry.name}`;
      chipEl.addEventListener('click', () => {
        appendChatSystemLine('hint', `Activating skill /${skillEntry.name}…`);
        dispatchChatMessage(`/${skillEntry.name}`, true, []);
      });
      sidebarSkillsListEl.appendChild(chipEl);
    });
  }

  function renderSidebarAssociations() {
    if (sidebarAssocCountEl) sidebarAssocCountEl.textContent = String(recentAssociations.length);
    if (!sidebarAssocListEl) return;
    if (recentAssociations.length === 0) {
      sidebarAssocListEl.textContent = 'No associations yet.';
      return;
    }
    sidebarAssocListEl.innerHTML = '';
    recentAssociations.slice(0, 5).forEach((assocItem) => {
      const rowEl = document.createElement('div');
      rowEl.className = 'sidebar-subvalue';
      rowEl.textContent = `• ${String(assocItem.content || '').slice(0, 80)}`;
      rowEl.title = String(assocItem.content || '');
      sidebarAssocListEl.appendChild(rowEl);
    });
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

  // 1. Activity & Telemetry Feed (non-redundant operational events + compact stream metrics)
  const MAX_ACTIVITY_ENTRIES = 250;
  const activityStreamCharCounts = new Map();
  let lastPrimerTelemetryText = '';

  function formatStreamMetricText(isThought, charCount) {
    const tokenEstimate = Math.max(1, Math.round(charCount / 4));
    const streamLabel = isThought ? 'Reasoning stream' : 'Response stream';
    return `${streamLabel} · ${charCount.toLocaleString()} chars (~${tokenEstimate.toLocaleString()} tok)`;
  }

  function appendActivityEntry({
    category,
    tag,
    text,
    timestamp,
    streamKey = null,
    isMetric = false,
    clickableHandler = null,
    title = '',
  }) {
    if (!thoughtStreamEl || !text) return;

    const systemInitMsg = thoughtStreamEl.querySelector('.system-msg');
    if (systemInitMsg) {
      systemInitMsg.remove();
    }

    const timeString = timestamp
      ? new Date(timestamp).toLocaleTimeString()
      : new Date().toLocaleTimeString();

    if (streamKey && streamEntriesById.has(streamKey)) {
      const existingEntry = streamEntriesById.get(streamKey);
      const textSpan = existingEntry.querySelector('.msg-text');
      const timeSpan = existingEntry.querySelector('.timestamp');
      if (textSpan) textSpan.textContent = text;
      if (timeSpan && timestamp) timeSpan.textContent = `[${timeString}]`;
      existingEntry.dataset.category = category;
      existingEntry.dataset.searchText = `${tag} ${text}`.toLowerCase();
      applyStreamEntryVisibility(existingEntry);
      if (!autoScrollPaused) {
        thoughtStreamEl.scrollTop = thoughtStreamEl.scrollHeight;
      }
      return;
    }

    const entryEl = document.createElement('div');
    entryEl.className = `log-entry ${category}${isMetric ? ' metric' : ''}`;
    entryEl.dataset.category = category;
    entryEl.dataset.searchText = `${tag} ${text}`.toLowerCase();

    const timeSpan = document.createElement('span');
    timeSpan.className = 'timestamp';
    timeSpan.textContent = `[${timeString}]`;

    const levelTag = document.createElement('span');
    levelTag.className = 'tag-pill';
    levelTag.textContent = tag;

    const textSpan = document.createElement('span');
    textSpan.className = 'msg-text';
    textSpan.textContent = text;

    entryEl.appendChild(timeSpan);
    entryEl.appendChild(levelTag);
    entryEl.appendChild(textSpan);

    if (clickableHandler) {
      entryEl.classList.add('clickable');
      if (title) entryEl.title = title;
      entryEl.addEventListener('click', clickableHandler);
    }

    if (streamKey) {
      streamEntriesById.set(streamKey, entryEl);
    }

    applyStreamEntryVisibility(entryEl);
    thoughtStreamEl.appendChild(entryEl);

    while (thoughtStreamEl.children.length > MAX_ACTIVITY_ENTRIES) {
      const oldestEl = thoughtStreamEl.firstElementChild;
      if (!oldestEl) break;
      oldestEl.remove();
    }
    for (const [entryKey, entryNode] of streamEntriesById) {
      if (!entryNode.isConnected) {
        streamEntriesById.delete(entryKey);
        activityStreamCharCounts.delete(entryKey);
      }
    }

    if (!autoScrollPaused) {
      thoughtStreamEl.scrollTop = thoughtStreamEl.scrollHeight;
    }
  }

  function logMemoryTelemetry(payload, timestamp) {
    if (!payload || !payload.action) return;
    if (String(payload.id || '').startsWith('mem-tool-')) return;
    if (payload.action === 'primer') {
      const stats = payload.stats || {};
      const projectName = stats.project_name || 'project';
      const scoutedCount = Number(stats.scouted_count || 0);
      const totalCount = Number(stats.total_count || 0);
      const primerText =
        totalCount > 0
          ? `Primer ${projectName}: ${scoutedCount}/${totalCount} scouted`
          : `Primer loaded: ${String(payload.content || projectName).slice(0, 72)}`;
      if (primerText === lastPrimerTelemetryText) return;
      lastPrimerTelemetryText = primerText;
      appendActivityEntry({
        category: 'memory',
        tag: 'PRIMER',
        text: primerText,
        timestamp,
        streamKey: 'primer-status',
      });
      return;
    }
    const rawContent = String(payload.content || '').replace(/\s+/g, ' ').trim();
    const excerpt = rawContent.length > 72 ? `${rawContent.slice(0, 72)}…` : rawContent;
    const nodeId = payload.id || '';
    appendActivityEntry({
      category: 'memory',
      tag: 'MEM',
      text: `${payload.action} · ${excerpt || nodeId || 'memory node'}`,
      timestamp,
      clickableHandler: () => {
        const memDatum = memoryNodesMap.get(nodeId);
        if (memDatum) openMemoryInspector(memDatum);
      },
      title: 'Click to inspect memory node',
    });
  }

  function logFilesystemTelemetry(payload, timestamp) {
    if (!payload || !payload.path) return;
    const targetPath = String(payload.path);
    const fileAction = String(payload.action || 'modified');
    appendActivityEntry({
      category: 'tool',
      tag: 'FILE',
      text: `${fileAction} ${targetPath}`,
      timestamp,
      clickableHandler: () => {
        openFileInspector(targetPath, trackedFiles[targetPath] || fileAction, fileDetails[targetPath] || {});
      },
      title: 'Click to inspect file details',
    });
  }

  function appendOrUpdateThoughtLog(payload, timestamp) {
    if (!thoughtStreamEl || !payload) return;

    const levelName = payload.level || 'info';
    if (levelName === 'user') return;

    const streamId = payload.stream_id || null;
    const hasFullText = typeof payload.text === 'string' && payload.text.length > 0;
    const deltaText = typeof payload.delta === 'string' ? payload.delta : '';

    // Never duplicate chat prose in Activity & Telemetry: record compact stream metrics instead.
    if (levelName === 'thought' || levelName === 'assistant') {
      const metricKey = streamId ? `metric-${levelName}-${streamId}` : null;
      let charCount = hasFullText ? payload.text.length : deltaText.length;
      if (metricKey) {
        if (hasFullText) {
          charCount = payload.text.length;
        } else {
          charCount = (activityStreamCharCounts.get(metricKey) || 0) + deltaText.length;
        }
        activityStreamCharCounts.set(metricKey, charCount);
      }
      if (charCount === 0) return;
      const isThought = levelName === 'thought';
      appendActivityEntry({
        category: 'system',
        tag: isThought ? 'THINK' : 'GEN',
        text: formatStreamMetricText(isThought, charCount),
        timestamp,
        streamKey: metricKey,
        isMetric: true,
      });
      return;
    }

    const fullText = hasFullText ? payload.text : deltaText;
    if (!fullText) return;

    let category = 'system';
    let tagLabel = levelName === 'success' ? 'OK' : 'SYS';
    let clickableHandler = null;
    let tooltipTitle = '';

    if (levelName === 'error' || levelName === 'warning') {
      category = 'error';
      tagLabel = levelName === 'warning' ? 'WARN' : 'ERR';
    } else if (levelName === 'subagent' || payload.source === 'primer' || payload.agent_name) {
      category = 'subagent';
      tagLabel = String(payload.agent_name || payload.source || 'AGENT')
        .toUpperCase()
        .slice(0, 10);
    } else if (fullText.startsWith('🔍 Searching memories:')) {
      category = 'memory';
      tagLabel = 'MEM';
      const queryMatch = fullText.match(/'([^']+)'/);
      if (queryMatch && queryMatch[1]) {
        lastMemorySearchQuery = queryMatch[1];
        renderMemoryInsights();
      }
    } else if (levelName === 'tool' || payload.tool_call_id || payload.tool_name) {
      category = 'tool';
      tagLabel = 'TOOL';
      tooltipTitle = 'Click to inspect tool execution';
      clickableHandler = () => {
        const matchingExec = toolExecutions.find(
          (execItem) =>
            (payload.tool_call_id && execItem.id === payload.tool_call_id) ||
            (payload.tool_name && execItem.name === payload.tool_name)
        );
        if (matchingExec) {
          openToolInspector(matchingExec);
        }
      };
    }

    appendActivityEntry({
      category,
      tag: tagLabel,
      text: fullText,
      timestamp,
      streamKey: payload.source === 'primer' ? 'primer-status' : streamId,
      clickableHandler,
      title: tooltipTitle,
    });
  }

  function applyStreamEntryVisibility(entryEl) {
    const entryCategory = entryEl.dataset.category || 'system';
    const entryText = entryEl.dataset.searchText || '';
    const matchesFilter = activeStreamFilter === 'all' || entryCategory === activeStreamFilter;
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
      pauseBtn.classList.toggle('paused', autoScrollPaused);
      setTooltipText(pauseBtn, autoScrollPaused ? 'Resume Auto-Scroll' : 'Pause Auto-Scroll');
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
      activityStreamCharCounts.clear();
      lastPrimerTelemetryText = '';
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
      if (selectedTab === 'graph') {
        renderSubagentGraph();
      } else {
        if (subagentSimulation) subagentSimulation.stop();
        if (subagentTooltipEl) subagentTooltipEl.classList.add('hidden');
      }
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
    if (subagentGraphViewEl && subagentGraphViewEl.classList.contains('hidden')) {
      if (subagentSimulation) subagentSimulation.stop();
      if (subagentTooltipEl) subagentTooltipEl.classList.add('hidden');
      return;
    }
    const svgEl = document.getElementById('subagent-graph');
    if (!svgEl || typeof d3 === 'undefined') return;

    const width = svgEl.clientWidth;
    const height = svgEl.clientHeight;
    if (!width || !height) return;

    const svg = d3.select(svgEl);

    // Root node merged with any reported dendrophis-core payload so the ID is never duplicated.
    const reportedRoot = subagentAgentsById.get('dendrophis-core');
    const rootNode = {
      id: 'dendrophis-core',
      name: (reportedRoot && reportedRoot.name) || 'Dendrophis Core',
      kind: 'core',
      status: (reportedRoot && reportedRoot.status) || 'active',
      task: (reportedRoot && reportedRoot.task) || 'Orchestrator',
      calls: (reportedRoot && reportedRoot.calls) || 0,
    };
    const childAgents = Array.from(subagentAgentsById.values()).filter(
      (agentItem) => agentItem && agentItem.id && agentItem.id !== 'dendrophis-core'
    );
    const nodeArray = [rootNode, ...childAgents];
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
            .distance(88)
            .strength(0.6)
        )
        .force('charge', d3.forceManyBody().strength(-190))
        .force('center', d3.forceCenter(width / 2, height / 2))
        .force('x', d3.forceX(width / 2).strength(0.08))
        .force('y', d3.forceY(height / 2).strength(0.08))
        .force('collide', d3.forceCollide().radius((agentDatum) => subagentNodeRadius(agentDatum) + 34))
        .on('tick', () => {
          const graphState = svg.datum() || {};
          const currentWidth = graphState.width || width;
          const currentHeight = graphState.height || height;
          const padX = Math.min(58, currentWidth / 3);
          const padY = 24;
          nodeGroup.selectAll('g.subagent-node').each((agentDatum) => {
            agentDatum.x = Math.max(padX, Math.min(currentWidth - padX, agentDatum.x));
            agentDatum.y = Math.max(padY, Math.min(currentHeight - padY - 14, agentDatum.y));
          });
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
      svg.datum({ linkGroup, nodeGroup, width, height });
    }

    const graphDatum = svg.datum();
    graphDatum.width = width;
    graphDatum.height = height;
    const { linkGroup, nodeGroup } = graphDatum;
    subagentSimulation.nodes(nodeArray);
    subagentSimulation.force('link').links(linkArray);
    subagentSimulation.force('center', d3.forceCenter(width / 2, height / 2));
    subagentSimulation.force('x', d3.forceX(width / 2).strength(0.08));
    subagentSimulation.force('y', d3.forceY(height / 2).strength(0.08));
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
      .text((agentDatum) => String(agentDatum.name).slice(0, 22))
      .attr('y', (agentDatum) => subagentNodeRadius(agentDatum) + 11)
      .attr('fill', '#94a3b8')
      .attr('font-size', '9px')
      .attr('font-family', 'monospace');
  }

  function updateToolTimeline(payload) {
    if (!payload) return;
    if (Array.isArray(payload.executions)) {
      toolExecutions = payload.executions;
      toolExecutions.forEach((execItem) => syncApprovalRunningState(execItem));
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
      syncApprovalRunningState(incoming);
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

  // 3. Memory Insights (Ranked cards, KPIs, search query, tag filters) + D3 Tag Cluster Graph
  const memoryTabsEl = document.getElementById('memory-tabs');
  const memorySortBtnEl = document.getElementById('memory-sort-btn');
  const memoryBrowseBtnEl = document.getElementById('memory-browse-btn');
  const memoryInsightsViewEl = document.getElementById('memory-insights-view');
  const memoryGraphViewEl = document.getElementById('memory-graph-view');
  const memoryKpiRecalledEl = document.getElementById('memory-kpi-recalled');
  const memoryKpiSavedEl = document.getElementById('memory-kpi-saved');
  const memoryKpiAssocEl = document.getElementById('memory-kpi-assoc');
  const memoryKpiScoreEl = document.getElementById('memory-kpi-score');
  const memoryQueryBarEl = document.getElementById('memory-query-bar');
  const memoryQueryTextEl = document.getElementById('memory-query-text');
  const memoryTagBarEl = document.getElementById('memory-tag-bar');
  const memoryCardsListEl = document.getElementById('memory-cards-list');

  let memorySortMode = 'score';
  let activeMemoryTagFilter = 'all';
  let lastMemorySearchQuery = '';
  let memoryEventSequence = 0;

  function isSyntheticMemoryNode(memoryId, actionName) {
    if (actionName === 'primer') return true;
    const rawId = String(memoryId || '');
    return (
      rawId.startsWith('mem-core-') ||
      rawId.startsWith('mem-session-') ||
      rawId.startsWith('prompt-ctx-') ||
      rawId.startsWith('mem-tool-') ||
      rawId.startsWith('primer-') ||
      rawId.startsWith('scout-')
    );
  }

  function getRealMemoryEntries() {
    return Array.from(memoryNodesMap.values()).filter((memDatum) => !memDatum.isSynthetic);
  }

  function scoreClassForRelevance(relevanceVal) {
    if (relevanceVal >= 0.8) return 'score-high';
    if (relevanceVal >= 0.6) return 'score-mid';
    return 'score-low';
  }

  function updateMemoryNebula(payload) {
    if (!payload) return;
    const validActions = ['saved', 'retrieved', 'association', 'primer'];
    if (!validActions.includes(payload.action)) return;

    const memoryId = payload.id || `mem-${memoryNodesMap.size + 1}`;
    const existingNode = memoryNodesMap.get(memoryId);
    const isSynthetic = isSyntheticMemoryNode(memoryId, payload.action);
    const numericRelevance = Number(payload.relevance);
    const safeRelevance = Number.isFinite(numericRelevance)
      ? Math.max(0, Math.min(1, numericRelevance))
      : 0.8;

    if (typeof payload.query === 'string' && payload.query.trim()) {
      lastMemorySearchQuery = payload.query.trim();
    }

    memoryEventSequence += 1;
    const incomingTags = Array.isArray(payload.tags) ? payload.tags.filter(Boolean).map(String) : [];
    const hitCount = existingNode ? Number(existingNode.hits || 1) + 1 : 1;
    const resolvedRelevance = existingNode
      ? Math.max(Number(existingNode.relevance || 0), safeRelevance)
      : safeRelevance;
    const resolvedQuery =
      typeof payload.query === 'string' && payload.query.trim()
        ? payload.query.trim()
        : existingNode && existingNode.query
          ? existingNode.query
          : isSynthetic
            ? ''
            : lastMemorySearchQuery;

    memoryNodesMap.set(memoryId, {
      id: memoryId,
      content: payload.content || (existingNode ? existingNode.content : ''),
      relevance: resolvedRelevance,
      action: payload.action,
      tags: incomingTags.length > 0 ? incomingTags : existingNode ? existingNode.tags : [],
      hits: hitCount,
      query: resolvedQuery,
      isSynthetic,
      firstSeenAt: existingNode ? existingNode.firstSeenAt : memoryEventSequence,
      lastSeenAt: memoryEventSequence,
    });

    // Keep sidebar primer and associations panels fed by their exact source events.
    if (payload.action === 'primer') {
      const previousStats = primerInfo ? primerInfo.stats : null;
      primerInfo = {
        content: payload.content || 'Project primer',
        loadedAt: Date.now(),
        stats: payload.stats ? { ...(previousStats || {}), ...payload.stats } : previousStats,
      };
      renderSidebarPrimer();
    }

    if (payload.action === 'association') {
      recentAssociations.unshift({ content: payload.content || '', relevance: safeRelevance });
      recentAssociations = recentAssociations.slice(0, 10);
      renderSidebarAssociations();
    }

    renderMemoryInsights();
    renderD3MemoryNebula();
  }

  function renderMemoryInsights() {
    const realMemories = getRealMemoryEntries();
    if (memoryCountEl) {
      const nounLabel = realMemories.length === 1 ? 'Memory' : 'Memories';
      memoryCountEl.textContent = `${realMemories.length} ${nounLabel}`;
    }

    let recalledCount = 0;
    let savedCount = 0;
    let assocCount = 0;
    let scoreSum = 0;
    const tagCounts = new Map();

    realMemories.forEach((memDatum) => {
      if (memDatum.action === 'saved') savedCount += 1;
      else if (memDatum.action === 'association') assocCount += 1;
      else recalledCount += 1;
      scoreSum += Number(memDatum.relevance || 0);
      (memDatum.tags || []).forEach((tagName) => {
        tagCounts.set(tagName, (tagCounts.get(tagName) || 0) + 1);
      });
    });

    if (memoryKpiRecalledEl) memoryKpiRecalledEl.textContent = String(recalledCount);
    if (memoryKpiSavedEl) memoryKpiSavedEl.textContent = String(savedCount);
    if (memoryKpiAssocEl) memoryKpiAssocEl.textContent = String(assocCount);
    if (memoryKpiScoreEl) {
      memoryKpiScoreEl.textContent =
        realMemories.length > 0 ? `${Math.round((scoreSum / realMemories.length) * 100)}%` : '—';
    }

    if (memoryQueryBarEl && memoryQueryTextEl) {
      if (lastMemorySearchQuery) {
        memoryQueryTextEl.textContent = lastMemorySearchQuery;
        memoryQueryTextEl.title = lastMemorySearchQuery;
        memoryQueryBarEl.classList.remove('hidden');
      } else {
        memoryQueryBarEl.classList.add('hidden');
      }
    }

    if (memoryTagBarEl) {
      if (activeMemoryTagFilter !== 'all' && !tagCounts.has(activeMemoryTagFilter)) {
        activeMemoryTagFilter = 'all';
      }
      const sortedTags = Array.from(tagCounts.entries())
        .sort((firstPair, secondPair) => secondPair[1] - firstPair[1])
        .slice(0, 8);
      if (sortedTags.length === 0) {
        memoryTagBarEl.classList.add('hidden');
        memoryTagBarEl.innerHTML = '';
      } else {
        memoryTagBarEl.classList.remove('hidden');
        memoryTagBarEl.innerHTML = '';
        const makePill = (labelText, filterKey, countVal) => {
          const pillBtn = document.createElement('button');
          pillBtn.type = 'button';
          pillBtn.className = `memory-tag-pill${activeMemoryTagFilter === filterKey ? ' active' : ''}`;
          pillBtn.textContent = countVal !== null ? `${labelText} (${countVal})` : labelText;
          pillBtn.addEventListener('click', () => {
            activeMemoryTagFilter = filterKey;
            renderMemoryInsights();
          });
          return pillBtn;
        };
        memoryTagBarEl.appendChild(makePill('All', 'all', realMemories.length));
        sortedTags.forEach(([tagName, tagCount]) => {
          memoryTagBarEl.appendChild(makePill(`#${tagName}`, tagName, tagCount));
        });
      }
    }

    if (!memoryCardsListEl) return;
    const filteredMemories =
      activeMemoryTagFilter === 'all'
        ? realMemories.slice()
        : realMemories.filter((memDatum) => (memDatum.tags || []).includes(activeMemoryTagFilter));

    if (filteredMemories.length === 0) {
      memoryCardsListEl.innerHTML =
        '<div class="empty-state">No memories recalled or saved in this session yet.</div>';
      return;
    }

    filteredMemories.sort((firstMem, secondMem) => {
      if (memorySortMode === 'recent') {
        if (secondMem.lastSeenAt !== firstMem.lastSeenAt) return secondMem.lastSeenAt - firstMem.lastSeenAt;
        return secondMem.relevance - firstMem.relevance;
      }
      if (secondMem.relevance !== firstMem.relevance) return secondMem.relevance - firstMem.relevance;
      if (secondMem.hits !== firstMem.hits) return secondMem.hits - firstMem.hits;
      return secondMem.lastSeenAt - firstMem.lastSeenAt;
    });

    memoryCardsListEl.innerHTML = '';
    filteredMemories.forEach((memDatum) => {
      const scorePct = Math.round(Number(memDatum.relevance || 0) * 100);
      const scoreClass = scoreClassForRelevance(Number(memDatum.relevance || 0));
      const actionLabel =
        memDatum.action === 'saved' ? 'SAVED' : memDatum.action === 'association' ? 'ASSOC' : 'RECALLED';

      const cardEl = document.createElement('div');
      cardEl.className = `memory-card ${memDatum.action}`;
      cardEl.addEventListener('click', () => openMemoryInspector(memDatum));

      const topEl = document.createElement('div');
      topEl.className = 'memory-card-top';

      const badgesEl = document.createElement('div');
      badgesEl.className = 'memory-card-badges';
      const typePill = document.createElement('span');
      typePill.className = 'memory-type-pill';
      typePill.textContent = actionLabel;
      badgesEl.appendChild(typePill);
      if (memDatum.hits > 1) {
        const hitsPill = document.createElement('span');
        hitsPill.className = 'memory-hits-pill';
        hitsPill.textContent = `${memDatum.hits}×`;
        badgesEl.appendChild(hitsPill);
      }

      const scoreEl = document.createElement('span');
      scoreEl.className = `memory-score-label ${scoreClass}`;
      scoreEl.textContent = `${scorePct}%`;

      topEl.appendChild(badgesEl);
      topEl.appendChild(scoreEl);

      const trackEl = document.createElement('div');
      trackEl.className = 'memory-score-track';
      const fillEl = document.createElement('div');
      fillEl.className = `memory-score-fill ${scoreClass}`;
      fillEl.style.width = `${Math.max(4, Math.min(100, scorePct))}%`;
      trackEl.appendChild(fillEl);

      const contentEl = document.createElement('div');
      contentEl.className = 'memory-card-content';
      contentEl.textContent = memDatum.content || memDatum.id;

      cardEl.appendChild(topEl);
      cardEl.appendChild(trackEl);
      cardEl.appendChild(contentEl);

      const tagsList = Array.isArray(memDatum.tags) ? memDatum.tags : [];
      if (tagsList.length > 0) {
        const tagsRowEl = document.createElement('div');
        tagsRowEl.className = 'memory-card-tags';
        tagsList.slice(0, 4).forEach((tagName) => {
          const tagChip = document.createElement('span');
          tagChip.className = 'memory-card-tag';
          tagChip.textContent = `#${tagName}`;
          tagsRowEl.appendChild(tagChip);
        });
        cardEl.appendChild(tagsRowEl);
      }

      memoryCardsListEl.appendChild(cardEl);
    });
  }

  function formatNebulaLabel(memDatum) {
    const cleanedContent = String(memDatum.content || '').replace(/\s+/g, ' ').trim();
    if (cleanedContent) {
      return cleanedContent.length > 14 ? `${cleanedContent.slice(0, 14)}…` : cleanedContent;
    }
    const rawId = String(memDatum.id || '');
    return rawId.length > 12 ? `${rawId.slice(0, 12)}…` : rawId;
  }

  function renderD3MemoryNebula() {
    if (typeof d3 === 'undefined') return;
    const svgEl = document.getElementById('memory-nebula');
    const tooltipEl = document.getElementById('memory-tooltip');
    if (!svgEl) return;

    const width = svgEl.clientWidth;
    const height = svgEl.clientHeight;
    if (!width || !height) return;

    const svg = d3.select(svgEl);
    svg.selectAll('*').remove();

    const realMemories = getRealMemoryEntries();
    if (realMemories.length === 0) {
      svg
        .append('text')
        .attr('x', width / 2)
        .attr('y', height / 2)
        .attr('text-anchor', 'middle')
        .attr('fill', '#64748b')
        .attr('font-size', '11px')
        .attr('font-family', 'monospace')
        .text('No real memories recalled or saved yet.');
      return;
    }

    // Bipartite Tag ↔ Memory cluster graph (prioritize shared/top hubs so compact view stays readable)
    const tagFrequency = new Map();
    realMemories.forEach((memDatum) => {
      const memTags = Array.isArray(memDatum.tags) ? memDatum.tags : [];
      memTags.forEach((tagName) => {
        tagFrequency.set(tagName, (tagFrequency.get(tagName) || 0) + 1);
      });
    });
    const maxHubs = width < 520 ? 6 : 12;
    const allowedTags = new Set(
      Array.from(tagFrequency.entries())
        .sort((firstPair, secondPair) => secondPair[1] - firstPair[1])
        .slice(0, maxHubs)
        .map(([tagName]) => tagName)
    );

    const hubMap = new Map();
    const graphLinks = [];
    const memoryNodes = realMemories.map((memDatum) => {
      const nodeRadius = Math.max(6, Math.min(12, 5 + Number(memDatum.relevance || 0.5) * 6));
      const memoryNode = {
        nodeId: `mem:${memDatum.id}`,
        kind: 'memory',
        radius: nodeRadius,
        memDatum,
        halfW: 36,
        halfH: 18,
        x: width / 2,
        y: height / 2,
      };
      const rawTags = Array.isArray(memDatum.tags) ? memDatum.tags : [];
      const selectedTags = rawTags.filter((tagName) => allowedTags.has(tagName)).slice(0, 2);
      const tagList =
        selectedTags.length > 0
          ? selectedTags
          : [memDatum.action === 'saved' ? 'saved' : memDatum.action === 'association' ? 'assoc' : 'recalled'];
      tagList.forEach((tagName) => {
        const hubId = `tag:${tagName}`;
        if (!hubMap.has(hubId)) {
          const hubLabel = `#${String(tagName).slice(0, 12)}`;
          hubMap.set(hubId, {
            nodeId: hubId,
            kind: 'hub',
            label: hubLabel,
            count: 0,
            radius: 18,
            halfW: hubLabel.length * 3.6 + 12,
            halfH: 14,
            x: width / 2,
            y: height / 2,
          });
        }
        hubMap.get(hubId).count += 1;
        graphLinks.push({ source: hubId, target: memoryNode.nodeId });
      });
      return memoryNode;
    });

    const allNodes = [...Array.from(hubMap.values()), ...memoryNodes];
    const clusterSim = d3
      .forceSimulation(allNodes)
      .force(
        'link',
        d3
          .forceLink(graphLinks)
          .id((nodeDatum) => nodeDatum.nodeId)
          .distance(68)
          .strength(0.65)
      )
      .force('charge', d3.forceManyBody().strength(-190))
      .force('center', d3.forceCenter(width / 2, height / 2))
      .force('x', d3.forceX(width / 2).strength(0.08))
      .force('y', d3.forceY(height / 2).strength(0.08))
      .force(
        'collide',
        d3
          .forceCollide()
          .radius((nodeDatum) => (nodeDatum.kind === 'hub' ? nodeDatum.halfW + 6 : nodeDatum.radius + 26))
          .iterations(3)
      )
      .stop();

    const clampNode = (nodeDatum) => {
      const boundX = Math.max(nodeDatum.halfW + 6, 36);
      const boundY = Math.max(nodeDatum.halfH + 8, 22);
      nodeDatum.x = Math.max(boundX, Math.min(width - boundX, nodeDatum.x));
      nodeDatum.y = Math.max(boundY, Math.min(height - boundY, nodeDatum.y));
    };

    for (let tickIndex = 0; tickIndex < 140; tickIndex++) {
      clusterSim.tick();
      allNodes.forEach(clampNode);
    }

    // Pairwise box separation so tag pills and memory labels never overlap.
    for (let passIndex = 0; passIndex < 20; passIndex++) {
      for (let firstIndex = 0; firstIndex < allNodes.length; firstIndex++) {
        for (let secondIndex = firstIndex + 1; secondIndex < allNodes.length; secondIndex++) {
          const nodeFirst = allNodes[firstIndex];
          const nodeSecond = allNodes[secondIndex];
          const deltaX = nodeSecond.x - nodeFirst.x;
          const deltaY = nodeSecond.y - nodeFirst.y;
          const overlapX = nodeFirst.halfW + nodeSecond.halfW - Math.abs(deltaX);
          const overlapY = nodeFirst.halfH + nodeSecond.halfH - Math.abs(deltaY);
          if (overlapX > 0 && overlapY > 0) {
            if (overlapY <= overlapX || Math.abs(deltaX) < 6) {
              const pushY = (deltaY >= 0 ? 1 : -1) * (overlapY / 2 + 1);
              nodeFirst.y -= pushY;
              nodeSecond.y += pushY;
            } else {
              const pushX = (deltaX >= 0 ? 1 : -1) * (overlapX / 2 + 1);
              nodeFirst.x -= pushX;
              nodeSecond.x += pushX;
            }
          }
        }
      }
      allNodes.forEach(clampNode);
    }

    const linkSelection = svg
      .append('g')
      .selectAll('line')
      .data(graphLinks)
      .enter()
      .append('line')
      .attr('x1', (linkDatum) => linkDatum.source.x)
      .attr('y1', (linkDatum) => linkDatum.source.y)
      .attr('x2', (linkDatum) => linkDatum.target.x)
      .attr('y2', (linkDatum) => linkDatum.target.y)
      .attr('stroke', 'rgba(148, 163, 184, 0.22)')
      .attr('stroke-width', 1.2);

    const hubGroups = svg
      .append('g')
      .selectAll('g')
      .data(Array.from(hubMap.values()))
      .enter()
      .append('g')
      .attr('transform', (hubDatum) => `translate(${hubDatum.x},${hubDatum.y})`)
      .style('cursor', 'pointer')
      .on('mouseenter', (_mouseEvent, hubDatum) => {
        linkSelection
          .attr('stroke', (linkDatum) =>
            linkDatum.source.nodeId === hubDatum.nodeId
              ? 'rgba(99, 155, 255, 0.85)'
              : 'rgba(148, 163, 184, 0.1)'
          )
          .attr('stroke-width', (linkDatum) => (linkDatum.source.nodeId === hubDatum.nodeId ? 2 : 1));
      })
      .on('mouseleave', () => {
        linkSelection.attr('stroke', 'rgba(148, 163, 184, 0.22)').attr('stroke-width', 1.2);
      })
      .on('click', (_clickEvent, hubDatum) => {
        const bareTag = hubDatum.nodeId.slice(4);
        activeMemoryTagFilter = bareTag;
        if (memoryTabsEl) {
          const insightsBtn = memoryTabsEl.querySelector('[data-tab="insights"]');
          if (insightsBtn) insightsBtn.click();
        }
        renderMemoryInsights();
      });

    hubGroups
      .append('rect')
      .attr('x', (hubDatum) => -(hubDatum.label.length * 3.4 + 10))
      .attr('y', -10)
      .attr('width', (hubDatum) => hubDatum.label.length * 6.8 + 20)
      .attr('height', 20)
      .attr('rx', 10)
      .attr('fill', '#171721')
      .attr('stroke', 'rgba(99, 155, 255, 0.45)')
      .attr('stroke-width', 1);

    hubGroups
      .append('text')
      .text((hubDatum) => hubDatum.label)
      .attr('text-anchor', 'middle')
      .attr('y', 3)
      .attr('fill', '#93c5fd')
      .attr('font-size', '9px')
      .attr('font-family', 'monospace');

    const memGroups = svg
      .append('g')
      .selectAll('g')
      .data(memoryNodes)
      .enter()
      .append('g')
      .attr('transform', (nodeDatum) => `translate(${nodeDatum.x},${nodeDatum.y})`)
      .style('cursor', 'pointer')
      .on('mouseenter', (mouseEvent, nodeDatum) => {
        const memDatum = nodeDatum.memDatum;
        if (!tooltipEl) return;
        const scorePct = Math.round(Number(memDatum.relevance || 0) * 100);
        const hitsText = memDatum.hits > 1 ? ` · ${memDatum.hits}×` : '';
        tooltipEl.textContent = `[${memDatum.action.toUpperCase()} · ${scorePct}%${hitsText}] ${memDatum.content}`;
        tooltipEl.classList.remove('hidden');
        tooltipEl.style.left = `${Math.min(width - 240, Math.max(8, mouseEvent.offsetX + 12))}px`;
        tooltipEl.style.top = `${Math.max(8, mouseEvent.offsetY - 12)}px`;
      })
      .on('mouseleave', () => {
        if (tooltipEl) tooltipEl.classList.add('hidden');
      })
      .on('click', (_clickEvent, nodeDatum) => {
        openMemoryInspector(nodeDatum.memDatum);
      });

    memGroups
      .append('circle')
      .attr('r', (nodeDatum) => nodeDatum.radius)
      .attr('fill', (nodeDatum) => {
        const actionName = nodeDatum.memDatum.action;
        if (actionName === 'saved') return '#639bff';
        if (actionName === 'association') return '#fbbf24';
        return '#a78bfa';
      })
      .attr('stroke', '#e2e8f0')
      .attr('stroke-width', 1)
      .attr('opacity', 0.92);

    memGroups
      .append('text')
      .text((nodeDatum) => formatNebulaLabel(nodeDatum.memDatum))
      .attr('text-anchor', 'middle')
      .attr('x', 0)
      .attr('y', (nodeDatum) => nodeDatum.radius + 11)
      .attr('fill', '#cbd5e1')
      .attr('font-size', '8.5px')
      .attr('font-family', 'monospace')
      .style('paint-order', 'stroke')
      .style('stroke', '#111115')
      .style('stroke-width', '3px')
      .style('stroke-linejoin', 'round');
  }

  if (memoryTabsEl) {
    memoryTabsEl.addEventListener('click', (clickEvent) => {
      const tabBtn = clickEvent.target.closest('.tab-btn');
      if (!tabBtn) return;
      memoryTabsEl.querySelectorAll('.tab-btn').forEach((btn) => btn.classList.remove('active'));
      tabBtn.classList.add('active');
      const selectedTab = tabBtn.dataset.tab;
      const showGraph = selectedTab === 'graph';
      if (memoryInsightsViewEl) memoryInsightsViewEl.classList.toggle('hidden', showGraph);
      if (memoryGraphViewEl) memoryGraphViewEl.classList.toggle('hidden', !showGraph);
      if (memorySortBtnEl) memorySortBtnEl.classList.toggle('hidden', showGraph);
      if (showGraph) renderD3MemoryNebula();
    });
  }

  if (memorySortBtnEl) {
    memorySortBtnEl.addEventListener('click', () => {
      memorySortMode = memorySortMode === 'score' ? 'recent' : 'score';
      memorySortBtnEl.textContent = memorySortMode === 'score' ? 'Score ↓' : 'Recent ↓';
      renderMemoryInsights();
    });
  }

  if (memoryBrowseBtnEl) {
    memoryBrowseBtnEl.addEventListener('click', () => openMemoryViewer());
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

  // Sidebar primer panel, TUI parity: project name, scout coverage bar with
  // scouted/scouting counts, stale count, manifest tokens. The tracked-file
  // manifest lives in the Files inspector, so it is not duplicated here.
  function formatTokenSize(tokenCount) {
    if (tokenCount >= 1000) {
      let value = (tokenCount / 1000).toFixed(1);
      if (value.endsWith('.0')) value = value.slice(0, -2);
      return `${value}k`;
    }
    return String(tokenCount);
  }

  function renderSidebarPrimer() {
    const trackedPaths = Object.keys(trackedFiles);
    if (sidebarPrimerCountEl) sidebarPrimerCountEl.textContent = String(trackedPaths.length);
    const stats = primerInfo && primerInfo.stats ? primerInfo.stats : null;
    if (sidebarPrimerValEl) {
      sidebarPrimerValEl.textContent = stats
        ? stats.project_name || 'Project Primer'
        : primerInfo
          ? primerInfo.content
          : 'No primer loaded';
      sidebarPrimerValEl.title = sidebarPrimerValEl.textContent;
    }
    if (!sidebarPrimerFilesEl) return;
    sidebarPrimerFilesEl.innerHTML = '';
    if (!stats) {
      if (!primerInfo) {
        const hintEl = document.createElement('div');
        hintEl.className = 'sidebar-primer-fact dim';
        hintEl.textContent = 'Created automatically on the first file edit.';
        sidebarPrimerFilesEl.appendChild(hintEl);
      }
      return;
    }
    const coverageEl = document.createElement('div');
    coverageEl.className = 'sidebar-primer-fact';
    if (stats.file_count === 0) {
      coverageEl.textContent = '0 files tracked';
      coverageEl.classList.add('dim');
    } else {
      const doneCount = stats.summarised_count || 0;
      const totalCount = stats.file_count;
      const isComplete = doneCount >= totalCount;
      const filledCount = Math.floor((Math.min(doneCount, totalCount) * 10) / totalCount);
      const barEl = document.createElement('span');
      barEl.className = isComplete ? 'sidebar-primer-bar' : 'sidebar-primer-bar partial';
      barEl.textContent = '█'.repeat(filledCount) + '░'.repeat(10 - filledCount);
      const countEl = document.createElement('span');
      countEl.className = isComplete ? 'done' : 'warn';
      countEl.textContent = isComplete
        ? `${totalCount} scouted`
        : `${doneCount}/${totalCount} scouting…`;
      coverageEl.appendChild(barEl);
      coverageEl.appendChild(document.createTextNode(' '));
      coverageEl.appendChild(countEl);
    }
    sidebarPrimerFilesEl.appendChild(coverageEl);
    if (stats.stale_count > 0) {
      const staleEl = document.createElement('div');
      staleEl.className = 'sidebar-primer-fact warn';
      staleEl.textContent = `${stats.stale_count} changed`;
      sidebarPrimerFilesEl.appendChild(staleEl);
    }
    if (stats.manifest_tokens > 0) {
      const tokensEl = document.createElement('div');
      tokensEl.className = 'sidebar-primer-fact dim';
      tokensEl.textContent = `${formatTokenSize(stats.manifest_tokens)} tokens`;
      sidebarPrimerFilesEl.appendChild(tokensEl);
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
  function closeInspectorDrawer() {
    activeInspectorMemoryId = '';
    if (drawerEl) drawerEl.classList.add('hidden');
  }

  if (drawerCloseBtn) {
    drawerCloseBtn.addEventListener('click', closeInspectorDrawer);
  }

  function safeJsonStringify(rawValue, indentSpaces) {
    try {
      return JSON.stringify(rawValue, null, indentSpaces);
    } catch (_stringifyErr) {
      return String(rawValue);
    }
  }

  function tryParseJsonValue(rawValue) {
    if (rawValue !== null && typeof rawValue === 'object') {
      return { ok: true, value: rawValue };
    }
    if (typeof rawValue !== 'string') {
      return { ok: false, value: rawValue };
    }
    const trimmed = rawValue.trim();
    if (!trimmed) {
      return { ok: false, value: rawValue };
    }
    if (
      !trimmed.startsWith('{') &&
      !trimmed.startsWith('[') &&
      !trimmed.startsWith('"')
    ) {
      return { ok: false, value: rawValue };
    }
    try {
      let parsedValue = JSON.parse(trimmed);
      if (typeof parsedValue === 'string') {
        const innerTrimmed = parsedValue.trim();
        if (innerTrimmed.startsWith('{') || innerTrimmed.startsWith('[')) {
          try {
            parsedValue = JSON.parse(innerTrimmed);
          } catch (_innerErr) {
            // Keep first-level parsed string.
          }
        }
      }
      if (parsedValue !== null && typeof parsedValue === 'object') {
        return { ok: true, value: parsedValue };
      }
      return { ok: false, value: rawValue };
    } catch (_parseErr) {
      return { ok: false, value: rawValue };
    }
  }

  function formatJsonIfPossible(rawString) {
    const parsedResult = tryParseJsonValue(rawString);
    if (parsedResult.ok) {
      return safeJsonStringify(parsedResult.value, 2);
    }
    return rawString ? String(rawString) : '';
  }

  function copyPlainTextWithButtonFeedback(buttonEl, textValue) {
    const markCopied = () => {
      const originalLabel = buttonEl.dataset.originalLabel || buttonEl.textContent;
      buttonEl.dataset.originalLabel = originalLabel;
      buttonEl.classList.add('copied');
      buttonEl.textContent = 'Copied';
      setTimeout(() => {
        buttonEl.classList.remove('copied');
        buttonEl.textContent = originalLabel;
      }, 1400);
    };
    if (navigator.clipboard && typeof navigator.clipboard.writeText === 'function') {
      navigator.clipboard.writeText(textValue).then(markCopied).catch(() => {});
      return;
    }
    const tempArea = document.createElement('textarea');
    tempArea.value = textValue;
    tempArea.style.position = 'fixed';
    tempArea.style.opacity = '0';
    document.body.appendChild(tempArea);
    tempArea.select();
    try {
      document.execCommand('copy');
      markCopied();
    } catch (_copyErr) {
      // Ignore clipboard failure.
    }
    tempArea.remove();
  }

  function buildJsonSummaryText(jsonValue) {
    if (Array.isArray(jsonValue)) {
      return `${jsonValue.length} item${jsonValue.length === 1 ? '' : 's'}`;
    }
    const objectKeys = Object.keys(jsonValue);
    if (objectKeys.length === 0) return 'empty';
    const previewKeys = objectKeys.slice(0, 3).join(', ');
    const suffix = objectKeys.length > 3 ? ', …' : '';
    return `${objectKeys.length} key${objectKeys.length === 1 ? '' : 's'}: ${previewKeys}${suffix}`;
  }

  function buildJsonNodeElement(nodeValue, keyLabel, depthLevel, defaultOpenDepth) {
    const hasKey = keyLabel !== null && keyLabel !== undefined;
    if (nodeValue !== null && typeof nodeValue === 'object') {
      const isArray = Array.isArray(nodeValue);
      const openBracket = isArray ? '[' : '{';
      const closeBracket = isArray ? ']' : '}';
      const entries = isArray
        ? nodeValue.map((itemVal, itemIdx) => [String(itemIdx), itemVal])
        : Object.entries(nodeValue);

      if (entries.length === 0) {
        const emptyRow = document.createElement('div');
        emptyRow.className = 'json-row';
        if (hasKey) {
          const keySpan = document.createElement('span');
          keySpan.className = 'json-key';
          keySpan.textContent = `"${keyLabel}"`;
          const colonSpan = document.createElement('span');
          colonSpan.className = 'json-punct';
          colonSpan.textContent = ':';
          emptyRow.append(keySpan, colonSpan);
        }
        const punctSpan = document.createElement('span');
        punctSpan.className = 'json-punct';
        punctSpan.textContent = `${openBracket}${closeBracket}`;
        emptyRow.appendChild(punctSpan);
        return emptyRow;
      }

      const detailsEl = document.createElement('details');
      detailsEl.className = 'json-node';
      detailsEl.open = depthLevel < defaultOpenDepth;

      const summaryEl = document.createElement('summary');
      const caretEl = document.createElement('span');
      caretEl.className = 'json-caret';
      caretEl.textContent = '▸';
      summaryEl.appendChild(caretEl);

      if (hasKey) {
        const keySpan = document.createElement('span');
        keySpan.className = 'json-key';
        keySpan.textContent = isArray && /^\d+$/.test(keyLabel) ? keyLabel : `"${keyLabel}"`;
        const colonSpan = document.createElement('span');
        colonSpan.className = 'json-punct';
        colonSpan.textContent = ':';
        summaryEl.append(keySpan, colonSpan);
      }

      const openSpan = document.createElement('span');
      openSpan.className = 'json-punct';
      openSpan.textContent = openBracket;
      summaryEl.appendChild(openSpan);

      const previewSpan = document.createElement('span');
      previewSpan.className = 'json-collapsed-preview json-summary';
      previewSpan.textContent = `${buildJsonSummaryText(nodeValue)} ${closeBracket}`;
      summaryEl.appendChild(previewSpan);

      const childrenWrap = document.createElement('div');
      childrenWrap.className = 'json-children';
      entries.forEach(([childKey, childValue]) => {
        childrenWrap.appendChild(
          buildJsonNodeElement(childValue, isArray ? null : childKey, depthLevel + 1, defaultOpenDepth)
        );
      });

      const closeLine = document.createElement('div');
      closeLine.className = 'json-close-line';
      closeLine.textContent = closeBracket;

      detailsEl.append(summaryEl, childrenWrap, closeLine);
      return detailsEl;
    }

    const rowEl = document.createElement('div');
    rowEl.className = 'json-row';
    if (hasKey) {
      const keySpan = document.createElement('span');
      keySpan.className = 'json-key';
      keySpan.textContent = `"${keyLabel}"`;
      const colonSpan = document.createElement('span');
      colonSpan.className = 'json-punct';
      colonSpan.textContent = ':';
      rowEl.append(keySpan, colonSpan);
    }

    const valueSpan = document.createElement('span');
    if (nodeValue === null) {
      valueSpan.className = 'json-null';
      valueSpan.textContent = 'null';
      rowEl.appendChild(valueSpan);
    } else if (typeof nodeValue === 'boolean') {
      valueSpan.className = 'json-bool';
      valueSpan.textContent = String(nodeValue);
      rowEl.appendChild(valueSpan);
    } else if (typeof nodeValue === 'number') {
      valueSpan.className = 'json-num';
      valueSpan.textContent = String(nodeValue);
      rowEl.appendChild(valueSpan);
    } else {
      const stringText = String(nodeValue);
      valueSpan.className = 'json-str';
      const maxInlineLength = 220;
      if (stringText.length > maxInlineLength) {
        let isExpanded = false;
        const previewText = `${stringText.slice(0, 180)}…`;
        valueSpan.textContent = safeJsonStringify(previewText);
        const toggleBtn = document.createElement('button');
        toggleBtn.type = 'button';
        toggleBtn.className = 'json-str-toggle';
        toggleBtn.textContent = `Show all (${stringText.length} chars)`;
        toggleBtn.addEventListener('click', (clickEvent) => {
          clickEvent.stopPropagation();
          isExpanded = !isExpanded;
          valueSpan.textContent = safeJsonStringify(isExpanded ? stringText : previewText);
          toggleBtn.textContent = isExpanded ? 'Collapse' : `Show all (${stringText.length} chars)`;
        });
        rowEl.append(valueSpan, toggleBtn);
      } else {
        valueSpan.textContent = safeJsonStringify(stringText);
        rowEl.appendChild(valueSpan);
      }
    }
    return rowEl;
  }

  function createJsonTreeView(parsedValue, optionsObj = {}) {
    const defaultOpenDepth = typeof optionsObj.defaultOpenDepth === 'number' ? optionsObj.defaultOpenDepth : 2;
    const showToolbar = optionsObj.showToolbar !== false;

    const blockEl = document.createElement('div');
    blockEl.className = 'json-block';

    const treeEl = document.createElement('div');
    treeEl.className = 'json-tree';
    treeEl.appendChild(buildJsonNodeElement(parsedValue, null, 0, defaultOpenDepth));

    if (showToolbar) {
      const toolbarEl = document.createElement('div');
      toolbarEl.className = 'json-toolbar';

      const metaEl = document.createElement('span');
      metaEl.className = 'json-toolbar-meta';
      metaEl.textContent = buildJsonSummaryText(parsedValue);

      const actionsEl = document.createElement('div');
      actionsEl.className = 'json-toolbar-actions';

      const expandBtn = document.createElement('button');
      expandBtn.type = 'button';
      expandBtn.className = 'json-tool-btn';
      expandBtn.textContent = 'Expand';
      expandBtn.addEventListener('click', () => {
        treeEl.querySelectorAll('details.json-node').forEach((detailsNode) => {
          detailsNode.open = true;
        });
      });

      const collapseBtn = document.createElement('button');
      collapseBtn.type = 'button';
      collapseBtn.className = 'json-tool-btn';
      collapseBtn.textContent = 'Collapse';
      collapseBtn.addEventListener('click', () => {
        treeEl.querySelectorAll('details.json-node').forEach((detailsNode) => {
          detailsNode.open = false;
        });
      });

      const copyBtn = document.createElement('button');
      copyBtn.type = 'button';
      copyBtn.className = 'json-tool-btn';
      copyBtn.textContent = 'Copy JSON';
      copyBtn.addEventListener('click', () => {
        copyPlainTextWithButtonFeedback(copyBtn, safeJsonStringify(parsedValue, 2));
      });

      actionsEl.append(expandBtn, collapseBtn, copyBtn);
      toolbarEl.append(metaEl, actionsEl);
      blockEl.appendChild(toolbarEl);
    }

    blockEl.appendChild(treeEl);
    return blockEl;
  }

  function renderDrawerMetaPills(pillEntries) {
    if (!drawerMetaEl) return;
    drawerMetaEl.innerHTML = '';
    pillEntries.forEach((pillSpec) => {
      if (!pillSpec || !pillSpec.text) return;
      const pillEl = document.createElement('span');
      pillEl.className = `drawer-meta-pill${pillSpec.variant ? ` ${pillSpec.variant}` : ''}`;
      pillEl.textContent = pillSpec.text;
      drawerMetaEl.appendChild(pillEl);
    });
  }

  function createDrawerSection({ title, badgeText = '', contentEl, defaultOpen = true, rawCopyText = '' }) {
    const detailsEl = document.createElement('details');
    detailsEl.className = 'drawer-section';
    detailsEl.open = defaultOpen;

    const summaryEl = document.createElement('summary');
    summaryEl.className = 'drawer-section-header';

    const leftEl = document.createElement('span');
    leftEl.className = 'drawer-section-left';
    const caretEl = document.createElement('span');
    caretEl.className = 'drawer-section-caret';
    caretEl.textContent = '▸';
    const titleEl = document.createElement('span');
    titleEl.className = 'drawer-section-title';
    titleEl.textContent = title;
    leftEl.append(caretEl, titleEl);

    if (badgeText) {
      const badgeEl = document.createElement('span');
      badgeEl.className = 'drawer-section-badge';
      badgeEl.textContent = badgeText;
      leftEl.appendChild(badgeEl);
    }

    summaryEl.appendChild(leftEl);

    if (rawCopyText) {
      const copyBtn = document.createElement('button');
      copyBtn.type = 'button';
      copyBtn.className = 'json-tool-btn';
      copyBtn.textContent = 'Copy';
      copyBtn.addEventListener('click', (clickEvent) => {
        clickEvent.preventDefault();
        clickEvent.stopPropagation();
        copyPlainTextWithButtonFeedback(copyBtn, rawCopyText);
      });
      summaryEl.appendChild(copyBtn);
    }

    const contentWrap = document.createElement('div');
    contentWrap.className = 'drawer-section-content';
    contentWrap.appendChild(contentEl);

    detailsEl.append(summaryEl, contentWrap);
    return detailsEl;
  }

  function buildInspectorPayloadElement(rawValue, defaultOpenDepth = 2) {
    const parsedResult = tryParseJsonValue(rawValue);
    if (parsedResult.ok) {
      return {
        element: createJsonTreeView(parsedResult.value, { defaultOpenDepth }),
        badgeText: `JSON · ${buildJsonSummaryText(parsedResult.value)}`,
        copyText: safeJsonStringify(parsedResult.value, 2),
      };
    }
    const textValue = String(rawValue || '');
    const preEl = document.createElement('pre');
    preEl.className = 'code-block';
    preEl.textContent = textValue;
    return {
      element: preEl,
      badgeText: `${textValue.length.toLocaleString()} chars`,
      copyText: textValue,
    };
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
    activeInspectorMemoryId = '';
    drawerBadgeEl.textContent = (execItem.kind || 'TOOL').toUpperCase();
    drawerTitleEl.textContent = execItem.name;

    const statusName = String(execItem.status || 'unknown');
    const statusVariant =
      statusName === 'success'
        ? 'meta-success'
        : statusName === 'error'
          ? 'meta-error'
          : statusName === 'running'
            ? 'meta-running'
            : '';
    const metaPills = [
      { text: `status: ${statusName}`, variant: statusVariant },
      execItem.id ? { text: `id: ${String(execItem.id).slice(0, 14)}` } : null,
      execItem.duration_seconds !== null && execItem.duration_seconds !== undefined
        ? { text: `${execItem.duration_seconds}s` }
        : null,
    ].filter(Boolean);
    renderDrawerMetaPills(metaPills);

    drawerBodyEl.innerHTML = '';
    let renderedCount = 0;

    if (execItem.arguments) {
      const builtArgs = buildInspectorPayloadElement(execItem.arguments, 2);
      drawerBodyEl.appendChild(
        createDrawerSection({
          title: 'Arguments',
          badgeText: builtArgs.badgeText,
          contentEl: builtArgs.element,
          defaultOpen: true,
          rawCopyText: builtArgs.copyText,
        })
      );
      renderedCount += 1;
    }

    if (execItem.diff) {
      const lineCount = String(execItem.diff).split('\n').length;
      drawerBodyEl.appendChild(
        createDrawerSection({
          title: 'Unified Diff',
          badgeText: `${lineCount} lines`,
          contentEl: createColoredDiffBlock(execItem.diff),
          defaultOpen: true,
          rawCopyText: String(execItem.diff),
        })
      );
      renderedCount += 1;
    }

    if (execItem.output) {
      const builtOut = buildInspectorPayloadElement(execItem.output, 2);
      drawerBodyEl.appendChild(
        createDrawerSection({
          title: 'Output',
          badgeText: builtOut.badgeText,
          contentEl: builtOut.element,
          defaultOpen: true,
          rawCopyText: builtOut.copyText,
        })
      );
      renderedCount += 1;
    }

    if (renderedCount === 0) {
      const builtRaw = buildInspectorPayloadElement(execItem, 2);
      drawerBodyEl.appendChild(
        createDrawerSection({
          title: 'Execution Record',
          badgeText: builtRaw.badgeText,
          contentEl: builtRaw.element,
          defaultOpen: true,
          rawCopyText: builtRaw.copyText,
        })
      );
    }

    drawerEl.classList.remove('hidden');
  }

  function openFileInspector(filePath, actionType, detailRecord) {
    if (!drawerEl) return;
    activeInspectorMemoryId = '';
    drawerBadgeEl.textContent = actionType.toUpperCase();
    drawerTitleEl.textContent = filePath;
    renderDrawerMetaPills([
      { text: `touches: ${detailRecord.touch_count || 1}` },
      { text: `tool: ${detailRecord.tool_name || 'filesystem'}` },
    ]);

    drawerBodyEl.innerHTML = '';
    if (detailRecord.diff) {
      const lineCount = String(detailRecord.diff).split('\n').length;
      drawerBodyEl.appendChild(
        createDrawerSection({
          title: 'Latest Diff',
          badgeText: `${lineCount} lines`,
          contentEl: createColoredDiffBlock(detailRecord.diff),
          defaultOpen: true,
          rawCopyText: String(detailRecord.diff),
        })
      );
    } else {
      const builtDetail = buildInspectorPayloadElement(
        detailRecord && Object.keys(detailRecord).length > 0
          ? detailRecord
          : `File ${filePath} was ${actionType} during this session.`,
        2
      );
      drawerBodyEl.appendChild(
        createDrawerSection({
          title: 'Details',
          badgeText: builtDetail.badgeText,
          contentEl: builtDetail.element,
          defaultOpen: true,
          rawCopyText: builtDetail.copyText,
        })
      );
    }
    drawerEl.classList.remove('hidden');
  }

  const memoryFullCache = new Map();
  let activeInspectorMemoryId = '';

  async function fetchFullMemoryRecord(memoryId) {
    if (!memoryId) return null;
    if (memoryFullCache.has(memoryId)) return memoryFullCache.get(memoryId);
    try {
      const directResp = await fetch(`/api/memories/${encodeURIComponent(memoryId)}`, { cache: 'no-store' });
      if (directResp.ok) {
        const directPayload = await directResp.json();
        if (directPayload && directPayload.memory) {
          memoryFullCache.set(memoryId, directPayload.memory);
          return directPayload.memory;
        }
      }
      if (directResp.status === 404 || directResp.status === 405) {
        // Fallback for pre-restart server without GET /api/memories/{id}
        const listResp = await fetch('/api/memories?query=&limit=200', { cache: 'no-store' });
        if (listResp.ok) {
          const listPayload = await listResp.json();
          const candidates = Array.isArray(listPayload.memories) ? listPayload.memories : [];
          const matchedRecord = candidates.find(
            (entry) => entry && entry.id && (entry.id === memoryId || entry.id.startsWith(memoryId))
          );
          if (matchedRecord) {
            memoryFullCache.set(memoryId, matchedRecord);
            return matchedRecord;
          }
        }
      }
    } catch (_lookupError) {
      // Fall back to already-rendered snippet.
    }
    return null;
  }

  function renderMemoryInspectorContents(fullRecord, isLoadingFull) {
    if (!drawerEl) return;
    const actionLabel = String(fullRecord.action || 'stored').toUpperCase();
    drawerBadgeEl.textContent = `MEMORY (${actionLabel})`;
    drawerTitleEl.textContent = fullRecord.id || 'memory';

    const metaPills = [];
    if (typeof fullRecord.relevance === 'number' && Number.isFinite(fullRecord.relevance)) {
      const scorePct = Math.round(fullRecord.relevance * 100);
      metaPills.push({
        text: `match: ${scorePct}%`,
        variant: scorePct >= 80 ? 'meta-success' : scorePct >= 60 ? 'meta-running' : '',
      });
    }
    if (fullRecord.source) metaPills.push({ text: `source: ${fullRecord.source}` });
    if (fullRecord.project_id) {
      const projectLabel = fullRecord.project_id === 'global' ? 'global' : String(fullRecord.project_id).slice(0, 12);
      metaPills.push({ text: `project: ${projectLabel}` });
    }
    if (fullRecord.created_at) {
      metaPills.push({ text: `created: ${String(fullRecord.created_at).slice(0, 19).replace('T', ' ')}` });
    }
    if (fullRecord.hits && fullRecord.hits > 1) metaPills.push({ text: `hits: ${fullRecord.hits}×` });
    if (fullRecord.tags && fullRecord.tags.length > 0) {
      metaPills.push({ text: `tags: ${fullRecord.tags.join(', ')}` });
    }
    if (fullRecord.query) metaPills.push({ text: `query: ${fullRecord.query}` });
    if (isLoadingFull) metaPills.push({ text: 'loading full…', variant: 'meta-running' });
    renderDrawerMetaPills(metaPills);

    drawerBodyEl.innerHTML = '';
    const fullText = String(fullRecord.content || '');
    const parsedContent = tryParseJsonValue(fullText);
    if (parsedContent.ok) {
      drawerBodyEl.appendChild(
        createDrawerSection({
          title: 'Full Content',
          badgeText: `JSON · ${buildJsonSummaryText(parsedContent.value)}`,
          contentEl: createJsonTreeView(parsedContent.value, { defaultOpenDepth: 2 }),
          defaultOpen: true,
          rawCopyText: safeJsonStringify(parsedContent.value, 2),
        })
      );
    } else {
      const markdownDiv = document.createElement('div');
      markdownDiv.className = 'drawer-markdown';
      markdownDiv.innerHTML = renderMarkdown(fullText);
      drawerBodyEl.appendChild(
        createDrawerSection({
          title: 'Full Content',
          badgeText: `${fullText.length.toLocaleString()} chars`,
          contentEl: markdownDiv,
          defaultOpen: true,
          rawCopyText: fullText,
        })
      );
    }

    if (fullRecord.summary && String(fullRecord.summary).trim() && String(fullRecord.summary).trim() !== fullText.trim()) {
      const summaryPre = document.createElement('pre');
      summaryPre.className = 'code-block';
      summaryPre.textContent = String(fullRecord.summary);
      drawerBodyEl.appendChild(
        createDrawerSection({
          title: 'Summary',
          badgeText: `${String(fullRecord.summary).length} chars`,
          contentEl: summaryPre,
          defaultOpen: false,
          rawCopyText: String(fullRecord.summary),
        })
      );
    }

    const recordForTree = { ...fullRecord };
    delete recordForTree._fullLoaded;
    drawerBodyEl.appendChild(
      createDrawerSection({
        title: 'Raw Record',
        badgeText: `JSON · ${buildJsonSummaryText(recordForTree)}`,
        contentEl: createJsonTreeView(recordForTree, { defaultOpenDepth: 2 }),
        defaultOpen: false,
        rawCopyText: safeJsonStringify(recordForTree, 2),
      })
    );
  }

  function openMemoryInspector(memDatum) {
    if (!drawerEl || !memDatum) return;
    const memoryId = String(memDatum.id || '');
    activeInspectorMemoryId = memoryId;

    const cachedFull = memoryFullCache.get(memoryId);
    const shouldFetchFull = Boolean(
      memoryId && !memDatum.isSynthetic && !memDatum._fullLoaded && !cachedFull
    );
    const initialRecord = cachedFull
      ? {
          ...memDatum,
          ...cachedFull,
          content: cachedFull.content || memDatum.content,
          tags:
            Array.isArray(cachedFull.tags) && cachedFull.tags.length > 0
              ? cachedFull.tags
              : memDatum.tags || [],
          _fullLoaded: true,
        }
      : { ...memDatum };

    renderMemoryInspectorContents(initialRecord, shouldFetchFull);
    drawerEl.classList.remove('hidden');

    if (shouldFetchFull) {
      fetchFullMemoryRecord(memoryId).then((fetchedRecord) => {
        if (activeInspectorMemoryId !== memoryId || !drawerEl || drawerEl.classList.contains('hidden')) return;
        if (!fetchedRecord) {
          renderMemoryInspectorContents(initialRecord, false);
          return;
        }
        const mergedRecord = {
          ...initialRecord,
          ...fetchedRecord,
          content: fetchedRecord.content || initialRecord.content,
          tags:
            Array.isArray(fetchedRecord.tags) && fetchedRecord.tags.length > 0
              ? fetchedRecord.tags
              : initialRecord.tags || [],
          _fullLoaded: true,
        };
        renderMemoryInspectorContents(mergedRecord, false);
      });
    }
  }

  function openNodeInspector(nodeDatum) {
    if (!drawerEl) return;
    activeInspectorMemoryId = '';
    drawerBadgeEl.textContent = (nodeDatum.kind || 'NODE').toUpperCase();
    drawerTitleEl.textContent = nodeDatum.name;
    renderDrawerMetaPills([
      {
        text: `status: ${nodeDatum.status}`,
        variant:
          nodeDatum.status === 'executing' || nodeDatum.status === 'active'
            ? 'meta-success'
            : nodeDatum.status === 'error'
              ? 'meta-error'
              : '',
      },
      { text: `calls: ${nodeDatum.calls || 0}` },
    ]);

    drawerBodyEl.innerHTML = '';
    const builtTask = buildInspectorPayloadElement(nodeDatum.task || 'Idle', 2);
    drawerBodyEl.appendChild(
      createDrawerSection({
        title: 'Task',
        badgeText: builtTask.badgeText,
        contentEl: builtTask.element,
        defaultOpen: true,
        rawCopyText: builtTask.copyText,
      })
    );
    drawerBodyEl.appendChild(
      createDrawerSection({
        title: 'Node Data',
        badgeText: `JSON · ${buildJsonSummaryText(nodeDatum)}`,
        contentEl: createJsonTreeView(nodeDatum, { defaultOpenDepth: 1 }),
        defaultOpen: false,
        rawCopyText: safeJsonStringify(nodeDatum, 2),
      })
    );
    drawerEl.classList.remove('hidden');
  }

  // 6. Chat Console — message list, streaming bubbles, slash commands, input bar
  const chatMessagesEl = document.getElementById('chat-messages');
  const chatInputEl = document.getElementById('chat-input');
  const chatSendBtn = document.getElementById('chat-send-btn');
  const chatInterruptBtn = document.getElementById('chat-interrupt-btn');
  const chatQueueBadgeEl = document.getElementById('chat-queue-badge');
  const chatClearBtn = document.getElementById('chat-clear-btn');
  const chatSlashMenuEl = document.getElementById('chat-slash-menu');
  const chatTurnBadgeEl = document.getElementById('chat-turn-badge');
  const chatImageTrayEl = document.getElementById('chat-image-tray');

  // Pasted-image attachments awaiting the next send (data URIs).
  let pendingChatImages = [];
  const MAX_PASTED_IMAGES = 4;
  const MAX_PASTED_IMAGE_BYTES = 8 * 1024 * 1024;

  function renderChatImageTray() {
    if (!chatImageTrayEl) return;
    chatImageTrayEl.innerHTML = '';
    if (!pendingChatImages.length) {
      chatImageTrayEl.classList.add('hidden');
      return;
    }
    chatImageTrayEl.classList.remove('hidden');
    pendingChatImages.forEach((imageUri, imageIndex) => {
      const chipEl = document.createElement('div');
      chipEl.className = 'chat-image-chip';
      const thumbEl = document.createElement('img');
      thumbEl.className = 'chat-image-thumb';
      thumbEl.src = imageUri;
      thumbEl.alt = `Pasted image ${imageIndex + 1}`;
      const removeBtn = document.createElement('button');
      removeBtn.type = 'button';
      removeBtn.className = 'chat-image-remove';
      removeBtn.title = 'Remove image';
      removeBtn.textContent = '\u2715';
      removeBtn.addEventListener('click', () => {
        pendingChatImages.splice(imageIndex, 1);
        renderChatImageTray();
      });
      chipEl.appendChild(thumbEl);
      chipEl.appendChild(removeBtn);
      chatImageTrayEl.appendChild(chipEl);
    });
  }

  // Clipboard paste: pull image files out of the clipboard, convert to data
  // URIs, and queue them as attachments for the next send.
  function handleChatPaste(clipboardEvent) {
    if (!clipboardEvent.clipboardData) return;
    const imageItems = Array.from(clipboardEvent.clipboardData.items).filter(
      (itemEl) => itemEl.kind === 'file' && itemEl.type.startsWith('image/')
    );
    if (!imageItems.length) return;
    clipboardEvent.preventDefault();
    imageItems.forEach((itemEl) => {
      const fileEl = itemEl.getAsFile();
      if (!fileEl) return;
      if (pendingChatImages.length >= MAX_PASTED_IMAGES) {
        appendChatSystemLine('hint', `Image limit reached (${MAX_PASTED_IMAGES} per message).`);
        return;
      }
      if (fileEl.size > MAX_PASTED_IMAGE_BYTES) {
        appendChatSystemLine('error', `Pasted image too large (max 8 MB): ${fileEl.name || 'clipboard image'}`);
        return;
      }
      const readerEl = new FileReader();
      readerEl.onload = () => {
        pendingChatImages.push(String(readerEl.result));
        renderChatImageTray();
      };
      readerEl.onerror = () => appendChatSystemLine('error', 'Could not read pasted image.');
      readerEl.readAsDataURL(fileEl);
    });
  }

  const SLASH_COMMANDS = [
    { name: '/hello', description: 'Greeting from Dendrophis' },
    { name: '/help', description: 'Show available commands' },
    { name: '/clear', description: 'Clear chat and reset context' },
    { name: '/fresh', description: 'Clear chat without primer' },
    { name: '/reset', description: 'Reset the session' },
    { name: '/compact', description: 'Compact the context window' },
    { name: '/interrupt', description: 'Cancel the in-flight turn' },
    { name: '/model', description: 'Switch model — /model <model-id>' },
    { name: '/fork', description: 'Fork session into a new branch — /fork [name]' },
    { name: '/origin', description: 'Switch back to parent session of a fork' },
    { name: '/export', description: 'Export conversation to markdown' },
    { name: '/theme', description: 'Pick a UI theme with live preview' },
    { name: '/recall', description: 'Surface a memory association — /recall [hint]' },
    { name: '/set', description: 'Override the last assistant response' },
  ];

  // stream_id -> { textEl } for live assistant/reasoning bubbles
  const chatStreamsById = new Map();
  // tool_call_id -> tool line element, for in-place result updates
  const chatToolLinesById = new Map();
  // streaming tool-call index -> { lineEl, nameEl, argsEl, statusEl, argumentText }
  const chatToolArgLinesByIndex = new Map();
  let chatFollowing = true;
  let chatProgrammaticScrollUntil = 0;
  let chatStreaming = false;
  const pendingLocalUserMessages = [];
  const MAX_PENDING_LOCAL_USER_MESSAGES = 32;
  const queuedChatMessages = [];
  const MAX_QUEUED_CHAT_MESSAGES = 10;

  function syncChatQueueBadge() {
    if (!chatQueueBadgeEl) return;
    const count = queuedChatMessages.length;
    chatQueueBadgeEl.classList.toggle('hidden', count === 0);
    if (count > 0) {
      chatQueueBadgeEl.textContent = `${count} queued`;
      chatQueueBadgeEl.title = `${count} queued message${count === 1 ? '' : 's'} — will send when current turn finishes (click to clear)`;
    }
  }

  function clearQueuedChatMessages() {
    queuedChatMessages.length = 0;
    syncChatQueueBadge();
  }

  function flushNextQueuedChatMessage() {
    if (chatStreaming || queuedChatMessages.length === 0 || !isTransportConnected()) return;
    const nextItem = queuedChatMessages.shift();
    syncChatQueueBadge();
    if (!nextItem) return;
    renderAndSendChatMessage(nextItem.text, false, nextItem.images);
  }
  let slashMenuItems = [];
  let slashMenuIndex = 0;
  let fileAutocompleteSeq = 0;
  let fileAutocompleteDebounceId = null;
  let fileAutocompleteAbortController = null;

  // Minimal self-contained markdown renderer for chat bubbles (offline-safe).
  // Escape-first: all text is HTML-escaped before any markdown substitution.
  function escapeHtml(rawText) {
    return rawText
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;');
  }

  function splitTableRow(rowText) {
    return rowText
      .trim()
      .replace(/^\|/, '')
      .replace(/\|$/, '')
      .split('|')
      .map((cellText) => cellText.trim());
  }

  function isTableRowSeparator(rowText) {
    return /^\s*\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)*\|?\s*$/.test(rowText);
  }

  // Per-column alignment from the separator row: leading ':' and/or trailing
  // ':' set center/right; bare dashes stay left.
  function parseTableAlignments(separatorText) {
    return splitTableRow(separatorText).map((cellText) => {
      const startsWithColon = cellText.startsWith(':');
      const endsWithColon = cellText.endsWith(':');
      if (startsWithColon && endsWithColon) return 'center';
      if (endsWithColon) return 'right';
      return 'left';
    });
  }

  function renderTableCell(cellText, isHeader, alignment) {
    const tag = isHeader ? 'th' : 'td';
    const alignAttr =
      alignment === 'right' || alignment === 'center' ? ` style="text-align:${alignment}"` : '';
    return `<${tag}${alignAttr}>${renderMarkdownInline(escapeHtml(cellText))}</${tag}>`;
  }

  function renderMarkdownInline(escapedText) {
    // Protect backslash escapes first so escaped markers stay literal.
    const escapeStore = [];
    let workingText = escapedText.replace(/\\([\\`*_{}[\]()#+\-.!~<>|$%:;=@^'])/g, (whole, char) => {
      escapeStore.push(char);
      return `\u0000e${escapeStore.length - 1}\u0000`;
    });
    // Pair code spans left-to-right; an unmatched backtick stays literal.
    const codeStore = [];
    let inlineHtml = '';
    let cursor = 0;
    for (;;) {
      const openIndex = workingText.indexOf('`', cursor);
      if (openIndex === -1) {
        inlineHtml += workingText.slice(cursor);
        break;
      }
      const closeIndex = workingText.indexOf('`', openIndex + 1);
      const candidate = closeIndex === -1 ? '' : workingText.slice(openIndex + 1, closeIndex);
      if (closeIndex === -1 || !candidate || candidate.startsWith('`') || candidate.endsWith('`')) {
        inlineHtml += workingText.slice(cursor, openIndex + 1);
        cursor = openIndex + 1;
        continue;
      }
      inlineHtml += workingText.slice(cursor, openIndex);
      codeStore.push(`<code>${candidate}</code>`);
      inlineHtml += `\u0000c${codeStore.length - 1}\u0000`;
      cursor = closeIndex + 1;
    }
    // Emphasis with flanking rules: delimiters must hug non-space content,
    // so lone asterisks and unclosed runs stay literal.
    inlineHtml = inlineHtml
      .replace(/\*\*(?=\S)([\s\S]*?\S)\*\*/g, '<strong>$1</strong>')
      .replace(/(^|[^*])\*(?=\S)([^*\n]*?\S)\*/g, '$1<em>$2</em>')
      .replace(/~~(?=\S)([\s\S]*?\S)~~/g, '<del>$1</del>')
      .replace(/\[([^\]]+)\]\(((?:https?:|file:)\/\/[^\s)]+)\)/g, '<a href="$2" target="_blank" rel="noopener">$1</a>');
    for (let codeIndex = codeStore.length - 1; codeIndex >= 0; codeIndex -= 1) {
      inlineHtml = inlineHtml.replace(`\u0000c${codeIndex}\u0000`, codeStore[codeIndex]);
    }
    for (let escapeIndex = 0; escapeIndex < escapeStore.length; escapeIndex += 1) {
      inlineHtml = inlineHtml.replace(`\u0000e${escapeIndex}\u0000`, escapeStore[escapeIndex]);
    }
    return inlineHtml;
  }

  // Lightweight offline-safe syntax highlighter for fenced code blocks.
  // Per-language configs feed a single scanner that tags comments, strings,
  // numbers, keywords, constants, and call-name identifiers with tok-* classes.
  const SYNTAX_CONFIGS = {
    python: {
      keywords: new Set(
        'def class return if elif else for while in not and or import from as with try except finally raise lambda yield pass break continue global nonlocal assert del is async await match case'.split(' ')
      ),
      constants: new Set(['None', 'True', 'False']),
      lineComments: ['#'],
      tripleStrings: ['"""', "'''"],
    },
    javascript: {
      keywords: new Set(
        'const let var function return if else for while do switch case break continue new delete typeof instanceof in of class extends super this null undefined true false async await yield try catch finally throw import export from default void static get set interface type enum implements readonly namespace public private protected as satisfies keyof infer declare abstract'.split(' ')
      ),
      lineComments: ['//'],
      blockComments: ['/*', '*/'],
    },
    typescript: {
      keywords: new Set(
        'const let var function return if else for while do switch case break continue new delete typeof instanceof in of class extends super this null undefined true false async await yield try catch finally throw import export from default void static get set interface type enum implements readonly namespace public private protected as satisfies keyof infer declare abstract'.split(' ')
      ),
      lineComments: ['//'],
      blockComments: ['/*', '*/'],
    },
    bash: {
      keywords: new Set(
        'if then elif else fi for while until do done case esac function return in select export local read set shift source exit echo cd printf unset trap'.split(' ')
      ),
      lineComments: ['#'],
    },
    json: {
      keywords: new Set(['true', 'false', 'null']),
      lineComments: [],
    },
    generic: {
      keywords: new Set(),
      lineComments: ['//', '#'],
      blockComments: ['/*', '*/'],
    },
  };

  const SYNTAX_ALIASES = {
    py: 'python',
    js: 'javascript',
    jsx: 'javascript',
    ts: 'typescript',
    tsx: 'typescript',
    sh: 'bash',
    shell: 'bash',
    zsh: 'bash',
    jsonc: 'json',
    md: 'generic',
    text: 'generic',
    plain: 'generic',
  };

  function highlightCode(codeText, languageName) {
    const config =
      SYNTAX_CONFIGS[SYNTAX_ALIASES[languageName] || languageName] || SYNTAX_CONFIGS.generic;
    const parts = [];
    const codeLength = codeText.length;
    let pos = 0;

    function pushPlain(text) {
      if (text) parts.push(escapeHtml(text));
    }
    function pushToken(className, text) {
      parts.push(`<span class="${className}">${escapeHtml(text)}</span>`);
    }

    while (pos < codeLength) {
      const rest = codeText.slice(pos);
      let matched = false;

      // Triple-quoted strings (python docstrings / multiline blocks).
      if (config.tripleStrings) {
        for (const quote of config.tripleStrings) {
          if (rest.startsWith(quote)) {
            const endIndex = codeText.indexOf(quote, pos + quote.length);
            const stopIndex = endIndex === -1 ? codeLength : endIndex + quote.length;
            pushToken('tok-str', codeText.slice(pos, stopIndex));
            pos = stopIndex;
            matched = true;
            break;
          }
        }
      }
      if (matched) continue;

      // Line comments.
      for (const marker of config.lineComments || []) {
        if (rest.startsWith(marker)) {
          const newlineIndex = codeText.indexOf('\n', pos);
          const stopIndex = newlineIndex === -1 ? codeLength : newlineIndex;
          pushToken('tok-com', codeText.slice(pos, stopIndex));
          pos = stopIndex;
          matched = true;
          break;
        }
      }
      if (matched) continue;

      // Block comments.
      if (config.blockComments && rest.startsWith(config.blockComments[0])) {
        const closeMarker = config.blockComments[1];
        const endIndex = codeText.indexOf(closeMarker, pos + closeMarker.length);
        const stopIndex = endIndex === -1 ? codeLength : endIndex + closeMarker.length;
        pushToken('tok-com', codeText.slice(pos, stopIndex));
        pos = stopIndex;
        matched = true;
        continue;
      }

      // Single-quoted strings; backtick template literals may span newlines.
      const currentChar = codeText[pos];
      if (currentChar === '"' || currentChar === "'" || currentChar === '`') {
        let scanIndex = pos + 1;
        while (scanIndex < codeLength) {
          if (codeText[scanIndex] === '\\') {
            scanIndex += 2;
            continue;
          }
          if (codeText[scanIndex] === currentChar) {
            scanIndex += 1;
            break;
          }
          if (currentChar !== '`' && codeText[scanIndex] === '\n') break;
          scanIndex += 1;
        }
        pushToken('tok-str', codeText.slice(pos, scanIndex));
        pos = scanIndex;
        continue;
      }

      // Numeric literals.
      const numberMatch = rest.match(/^(0[xX][0-9a-fA-F]+|\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)/);
      if (numberMatch) {
        pushToken('tok-num', numberMatch[0]);
        pos += numberMatch[0].length;
        continue;
      }

      // Identifiers: keyword / constant / call-name / plain word.
      const wordMatch = rest.match(/^[A-Za-z_$][A-Za-z0-9_$]*/);
      if (wordMatch) {
        const word = wordMatch[0];
        const nextChar = codeText[pos + word.length];
        if (config.keywords.has(word) || (config.constants && config.constants.has(word))) {
          pushToken('tok-kw', word);
        } else if (nextChar === '(') {
          pushToken('tok-fn', word);
        } else {
          pushPlain(word);
        }
        pos += word.length;
        continue;
      }

      // Any other character passes through untouched.
      pushPlain(currentChar);
      pos += 1;
    }
    return parts.join('');
  }

  function renderMarkdown(sourceText) {
    const lines = String(sourceText).split('\n');
    const htmlParts = [];
    const listStack = [];
    let paragraph = [];
    let inCodeBlock = false;
    let codeLines = [];
    let codeLang = '';
    let tableHeaderCells = null;
    let tableAlignments = [];

    function flushParagraph() {
      if (paragraph.length) {
        const bodyHtml = renderMarkdownInline(escapeHtml(paragraph.join('\n'))).replace(/\n/g, '<br>');
        htmlParts.push(`<p>${bodyHtml}</p>`);
        paragraph = [];
      }
    }
    function closeAllLists() {
      while (listStack.length) {
        const closedEntry = listStack.pop();
        htmlParts.push('</li>', `</${closedEntry.type}>`);
      }
    }

    for (let lineIndex = 0; lineIndex < lines.length; lineIndex += 1) {
      const lineText = lines[lineIndex];
      const fenceMatch = lineText.match(/^```(\w*)\s*$/);
      if (fenceMatch) {
        if (inCodeBlock) {
          const safeLangLabel = escapeHtml(codeLang || 'code');
          htmlParts.push(
            `<div class="md-code-wrap"><div class="md-code-head"><span class="md-code-lang">${safeLangLabel}</span><button type="button" class="md-code-copy"><span class="material-symbols-outlined" aria-hidden="true">content_copy</span><span>Copy</span></button></div><pre class="md-code"><code class="lang-${escapeHtml(codeLang)}">${highlightCode(codeLines.join('\n'), codeLang)}</code></pre></div>`
          );
          codeLines = [];
          inCodeBlock = false;
          codeLang = '';
        } else {
          flushParagraph();
          closeAllLists();
          inCodeBlock = true;
          codeLang = (fenceMatch[1] || '').toLowerCase();
        }
        continue;
      }
      if (inCodeBlock) {
        codeLines.push(lineText);
        continue;
      }

      // GFM table: a pipe row whose next line is a |---|---| separator.
      if (
        tableHeaderCells === null &&
        lineText.includes('|') &&
        isTableRowSeparator(lines[lineIndex + 1] ?? '')
      ) {
        flushParagraph();
        closeAllLists();
        tableHeaderCells = splitTableRow(lineText);
        tableAlignments = parseTableAlignments(lines[lineIndex + 1] ?? '');
        htmlParts.push('<table class="md-table"><thead><tr>');
        for (let headerIndex = 0; headerIndex < tableHeaderCells.length; headerIndex += 1) {
          htmlParts.push(renderTableCell(tableHeaderCells[headerIndex], true, tableAlignments[headerIndex]));
        }
        htmlParts.push('</tr></thead><tbody>');
        continue;
      }

      const headingMatch = lineText.match(/^(#{1,3})\s+(.*?)(?:\s+#+)?\s*$/);
      if (headingMatch) {
        flushParagraph();
        closeAllLists();
        const headingLevel = headingMatch[1].length + 3;
        htmlParts.push(
          `<h${headingLevel} class="md-heading">${renderMarkdownInline(escapeHtml(headingMatch[2]))}</h${headingLevel}>`
        );
        continue;
      }
      if (tableHeaderCells !== null) {
        if (!lineText.trim() || !lineText.includes('|')) {
          htmlParts.push('</tbody></table>');
          tableHeaderCells = null;
          tableAlignments = [];
          // fall through to normal handling for this line
        } else if (isTableRowSeparator(lineText)) {
          // separator already consumed by the header lookahead; skip it
          continue;
        } else {
          const bodyCells = splitTableRow(lineText);
          htmlParts.push('<tr>');
          for (let cellIndex = 0; cellIndex < tableHeaderCells.length; cellIndex += 1) {
            htmlParts.push(
              renderTableCell(bodyCells[cellIndex] ?? '', false, tableAlignments[cellIndex])
            );
          }
          htmlParts.push('</tr>');
          continue;
        }
      }
      if (/^\s*(---|\*\*\*)\s*$/.test(lineText)) {
        flushParagraph();
        closeAllLists();
        htmlParts.push('<hr>');
        continue;
      }
      // Blockquote run: consecutive '>' lines merge into one blockquote and
      // recurse, so nested '>' levels and lists inside quotes work.
      if (lineText.startsWith('>')) {
        flushParagraph();
        closeAllLists();
        const quoteLines = [];
        while (lineIndex < lines.length && lines[lineIndex].startsWith('>')) {
          quoteLines.push(lines[lineIndex].replace(/^>\s?/, ''));
          lineIndex += 1;
        }
        lineIndex -= 1;
        htmlParts.push(`<blockquote>${renderMarkdown(quoteLines.join('\n'))}</blockquote>`);
        continue;
      }
      // Lists: indent width (2 spaces per level) drives a stack of open
      // lists; nested lists open inside the still-open parent <li>.
      const listMatch = lineText.match(/^(\s*)(?:([-*])|(\d+)[.)])\s+(.*)$/);
      if (listMatch) {
        flushParagraph();
        const itemDepth = Math.floor(listMatch[1].length / 2);
        const itemIsOrdered = Boolean(listMatch[3]);
        while (listStack.length > itemDepth + 1) {
          const closedEntry = listStack.pop();
          htmlParts.push('</li>', `</${closedEntry.type}>`);
        }
        if (
          listStack.length === itemDepth + 1 &&
          listStack[itemDepth].ordered !== itemIsOrdered
        ) {
          const closedEntry = listStack.pop();
          htmlParts.push('</li>', `</${closedEntry.type}>`);
        }
        if (listStack.length === itemDepth + 1) {
          htmlParts.push('</li>');
        }
        while (listStack.length < itemDepth + 1) {
          const openTag = itemIsOrdered ? 'ol' : 'ul';
          htmlParts.push(`<${openTag}>`);
          listStack.push({ type: openTag, ordered: itemIsOrdered });
        }
        const taskMatch = listMatch[4].match(/^\[( |x|X)\]\s+(.*)$/);
        const itemBody = taskMatch
          ? `<input type="checkbox" disabled${taskMatch[1] === ' ' ? '' : ' checked'} /> ${renderMarkdownInline(escapeHtml(taskMatch[2]))}`
          : renderMarkdownInline(escapeHtml(listMatch[4]));
        // Leave the <li> open; a sibling, a shallower item, or closeAllLists
        // closes it, so nested lists land inside the parent item.
        htmlParts.push(`<li>${itemBody}`);
        continue;
      }
      if (!lineText.trim()) {
        flushParagraph();
        closeAllLists();
        continue;
      }
      if (listStack.length) {
        closeAllLists();
      }
      paragraph.push(lineText);
    }
    if (tableHeaderCells !== null) {
      htmlParts.push('</tbody></table>');
      tableHeaderCells = null;
      tableAlignments = [];
    }
    if (inCodeBlock && codeLines.length) {
      htmlParts.push(
        `<div class="md-code-wrap"><div class="md-code-head"><span class="md-code-lang">${escapeHtml(codeLang || 'code')}</span><button type="button" class="md-code-copy"><span class="material-symbols-outlined" aria-hidden="true">content_copy</span><span>Copy</span></button></div><pre class="md-code"><code>${escapeHtml(codeLines.join('\n'))}</code></pre></div>`
      );
    }
    flushParagraph();
    closeAllLists();
    return htmlParts.join('');
  }

  // Convert finished assistant/reasoning bubbles from plain text to markdown.
  // Progressive streaming render: dataset.raw is the source of truth while a
  // bubble streams; the accumulated text is re-rendered at most once per
  // animation frame so long turns stay smooth and markdown appears as it arrives.
  const streamMarkdownDirtyEls = new Set();
  let streamMarkdownFrameId = null;

  function scheduleStreamMarkdownRender(textEl) {
    if (!textEl || !textEl.dataset.raw) return;
    streamMarkdownDirtyEls.add(textEl);
    if (streamMarkdownFrameId !== null) return;
    streamMarkdownFrameId = requestAnimationFrame(() => {
      streamMarkdownFrameId = null;
      for (const dirtyEl of streamMarkdownDirtyEls) {
        if (dirtyEl.isConnected) dirtyEl.innerHTML = renderMarkdown(dirtyEl.dataset.raw || '');
      }
      streamMarkdownDirtyEls.clear();
      // The re-render can grow the bubble after the synchronous auto-scroll
      // already ran; re-pin to the bottom when the user is still following.
      if (chatFollowing && chatMessagesEl) {
        chatMessagesEl.scrollTop = chatMessagesEl.scrollHeight;
      }
    });
  }

  // Raw text is tracked in dataset.raw during streaming; each bubble renders once.
  function finalizeChatMarkdown(scopeEl) {
    if (!scopeEl) return;
    if (streamMarkdownFrameId !== null) {
      cancelAnimationFrame(streamMarkdownFrameId);
      streamMarkdownFrameId = null;
    }
    scopeEl
      .querySelectorAll('.chat-msg-text[data-raw]:not([data-rendered])')
      .forEach((textEl) => {
        textEl.innerHTML = renderMarkdown(textEl.dataset.raw);
        textEl.dataset.rendered = '1';
        streamMarkdownDirtyEls.delete(textEl);
      });
    if (scopeEl === chatMessagesEl) {
      streamMarkdownDirtyEls.clear();
    }
  }

  function removeChatEmptyState() {
    if (!chatMessagesEl) return;
    const emptyStateEl = chatMessagesEl.querySelector('.chat-empty-state');
    if (emptyStateEl) emptyStateEl.remove();
  }

  function chatScrollToBottom() {
    if (!chatMessagesEl || !chatFollowing) return;
    chatMessagesEl.scrollTop = chatMessagesEl.scrollHeight;
  }

  // Scrollback limit (ui.scrollback_limit, TUI parity): the chat console keeps
  // at most this many top-level entries; the oldest are evicted as new ones
  // arrive. The limit is read from the settings schema payload when it arrives.
  let chatScrollbackLimit = 200;

  function applyChatScrollbackLimit() {
    if (!chatMessagesEl) return;
    const entryEls = Array.from(chatMessagesEl.children).filter(
      (childEl) => !childEl.classList.contains('chat-empty-state')
    );
    if (entryEls.length <= chatScrollbackLimit) return;
    entryEls.slice(0, entryEls.length - chatScrollbackLimit).forEach((entryEl) => entryEl.remove());
    // Drop map entries whose elements were evicted so later deltas don't
    // update detached bubbles.
    for (const [streamKey, streamEntry] of chatStreamsById) {
      if (!streamEntry.textEl.isConnected) chatStreamsById.delete(streamKey);
    }
    for (const [toolCallId, toolEntry] of chatToolLinesById) {
      if (!toolEntry || !toolEntry.lineEl || !toolEntry.lineEl.isConnected) {
        chatToolLinesById.delete(toolCallId);
      }
    }
    for (const [argIndex, argEntry] of chatToolArgLinesByIndex) {
      if (!argEntry.lineEl.isConnected) chatToolArgLinesByIndex.delete(argIndex);
    }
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
    applyChatScrollbackLimit();
    chatScrollToBottom();
    return { msgEl, textEl };
  }

  // WhatsApp-style delivery status on the latest user bubble: single tick when
  // sent, double tick when the server starts the turn, blue double tick once
  // the assistant responds. Only tracked for bubbles this browser created live;
  // replayed history shows no status.
  let pendingUserStatusEl = null;

  function setUserMessageStatus(state) {
    if (!pendingUserStatusEl) return;
    if (state === 'sent') {
      pendingUserStatusEl.textContent = '\u2713';
      pendingUserStatusEl.className = 'chat-msg-status sent';
    } else if (state === 'received') {
      pendingUserStatusEl.textContent = '\u2713\u2713';
      pendingUserStatusEl.className = 'chat-msg-status received';
    } else if (state === 'responded') {
      pendingUserStatusEl.textContent = '\u2713\u2713';
      pendingUserStatusEl.className = 'chat-msg-status responded';
    }
  }

  function trackUserMessageStatusFromThoughtLog(payload) {
    if (!pendingUserStatusEl || !payload) return;
    const levelName = payload.level || 'info';
    if (payload.phase === 'turn_start') {
      setUserMessageStatus('received');
      return;
    }
    if (levelName === 'assistant' || payload.phase === 'turn_complete') {
      setUserMessageStatus('responded');
    }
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
    applyChatScrollbackLimit();
    chatScrollToBottom();
    return { detailsEl, textEl };
  }

  // Server project root (from CHAT_HISTORY.cwd) so absolute tool paths can be
  // shown relative to the repo, mirroring the TUI formatter.
  let chatProjectRoot = '';

  function relativizeToolPath(rawPath) {
    const pathText = String(rawPath || '');
    if (chatProjectRoot && pathText.startsWith(chatProjectRoot)) {
      const relativePath = pathText.slice(chatProjectRoot.length).replace(/^\/+/, '');
      if (relativePath) return relativePath;
    }
    return pathText;
  }

  function clipToolHead(value, maxLength) {
    const text = String(value);
    return text.length > maxLength ? text.slice(0, maxLength - 1) + '…' : text;
  }

  function clipToolTail(value, maxLength) {
    const text = String(value);
    return text.length > maxLength ? '…' + text.slice(-(maxLength - 1)) : text;
  }

  // Compact per-tool argument preview for chat tool lines. Mirrors the TUI
  // formatter in dendrophis/ui/widgets/chat/formatting.py (plain text, no markup).
  function formatToolArgs(toolName, argsText) {
    if (!argsText) return '';
    let args;
    try {
      args = JSON.parse(argsText);
    } catch (parseError) {
      // Truncated payloads (large write contents) still carry a readable file_path.
      const truncatedMatch = String(argsText).match(/"file_path"\s*:\s*"([^"]+)"/);
      if (truncatedMatch) return clipToolTail(relativizeToolPath(truncatedMatch[1]), 60);
      return '';
    }
    if (!args || typeof args !== 'object' || Array.isArray(args) || !Object.keys(args).length) return '';
    const tool = String(toolName || '');

    if (tool === 'bash') {
      if (args.command) return clipToolHead(args.command, 60);
    }
    if (tool === 'glob' || tool === 'ripgrep') {
      const pattern = args.pattern;
      const scopePath = args.path || args.directory || args.file_path || args.search_path;
      if (pattern) return scopePath ? `${pattern} in ${scopePath}` : String(pattern);
    }
    if (tool === 'search_memory') {
      const parts = [];
      if (args.query) parts.push(clipToolHead(args.query, 60));
      const tags = Array.isArray(args.tags) ? args.tags.filter(Boolean).join(', ') : args.tags;
      if (tags) parts.push(`(${tags})`);
      if (!parts.length) {
        if (args.project_id) parts.push(`project: ${args.project_id}`);
        if (args.limit != null) parts.push(`limit: ${args.limit}`);
      }
      if (parts.length) return parts.join(' ');
    }
    if (tool === 'recall_memory' || tool === 'delete_memory') {
      const identifier = args.memory_id || args.id || args.query;
      if (identifier) return clipToolHead(identifier, 60);
    }
    if (tool === 'save_memory') {
      const content = args.content || args.memory || args.text;
      if (content) {
        const tags = Array.isArray(args.tags) ? args.tags.join(', ') : args.tags;
        return tags ? `${clipToolHead(content, 60)} (${tags})` : clipToolHead(content, 60);
      }
    }
    if (tool === 'ask_multiple_choice') {
      const question = args.question || args.prompt;
      if (question) return clipToolHead(question, 60);
    }
    if (tool === 'invoke_subagent') {
      const agent = args.agent || args.subagent || args.role || args.name || '';
      const task = args.task || args.prompt || args.description || '';
      return `${agent} ${clipToolHead(task, 50)}`.trim();
    }
    if (tool === 'execute_code' || tool === 'python_exec') {
      const code = args.code || args.script || args.command;
      if (code) return clipToolHead(code, 60);
    }
    if (tool === 'todo') {
      const item = args.text || args.todo_id || '';
      return `${args.action || ''} ${item}`.trim();
    }
    if (
      [
        'read',
        'edit',
        'write',
        'analyze_functions',
        'get_function',
        'replace_function',
        'read_file',
        'write_file',
        'edit_function',
        'list_dir',
        'patch',
      ].includes(tool)
    ) {
      const filePath =
        args.file_path || args.path || args.directory || args.dir_path || args.target_file;
      if (filePath != null && filePath !== '') {
        const relativePath = clipToolTail(relativizeToolPath(filePath), 60);
        if (tool === 'read' || tool === 'read_file') {
          const offsetNumber = args.offset == null ? 1 : Number(args.offset);
          if (args.limit == null || String(args.limit).toLowerCase() === 'all') {
            return `${relativePath} [${offsetNumber}:all]`;
          }
          const limitNumber = Number(args.limit);
          return `${relativePath} [${offsetNumber}:${offsetNumber + limitNumber - 1}]`;
        }
        if (tool === 'get_function' || tool === 'replace_function') {
          if (args.function_name) return `${relativePath} (${args.function_name})`;
        }
        return relativePath;
      }
    }
    const commonKeys = [
      'file_path',
      'path',
      'command',
      'pattern',
      'query',
      'memory_id',
      'agent',
      'question',
      'prompt',
      'code',
      'content',
      'text',
      'directory',
      'target_file',
    ];
    for (const keyName of commonKeys) {
      const valueData = args[keyName];
      if (valueData != null && valueData !== '') return clipToolHead(valueData, 60);
    }
    const fallbackParts = [];
    for (const [argumentKey, argumentValue] of Object.entries(args)) {
      if (argumentValue == null || argumentValue === '') continue;
      const valueString =
        typeof argumentValue === 'object' ? JSON.stringify(argumentValue) : String(argumentValue);
      fallbackParts.push(`${argumentKey}=${clipToolHead(valueString, 40)}`);
      if (fallbackParts.length >= 3) break;
    }
    return fallbackParts.join(', ');
  }

  // Set a tool line's argument preview, falling back to a raw slice when the
  // payload is not parseable JSON.
  function applyToolArgs(toolEntry, toolName, argsText) {
    const preview = formatToolArgs(toolName, argsText);
    toolEntry.argsEl.textContent = preview || String(argsText || '').slice(0, 240);
    toolEntry.hasArgs = true;
    // Keep the raw payload so the inspector can show Arguments even when the
    // live execution record has been trimmed or never existed (history replay).
    toolEntry.rawArgs = String(argsText || '');
  }

  function createChatToolLine(iconText, toolName) {
    removeChatEmptyState();
    const lineEl = document.createElement('div');
    lineEl.className = 'chat-tool-line clickable';
    setTooltipText(lineEl, 'Click to inspect tool execution');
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
    const toolDescriptor = {
      lineEl,
      iconEl,
      nameEl,
      argsEl,
      statusEl,
      toolName,
      toolCallId: null,
      hasArgs: false,
      isDone: false,
    };
    lineEl.addEventListener('click', () => {
      const targetCallId = toolDescriptor.toolCallId;
      const targetName = toolDescriptor.toolName;
      let matchingExec = null;
      if (targetCallId) {
        matchingExec = toolExecutions.find((execItem) => execItem.id === targetCallId) || null;
      }
      if (!matchingExec && targetName) {
        for (let execIndex = toolExecutions.length - 1; execIndex >= 0; execIndex -= 1) {
          if (toolExecutions[execIndex].name === targetName) {
            matchingExec = toolExecutions[execIndex];
            break;
          }
        }
      }
      if (!matchingExec) {
        // No live execution record (history replay or trimmed window): build a
        // synthetic one from the line's own data so the click still inspects.
        const lineIsError = lineEl.classList.contains('error');
        matchingExec = {
          id: toolDescriptor.toolCallId || '',
          name: toolDescriptor.toolName || 'tool',
          kind: 'tool',
          status: toolDescriptor.isDone ? (lineIsError ? 'error' : 'success') : 'running',
          arguments: toolDescriptor.rawArgs || '',
          output: '',
          diff: '',
          duration_seconds: null,
        };
      }
      openToolInspector(matchingExec);
    });
    chatMessagesEl.appendChild(lineEl);
    applyChatScrollbackLimit();
    chatScrollToBottom();
    return toolDescriptor;
  }

  function findChatToolEntry(toolCallId, toolName, { matchPlaceholder = false, callIndex = null } = {}) {
    const isConnectedEntry = (candidateEntry) =>
      Boolean(candidateEntry && candidateEntry.lineEl && candidateEntry.lineEl.isConnected);
    if (toolCallId) {
      if (chatToolLinesById.has(toolCallId)) {
        const mappedEntry = chatToolLinesById.get(toolCallId);
        if (isConnectedEntry(mappedEntry)) return mappedEntry;
        chatToolLinesById.delete(toolCallId);
      }
      if (callIndex !== null && chatToolArgLinesByIndex.has(callIndex)) {
        const indexedEntry = chatToolArgLinesByIndex.get(callIndex);
        if (isConnectedEntry(indexedEntry) && (!indexedEntry.toolCallId || indexedEntry.toolCallId === toolCallId)) {
          return indexedEntry;
        }
      }
      return null;
    }
    if (callIndex !== null && chatToolArgLinesByIndex.has(callIndex)) {
      const indexedEntry = chatToolArgLinesByIndex.get(callIndex);
      if (isConnectedEntry(indexedEntry)) return indexedEntry;
    }
    if (toolName) {
      const entriesList = Array.from(chatToolLinesById.values());
      for (let entryIndex = entriesList.length - 1; entryIndex >= 0; entryIndex--) {
        const candidateEntry = entriesList[entryIndex];
        if (isConnectedEntry(candidateEntry) && !candidateEntry.isDone && candidateEntry.toolName === toolName) {
          return candidateEntry;
        }
      }
      const pendingArgEntries = Array.from(chatToolArgLinesByIndex.values());
      for (let pendingIndex = pendingArgEntries.length - 1; pendingIndex >= 0; pendingIndex--) {
        const candidateArg = pendingArgEntries[pendingIndex];
        if (isConnectedEntry(candidateArg) && !candidateArg.isDone && candidateArg.toolName === toolName) {
          return candidateArg;
        }
      }
    }
    if (matchPlaceholder) {
      for (const candidateArg of chatToolArgLinesByIndex.values()) {
        if (
          isConnectedEntry(candidateArg) &&
          !candidateArg.isDone &&
          candidateArg.toolName === 'tool call' &&
          !candidateArg.toolCallId
        ) {
          return candidateArg;
        }
      }
    }
    return null;
  }

  function appendChatSystemLine(variant, textContent) {
    if (!chatMessagesEl || !textContent) return;
    const { msgEl, textEl } = createChatMessage('system');
    if (variant === 'error') {
      msgEl.classList.add('system-error');
    } else if (variant === 'hint') {
      msgEl.classList.add('system-hint');
    }
    textEl.textContent = textContent;
  }

  function setChatStreaming(isStreaming) {
    chatStreaming = isStreaming;
    if (isStreaming) {
      setSidebarActivity('streaming', 'Turn in progress');
    } else if (sidebarActivityState === 'streaming' || sidebarActivityState === 'tool') {
      setSidebarActivity('idle', 'Ready');
    }
    if (chatTurnBadgeEl) {
      chatTurnBadgeEl.textContent = isStreaming ? 'STREAMING' : 'IDLE';
      chatTurnBadgeEl.classList.toggle('streaming', isStreaming);
    }
    syncChatInterruptVisibility();
    if (!isStreaming) {
      chatToolArgLinesByIndex.clear();
      if (chatMessagesEl) {
        // Render finished assistant/reasoning bubbles as markdown once per turn.
        finalizeChatMarkdown(chatMessagesEl);
        // Collapse any still-open reasoning bubbles once the turn ends.
        chatMessagesEl.querySelectorAll('details.chat-reasoning[open]').forEach((detailsEl) => {
          detailsEl.open = false;
        });
      }
      if (queuedChatMessages.length > 0) {
        setTimeout(flushNextQueuedChatMessage, 0);
      }
    }
  }

  function buildChatEmptyStateHtml() {
    return (
      '<div class="chat-empty-state">' +
      '<div class="chat-empty-logo-card">' +
      '<img src="/static/dendrophis-logo.png?v=2.0.28" alt="Dendrophis AI Harness" class="chat-empty-logo-img" />' +
      '</div>' +
      '<div class="chat-empty-subtitle">No messages yet — send a prompt below or type <code>/</code> for commands.</div>' +
      '</div>'
    );
  }

  function clearChatPanel() {
    if (!chatMessagesEl) return;
    chatMessagesEl.innerHTML = buildChatEmptyStateHtml();
    streamMarkdownDirtyEls.clear();
    if (streamMarkdownFrameId !== null) {
      cancelAnimationFrame(streamMarkdownFrameId);
      streamMarkdownFrameId = null;
    }
    chatStreamsById.clear();
    chatToolLinesById.clear();
    chatToolArgLinesByIndex.clear();
    pendingLocalUserMessages.length = 0;
    clearQueuedChatMessages();
    resetApprovalClientState();
    setChatStreaming(false);
    chatFollowing = true;
    chatProgrammaticScrollUntil = 0;
    updateJumpBottomVisibility();
    hideSlashMenu();
    pendingChatImages = [];
    renderChatImageTray();
  }

  function renderChatHistoryReplay(payload) {
    if (!chatMessagesEl) return;
    clearChatPanel();
    if (payload && payload.cwd) {
      chatProjectRoot = String(payload.cwd);
    }
    const messagesList = Array.isArray(payload && payload.messages) ? payload.messages : [];
    messagesList.forEach((entry) => {
      if (!entry || typeof entry !== 'object') return;
      const roleName = String(entry.role || '');
      if (roleName === 'user') {
        const userText = String(entry.content || '');
        if (!userText) return;
        createChatMessage('user').textEl.textContent = userText;
        return;
      }
      if (roleName === 'assistant') {
        const reasoningText = String(entry.reasoning || '');
        if (reasoningText) {
          const reasoningEntry = createChatReasoning();
          reasoningEntry.textEl.dataset.raw = reasoningText;
          reasoningEntry.textEl.innerHTML = renderMarkdown(reasoningText);
        }
        const assistantText = String(entry.content || '');
        if (assistantText) {
          const assistantEntry = createChatMessage('assistant');
          assistantEntry.textEl.dataset.raw = assistantText;
          assistantEntry.textEl.innerHTML = renderMarkdown(assistantText);
        }
        const toolCalls = Array.isArray(entry.tool_calls) ? entry.tool_calls : [];
        toolCalls.forEach((toolCall) => {
          if (!toolCall || typeof toolCall !== 'object') return;
          const toolName = String(toolCall.name || 'tool');
          const toolEntry = createChatToolLine('⚙', toolName);
          toolEntry.toolName = toolName;
          if (toolCall.arguments) {
            applyToolArgs(toolEntry, toolName, String(toolCall.arguments));
          }
          toolEntry.iconEl.textContent = '✓';
          toolEntry.statusEl.textContent = 'done';
          toolEntry.lineEl.classList.add('done');
          toolEntry.isDone = true;
          if (toolCall.id) {
            toolEntry.toolCallId = String(toolCall.id);
            chatToolLinesById.set(toolEntry.toolCallId, toolEntry);
          }
        });
        return;
      }
      if (roleName === 'tool') {
        const toolCallId = entry.tool_call_id ? String(entry.tool_call_id) : null;
        const toolName = String(entry.tool_name || 'tool');
        const toolEntry = findChatToolEntry(toolCallId, toolName) || createChatToolLine('⚙', toolName);
        if (!toolEntry.hasArgs && entry.arguments) {
          applyToolArgs(toolEntry, toolName, String(entry.arguments));
        }
        const isError = Boolean(entry.is_error);
        toolEntry.isDone = true;
        toolEntry.iconEl.textContent = isError ? '✕' : '✓';
        toolEntry.statusEl.textContent = isError ? 'failed' : 'done';
        toolEntry.lineEl.classList.remove('done', 'error');
        toolEntry.lineEl.classList.add(isError ? 'error' : 'done');
        return;
      }
      if (roleName === 'system') {
        const systemText = String(entry.content || '');
        if (systemText) appendChatSystemLine('info', systemText);
      }
    });
    applyChatScrollbackLimit();
    chatScrollToBottom();
    if (messagesList.length > 0) {
      appendActivityEntry({
        category: 'system',
        tag: 'SESSION',
        text: `Restored ${messagesList.length} message${messagesList.length === 1 ? '' : 's'} into chat console.`,
        timestamp: new Date().toISOString(),
      });
    }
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

    // Primer status and scout activity belong to the sidebar primer panel and
    // Activity & Telemetry stream, not the chat console. Other subagents still render here.
    if (payload.source === 'primer') return;
    if (String(payload.agent_name || '').toLowerCase() === 'scout') return;
    if (/Subagent \[scout\] (?:started|finished)/i.test(fullText)) return;
    if (/^↳ \[scout\]/i.test(fullText)) return;

    if (levelName === 'assistant' || levelName === 'thought') {
      if (!chatStreaming) {
        setChatStreaming(true);
      }
      if (streamId && chatStreamsById.has(streamId)) {
        const streamEntry = chatStreamsById.get(streamId);
        if (hasFullText) {
          streamEntry.textEl.dataset.raw = payload.text;
        } else if (deltaText) {
          streamEntry.textEl.dataset.raw = (streamEntry.textEl.dataset.raw || '') + deltaText;
        }
        scheduleStreamMarkdownRender(streamEntry.textEl);
        chatScrollToBottom();
        return;
      }
      if (!hasFullText && !deltaText) return;
      const createdEntry =
        levelName === 'assistant' ? createChatMessage('assistant') : createChatReasoning();
      createdEntry.textEl.textContent = hasFullText ? payload.text : deltaText;
      createdEntry.textEl.dataset.raw = hasFullText ? payload.text : deltaText;
      scheduleStreamMarkdownRender(createdEntry.textEl);
      if (streamId) chatStreamsById.set(streamId, createdEntry);
      return;
    }

    if (levelName === 'user') {
      const displayText = fullText.startsWith('💬 User: ') ? fullText.slice('💬 User: '.length) : fullText;
      if (!displayText) return;
      // Skip the server echo of a message we already rendered optimistically.
      const matchedIndex = pendingLocalUserMessages.indexOf(displayText);
      if (matchedIndex !== -1) {
        pendingLocalUserMessages.splice(matchedIndex, 1);
        return;
      }
      createChatMessage('user').textEl.textContent = displayText;
      return;
    }

    if (levelName === 'tool') {
      const toolCallId = payload.tool_call_id || null;
      const toolName = payload.tool_name || 'tool';
      const callIndex =
        typeof payload.index === 'number' && Number.isFinite(payload.index) ? payload.index : null;
      let toolEntry = findChatToolEntry(toolCallId, toolName, {
        matchPlaceholder: !toolCallId,
        callIndex,
      });
      if (!toolEntry) {
        toolEntry = createChatToolLine('⚡', toolName);
      } else if (toolName && toolName !== 'tool' && (!toolEntry.toolName || toolEntry.toolName === 'tool call')) {
        toolEntry.toolName = toolName;
        toolEntry.nameEl.textContent = toolName;
      }
      if (toolCallId) {
        toolEntry.toolCallId = toolCallId;
        chatToolLinesById.set(toolCallId, toolEntry);
      }
      if (callIndex !== null && !chatToolArgLinesByIndex.has(callIndex)) {
        chatToolArgLinesByIndex.set(callIndex, toolEntry);
      }
      // The bridge's "🛠️ Tool call [name] (id)" placeholder text is redundant
      // with the tool name already shown on the line; keep the args slot clean.
      if (!toolEntry.hasArgs && fullText && !fullText.startsWith('🛠️ Tool call [')) {
        toolEntry.argsEl.textContent = fullText;
      }
      if (!toolEntry.isDone && !toolEntry.statusEl.textContent) {
        toolEntry.statusEl.textContent = 'running';
      }
      chatScrollToBottom();
      return;
    }

    if ((levelName === 'success' || levelName === 'error') && (payload.tool_call_id || payload.tool_name)) {
      const matchedToolEntry = findChatToolEntry(payload.tool_call_id || null, payload.tool_name || '');
      if (matchedToolEntry) {
        const isError = levelName === 'error';
        matchedToolEntry.isDone = true;
        matchedToolEntry.iconEl.textContent = isError ? '✕' : '✓';
        matchedToolEntry.statusEl.textContent = isError ? 'failed' : 'done';
        matchedToolEntry.lineEl.classList.remove('done', 'error');
        matchedToolEntry.lineEl.classList.add(isError ? 'error' : 'done');
        if (payload.tool_name) {
          syncApprovalRunningState({ name: payload.tool_name, status: levelName });
        }
        chatScrollToBottom();
        return;
      }
    }

    if (levelName === 'info' && fullText.startsWith('🔍 Searching memories:')) {
      return;
    }

    if (levelName === 'info' && (payload.phase === 'turn_start' || fullText.startsWith('🚀 Turn started'))) {
      setChatStreaming(true);
      clientTurnTpsSum = 0;
      clientTurnTpsSamples = 0;
      return;
    }
    if (
      levelName === 'success' &&
      (payload.phase === 'turn_complete' || fullText.startsWith('✅ Turn completed'))
    ) {
      setChatStreaming(false);
      // Hand focus back to the input at turn end so the next prompt can be
      // typed immediately, unless the user is already typing somewhere else.
      if (chatInputEl && document.activeElement !== chatInputEl) {
        chatInputEl.focus();
      }
      if (!serverProvidesAvgTps && clientTurnTpsSamples > 0) {
        const turnMean = clientTurnTpsSum / clientTurnTpsSamples;
        clientAvgTps =
          clientSpeedTurnCount === 0
            ? turnMean
            : (clientSpeedTurnCount * clientAvgTps + turnMean) / (clientSpeedTurnCount + 1);
        clientSpeedTurnCount += 1;
        clientTurnTpsSum = 0;
        clientTurnTpsSamples = 0;
        if (sidebarSpeedAvgEl) sidebarSpeedAvgEl.textContent = clientAvgTps.toFixed(1);
      }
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
    if (argEntry && (!argEntry.lineEl || !argEntry.lineEl.isConnected)) {
      chatToolArgLinesByIndex.delete(callIndex);
      argEntry = undefined;
    }
    if (!argEntry) {
      const toolLine = createChatToolLine('⚙', 'tool call');
      argEntry = {
        ...toolLine,
        toolName: 'tool call',
        hasArgs: true,
        isDone: false,
        argumentText: '',
      };
      chatToolArgLinesByIndex.set(callIndex, argEntry);
    }
    argEntry.argumentText = (argEntry.argumentText || '') + (payload.delta || '');
    argEntry.hasArgs = argEntry.argumentText.length > 0;
    if (!argEntry.isDone) {
      argEntry.statusEl.textContent = 'calling';
    }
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
    const existingEntry = findChatToolEntry(payload.id || null, toolName);
    const reusableArgEntry =
      argEntry &&
      argEntry.lineEl &&
      argEntry.lineEl.isConnected &&
      (!argEntry.toolCallId || !payload.id || argEntry.toolCallId === payload.id)
        ? argEntry
        : null;
    const targetEntry = existingEntry || reusableArgEntry || createChatToolLine('⚙', toolName);
    // Only remove a transient delta line when it isn't owned by another tool_call_id.
    if (argEntry && targetEntry !== argEntry && (!argEntry.toolCallId || argEntry.toolCallId === payload.id)) {
      argEntry.lineEl.remove();
    }
    targetEntry.toolName = toolName;
    targetEntry.nameEl.textContent = toolName;
    if (argumentsText) {
      applyToolArgs(targetEntry, toolName, argumentsText);
    }
    if (!targetEntry.isDone) {
      targetEntry.statusEl.textContent = 'running';
    }
    if (payload.id) {
      targetEntry.toolCallId = payload.id;
      chatToolLinesById.set(payload.id, targetEntry);
    }
  }

  function cancelPendingFileAutocomplete() {
    fileAutocompleteSeq += 1;
    if (fileAutocompleteDebounceId !== null) {
      clearTimeout(fileAutocompleteDebounceId);
      fileAutocompleteDebounceId = null;
    }
    if (fileAutocompleteAbortController) {
      fileAutocompleteAbortController.abort();
      fileAutocompleteAbortController = null;
    }
  }

  function hideSlashMenu() {
    cancelPendingFileAutocomplete();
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
    cancelPendingFileAutocomplete();
    const rawValue = chatInputEl.value;
    const fileMatch = rawValue.match(/(?:^|\s)@([^\s]*)$/);
    if (fileMatch) {
      const filePrefix = fileMatch[1];
      const requestSeq = ++fileAutocompleteSeq;
      fileAutocompleteDebounceId = setTimeout(() => {
        fileAutocompleteDebounceId = null;
        if (requestSeq !== fileAutocompleteSeq || !chatInputEl || document.activeElement !== chatInputEl) {
          return;
        }
        const abortController = new AbortController();
        fileAutocompleteAbortController = abortController;
        fetch(`/api/files?prefix=${encodeURIComponent(filePrefix)}&limit=15`, {
          signal: abortController.signal,
        })
          .then((response) => response.json())
          .then((data) => {
            if (requestSeq !== fileAutocompleteSeq || !chatInputEl || document.activeElement !== chatInputEl) {
              return;
            }
            const currentMatch = chatInputEl.value.match(/(?:^|\s)@([^\s]*)$/);
            if (!currentMatch || currentMatch[1] !== filePrefix) {
              return;
            }
            const fileItems = (data.files || []).map((relPath) => ({
              name: `@${relPath}`,
              description: 'file',
              kind: 'file',
            }));
            if (fileItems.length === 0) {
              hideSlashMenu();
              return;
            }
            slashMenuItems = fileItems;
            slashMenuIndex = 0;
            renderSlashMenu();
          })
          .catch((fetchError) => {
            if (fetchError && fetchError.name === 'AbortError') return;
            if (requestSeq === fileAutocompleteSeq) hideSlashMenu();
          })
          .finally(() => {
            if (fileAutocompleteAbortController === abortController) {
              fileAutocompleteAbortController = null;
            }
          });
      }, 80);
      return;
    }
    const matchResult = rawValue.match(/^\/([a-zA-Z0-9_-]*)$/);
    if (!matchResult) {
      hideSlashMenu();
      return;
    }
    const prefixText = matchResult[1].toLowerCase();
    const skillCommands = availableSkills.map((skillEntry) => ({
      name: `/${skillEntry.name}`,
      description: skillEntry.description || 'skill',
    }));
    const allCommands = [...SLASH_COMMANDS, ...skillCommands];
    slashMenuItems = allCommands.filter((commandEntry) =>
      commandEntry.name.slice(1).toLowerCase().startsWith(prefixText)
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
    if (commandEntry.kind === 'file') {
      chatInputEl.value = chatInputEl.value.replace(/@([^\s]*)$/, `${commandEntry.name} `);
    } else {
      chatInputEl.value = `${commandEntry.name} `;
    }
    hideSlashMenu();
    chatInputEl.focus();
    autoResizeChatInput();
  }

  function autoResizeChatInput() {
    if (!chatInputEl) return;
    chatInputEl.style.height = 'auto';
    chatInputEl.style.height = `${Math.min(chatInputEl.scrollHeight, 120)}px`;
  }

  function dispatchChatMessage(text, isCommand, images) {
    const imageField = images && images.length ? { images } : {};
    const envelope = isCommand ? { type: 'command', text } : { type: 'chat', text, ...imageField };
    if (socket && socket.readyState === WebSocket.OPEN) {
      socket.send(JSON.stringify(envelope));
      return;
    }
    // REST fallback for SSE-only mode or a dropped WebSocket.
    fetch('/api/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text, ...imageField }),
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

  function renderAndSendChatMessage(rawText, isCommand, imagesToSend) {
    const userBubble = createChatMessage('user');
    userBubble.textEl.textContent = rawText;
    const statusEl = document.createElement('span');
    statusEl.className = 'chat-msg-status sent';
    statusEl.textContent = '\u2713';
    const authorRowEl = userBubble.msgEl.querySelector('.chat-msg-author');
    if (authorRowEl) authorRowEl.appendChild(statusEl);
    pendingUserStatusEl = statusEl;
    if (imagesToSend.length) {
      const imageNoteEl = document.createElement('div');
      imageNoteEl.className = 'chat-user-images';
      imageNoteEl.textContent = `\u{1F4F7} ${imagesToSend.length} image${imagesToSend.length > 1 ? 's' : ''} attached`;
      userBubble.msgEl.appendChild(imageNoteEl);
    }
    if (!isCommand && rawText) {
      pendingLocalUserMessages.push(rawText);
      if (pendingLocalUserMessages.length > MAX_PENDING_LOCAL_USER_MESSAGES) {
        pendingLocalUserMessages.shift();
      }
    }
    chatScrollToBottom();
    dispatchChatMessage(rawText, isCommand, imagesToSend);
  }

  function sendChatInput() {
    if (!chatInputEl) return;
    const rawText = chatInputEl.value.trim();
    if (!rawText && pendingChatImages.length === 0) return;
    hideSlashMenu();
    const isCommand = rawText.startsWith('/');
    const imagesToSend = isCommand ? [] : pendingChatImages.slice();
    chatInputEl.value = '';
    pendingChatImages = [];
    renderChatImageTray();
    autoResizeChatInput();
    if (!isCommand && chatStreaming) {
      queuedChatMessages.push({ text: rawText, images: imagesToSend });
      if (queuedChatMessages.length > MAX_QUEUED_CHAT_MESSAGES) {
        queuedChatMessages.shift();
      }
      syncChatQueueBadge();
      chatInputEl.focus();
      return;
    }
    renderAndSendChatMessage(rawText, isCommand, imagesToSend);
    chatInputEl.focus();
  }

  function interruptChatTurn() {
    clearQueuedChatMessages();
    if (socket && socket.readyState === WebSocket.OPEN) {
      socket.send(JSON.stringify({ type: 'interrupt' }));
      return;
    }
    fetch('/api/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text: '/interrupt' }),
    }).catch((interruptError) => {
      appendChatSystemLine('error', `Interrupt failed: ${interruptError.message}`);
    });
  }

  function updateJumpBottomVisibility() {
    if (!chatJumpBottomBtn || !chatMessagesEl) return;
    const hasScrollableContent = chatMessagesEl.scrollHeight > chatMessagesEl.clientHeight + 60;
    chatJumpBottomBtn.classList.toggle('hidden', chatFollowing || !hasScrollableContent);
  }

  function copyCodeText(copyBtn, rawCodeText) {
    const markCopied = () => {
      copyBtn.classList.add('copied');
      const iconEl = copyBtn.querySelector('.material-symbols-outlined');
      const labelEl = copyBtn.querySelector('span:last-child');
      if (iconEl) iconEl.textContent = 'check';
      if (labelEl) labelEl.textContent = 'Copied';
      setTimeout(() => {
        copyBtn.classList.remove('copied');
        if (iconEl) iconEl.textContent = 'content_copy';
        if (labelEl) labelEl.textContent = 'Copy';
      }, 1500);
    };
    if (navigator.clipboard && typeof navigator.clipboard.writeText === 'function') {
      navigator.clipboard.writeText(rawCodeText).then(markCopied).catch(() => {});
      return;
    }
    const tempArea = document.createElement('textarea');
    tempArea.value = rawCodeText;
    tempArea.style.position = 'fixed';
    tempArea.style.opacity = '0';
    document.body.appendChild(tempArea);
    tempArea.select();
    try {
      document.execCommand('copy');
      markCopied();
    } catch (_copyError) {
      // Ignore clipboard failure.
    }
    tempArea.remove();
  }

  if (chatMessagesEl) {
    const cancelProgrammaticScroll = () => {
      chatProgrammaticScrollUntil = 0;
    };
    chatMessagesEl.addEventListener('wheel', cancelProgrammaticScroll, { passive: true });
    chatMessagesEl.addEventListener('pointerdown', cancelProgrammaticScroll, { passive: true });
    chatMessagesEl.addEventListener('touchstart', cancelProgrammaticScroll, { passive: true });
    chatMessagesEl.addEventListener('scroll', () => {
      const distanceFromBottom =
        chatMessagesEl.scrollHeight - chatMessagesEl.scrollTop - chatMessagesEl.clientHeight;
      if (distanceFromBottom < 40) {
        chatProgrammaticScrollUntil = 0;
        chatFollowing = true;
      } else if (Date.now() < chatProgrammaticScrollUntil) {
        chatFollowing = true;
      } else {
        chatFollowing = false;
      }
      updateJumpBottomVisibility();
    });
    chatMessagesEl.addEventListener('click', (clickEvent) => {
      const copyBtn = clickEvent.target.closest('.md-code-copy');
      if (!copyBtn) return;
      clickEvent.stopPropagation();
      const codeWrap = copyBtn.closest('.md-code-wrap');
      const codeEl = codeWrap ? codeWrap.querySelector('pre code') : null;
      if (codeEl) copyCodeText(copyBtn, codeEl.textContent || '');
    });
  }

  if (chatJumpBottomBtn && chatMessagesEl) {
    chatJumpBottomBtn.addEventListener('click', () => {
      chatFollowing = true;
      chatProgrammaticScrollUntil = Date.now() + 700;
      chatJumpBottomBtn.classList.add('hidden');
      chatMessagesEl.scrollTo({ top: chatMessagesEl.scrollHeight, behavior: 'smooth' });
    });
  }

  if (chatInputEl) {
    chatInputEl.addEventListener('paste', handleChatPaste);
    chatInputEl.addEventListener('blur', () => {
      hideSlashMenu();
    });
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
          keyEvent.stopPropagation();
          hideSlashMenu();
          return;
        }
      }
      if (keyEvent.key === 'Enter' && !keyEvent.shiftKey) {
        keyEvent.preventDefault();
        sendChatInput();
        return;
      }
      if (keyEvent.key === 'Escape' && chatStreaming && !hasAnyOverlayOpen()) {
        keyEvent.preventDefault();
        keyEvent.stopPropagation();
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

  if (chatQueueBadgeEl) {
    chatQueueBadgeEl.addEventListener('click', () => {
      clearQueuedChatMessages();
    });
  }

  if (chatClearBtn) {
    chatClearBtn.addEventListener('click', () => {
      // Instant local feedback, then dispatch the real /clear command so the
      // session context resets and every client's view wipes via SCREEN_CLEAR.
      // A DOM-only wipe left the conversation alive server-side and replayed
      // it on reconnect.
      clearChatPanel();
      dispatchChatMessage('/clear', true, []);
      if (chatInputEl) chatInputEl.focus();
    });
  }

  // Settings modal: schema-driven editor generated from the SETTINGS_SCHEMA
  // wire payload — the same schema that drives the TUI settings screen. Tabs,
  // groups and widgets render generically; Save diffs against the payload
  // values and sends one settings_save with changed key_paths plus the
  // dynamic extras (permissions, system prompt, MCP servers, raw YAML).
  const settingsModalEl = document.getElementById('settings-modal');
  const settingsBtn = document.getElementById('settings-btn');
  const settingsCloseBtn = document.getElementById('settings-close-btn');
  const settingsSaveBtn = document.getElementById('settings-save-btn');
  const settingsStatusEl = document.getElementById('settings-status');
  const settingsTabsEl = document.getElementById('settings-tabs');
  const settingsContentEl = document.getElementById('settings-content');
  const settingsConfigFileEl = document.getElementById('settings-config-file');
  let settingsPayload = null;
  let settingsActiveTab = 'tab-llm';
  let settingsEditorState = 'closed'; // 'closed' | 'clean' | 'dirty' | 'saving'
  const settingsDraft = {
    changesByWidgetId: new Map(), // widgetId -> { key_path, value }
    toolPermissions: new Map(), // name -> value
    categoryPermissions: new Map(), // name -> value
    systemPrompt: null,
    mcpServersText: null,
    rawYaml: null,
  };

  function isSettingsModalOpen() {
    return Boolean(settingsModalEl && !settingsModalEl.classList.contains('hidden'));
  }

  function setSettingsEditorState(nextState) {
    settingsEditorState = nextState;
    if (settingsSaveBtn) {
      settingsSaveBtn.disabled = nextState === 'saving';
    }
  }

  function resetSettingsDraft() {
    settingsDraft.changesByWidgetId.clear();
    settingsDraft.toolPermissions.clear();
    settingsDraft.categoryPermissions.clear();
    settingsDraft.systemPrompt = null;
    settingsDraft.mcpServersText = null;
    settingsDraft.rawYaml = null;
  }

  function hasSettingsDraftChanges() {
    return (
      settingsDraft.changesByWidgetId.size > 0 ||
      settingsDraft.toolPermissions.size > 0 ||
      settingsDraft.categoryPermissions.size > 0 ||
      settingsDraft.systemPrompt !== null ||
      settingsDraft.mcpServersText !== null ||
      settingsDraft.rawYaml !== null
    );
  }

  let settingsCalibrating = false;

  function syncCalibrationButtonState() {
    const calibrateBtn = document.getElementById('settings-calibrate-btn');
    if (!calibrateBtn) return;
    calibrateBtn.disabled = settingsCalibrating;
    calibrateBtn.textContent = settingsCalibrating ? 'Calibrating…' : 'Calibrate Model';
  }

  function handleSettingsDisconnectWhileSaving() {
    if (settingsEditorState === 'saving') {
      setSettingsEditorState('dirty');
      settingsSetStatus('Connection lost while saving — click Save to retry.');
    }
    if (settingsCalibrating) {
      settingsCalibrating = false;
      syncCalibrationButtonState();
    }
  }

  function captureCurrentSettingsTabDraft() {
    if (!settingsContentEl || !settingsPayload) return;
    settingsContentEl.querySelectorAll('[data-widget-id]').forEach((widgetEl) => {
      const widgetId = widgetEl.dataset.widgetId;
      const widgetKind = widgetEl.dataset.widget;
      const originalValue = widgetEl.dataset.original || '';
      let currentValue;
      if (widgetKind === 'checkbox_grid') {
        currentValue = Array.from(widgetEl.querySelectorAll('input[type=checkbox]'))
          .filter((checkEl) => checkEl.checked)
          .map((checkEl) => checkEl.dataset.panelId);
      } else if (widgetKind === 'switch') {
        currentValue = widgetEl.checked ? 'True' : 'False';
      } else {
        currentValue = widgetEl.value;
      }
      const comparableCurrent = Array.isArray(currentValue) ? currentValue.join(', ') : String(currentValue);
      if (comparableCurrent !== originalValue) {
        settingsDraft.changesByWidgetId.set(widgetId, {
          key_path: JSON.parse(widgetEl.dataset.keyPath),
          value: currentValue,
        });
      } else {
        settingsDraft.changesByWidgetId.delete(widgetId);
      }
    });

    const toolPermEls = settingsContentEl.querySelectorAll('[data-perm-kind=tool]');
    if (toolPermEls.length > 0) {
      toolPermEls.forEach((selectEl) => {
        settingsDraft.toolPermissions.set(selectEl.dataset.permName, selectEl.value);
      });
    }
    const catPermEls = settingsContentEl.querySelectorAll('[data-perm-kind=category]');
    if (catPermEls.length > 0) {
      catPermEls.forEach((selectEl) => {
        settingsDraft.categoryPermissions.set(selectEl.dataset.permName, selectEl.value);
      });
    }

    const promptEl = document.getElementById('settings-system-prompt');
    if (promptEl && !promptEl.disabled) {
      settingsDraft.systemPrompt = promptEl.value !== promptEl.dataset.original ? promptEl.value : null;
    }
    const mcpEl = document.getElementById('settings-mcp');
    if (mcpEl) {
      settingsDraft.mcpServersText = mcpEl.value !== (mcpEl.dataset.original || '') ? mcpEl.value : null;
    }
    const yamlEl = document.getElementById('settings-yaml');
    if (yamlEl) {
      settingsDraft.rawYaml = yamlEl.value !== (settingsPayload.raw_yaml || '') ? yamlEl.value : null;
    }
  }

  function settingsSetStatus(text) {
    if (settingsStatusEl) settingsStatusEl.textContent = text;
  }

  // Pull ui.scrollback_limit out of the settings schema payload (TUI parity
  // for the chat console's eviction window).
  function readScrollbackLimitFromPayload(payload) {
    for (const tabSpec of payload.schema || []) {
      for (const groupSpec of tabSpec.groups || []) {
        for (const fieldSpec of groupSpec.fields || []) {
          if (fieldSpec.widget_id === 'ui_scrollback_limit') {
            const parsedLimit = parseInt(fieldSpec.value, 10);
            return Number.isFinite(parsedLimit) && parsedLimit > 0 ? parsedLimit : null;
          }
        }
      }
    }
    return null;
  }

  function findSettingsFieldValue(payload, widgetId) {
    for (const tabSpec of payload.schema || []) {
      for (const groupSpec of tabSpec.groups || []) {
        for (const fieldSpec of groupSpec.fields || []) {
          if (fieldSpec.widget_id === widgetId) {
            return fieldSpec.value;
          }
        }
      }
    }
    return null;
  }

  function hexRelativeLuminance(hexColor) {
    const normalized = normalizeHexColor(hexColor, '#000000');
    const redChan = parseInt(normalized.slice(1, 3), 16) / 255;
    const greenChan = parseInt(normalized.slice(3, 5), 16) / 255;
    const blueChan = parseInt(normalized.slice(5, 7), 16) / 255;
    const toLinear = (channelVal) =>
      channelVal <= 0.03928 ? channelVal / 12.92 : Math.pow((channelVal + 0.055) / 1.055, 2.4);
    return 0.2126 * toLinear(redChan) + 0.7152 * toLinear(greenChan) + 0.0722 * toLinear(blueChan);
  }

  function mixHexColors(baseHex, targetHex, weight) {
    const clampedWeight = Math.max(0, Math.min(1, Number(weight) || 0));
    const normBase = normalizeHexColor(baseHex, '#000000');
    const normTarget = normalizeHexColor(targetHex, '#000000');
    const blendChannel = (offsetIndex) => {
      const startVal = parseInt(normBase.slice(offsetIndex, offsetIndex + 2), 16);
      const endVal = parseInt(normTarget.slice(offsetIndex, offsetIndex + 2), 16);
      const blended = Math.round(startVal + (endVal - startVal) * clampedWeight);
      return blended.toString(16).padStart(2, '0');
    };
    return `#${blendChannel(1)}${blendChannel(3)}${blendChannel(5)}`;
  }

  function applySidebarPanelsConfig(payload) {
    const rawPanels = findSettingsFieldValue(payload, 'ui_sidebar_panels');
    if (typeof rawPanels !== 'string' || !rawPanels.trim()) return;
    const configuredIds = rawPanels
      .split(',')
      .map((entry) => entry.trim())
      .filter(Boolean);
    if (configuredIds.length === 0) return;

    const panelAliasMap = {
      mcp_status: 'mcp',
      memory_association: 'memory-assoc',
      sys_info: 'sysinfo',
      temp: 'tuning',
      temperature: 'tuning',
      reasoning: 'tuning',
    };
    const orderByWebId = new Map();
    orderByWebId.set('session', -1);
    configuredIds.forEach((tuiPanelId, listIndex) => {
      const webPanelId = panelAliasMap[tuiPanelId] || tuiPanelId;
      if (!orderByWebId.has(webPanelId)) {
        orderByWebId.set(webPanelId, listIndex);
      }
    });

    document.querySelectorAll('#sidebar > .sidebar-panel').forEach((panelEl) => {
      const webPanelId = panelEl.dataset.panel;
      if (!webPanelId) return;
      if (orderByWebId.has(webPanelId)) {
        panelEl.classList.remove('hidden');
        panelEl.style.order = String(orderByWebId.get(webPanelId));
      } else {
        panelEl.classList.add('hidden');
        panelEl.style.order = '';
      }
    });
  }

  const THEME_CONTROLLED_CSS_VARS = [
    '--bg-dark',
    '--panel-bg',
    '--surface-elevated',
    '--surface-hover',
    '--drawer-bg',
    '--border-color',
    '--border-strong',
    '--border-hover',
    '--text-main',
    '--text-muted',
    '--text-dim',
    '--accent-cyan',
    '--accent-purple',
    '--accent-green',
    '--accent-amber',
    '--accent-rose',
  ];

  function clearInlineThemeVars() {
    THEME_CONTROLLED_CSS_VARS.forEach((cssVarName) => {
      document.documentElement.style.removeProperty(cssVarName);
    });
    document.documentElement.style.colorScheme = '';
  }

  function applyCustomColorsConfig(payload, options) {
    if (!payload) return;
    const forceApply = Boolean(options && options.force);
    let storedThemeId = null;
    try {
      storedThemeId = localStorage.getItem('dendrophis_web_theme');
    } catch (_storageError) {
      storedThemeId = null;
    }
    const shouldUseCustom =
      forceApply ||
      pendingCustomColorSave ||
      activeWebThemeId === 'custom' ||
      storedThemeId === 'custom' ||
      (payload.ui_theme === 'dendrophis-custom' && !storedThemeId);
    if (!shouldUseCustom) {
      const targetThemeId = activeWebThemeId || storedThemeId || 'obsidian';
      if (targetThemeId !== 'custom') {
        applyCssThemeById(targetThemeId, { persist: false });
      }
      return;
    }
    if (pendingCustomColorSave || forceApply) {
      pendingCustomColorSave = false;
      activeWebThemeId = 'custom';
      try {
        localStorage.setItem('dendrophis_web_theme', 'custom');
      } catch (_storageError) {
        // Ignore storage errors.
      }
    }
    setThemeStylesheetHref('');
    clearInlineThemeVars();
    const rootStyle = document.documentElement.style;
    const accentMap = [
      ['ui_colors_primary', '--accent-cyan'],
      ['ui_colors_secondary', '--accent-purple'],
      ['ui_colors_success', '--accent-green'],
      ['ui_colors_warning', '--accent-amber'],
      ['ui_colors_danger', '--accent-rose'],
    ];
    accentMap.forEach(([widgetId, cssVarName]) => {
      const rawValue = findSettingsFieldValue(payload, widgetId);
      const validHex = rawValue ? normalizeHexColor(rawValue, '') : '';
      if (validHex) {
        rootStyle.setProperty(cssVarName, validHex);
      }
    });
    const surfaceVal = findSettingsFieldValue(payload, 'ui_colors_surface');
    const textVal = findSettingsFieldValue(payload, 'ui_colors_text');
    const neutralVal = findSettingsFieldValue(payload, 'ui_colors_neutral');
    const surfaceHex = surfaceVal ? normalizeHexColor(surfaceVal, '') : '';
    const textHex = textVal ? normalizeHexColor(textVal, '') : '';
    const neutralHex = neutralVal ? normalizeHexColor(neutralVal, '') : '';
    if (surfaceHex) {
      const isLightSurface = hexRelativeLuminance(surfaceHex) > 0.45;
      rootStyle.colorScheme = isLightSurface ? 'light' : 'dark';
      const bgDarkHex = isLightSurface
        ? mixHexColors(surfaceHex, '#0f172a', 0.06)
        : mixHexColors(surfaceHex, '#000000', 0.28);
      const elevatedHex = isLightSurface
        ? mixHexColors(surfaceHex, '#0f172a', 0.03)
        : mixHexColors(surfaceHex, '#ffffff', 0.05);
      const hoverHex = isLightSurface
        ? mixHexColors(surfaceHex, '#0f172a', 0.08)
        : mixHexColors(surfaceHex, '#ffffff', 0.1);
      const drawerHex = isLightSurface
        ? mixHexColors(surfaceHex, '#0f172a', 0.02)
        : mixHexColors(surfaceHex, '#000000', 0.14);
      rootStyle.setProperty('--bg-dark', bgDarkHex);
      rootStyle.setProperty('--panel-bg', surfaceHex);
      rootStyle.setProperty('--surface-elevated', elevatedHex);
      rootStyle.setProperty('--surface-hover', hoverHex);
      rootStyle.setProperty('--drawer-bg', drawerHex);
      if (isLightSurface) {
        rootStyle.setProperty('--border-color', 'rgba(15, 23, 42, 0.12)');
        rootStyle.setProperty('--border-strong', 'rgba(15, 23, 42, 0.2)');
        rootStyle.setProperty('--border-hover', 'rgba(15, 23, 42, 0.3)');
      } else {
        rootStyle.setProperty('--border-color', 'rgba(255, 255, 255, 0.08)');
        rootStyle.setProperty('--border-strong', 'rgba(255, 255, 255, 0.14)');
        rootStyle.setProperty('--border-hover', 'rgba(255, 255, 255, 0.22)');
      }
      if (textHex && Math.abs(hexRelativeLuminance(surfaceHex) - hexRelativeLuminance(textHex)) >= 0.25) {
        rootStyle.setProperty('--text-main', textHex);
        const hasReadableNeutral =
          neutralHex && Math.abs(hexRelativeLuminance(surfaceHex) - hexRelativeLuminance(neutralHex)) >= 0.15;
        rootStyle.setProperty('--text-muted', hasReadableNeutral ? neutralHex : mixHexColors(textHex, surfaceHex, 0.38));
        rootStyle.setProperty('--text-dim', mixHexColors(textHex, surfaceHex, 0.56));
      }
    }
  }

  function renderSettingsSchema(payload) {
    if (!payload || !Array.isArray(payload.schema)) return;
    settingsPayload = payload;
    if (settingsConfigFileEl) {
      settingsConfigFileEl.innerHTML = '';
      (payload.config_files || []).forEach((filePath) => {
        const optionEl = document.createElement('option');
        optionEl.value = filePath;
        const fileName = filePath.split('/').pop();
        optionEl.textContent = fileName;
        settingsConfigFileEl.appendChild(optionEl);
      });
      settingsConfigFileEl.value = payload.config_path || '';
    }
    const scrollbackLimit = readScrollbackLimitFromPayload(payload);
    if (scrollbackLimit !== null) {
      chatScrollbackLimit = scrollbackLimit;
      applyChatScrollbackLimit();
    }
    applySidebarPanelsConfig(payload);
    applyCustomColorsConfig(payload);
    if (isSettingsModalOpen() && settingsEditorState === 'saving') {
      return;
    }
    if (isSettingsModalOpen() && settingsEditorState === 'dirty') {
      settingsSetStatus('Config updated externally — Save to apply your edits or close/reopen to reload.');
      return;
    }
    resetSettingsDraft();
    setSettingsEditorState(isSettingsModalOpen() ? 'clean' : 'closed');
    renderSettingsTabs();
    renderSettingsTab();
    settingsSetStatus('');
  }

  function renderSettingsTabs() {
    if (!settingsTabsEl || !settingsPayload) return;
    settingsTabsEl.innerHTML = '';
    const tabList = settingsPayload.schema.slice();
    tabList.push({ id: 'tab-yaml', title: 'Advanced (YAML)' });
    tabList.forEach((tabSpec) => {
      const tabBtn = document.createElement('button');
      tabBtn.type = 'button';
      tabBtn.className = 'settings-tab' + (tabSpec.id === settingsActiveTab ? ' settings-tab-active' : '');
      tabBtn.textContent = tabSpec.title;
      tabBtn.addEventListener('click', () => {
        captureCurrentSettingsTabDraft();
        settingsActiveTab = tabSpec.id;
        renderSettingsTabs();
        renderSettingsTab();
      });
      settingsTabsEl.appendChild(tabBtn);
    });
  }

  function normalizeHexColor(rawColor, fallbackHex) {
    const trimmed = String(rawColor || '').trim();
    if (/^#[0-9a-f]{6}$/i.test(trimmed)) return trimmed.toLowerCase();
    if (/^#[0-9a-f]{3}$/i.test(trimmed)) {
      const redChar = trimmed[1];
      const greenChar = trimmed[2];
      const blueChar = trimmed[3];
      return `#${redChar}${redChar}${greenChar}${greenChar}${blueChar}${blueChar}`.toLowerCase();
    }
    return fallbackHex;
  }

  function updateSettingsColorPreview() {
    const previewEl = document.getElementById('settings-color-preview');
    if (!previewEl || !settingsContentEl) return;
    const readColor = (widgetId, fallbackHex) => {
      const inputEl = settingsContentEl.querySelector(`[data-widget-id="${widgetId}"]`);
      return normalizeHexColor(inputEl ? inputEl.value : '', fallbackHex);
    };
    const palette = {
      primary: readColor('ui_colors_primary', '#60a5fa'),
      secondary: readColor('ui_colors_secondary', '#a78bfa'),
      success: readColor('ui_colors_success', '#4ade80'),
      warning: readColor('ui_colors_warning', '#fbbf24'),
      danger: readColor('ui_colors_danger', '#f87171'),
      surface: readColor('ui_colors_surface', '#14171c'),
      text: readColor('ui_colors_text', '#d8dee9'),
      neutral: readColor('ui_colors_neutral', '#9ca3af'),
    };
    previewEl.style.background = palette.surface;
    previewEl.style.color = palette.text;
    previewEl.style.borderColor = `${palette.neutral}55`;
    const titleEl = previewEl.querySelector('.settings-color-preview-title');
    if (titleEl) titleEl.style.color = palette.primary;
    const subEl = previewEl.querySelector('.settings-color-preview-sub');
    if (subEl) subEl.style.color = palette.neutral;
    const bodyEl = previewEl.querySelector('.settings-color-preview-body');
    if (bodyEl) bodyEl.style.color = palette.text;
    const secondaryPill = previewEl.querySelector('[data-preview-pill="secondary"]');
    if (secondaryPill) secondaryPill.style.color = palette.secondary;
    const successPill = previewEl.querySelector('[data-preview-pill="success"]');
    if (successPill) successPill.style.color = palette.success;
    const warningPill = previewEl.querySelector('[data-preview-pill="warning"]');
    if (warningPill) warningPill.style.color = palette.warning;
    const dangerPill = previewEl.querySelector('[data-preview-pill="danger"]');
    if (dangerPill) dangerPill.style.color = palette.danger;
    const swatchKeys = ['primary', 'secondary', 'success', 'warning', 'danger', 'surface', 'text', 'neutral'];
    swatchKeys.forEach((swatchKey) => {
      const dotEl = previewEl.querySelector(`[data-preview-swatch="${swatchKey}"]`);
      if (dotEl) {
        dotEl.style.background = palette[swatchKey];
        dotEl.title = `${swatchKey}: ${palette[swatchKey].toUpperCase()}`;
      }
    });
  }

  function buildSettingsColorPreviewCard() {
    const previewEl = document.createElement('div');
    previewEl.id = 'settings-color-preview';
    previewEl.className = 'settings-color-preview';

    const headEl = document.createElement('div');
    headEl.className = 'settings-color-preview-head';
    const titleEl = document.createElement('span');
    titleEl.className = 'settings-color-preview-title';
    titleEl.textContent = 'Live Theme Preview';
    const subEl = document.createElement('span');
    subEl.className = 'settings-color-preview-sub';
    subEl.textContent = 'ui.colors';
    headEl.append(titleEl, subEl);

    const bodyEl = document.createElement('div');
    bodyEl.className = 'settings-color-preview-body';
    bodyEl.textContent = 'Sample body text showing surface contrast and accent hierarchy.';

    const pillsEl = document.createElement('div');
    pillsEl.className = 'settings-color-preview-pills';
    const pillSpecs = [
      ['secondary', 'Secondary'],
      ['success', 'Success'],
      ['warning', 'Warning'],
      ['danger', 'Danger'],
    ];
    pillSpecs.forEach(([pillKey, pillLabel]) => {
      const pillEl = document.createElement('span');
      pillEl.className = 'settings-color-preview-pill';
      pillEl.dataset.previewPill = pillKey;
      pillEl.textContent = pillLabel;
      pillsEl.appendChild(pillEl);
    });

    const swatchesEl = document.createElement('div');
    swatchesEl.className = 'settings-color-preview-swatches';
    ['primary', 'secondary', 'success', 'warning', 'danger', 'surface', 'text', 'neutral'].forEach((swatchKey) => {
      const dotEl = document.createElement('span');
      dotEl.className = 'settings-color-preview-dot';
      dotEl.dataset.previewSwatch = swatchKey;
      swatchesEl.appendChild(dotEl);
    });

    previewEl.append(headEl, bodyEl, pillsEl, swatchesEl);
    return previewEl;
  }

  // Reusable Settings model chooser popover (shares look, search, and favorites with chat chooser).
  const SETTINGS_MODEL_FIELDS = {
    llm_model: { title: 'Choose Model', mode: 'text', allowClear: false, placeholder: 'Select model…' },
    llm_code_writer_model: {
      title: 'Code Writer Model',
      mode: 'text',
      allowClear: true,
      placeholder: 'Default (same as Model)',
    },
    llm_code_reviewer_model: {
      title: 'Code Reviewer Model',
      mode: 'text',
      allowClear: true,
      placeholder: 'Default (same as Model)',
    },
    memory_model: {
      title: 'Choose Embedding Model',
      mode: 'embedding',
      allowClear: false,
      placeholder: 'Select embedding model…',
    },
  };
  const settingsModelPickerEl = document.getElementById('settings-model-picker');
  const settingsModelPickerTitleEl = document.getElementById('settings-model-picker-title');
  const settingsModelPickerStatusEl = document.getElementById('settings-model-picker-status');
  const settingsModelPickerSearchEl = document.getElementById('settings-model-picker-search');
  const settingsModelPickerListEl = document.getElementById('settings-model-picker-list');
  const settingsModelPickerAllWrapEl = document.getElementById('settings-model-picker-all-wrap');
  const settingsModelPickerShowAllEl = document.getElementById('settings-model-picker-show-all');
  const settingsModelPickerFavBtnEl = document.getElementById('settings-model-picker-fav');
  const settingsModelPickerClearBtnEl = document.getElementById('settings-model-picker-clear');
  const settingsModelPickerSelectBtnEl = document.getElementById('settings-model-picker-select');
  const settingsModelPickerCancelBtnEl = document.getElementById('settings-model-picker-cancel');

  let settingsModelTargetInput = null;
  let settingsModelTargetSpec = null;
  let settingsModelTargetControl = null;
  let settingsModelHighlightedId = '';
  let settingsModelVisibleIds = [];

  function setSettingsModelPickerStatus(statusText) {
    if (settingsModelPickerStatusEl) settingsModelPickerStatusEl.textContent = statusText;
  }

  function getSettingsModelCandidates() {
    if (!settingsModelTargetSpec) return { models: [], fallbackAll: false, modeLabel: 'models' };
    if (settingsModelTargetSpec.mode === 'embedding') {
      if (settingsModelPickerAllWrapEl) settingsModelPickerAllWrapEl.classList.remove('hidden');
      const embeddingMatches = allCatalogModels.filter(
        (modelEntry) =>
          modelEntry.is_text_generation === false ||
          /embed|bge|nomic|e5|gte|minilm/i.test(String(modelEntry.id || ''))
      );
      const showAll = Boolean(settingsModelPickerShowAllEl && settingsModelPickerShowAllEl.checked);
      if (showAll || embeddingMatches.length === 0) {
        return {
          models: allCatalogModels,
          fallbackAll: !showAll && embeddingMatches.length === 0 && allCatalogModels.length > 0,
          modeLabel: 'catalog models',
        };
      }
      return { models: embeddingMatches, fallbackAll: false, modeLabel: 'embedding models' };
    }
    if (settingsModelPickerAllWrapEl) settingsModelPickerAllWrapEl.classList.add('hidden');
    return { models: modelPickerModels, fallbackAll: false, modeLabel: 'text models' };
  }

  function syncSettingsModelPickerButtons() {
    if (!settingsModelPickerFavBtnEl || !settingsModelPickerSelectBtnEl) return;
    const hasHighlight = Boolean(settingsModelHighlightedId);
    const isFavorite = modelPickerFavorites.has(settingsModelHighlightedId);
    settingsModelPickerFavBtnEl.textContent = isFavorite ? '★' : '☆';
    setTooltipText(
      settingsModelPickerFavBtnEl,
      hasHighlight ? (isFavorite ? 'Unfavorite' : 'Favorite') : 'Toggle favorite'
    );
    settingsModelPickerFavBtnEl.disabled = !hasHighlight || favoriteToggleInFlight;
    settingsModelPickerSelectBtnEl.disabled = !hasHighlight;
  }

  function renderSettingsModelPickerList() {
    if (!settingsModelPickerListEl || !settingsModelTargetSpec) return;
    const { models: candidateModels, fallbackAll, modeLabel } = getSettingsModelCandidates();
    const currentValue = settingsModelTargetInput ? settingsModelTargetInput.value.trim() : '';
    const filterText = (settingsModelPickerSearchEl ? settingsModelPickerSearchEl.value : '').trim().toLowerCase();

    const sortedModels = [...candidateModels].sort((leftModel, rightModel) => {
      const leftRank = [
        leftModel.id === currentValue ? 0 : 1,
        modelPickerFavorites.has(leftModel.id) ? 0 : 1,
        leftModel.id,
      ];
      const rightRank = [
        rightModel.id === currentValue ? 0 : 1,
        modelPickerFavorites.has(rightModel.id) ? 0 : 1,
        rightModel.id,
      ];
      for (let rankIndex = 0; rankIndex < leftRank.length; rankIndex += 1) {
        if (leftRank[rankIndex] !== rightRank[rankIndex]) return leftRank[rankIndex] < rightRank[rankIndex] ? -1 : 1;
      }
      return 0;
    });

    const visibleModels = sortedModels.filter((modelEntry) =>
      String(modelEntry.id || '').toLowerCase().includes(filterText)
    );
    settingsModelVisibleIds = visibleModels.map((modelEntry) => modelEntry.id);
    if (!settingsModelVisibleIds.includes(settingsModelHighlightedId)) {
      settingsModelHighlightedId = settingsModelVisibleIds.length > 0 ? settingsModelVisibleIds[0] : '';
    }

    settingsModelPickerListEl.innerHTML = '';
    if (candidateModels.length === 0) {
      settingsModelPickerListEl.innerHTML =
        '<div class="empty-state">No models loaded from provider — type a model ID manually.</div>';
      setSettingsModelPickerStatus('0 models');
      syncSettingsModelPickerButtons();
      return;
    }

    visibleModels.forEach((modelEntry) => {
      const rowEl = document.createElement('button');
      rowEl.type = 'button';
      rowEl.className = 'model-picker-row';
      if (modelEntry.id === settingsModelHighlightedId) rowEl.classList.add('highlighted');
      rowEl.dataset.modelId = modelEntry.id;
      rowEl.title = modelEntry.id;

      const starEl = document.createElement('span');
      starEl.className = 'model-picker-star';
      starEl.textContent = modelPickerFavorites.has(modelEntry.id) ? '★' : '☆';

      const idEl = document.createElement('span');
      idEl.className = 'model-picker-id';
      idEl.textContent = modelEntry.id;

      const metaParts = [];
      if (modelEntry.id === currentValue) metaParts.push('● selected');
      if (modelEntry.is_text_generation === false) {
        metaParts.push('embedding');
      } else {
        metaParts.push(modelEntry.supports_tools ? '✓ tools' : '✗ tools');
      }
      if (modelEntry.context_window) {
        metaParts.push(`${Math.round(modelEntry.context_window / 1024)}k ctx`);
      }
      metaParts.push(modelEntry.cost_per_1m > 0 ? `$${modelEntry.cost_per_1m.toFixed(2)}/1M` : 'free');

      const metaEl = document.createElement('span');
      metaEl.className = 'model-picker-meta';
      metaEl.textContent = metaParts.join(' · ');

      rowEl.append(starEl, idEl, metaEl);
      rowEl.addEventListener('click', (rowClickEvent) => {
        rowClickEvent.stopPropagation();
        settingsModelHighlightedId = modelEntry.id;
        settingsModelPickerListEl.querySelectorAll('.model-picker-row').forEach((existingRow) => {
          existingRow.classList.toggle('highlighted', existingRow.dataset.modelId === settingsModelHighlightedId);
        });
        syncSettingsModelPickerButtons();
      });
      rowEl.addEventListener('dblclick', (dblClickEvent) => {
        dblClickEvent.stopPropagation();
        settingsModelHighlightedId = modelEntry.id;
        applySettingsModelSelection(modelEntry.id);
      });
      settingsModelPickerListEl.appendChild(rowEl);
    });

    if (filterText) {
      setSettingsModelPickerStatus(`${visibleModels.length} of ${candidateModels.length} match "${filterText}"`);
    } else if (fallbackAll) {
      setSettingsModelPickerStatus(`No embedding tag · ${visibleModels.length} catalog models`);
    } else {
      setSettingsModelPickerStatus(`${visibleModels.length} ${modeLabel}`);
    }
    syncSettingsModelPickerButtons();
  }

  function positionSettingsModelPicker(anchorEl) {
    if (!settingsModelPickerEl || !anchorEl) return;
    const anchorRect = anchorEl.getBoundingClientRect();
    settingsModelPickerEl.style.left = '12px';
    settingsModelPickerEl.style.top = '12px';
    const pickerRect = settingsModelPickerEl.getBoundingClientRect();
    const edgePadding = 12;
    const gapOffset = 6;

    let topPos = anchorRect.bottom + gapOffset;
    if (topPos + pickerRect.height > window.innerHeight - edgePadding) {
      topPos = Math.max(edgePadding, anchorRect.top - pickerRect.height - gapOffset);
    }
    let leftPos = anchorRect.right - pickerRect.width;
    leftPos = Math.max(edgePadding, Math.min(window.innerWidth - pickerRect.width - edgePadding, leftPos));

    settingsModelPickerEl.style.left = `${Math.round(leftPos)}px`;
    settingsModelPickerEl.style.top = `${Math.round(topPos)}px`;
  }

  function openSettingsModelPicker(inputEl, controlWrap, modelFieldSpec) {
    if (!settingsModelPickerEl) return;
    settingsModelTargetInput = inputEl;
    settingsModelTargetControl = controlWrap;
    settingsModelTargetSpec = modelFieldSpec;
    settingsModelHighlightedId = inputEl.value.trim();

    if (settingsModelPickerTitleEl) settingsModelPickerTitleEl.textContent = modelFieldSpec.title;
    if (settingsModelPickerSearchEl) settingsModelPickerSearchEl.value = '';
    if (settingsModelPickerShowAllEl) settingsModelPickerShowAllEl.checked = false;
    if (settingsModelPickerClearBtnEl) {
      settingsModelPickerClearBtnEl.classList.toggle('hidden', !modelFieldSpec.allowClear);
    }

    settingsModelPickerEl.classList.remove('hidden');
    renderSettingsModelPickerList();
    positionSettingsModelPicker(controlWrap || inputEl);
    if (settingsModelPickerSearchEl) settingsModelPickerSearchEl.focus();
  }

  function closeSettingsModelPicker() {
    if (settingsModelPickerEl) settingsModelPickerEl.classList.add('hidden');
    settingsModelTargetInput = null;
    settingsModelTargetSpec = null;
    settingsModelTargetControl = null;
    settingsModelHighlightedId = '';
    settingsModelVisibleIds = [];
  }

  function applySettingsModelSelection(selectedModelId) {
    if (settingsModelTargetInput) {
      settingsModelTargetInput.value = selectedModelId;
      settingsModelTargetInput.dispatchEvent(new Event('change', { bubbles: true }));
    }
    closeSettingsModelPicker();
  }

  async function toggleSettingsModelFavorite() {
    if (!settingsModelHighlightedId || favoriteToggleInFlight) return;
    const targetModelId = settingsModelHighlightedId;
    const requestSeq = ++favoriteToggleSeq;
    favoriteToggleInFlight = true;
    syncModelPickerButtons();
    syncSettingsModelPickerButtons();
    try {
      const response = await fetch('/api/model-favorite', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ id: targetModelId }),
      });
      const favoriteResult = await response.json();
      if (requestSeq !== favoriteToggleSeq) return;
      if (favoriteResult.error) {
        setSettingsModelPickerStatus(favoriteResult.error);
        return;
      }
      modelPickerFavorites = new Set(Array.isArray(favoriteResult.favorites) ? favoriteResult.favorites : []);
      renderModelPickerList();
      renderSettingsModelPickerList();
    } catch (favoriteError) {
      if (requestSeq === favoriteToggleSeq) {
        setSettingsModelPickerStatus(`Favorite toggle failed: ${favoriteError.message}`);
      }
    } finally {
      if (requestSeq === favoriteToggleSeq) {
        favoriteToggleInFlight = false;
        syncModelPickerButtons();
        syncSettingsModelPickerButtons();
      }
    }
  }

  if (settingsModelPickerSearchEl) {
    settingsModelPickerSearchEl.addEventListener('input', renderSettingsModelPickerList);
    settingsModelPickerSearchEl.addEventListener('keydown', (keyEvent) => {
      if (keyEvent.key === 'ArrowDown' || keyEvent.key === 'ArrowUp') {
        if (settingsModelVisibleIds.length === 0) return;
        keyEvent.preventDefault();
        const currentIndex = settingsModelVisibleIds.indexOf(settingsModelHighlightedId);
        const stepDelta = keyEvent.key === 'ArrowDown' ? 1 : -1;
        const nextIndex =
          currentIndex === -1
            ? 0
            : (currentIndex + stepDelta + settingsModelVisibleIds.length) % settingsModelVisibleIds.length;
        settingsModelHighlightedId = settingsModelVisibleIds[nextIndex];
        settingsModelPickerListEl.querySelectorAll('.model-picker-row').forEach((existingRow) => {
          const isMatch = existingRow.dataset.modelId === settingsModelHighlightedId;
          existingRow.classList.toggle('highlighted', isMatch);
          if (isMatch) existingRow.scrollIntoView({ block: 'nearest' });
        });
        syncSettingsModelPickerButtons();
        return;
      }
      if (keyEvent.key === 'Enter' && settingsModelHighlightedId) {
        keyEvent.preventDefault();
        applySettingsModelSelection(settingsModelHighlightedId);
      }
    });
  }
  if (settingsModelPickerShowAllEl) {
    settingsModelPickerShowAllEl.addEventListener('change', () => {
      renderSettingsModelPickerList();
      if (settingsModelTargetControl) positionSettingsModelPicker(settingsModelTargetControl);
    });
  }
  if (settingsModelPickerFavBtnEl) {
    settingsModelPickerFavBtnEl.addEventListener('click', toggleSettingsModelFavorite);
  }
  if (settingsModelPickerClearBtnEl) {
    settingsModelPickerClearBtnEl.addEventListener('click', () => applySettingsModelSelection(''));
  }
  if (settingsModelPickerSelectBtnEl) {
    settingsModelPickerSelectBtnEl.addEventListener('click', () => {
      if (settingsModelHighlightedId) applySettingsModelSelection(settingsModelHighlightedId);
    });
  }
  if (settingsModelPickerCancelBtnEl) {
    settingsModelPickerCancelBtnEl.addEventListener('click', closeSettingsModelPicker);
  }
  document.addEventListener('click', (clickEvent) => {
    if (!settingsModelPickerEl || settingsModelPickerEl.classList.contains('hidden')) return;
    if (settingsModelPickerEl.contains(clickEvent.target)) return;
    if (settingsModelTargetControl && settingsModelTargetControl.contains(clickEvent.target)) return;
    closeSettingsModelPicker();
  });

  function buildSettingsFieldWidget(fieldSpec) {
    const originalValue = fieldSpec.value === null || fieldSpec.value === undefined ? '' : String(fieldSpec.value);
    const draftEntry = settingsDraft.changesByWidgetId.get(fieldSpec.widget_id);
    const effectiveValue = draftEntry
      ? Array.isArray(draftEntry.value)
        ? draftEntry.value.join(', ')
        : String(draftEntry.value)
      : originalValue;
    if (fieldSpec.widget === 'checkbox_grid') {
      const rowEl = document.createElement('div');
      rowEl.className = 'settings-field settings-field-block';
      const labelEl = document.createElement('span');
      labelEl.textContent = fieldSpec.label;
      rowEl.appendChild(labelEl);
      const gridEl = document.createElement('div');
      gridEl.className = 'settings-panels-grid';
      const selectedSet = new Set(effectiveValue.split(',').map((entry) => entry.trim()).filter(Boolean));
      (settingsPayload.panels || []).forEach((panelId) => {
        const checkLabel = document.createElement('label');
        checkLabel.className = 'settings-panel-check';
        const checkEl = document.createElement('input');
        checkEl.type = 'checkbox';
        checkEl.checked = selectedSet.has(panelId);
        checkEl.dataset.panelId = panelId;
        const nameSpan = document.createElement('span');
        nameSpan.textContent = panelId;
        checkLabel.appendChild(checkEl);
        checkLabel.appendChild(nameSpan);
        gridEl.appendChild(checkLabel);
      });
      rowEl.appendChild(gridEl);
      rowEl.dataset.widgetId = fieldSpec.widget_id;
      rowEl.dataset.keyPath = JSON.stringify(fieldSpec.key_path);
      rowEl.dataset.widget = 'checkbox_grid';
      rowEl.dataset.original = originalValue;
      return rowEl;
    }

    if (fieldSpec.widget === 'color_input') {
      const rowEl = document.createElement('div');
      rowEl.className = 'settings-field';
      const labelEl = document.createElement('span');
      labelEl.className = 'settings-field-label';
      labelEl.textContent = fieldSpec.label;
      rowEl.appendChild(labelEl);

      const controlWrap = document.createElement('div');
      controlWrap.className = 'settings-color-control';
      const pickerEl = document.createElement('input');
      pickerEl.type = 'color';
      pickerEl.className = 'settings-color-picker';
      pickerEl.value = normalizeHexColor(effectiveValue, '#60a5fa');
      pickerEl.setAttribute('aria-label', `${fieldSpec.label} color picker`);

      const textInputEl = document.createElement('input');
      textInputEl.type = 'text';
      textInputEl.className = 'settings-color-text';
      textInputEl.value = effectiveValue;
      textInputEl.placeholder = '#rrggbb';
      textInputEl.dataset.widgetId = fieldSpec.widget_id;
      textInputEl.dataset.keyPath = JSON.stringify(fieldSpec.key_path);
      textInputEl.dataset.widget = 'color_input';
      textInputEl.dataset.original = originalValue;

      const openPicker = () => {
        try {
          if (typeof pickerEl.showPicker === 'function') {
            pickerEl.showPicker();
          } else {
            pickerEl.click();
          }
        } catch (_pickerErr) {
          pickerEl.click();
        }
      };

      pickerEl.addEventListener('input', () => {
        textInputEl.value = pickerEl.value.toUpperCase();
        updateSettingsColorPreview();
      });
      pickerEl.addEventListener('change', () => {
        textInputEl.value = pickerEl.value.toUpperCase();
        updateSettingsColorPreview();
      });
      textInputEl.addEventListener('input', () => {
        const maybeHex = textInputEl.value.trim();
        if (/^#([0-9a-f]{3}|[0-9a-f]{6})$/i.test(maybeHex)) {
          pickerEl.value = normalizeHexColor(maybeHex, pickerEl.value);
          updateSettingsColorPreview();
        }
      });
      textInputEl.addEventListener('click', openPicker);
      controlWrap.addEventListener('click', (clickEvent) => {
        if (clickEvent.target === controlWrap) openPicker();
      });

      controlWrap.append(pickerEl, textInputEl);
      rowEl.appendChild(controlWrap);
      return rowEl;
    }

    const modelFieldSpec = SETTINGS_MODEL_FIELDS[fieldSpec.widget_id];
    if (modelFieldSpec) {
      const rowEl = document.createElement('div');
      rowEl.className = 'settings-field';
      const labelEl = document.createElement('span');
      labelEl.className = 'settings-field-label';
      labelEl.textContent = fieldSpec.label;
      rowEl.appendChild(labelEl);

      const controlWrap = document.createElement('div');
      controlWrap.className = 'settings-model-control';
      const textInputEl = document.createElement('input');
      textInputEl.type = 'text';
      textInputEl.className = 'settings-model-input';
      textInputEl.value = effectiveValue;
      textInputEl.placeholder = modelFieldSpec.placeholder;
      textInputEl.autocomplete = 'off';
      textInputEl.spellcheck = false;
      textInputEl.dataset.widgetId = fieldSpec.widget_id;
      textInputEl.dataset.keyPath = JSON.stringify(fieldSpec.key_path);
      textInputEl.dataset.widget = fieldSpec.widget;
      textInputEl.dataset.original = originalValue;

      const triggerBtn = document.createElement('button');
      triggerBtn.type = 'button';
      triggerBtn.className = 'settings-model-trigger';
      setTooltipText(triggerBtn, modelFieldSpec.title);
      const triggerIcon = document.createElement('span');
      triggerIcon.className = 'material-symbols-outlined';
      triggerIcon.setAttribute('aria-hidden', 'true');
      triggerIcon.textContent = 'unfold_more';
      triggerBtn.appendChild(triggerIcon);

      const launchPicker = (clickEvent) => {
        clickEvent.stopPropagation();
        openSettingsModelPicker(textInputEl, controlWrap, modelFieldSpec);
      };
      textInputEl.addEventListener('click', launchPicker);
      triggerBtn.addEventListener('click', launchPicker);

      controlWrap.append(textInputEl, triggerBtn);
      rowEl.appendChild(controlWrap);
      return rowEl;
    }

    const rowEl = document.createElement('label');
    rowEl.className = 'settings-field';
    const labelEl = document.createElement('span');
    labelEl.textContent = fieldSpec.label;
    rowEl.appendChild(labelEl);
    let controlEl;
    if (fieldSpec.widget === 'select') {
      controlEl = document.createElement('select');
      (fieldSpec.options || []).forEach(([optionLabel, optionValue]) => {
        const optionEl = document.createElement('option');
        optionEl.value = optionValue;
        optionEl.textContent = optionLabel;
        controlEl.appendChild(optionEl);
      });
      controlEl.value = effectiveValue;
      // A value matching no option (e.g. empty for a None setting) leaves the
      // select blank; fall back to the "None" sentinel option, else the first.
      if (!controlEl.value) {
        const noneOption = (fieldSpec.options || []).find(([, optionValue]) => optionValue === 'None');
        const fallbackOption = noneOption || (fieldSpec.options || [])[0];
        controlEl.value = fallbackOption ? fallbackOption[1] : '';
      }
    } else if (fieldSpec.widget === 'switch') {
      controlEl = document.createElement('input');
      controlEl.type = 'checkbox';
      controlEl.checked = effectiveValue === 'True' || effectiveValue === 'true';
    } else if (fieldSpec.widget === 'slider') {
      const minVal = Number(fieldSpec.min || 4096);
      const maxVal = Number(fieldSpec.max || 131072);
      const stepVal = Number(fieldSpec.step || 4096);
      const numVal = Number(effectiveValue || minVal);
      const clampedVal = Number.isFinite(numVal) ? Math.min(Math.max(numVal, minVal), maxVal) : minVal;
      const sliderWrap = document.createElement('div');
      sliderWrap.className = 'settings-slider-wrap';
      controlEl = document.createElement('input');
      controlEl.type = 'range';
      controlEl.className = 'settings-slider-input';
      controlEl.min = String(minVal);
      controlEl.max = String(maxVal);
      controlEl.step = String(stepVal);
      controlEl.value = String(clampedVal);
      controlEl.dataset.widgetId = fieldSpec.widget_id;
      controlEl.dataset.keyPath = JSON.stringify(fieldSpec.key_path);
      controlEl.dataset.widget = fieldSpec.widget;
      controlEl.dataset.original = originalValue;
      const readoutEl = document.createElement('span');
      readoutEl.className = 'settings-slider-value';
      readoutEl.textContent = clampedVal.toLocaleString();
      controlEl.addEventListener('input', () => {
        readoutEl.textContent = Number(controlEl.value || 0).toLocaleString();
      });
      sliderWrap.append(controlEl, readoutEl);
      rowEl.appendChild(sliderWrap);
      return rowEl;
    } else {
      controlEl = document.createElement('input');
      controlEl.type = fieldSpec.widget === 'password' ? 'password' : 'text';
      controlEl.value = effectiveValue;
      if (fieldSpec.widget === 'password') controlEl.autocomplete = 'off';
    }
    controlEl.dataset.widgetId = fieldSpec.widget_id;
    controlEl.dataset.keyPath = JSON.stringify(fieldSpec.key_path);
    controlEl.dataset.widget = fieldSpec.widget;
    controlEl.dataset.original = originalValue;
    rowEl.appendChild(controlEl);
    return rowEl;
  }

  function renderSettingsTab() {
    closeSettingsModelPicker();
    if (!settingsContentEl || !settingsPayload) return;
    settingsContentEl.innerHTML = '';
    const tabSpec =
      settingsActiveTab === 'tab-yaml'
        ? { id: 'tab-yaml', title: 'Advanced (YAML)', groups: [] }
        : settingsPayload.schema.find((entry) => entry.id === settingsActiveTab);
    if (!tabSpec) return;
    if (tabSpec.id === 'tab-yaml') {
      const noteEl = document.createElement('p');
      noteEl.className = 'settings-hint';
      noteEl.textContent = 'Edit the raw config YAML directly. Save replaces the whole file.';
      settingsContentEl.appendChild(noteEl);
      const yamlEl = document.createElement('textarea');
      yamlEl.id = 'settings-yaml';
      yamlEl.className = 'settings-textarea';
      yamlEl.value = settingsDraft.rawYaml !== null ? settingsDraft.rawYaml : settingsPayload.raw_yaml || '';
      yamlEl.spellcheck = false;
      settingsContentEl.appendChild(yamlEl);
      return;
    }
    if (tabSpec.id === 'tab-llm') {
      const calibrationRowEl = document.createElement('div');
      calibrationRowEl.className = 'settings-group settings-calibration-row';
      const calibrateBtn = document.createElement('button');
      calibrateBtn.type = 'button';
      calibrateBtn.id = 'settings-calibrate-btn';
      calibrateBtn.className = 'settings-save-btn';
      calibrateBtn.textContent = 'Calibrate Model';
      calibrateBtn.addEventListener('click', startSettingsCalibration);
      const calibrationHintEl = document.createElement('span');
      calibrationHintEl.className = 'settings-hint';
      calibrationHintEl.textContent =
        'Probe thinking start mode, tool format, reasoning preservation, and stop tokens.';
      calibrationRowEl.appendChild(calibrateBtn);
      calibrationRowEl.appendChild(calibrationHintEl);
      settingsContentEl.appendChild(calibrationRowEl);
      syncCalibrationButtonState();
    }
    (tabSpec.groups || []).forEach((groupSpec) => {
      const groupEl = document.createElement('div');
      groupEl.className = 'settings-group';
      const titleEl = document.createElement('div');
      titleEl.className = 'settings-group-title';
      titleEl.textContent = groupSpec.title;
      groupEl.appendChild(titleEl);
      const groupFields = groupSpec.fields || [];
      const hasColorInputs = groupFields.some((fieldSpec) => fieldSpec.widget === 'color_input');
      if (hasColorInputs) {
        groupEl.appendChild(buildSettingsColorPreviewCard());
      }
      groupFields.forEach((fieldSpec) => {
        groupEl.appendChild(buildSettingsFieldWidget(fieldSpec));
      });
      settingsContentEl.appendChild(groupEl);
      if (hasColorInputs) {
        updateSettingsColorPreview();
      }
    });
    appendSettingsTabExtras(tabSpec.id);
  }

  function appendSettingsTabExtras(tabId) {
    if (tabId === 'tab-general-tools') {
      const promptGroupEl = document.createElement('div');
      promptGroupEl.className = 'settings-group';
      const promptTitleEl = document.createElement('div');
      promptTitleEl.className = 'settings-group-title';
      promptTitleEl.textContent = `System Prompt (loaded from ${settingsPayload.system_prompt_source || 'config'})`;
      promptGroupEl.appendChild(promptTitleEl);
      const promptEl = document.createElement('textarea');
      promptEl.id = 'settings-system-prompt';
      promptEl.className = 'settings-textarea';
      promptEl.value =
        settingsDraft.systemPrompt !== null ? settingsDraft.systemPrompt : settingsPayload.system_prompt || '';
      promptEl.dataset.original = settingsPayload.system_prompt || '';
      promptEl.disabled = settingsPayload.system_prompt_source === 'system.md';
      promptGroupEl.appendChild(promptEl);
      settingsContentEl.appendChild(promptGroupEl);

      const mcpGroupEl = document.createElement('div');
      mcpGroupEl.className = 'settings-group';
      const mcpTitleEl = document.createElement('div');
      mcpTitleEl.className = 'settings-group-title';
      mcpTitleEl.textContent = 'MCP Servers (JSON)';
      mcpGroupEl.appendChild(mcpTitleEl);
      const mcpEl = document.createElement('textarea');
      mcpEl.id = 'settings-mcp';
      mcpEl.className = 'settings-textarea';
      const originalMcpText = JSON.stringify(settingsPayload.mcp_servers || {}, null, 2);
      mcpEl.value = settingsDraft.mcpServersText !== null ? settingsDraft.mcpServersText : originalMcpText;
      mcpEl.dataset.original = originalMcpText;
      mcpEl.spellcheck = false;
      mcpGroupEl.appendChild(mcpEl);
      settingsContentEl.appendChild(mcpGroupEl);
    }
    if (tabId === 'tab-permissions') {
      const presetsList = Array.isArray(settingsPayload.permission_presets)
        ? settingsPayload.permission_presets
        : [];
      if (presetsList.length > 0) {
        const presetGroupEl = document.createElement('div');
        presetGroupEl.className = 'settings-group settings-calibration-row';
        const presetHintEl = document.createElement('span');
        presetHintEl.className = 'settings-hint';
        presetHintEl.textContent = 'Apply a preset, fine-tune rows below, then click Save.';
        presetsList.forEach((presetSpec) => {
          const presetBtn = document.createElement('button');
          presetBtn.type = 'button';
          presetBtn.id = `settings-perm-preset-${presetSpec.id}`;
          presetBtn.className = 'settings-save-btn';
          presetBtn.textContent = presetSpec.label;
          presetBtn.title = presetSpec.description || '';
          presetBtn.addEventListener('click', () => applySettingsPermissionPreset(presetSpec));
          presetGroupEl.appendChild(presetBtn);
        });
        presetGroupEl.appendChild(presetHintEl);
        settingsContentEl.appendChild(presetGroupEl);
      }

      const toolGroupEl = document.createElement('div');
      toolGroupEl.className = 'settings-group';
      const toolTitleEl = document.createElement('div');
      toolTitleEl.className = 'settings-group-title';
      toolTitleEl.textContent = 'Tool Permissions';
      toolGroupEl.appendChild(toolTitleEl);
      (settingsPayload.tool_permissions || []).forEach((permRow) => {
        const permValue = settingsDraft.toolPermissions.has(permRow.name)
          ? settingsDraft.toolPermissions.get(permRow.name)
          : permRow.value;
        toolGroupEl.appendChild(
          buildSettingsPermRow(permRow.name, permValue, 'tool', [
            ['Allow', 'allow'],
            ['Confirm', 'confirm'],
            ['Deny', 'deny'],
          ])
        );
      });
      settingsContentEl.appendChild(toolGroupEl);

      const catGroupEl = document.createElement('div');
      catGroupEl.className = 'settings-group';
      const catTitleEl = document.createElement('div');
      catTitleEl.className = 'settings-group-title';
      catTitleEl.textContent = 'Bash Category Permissions';
      catGroupEl.appendChild(catTitleEl);
      (settingsPayload.category_permissions || []).forEach((permRow) => {
        const permValue = settingsDraft.categoryPermissions.has(permRow.name)
          ? settingsDraft.categoryPermissions.get(permRow.name)
          : permRow.value;
        catGroupEl.appendChild(
          buildSettingsPermRow(permRow.name, permValue, 'category', [
            ['Auto-approve', 'auto'],
            ['Require confirm', 'confirm'],
            ['Deny', 'deny'],
          ])
        );
      });
      settingsContentEl.appendChild(catGroupEl);
    }
  }

  function applySettingsPermissionPreset(presetSpec) {
    if (!presetSpec || !settingsPayload) return;
    const toolOverrides = presetSpec.tool_overrides || {};
    const categoryOverrides = presetSpec.category_overrides || {};
    (settingsPayload.tool_permissions || []).forEach((permRow) => {
      const nextValue = Object.prototype.hasOwnProperty.call(toolOverrides, permRow.name)
        ? toolOverrides[permRow.name]
        : presetSpec.default_tool;
      settingsDraft.toolPermissions.set(permRow.name, nextValue);
      const selectEl = settingsContentEl.querySelector(
        `select[data-perm-kind="tool"][data-perm-name="${permRow.name}"]`
      );
      if (selectEl) selectEl.value = nextValue;
    });
    (settingsPayload.category_permissions || []).forEach((permRow) => {
      const nextValue = Object.prototype.hasOwnProperty.call(categoryOverrides, permRow.name)
        ? categoryOverrides[permRow.name]
        : presetSpec.default_category;
      settingsDraft.categoryPermissions.set(permRow.name, nextValue);
      const selectEl = settingsContentEl.querySelector(
        `select[data-perm-kind="category"][data-perm-name="${permRow.name}"]`
      );
      if (selectEl) selectEl.value = nextValue;
    });
    settingsSetStatus(`Applied '${presetSpec.label}' preset — click Save to persist.`);
  }

  function buildSettingsPermRow(name, value, kind, options) {
    const rowEl = document.createElement('label');
    rowEl.className = 'settings-field';
    const labelEl = document.createElement('span');
    labelEl.textContent = name.replace(/_/g, ' ');
    rowEl.appendChild(labelEl);
    const selectEl = document.createElement('select');
    selectEl.dataset.permKind = kind;
    selectEl.dataset.permName = name;
    options.forEach(([optionLabel, optionValue]) => {
      const optionEl = document.createElement('option');
      optionEl.value = optionValue;
      optionEl.textContent = optionLabel;
      selectEl.appendChild(optionEl);
    });
    selectEl.value = value;
    rowEl.appendChild(selectEl);
    return rowEl;
  }

  function collectSettingsSavePayload() {
    if (!settingsPayload) return null;
    captureCurrentSettingsTabDraft();
    const savePayload = {
      changes: Array.from(settingsDraft.changesByWidgetId.values()),
    };
    if (settingsDraft.toolPermissions.size > 0) {
      savePayload.tool_permissions = Array.from(settingsDraft.toolPermissions.entries()).map(([name, value]) => ({
        name,
        value,
      }));
    }
    if (settingsDraft.categoryPermissions.size > 0) {
      savePayload.category_permissions = Array.from(settingsDraft.categoryPermissions.entries()).map(
        ([name, value]) => ({ name, value })
      );
    }
    if (settingsDraft.systemPrompt !== null) {
      savePayload.system_prompt = settingsDraft.systemPrompt;
    }
    if (settingsDraft.mcpServersText !== null) {
      try {
        const parsedMcp = JSON.parse(settingsDraft.mcpServersText || '{}');
        if (JSON.stringify(parsedMcp) !== JSON.stringify(settingsPayload.mcp_servers || {})) {
          savePayload.mcp_servers = parsedMcp;
        }
      } catch (mcpError) {
        throw new Error(`MCP servers JSON invalid: ${mcpError.message}`);
      }
    }
    if (settingsDraft.rawYaml !== null) {
      savePayload.raw_yaml = settingsDraft.rawYaml;
    }
    return savePayload;
  }

  // Calibrate button: sends the current form's model/base-url/api-key to the
  // bridge, which probes the model in the background and pushes a refreshed
  // SETTINGS_SCHEMA (form populated with recommendations) plus a status line.
  function startSettingsCalibration() {
    if (!settingsPayload || settingsCalibrating) return;
    const modelFieldEl = settingsContentEl.querySelector('[data-widget-id="llm_model"]');
    const modelId = modelFieldEl ? modelFieldEl.value.trim() : '';
    if (!modelId) {
      settingsSetStatus('Please specify a model name to calibrate.');
      return;
    }
    const baseUrlFieldEl = settingsContentEl.querySelector('[data-widget-id="llm_base_url"]');
    const apiKeyFieldEl = settingsContentEl.querySelector('[data-widget-id="llm_api_key"]');
    const calibrationBody = {
      model_id: modelId,
      base_url: baseUrlFieldEl ? baseUrlFieldEl.value.trim() : '',
      api_key: apiKeyFieldEl ? apiKeyFieldEl.value.trim() : '',
    };
    settingsCalibrating = true;
    syncCalibrationButtonState();
    settingsSetStatus(`Calibrating ${modelId} in background\u2026`);
    if (socket && socket.readyState === WebSocket.OPEN) {
      try {
        socket.send(JSON.stringify({ type: 'settings_calibrate', ...calibrationBody }));
      } catch (sendError) {
        settingsCalibrating = false;
        syncCalibrationButtonState();
        settingsSetStatus(`Calibration failed: ${sendError.message}`);
      }
      return;
    }
    fetch('/api/settings-calibrate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(calibrationBody),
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
      .catch((calibrateError) => {
        settingsCalibrating = false;
        syncCalibrationButtonState();
        settingsSetStatus(`Calibration failed: ${calibrateError.message}`);
      });
  }

  function saveSettings() {
    if (settingsEditorState === 'saving') return;
    let savePayload;
    try {
      savePayload = collectSettingsSavePayload();
    } catch (collectError) {
      settingsSetStatus(`Failed: ${collectError.message}`);
      return;
    }
    if (!savePayload) return;
    const hasContent =
      (savePayload.changes && savePayload.changes.length) ||
      savePayload.tool_permissions ||
      savePayload.category_permissions ||
      savePayload.system_prompt ||
      savePayload.mcp_servers ||
      savePayload.raw_yaml;
    if (!hasContent) {
      setSettingsEditorState('clean');
      settingsSetStatus('No changes.');
      return;
    }
    const touchedCustomColors =
      Array.isArray(savePayload.changes) &&
      savePayload.changes.some(
        (changeEntry) =>
          Array.isArray(changeEntry.key_path) &&
          changeEntry.key_path[0] === 'ui' &&
          changeEntry.key_path[1] === 'colors'
      );
    setSettingsEditorState('saving');
    settingsSetStatus('Saving…');
    if (touchedCustomColors) {
      pendingCustomColorSave = true;
    }
    const usedWebSocket = Boolean(socket && socket.readyState === WebSocket.OPEN);
    if (usedWebSocket) {
      try {
        socket.send(JSON.stringify({ type: 'settings_save', ...savePayload }));
      } catch (sendError) {
        pendingCustomColorSave = false;
        setSettingsEditorState('dirty');
        settingsSetStatus(`Failed: ${sendError.message}`);
      }
      return;
    }
    fetch('/api/settings-save', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(savePayload),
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
      .then(() => {
        if (touchedCustomColors) {
          activeWebThemeId = 'custom';
          try {
            localStorage.setItem('dendrophis_web_theme', 'custom');
          } catch (_storageError) {
            // Ignore storage errors.
          }
          if (settingsPayload) {
            applyCustomColorsConfig(settingsPayload, { force: true });
          }
        }
        resetSettingsDraft();
        setSettingsEditorState('closed');
        settingsSetStatus('Saved.');
        if (settingsModalEl) settingsModalEl.classList.add('hidden');
      })
      .catch((saveError) => {
        pendingCustomColorSave = false;
        setSettingsEditorState('dirty');
        settingsSetStatus(`Failed: ${saveError.message}`);
      });
  }

  if (settingsContentEl) {
    const markSettingsDirty = () => {
      if (settingsEditorState === 'saving') return;
      captureCurrentSettingsTabDraft();
      setSettingsEditorState(hasSettingsDraftChanges() ? 'dirty' : 'clean');
    };
    settingsContentEl.addEventListener('input', markSettingsDirty);
    settingsContentEl.addEventListener('change', markSettingsDirty);
  }

  function openSettingsModal() {
    if (!settingsModalEl) return;
    closeOtherModals(settingsModalEl);
    settingsModalEl.classList.remove('hidden');
    resetSettingsDraft();
    setSettingsEditorState('clean');
    settingsSetStatus('');
    if (settingsPayload) renderSettingsTab();
  }

  function closeSettingsModal() {
    closeSettingsModelPicker();
    resetSettingsDraft();
    setSettingsEditorState('closed');
    if (settingsModalEl) settingsModalEl.classList.add('hidden');
  }

  if (settingsBtn && settingsModalEl) {
    settingsBtn.addEventListener('click', () => {
      if (settingsModalEl.classList.contains('hidden')) openSettingsModal();
      else closeSettingsModal();
    });
  }
  if (settingsCloseBtn && settingsModalEl) {
    settingsCloseBtn.addEventListener('click', closeSettingsModal);
  }
  if (settingsSaveBtn) {
    settingsSaveBtn.addEventListener('click', saveSettings);
  }
  if (settingsConfigFileEl) {
    settingsConfigFileEl.addEventListener('change', () => {
      const chosenPath = settingsConfigFileEl.value;
      if (!chosenPath) return;
      if (socket && socket.readyState === WebSocket.OPEN) {
        resetSettingsDraft();
        setSettingsEditorState('clean');
        socket.send(JSON.stringify({ type: 'settings_switch_config', path: chosenPath }));
        return;
      }
      settingsSetStatus('Switching config…');
      fetch('/api/settings-switch-config', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ path: chosenPath }),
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
        .then(() => {
          resetSettingsDraft();
          setSettingsEditorState('clean');
          settingsSetStatus('Config switched.');
        })
        .catch((switchError) => {
          if (settingsPayload && settingsPayload.config_path) {
            settingsConfigFileEl.value = settingsPayload.config_path;
          }
          settingsSetStatus(`Config switch failed: ${switchError.message}`);
        });
    });
  }

  // Session resume picker — TUI session-picker parity: list recent saved
  // sessions with preview/model/counts, resume in place or fork into a new id.
  const sessionResumeBtnEl = document.getElementById('session-resume-btn');
  const sessionModalEl = document.getElementById('session-modal');
  const sessionListEl = document.getElementById('session-list');
  const sessionStatusEl = document.getElementById('session-status');
  const sessionCloseBtnEl = document.getElementById('session-close-btn');

  function setSessionStatus(statusText) {
    if (sessionStatusEl) sessionStatusEl.textContent = statusText;
  }

  function renderSessionPickerRows(sessionsList) {
    if (!sessionListEl) return;
    sessionListEl.innerHTML = '';
    if (!sessionsList.length) {
      const emptyEl = document.createElement('div');
      emptyEl.className = 'empty-state';
      emptyEl.textContent = 'No saved sessions found.';
      sessionListEl.appendChild(emptyEl);
      return;
    }
    sessionsList.forEach((sessionEntry) => {
      const rowEl = document.createElement('div');
      rowEl.className = 'session-row';
      const mainEl = document.createElement('div');
      mainEl.className = 'session-row-main';
      const previewEl = document.createElement('div');
      previewEl.className = 'session-row-preview';
      previewEl.textContent = sessionEntry.preview || '(no prompt preview)';
      previewEl.title = sessionEntry.preview || '';
      const metaEl = document.createElement('div');
      metaEl.className = 'session-row-meta';
      const whenText = sessionEntry.timestamp ? String(sessionEntry.timestamp).slice(0, 19).replace('T', ' ') : '';
      metaEl.textContent = [
        sessionEntry.session_id ? String(sessionEntry.session_id).slice(0, 8) : 'unknown',
        sessionEntry.model || '',
        `${sessionEntry.message_count || 0} msgs`,
        whenText,
      ]
        .filter(Boolean)
        .join(' · ');
      mainEl.appendChild(previewEl);
      mainEl.appendChild(metaEl);
      const actionsEl = document.createElement('div');
      actionsEl.className = 'session-row-actions';
      const resumeBtn = document.createElement('button');
      resumeBtn.type = 'button';
      resumeBtn.className = 'chat-approval-btn';
      resumeBtn.textContent = 'Resume';
      resumeBtn.addEventListener('click', () => loadSessionFile(sessionEntry, false));
      const forkBtn = document.createElement('button');
      forkBtn.type = 'button';
      forkBtn.className = 'chat-approval-btn';
      forkBtn.textContent = 'Fork';
      forkBtn.addEventListener('click', () => loadSessionFile(sessionEntry, true));
      actionsEl.appendChild(resumeBtn);
      actionsEl.appendChild(forkBtn);
      rowEl.appendChild(mainEl);
      rowEl.appendChild(actionsEl);
      sessionListEl.appendChild(rowEl);
    });
  }

  function loadSessionFile(sessionEntry, fork) {
    const sessionPath = String(sessionEntry.path || '');
    if (!sessionPath) return;
    const shortId = String(sessionEntry.session_id || '').slice(0, 8);
    if (socket && socket.readyState === WebSocket.OPEN) {
      socket.send(JSON.stringify({ type: 'session_load', path: sessionPath, fork }));
    } else {
      fetch('/api/session-load', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ path: sessionPath, fork }),
      }).catch((loadError) => appendChatSystemLine('error', `Session load failed: ${loadError.message}`));
    }
    clearChatPanel();
    appendChatSystemLine('hint', fork ? `Forking session ${shortId}…` : `Resuming session ${shortId}…`);
    closeSessionPicker();
  }

  function openSessionPicker() {
    if (!sessionModalEl) return;
    closeOtherModals(sessionModalEl);
    setSessionStatus('Loading…');
    sessionModalEl.classList.remove('hidden');
    fetch('/api/sessions')
      .then((response) => {
        if (!response.ok) throw new Error(`HTTP ${response.status}`);
        return response.json();
      })
      .then((sessionsPayload) => {
        renderSessionPickerRows(Array.isArray(sessionsPayload.sessions) ? sessionsPayload.sessions : []);
        setSessionStatus('');
      })
      .catch((sessionsError) => {
        renderSessionPickerRows([]);
        setSessionStatus(`Failed: ${sessionsError.message}`);
      });
  }

  function closeSessionPicker() {
    if (sessionModalEl) sessionModalEl.classList.add('hidden');
  }

  if (sessionResumeBtnEl) sessionResumeBtnEl.addEventListener('click', openSessionPicker);
  if (sessionCloseBtnEl) sessionCloseBtnEl.addEventListener('click', closeSessionPicker);

  // Quit button: asks the host application to shut down via POST /api/quit.
  const quitBtn = document.getElementById('quit-btn');
  if (quitBtn) {
    quitBtn.addEventListener('click', () => {
      if (!window.confirm('Quit Dendrophis?')) return;
      quitBtn.disabled = true;
      fetch('/api/quit', { method: 'POST' })
        .then((response) => {
          if (!response.ok) throw new Error(`HTTP ${response.status}`);
          appendChatSystemLine('hint', 'Quitting Dendrophis…');
        })
        .catch((quitError) => {
          quitBtn.disabled = false;
          appendChatSystemLine('error', `Quit failed: ${quitError.message}`);
        });
    });
  }

  // 8. Approval Cards — browser-side answers to tool/edit/write/append/exec
  // proposals and multiple-choice questions. The bridge broadcasts APPROVAL
  // packages (phase: request|approved|rejected|cancelled|answered); the
  // buttons reply with {type:'approval', request_id, approved, selected_option}
  // which the bridge maps back onto the concrete response event the session
  // tool is waiting on. Cards resolve in place when the answer (or a
  // cancellation) comes back over the wire.
  // Approval answers the server has confirmed via a resolved-phase APPROVAL
  // event. A click whose envelope never lands (half-open socket, silent drop)
  // is retried over REST after a grace period, so a lost send can never again
  // look identical to success.
  const APPROVAL_PENDING_PHASES = new Set(['proposal', 'request']);
  const APPROVAL_RESOLVED_PHASES = new Set(['approved', 'rejected', 'cancelled', 'answered']);
  const confirmedApprovalRequestIds = new Set();
  const approvalFallbackTimers = new Map();

  function resetApprovalClientState() {
    for (const fallbackTimer of approvalFallbackTimers.values()) {
      clearTimeout(fallbackTimer);
    }
    approvalFallbackTimers.clear();
    confirmedApprovalRequestIds.clear();
  }

  function markApprovalConfirmed(requestId) {
    confirmedApprovalRequestIds.add(requestId);
    const fallbackTimer = approvalFallbackTimers.get(requestId);
    if (fallbackTimer !== undefined) {
      clearTimeout(fallbackTimer);
      approvalFallbackTimers.delete(requestId);
    }
  }

  function setApprovalCardSubmitting(cardEl, labelText) {
    if (!cardEl) return;
    cardEl.dataset.approvalState = 'submitting';
    cardEl.classList.add('submitting');
    cardEl.classList.remove('failed');
    cardEl.querySelectorAll('.chat-approval-btn').forEach((buttonEl) => {
      buttonEl.disabled = true;
    });
    const feedbackEl = cardEl.querySelector('.chat-approval-feedback');
    if (feedbackEl) {
      feedbackEl.textContent = labelText;
      feedbackEl.classList.remove('hidden');
    }
  }

  function setApprovalCardFailed(cardEl, errorMessage) {
    if (!cardEl || cardEl.dataset.approvalState === 'confirmed') return;
    cardEl.dataset.approvalState = 'failed';
    cardEl.classList.remove('submitting');
    cardEl.classList.add('failed');
    cardEl.querySelectorAll('.chat-approval-btn').forEach((buttonEl) => {
      buttonEl.disabled = false;
    });
    const feedbackEl = cardEl.querySelector('.chat-approval-feedback');
    if (feedbackEl) {
      feedbackEl.textContent = `Submission failed: ${errorMessage} — try again`;
      feedbackEl.classList.remove('hidden');
    }
  }

  // POST one approval envelope over REST. Resolves to {status:'accepted'} or
  // {status:'error', message}; never throws.
  function postApprovalViaRest(envelope) {
    return fetch('/api/approval', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(envelope)
    })
      .then((response) => {
        if (response.ok) return { status: 'accepted' };
        return response
          .json()
          .catch(() => null)
          .then((errorBody) => ({
            status: 'error',
            message: (errorBody && errorBody.error) || `HTTP ${response.status}`
          }));
      })
      .catch((networkError) => ({
        status: 'error',
        message: (networkError && networkError.message) || 'Network error'
      }));
  }

  function handleApprovalRestResult(cardEl, requestId, restResult, optimisticPhase, optimisticPayload) {
    if (restResult.status === 'accepted') {
      const confirmWaitTimer = setTimeout(() => {
        approvalFallbackTimers.delete(requestId);
        if (confirmedApprovalRequestIds.has(requestId)) return;
        resolveApprovalCard(cardEl, optimisticPhase, optimisticPayload);
        markApprovalConfirmed(requestId);
      }, 3000);
      approvalFallbackTimers.set(requestId, confirmWaitTimer);
      return;
    }
    if (restResult.message.includes('No pending approval')) {
      resolveApprovalCard(cardEl, optimisticPhase, optimisticPayload);
      markApprovalConfirmed(requestId);
      return;
    }
    setApprovalCardFailed(cardEl, restResult.message);
    appendChatSystemLine('error', `Approval failed: ${restResult.message}`);
  }

  function sendApprovalResponse(
    cardEl,
    requestId,
    approved,
    selectedOption,
    optimisticPhase,
    optimisticPayload,
    autoApproveScope
  ) {
    if (cardEl && (cardEl.dataset.approvalState === 'submitting' || cardEl.dataset.approvalState === 'confirmed')) {
      return;
    }
    setApprovalCardSubmitting(cardEl, 'Submitting…');
    const existingTimer = approvalFallbackTimers.get(requestId);
    if (existingTimer !== undefined) {
      clearTimeout(existingTimer);
      approvalFallbackTimers.delete(requestId);
    }
    const envelope = {
      type: 'approval',
      request_id: requestId,
      approved: approved,
      selected_option: selectedOption === undefined ? null : selectedOption
    };
    if (autoApproveScope === 'session' || autoApproveScope === 'always') {
      envelope.auto_approve = autoApproveScope;
    }
    if (socket && socket.readyState === WebSocket.OPEN) {
      try {
        socket.send(JSON.stringify(envelope));
      } catch (sendError) {
        postApprovalViaRest(envelope).then((restResult) => {
          handleApprovalRestResult(cardEl, requestId, restResult, optimisticPhase, optimisticPayload);
        });
        return;
      }
      // Grace-period retry: if the server never confirms this answer, resend
      // over REST. A "No pending approval" 400 there means the first send did
      // land and only the confirmation broadcast raced us — treat it as done.
      const fallbackTimer = setTimeout(() => {
        approvalFallbackTimers.delete(requestId);
        if (confirmedApprovalRequestIds.has(requestId)) return;
        postApprovalViaRest(envelope).then((restResult) => {
          handleApprovalRestResult(cardEl, requestId, restResult, optimisticPhase, optimisticPayload);
        });
      }, 4000);
      approvalFallbackTimers.set(requestId, fallbackTimer);
      return;
    }
    // REST fallback for SSE-only mode or a dropped WebSocket (parity with
    // dispatchChatMessage): without it, clicks vanish silently and the tool
    // keeps blocking on its response future.
    postApprovalViaRest(envelope).then((restResult) => {
      handleApprovalRestResult(cardEl, requestId, restResult, optimisticPhase, optimisticPayload);
    });
  }

  function approvalBodyText(payload) {
    if (payload.kind === 'tool_confirmation') return String(payload.arguments || '');
    if (payload.kind === 'edit') return String(payload.diff || '');
    return String(payload.content || payload.code || '');
  }

  function approvalTitle(payload) {
    if (payload.kind === 'tool_confirmation') return `${payload.tool_name || 'tool'} approval`;
    if (payload.kind === 'multiple_choice') return 'Question';
    if (payload.kind === 'python_exec') return 'Python execution';
    return `${payload.kind} proposal: ${payload.file_path || ''}`;
  }

  // Tool cards show their primary argument instead of the raw JSON envelope:
  // bash gets its command (plus description), execute_code its source, and
  // anything else pretty-printed JSON. Non-tool kinds keep their diff/content
  // body text.
  function appendApprovalBody(cardEl, payload) {
    if (payload.kind === 'tool_confirmation') {
      let parsedArgs = null;
      try {
        parsedArgs = JSON.parse(String(payload.arguments || ''));
      } catch (parseError) {
        parsedArgs = null;
      }
      if (parsedArgs && typeof parsedArgs === 'object' && !Array.isArray(parsedArgs)) {
        if (parsedArgs.command) {
          const cmdEl = document.createElement('pre');
          cmdEl.className = 'chat-approval-cmd';
          cmdEl.textContent = `$ ${String(parsedArgs.command)}`;
          cardEl.appendChild(cmdEl);
          if (parsedArgs.description) {
            const descEl = document.createElement('div');
            descEl.className = 'chat-approval-desc';
            descEl.textContent = String(parsedArgs.description);
            cardEl.appendChild(descEl);
          }
          return;
        }
        if (typeof parsedArgs.code === 'string') {
          const codeEl = document.createElement('pre');
          codeEl.className = 'chat-approval-body';
          codeEl.innerHTML = highlightCode(parsedArgs.code, 'python');
          cardEl.appendChild(codeEl);
          if (parsedArgs.description) {
            const descEl = document.createElement('div');
            descEl.className = 'chat-approval-desc';
            descEl.textContent = String(parsedArgs.description);
            cardEl.appendChild(descEl);
          }
          return;
        }
        const jsonEl = document.createElement('pre');
        jsonEl.className = 'chat-approval-body';
        jsonEl.textContent = JSON.stringify(parsedArgs, null, 2);
        cardEl.appendChild(jsonEl);
        return;
      }
    }
    const bodyText = approvalBodyText(payload);
    if (bodyText) {
      const bodyEl = document.createElement('pre');
      bodyEl.className = 'chat-approval-body';
      bodyEl.textContent = bodyText;
      cardEl.appendChild(bodyEl);
    }
  }

  function buildApprovalCard(payload) {
    const cardEl = document.createElement('div');
    cardEl.className = 'chat-approval';
    cardEl.id = `approval-${payload.request_id}`;
    cardEl.dataset.approvalState = 'pending';
    const approvalToolName =
      payload.kind === 'tool_confirmation'
        ? String(payload.tool_name || '')
        : payload.kind === 'python_exec'
          ? 'execute_code' // timeline executions are named execute_code, not python_exec
          : payload.kind !== 'multiple_choice'
            ? String(payload.kind || '')
            : '';
    if (approvalToolName) {
      cardEl.dataset.approvalToolName = approvalToolName;
    }

    const headerEl = document.createElement('div');
    headerEl.className = 'chat-approval-header';
    headerEl.textContent = approvalTitle(payload);
    cardEl.appendChild(headerEl);

    if (payload.reason) {
      const reasonEl = document.createElement('div');
      reasonEl.className = 'chat-approval-reason';
      reasonEl.textContent = payload.reason;
      cardEl.appendChild(reasonEl);
    }

    if (payload.kind === 'multiple_choice') {
      const questionEl = document.createElement('div');
      questionEl.className = 'chat-approval-question';
      questionEl.textContent = String(payload.question || '');
      cardEl.appendChild(questionEl);
    } else {
      appendApprovalBody(cardEl, payload);
    }

    const actionsEl = document.createElement('div');
    actionsEl.className = 'chat-approval-actions';
    if (payload.kind === 'multiple_choice') {
      for (const optionText of payload.options || []) {
        const optionBtn = document.createElement('button');
        optionBtn.className = 'chat-approval-btn';
        optionBtn.textContent = optionText;
        optionBtn.addEventListener('click', () => {
          sendApprovalResponse(
            cardEl,
            payload.request_id,
            true,
            optionText,
            'answered',
            { selected_option: optionText }
          );
        });
        actionsEl.appendChild(optionBtn);
      }
    } else {
      const approveBtn = document.createElement('button');
      approveBtn.className = 'chat-approval-btn approve';
      approveBtn.textContent = 'Approve';
      approveBtn.addEventListener('click', () => {
        sendApprovalResponse(cardEl, payload.request_id, true, undefined, 'approved', payload);
      });
      const rejectBtn = document.createElement('button');
      rejectBtn.className = 'chat-approval-btn reject';
      rejectBtn.textContent = 'Reject';
      rejectBtn.addEventListener('click', () => {
        sendApprovalResponse(cardEl, payload.request_id, false, undefined, 'rejected', payload);
      });
      actionsEl.appendChild(approveBtn);
      actionsEl.appendChild(rejectBtn);

      const autoGroupEl = document.createElement('div');
      autoGroupEl.className = 'chat-approval-auto-group';
      const autoSessionBtn = document.createElement('button');
      autoSessionBtn.className = 'chat-approval-btn auto-approve';
      autoSessionBtn.textContent = 'Auto-approve (session)';
      autoSessionBtn.title = 'Approve now and auto-approve this tool/category for the rest of this session';
      autoSessionBtn.addEventListener('click', () => {
        sendApprovalResponse(cardEl, payload.request_id, true, undefined, 'approved', payload, 'session');
      });
      const autoAlwaysBtn = document.createElement('button');
      autoAlwaysBtn.className = 'chat-approval-btn auto-approve';
      autoAlwaysBtn.textContent = 'Auto-approve (always)';
      autoAlwaysBtn.title = 'Approve now and save auto-approval to config.yaml';
      autoAlwaysBtn.addEventListener('click', () => {
        sendApprovalResponse(cardEl, payload.request_id, true, undefined, 'approved', payload, 'always');
      });
      autoGroupEl.appendChild(autoSessionBtn);
      autoGroupEl.appendChild(autoAlwaysBtn);
      actionsEl.appendChild(autoGroupEl);
    }
    cardEl.appendChild(actionsEl);

    const feedbackEl = document.createElement('div');
    feedbackEl.className = 'chat-approval-feedback hidden';
    cardEl.appendChild(feedbackEl);

    return cardEl;
  }

  function resolveApprovalCard(cardEl, phase, payload) {
    if (!cardEl || cardEl.dataset.approvalState === 'confirmed' || cardEl.dataset.approvalState === 'running') return;
    cardEl.dataset.approvalState = 'confirmed';
    cardEl.classList.remove('submitting', 'failed');
    cardEl.classList.add('resolved', `resolved-${phase}`);
    const feedbackEl = cardEl.querySelector('.chat-approval-feedback');
    if (feedbackEl) {
      feedbackEl.textContent = '';
      feedbackEl.classList.add('hidden');
    }
    const actionsEl = cardEl.querySelector('.chat-approval-actions');
    if (!actionsEl) return;
    actionsEl.innerHTML = '';
    const statusEl = document.createElement('span');
    statusEl.className = 'chat-approval-status';
    if (phase === 'approved' && cardEl.dataset.approvalToolName) {
      // Tool cards go straight into a running highlight: the answer is
      // confirmed but the tool has not reported completion yet. TOOL_TIMELINE
      // upserts flip the card to Completed/Failed (syncApprovalRunningState).
      cardEl.dataset.approvalState = 'running';
      cardEl.classList.add('running');
      statusEl.classList.add('running');
      statusEl.textContent = '▶ Running…';
      actionsEl.appendChild(statusEl);
      return;
    }
    if (phase === 'approved') statusEl.textContent = '✓ Approved';
    else if (phase === 'rejected') statusEl.textContent = '✗ Rejected';
    else if (phase === 'cancelled') statusEl.textContent = `Cancelled (${(payload && payload.reason) || 'timeout'})`;
    else statusEl.textContent = `Answered: ${(payload && payload.selected_option) || '—'}`;
    actionsEl.appendChild(statusEl);
  }

  // Approval cards in the running highlight are driven by TOOL_TIMELINE
  // upserts: a success/error execution for the same tool name completes the
  // oldest still-running card for that tool.
  function findApprovalCardByToolName(toolName, stateWanted) {
    if (!chatMessagesEl || !toolName) return null;
    const cardEls = chatMessagesEl.querySelectorAll('.chat-approval[data-approval-tool-name]');
    for (const cardEl of cardEls) {
      const cardToolName = cardEl.dataset.approvalToolName;
      const matchesTool = cardToolName === toolName || (cardToolName === 'edit' && toolName === 'patch');
      if (!matchesTool) continue;
      if (cardEl.dataset.approvalState !== stateWanted) continue;
      return cardEl;
    }
    return null;
  }

  function completeApprovalCard(cardEl, success) {
    cardEl.dataset.approvalState = 'confirmed';
    cardEl.classList.remove('running');
    cardEl.classList.add(success ? 'completed-ok' : 'completed-err');
    const statusEl = cardEl.querySelector('.chat-approval-status');
    if (statusEl) {
      statusEl.classList.remove('running');
      statusEl.classList.add(success ? 'ok' : 'err');
      statusEl.textContent = success ? '✓ Completed' : '✗ Failed';
    }
  }

  function syncApprovalRunningState(execution) {
    if (!execution || typeof execution.name !== 'string') return;
    if (execution.status === 'success' || execution.status === 'error') {
      const cardEl = findApprovalCardByToolName(execution.name, 'running');
      if (cardEl) completeApprovalCard(cardEl, execution.status === 'success');
    }
  }

  function handleApprovalEvent(payload) {
    if (!chatMessagesEl || !payload || !payload.request_id) return;
    const requestId = String(payload.request_id);
    const cardId = `approval-${requestId}`;
    let cardEl = document.getElementById(cardId);
    const phase = String(payload.phase || '');
    if (APPROVAL_RESOLVED_PHASES.has(phase)) {
      resolveApprovalCard(cardEl, phase, payload);
      markApprovalConfirmed(requestId);
      return;
    }
    if (!APPROVAL_PENDING_PHASES.has(phase)) return;
    if (cardEl) return;
    cardEl = buildApprovalCard(payload);
    chatMessagesEl.appendChild(cardEl);
    applyChatScrollbackLimit();
    chatScrollToBottom();
  }

  // 7. Panel Layout Controller — hide and fullscreen toggles for the five
  // dashboard panels. The sidebar is deliberately outside this system: it is
  // always visible and never hidden or fullscreened. Fullscreen spans the
  // grid columns left of the sidebar (see style.css). State persists in
  // localStorage under PANEL_STORAGE_KEY so a page reload restores the layout.
  const PANEL_STORAGE_KEY = 'dendrophis.panelLayout.v2';
  const dashboardGridEl = document.querySelector('.dashboard-grid');
  const panelsMenuBtnEl = document.getElementById('panels-menu-btn');
  const panelsHiddenBadgeEl = document.getElementById('panels-hidden-badge');
  const panelsMenuEl = document.getElementById('panels-menu');

  // Set of hidden panel ids; null means "no panel is fullscreened".
  // Default to Chat Console fullscreen on fresh loads.
  let panelHiddenIds = new Set();
  let panelFullscreenId = 'chat';

  /**
   * Return every dashboard panel element, in document order.
   * @returns {HTMLElement[]}
   */
  function getDashboardPanelEls() {
    return Array.from(document.querySelectorAll('.dashboard-grid > .panel'));
  }

  /**
   * Derive the human title of a panel from its header, falling back to its
   * data-panel id when the header is missing.
   * @param {HTMLElement} panelEl
   * @returns {string}
   */
  function getPanelTitle(panelEl) {
    const titleEl = panelEl.querySelector('.panel-title h2');
    return titleEl ? titleEl.textContent.trim() : panelEl.dataset.panel || 'Panel';
  }

  /**
   * Read the persisted layout. Malformed or absent storage yields null so
   * the caller falls back to the default (everything visible).
   * @returns {{hidden: string[], fullscreen: string|null}|null}
   */
  function loadPanelLayout() {
    try {
      const rawText = window.localStorage.getItem(PANEL_STORAGE_KEY);
      if (!rawText) return null;
      const parsed = JSON.parse(rawText);
      if (!parsed || typeof parsed !== 'object') return null;
      return parsed;
    } catch (storageError) {
      return null;
    }
  }

  /**
   * Persist the current layout. Storage failures (private mode, quota) are
   * swallowed: the layout still works for the rest of the session.
   */
  function savePanelLayout() {
    try {
      window.localStorage.setItem(
        PANEL_STORAGE_KEY,
        JSON.stringify({
          hidden: Array.from(panelHiddenIds),
          fullscreen: panelFullscreenId
        })
      );
    } catch (storageError) {
      // Intentionally ignored; see above.
    }
  }

  /**
   * Push the current state into the DOM: panel classes, header button
   * titles, the grid's fullscreen-mode class, and the menu rows.
   */
  function applyPanelLayout() {
    for (const panelEl of getDashboardPanelEls()) {
      const panelId = panelEl.dataset.panel;
      const isHidden = panelHiddenIds.has(panelId);
      const isFullscreen = panelFullscreenId === panelId;
      panelEl.classList.toggle('panel-hidden', isHidden);
      panelEl.classList.toggle('panel-fullscreen', isFullscreen);
      const hideBtn = panelEl.querySelector('.panel-hide-btn');
      if (hideBtn) setTooltipText(hideBtn, isHidden ? 'Show panel' : 'Hide panel');
      const fullscreenBtn = panelEl.querySelector('.panel-fullscreen-btn');
      if (fullscreenBtn) {
        setTooltipText(fullscreenBtn, isFullscreen ? 'Exit fullscreen' : 'Fullscreen panel');
        fullscreenBtn.classList.toggle('active', isFullscreen);
        fullscreenBtn.setAttribute('aria-pressed', isFullscreen ? 'true' : 'false');
      }
    }
    if (dashboardGridEl) {
      dashboardGridEl.classList.toggle('fullscreen-mode', panelFullscreenId !== null);
    }
    const hiddenCount = panelHiddenIds.size;
    if (panelsHiddenBadgeEl) {
      panelsHiddenBadgeEl.textContent = String(hiddenCount);
      panelsHiddenBadgeEl.classList.toggle('hidden', hiddenCount === 0);
    }
    if (panelsMenuBtnEl) {
      setTooltipText(
        panelsMenuBtnEl,
        hiddenCount > 0 ? `Panel visibility (${hiddenCount} hidden)` : 'Panel visibility'
      );
    }
    updatePanelsEmptyState();
    renderPanelsMenu();
    requestAnimationFrame(() => {
      renderD3MemoryNebula();
      if (subagentGraphViewEl && !subagentGraphViewEl.classList.contains('hidden')) {
        renderSubagentGraph();
      }
    });
  }

  /**
   * Restore every hidden panel in one click.
   */
  function restoreAllPanels() {
    panelHiddenIds.clear();
    savePanelLayout();
    applyPanelLayout();
  }

  /**
   * The overlay offered when every panel is hidden — the only visible
   * affordance left, so it must carry the way back.
   * @returns {HTMLElement|null}
   */
  function getPanelsEmptyStateEl() {
    const existingEl = document.getElementById('panels-empty-state');
    if (existingEl) return existingEl;
    if (!dashboardGridEl) return null;
    const emptyStateEl = document.createElement('div');
    emptyStateEl.id = 'panels-empty-state';
    emptyStateEl.className = 'panels-empty-state hidden';
    const messageEl = document.createElement('div');
    messageEl.className = 'panels-empty-state-message';
    messageEl.textContent = 'All panels hidden.';
    const restoreBtn = document.createElement('button');
    restoreBtn.className = 'panels-restore-btn';
    restoreBtn.textContent = 'Show all panels';
    restoreBtn.addEventListener('click', restoreAllPanels);
    emptyStateEl.appendChild(messageEl);
    emptyStateEl.appendChild(restoreBtn);
    dashboardGridEl.appendChild(emptyStateEl);
    return emptyStateEl;
  }

  /**
   * Show the empty-state overlay only when nothing is left on screen.
   */
  function updatePanelsEmptyState() {
    const emptyStateEl = getPanelsEmptyStateEl();
    if (!emptyStateEl) return;
    const visibleCount = getDashboardPanelEls().filter(
      (panelEl) => !panelHiddenIds.has(panelEl.dataset.panel)
    ).length;
    const allHidden = visibleCount === 0;
    emptyStateEl.classList.toggle('hidden', !allHidden || panelFullscreenId !== null);
  }

  function getValidPanelIds() {
    return new Set(
      getDashboardPanelEls()
        .map((panelEl) => panelEl.dataset.panel)
        .filter(Boolean)
    );
  }

  function sanitizePanelLayout() {
    const validPanelIds = getValidPanelIds();
    let changed = false;
    for (const hiddenId of Array.from(panelHiddenIds)) {
      if (!validPanelIds.has(hiddenId)) {
        panelHiddenIds.delete(hiddenId);
        changed = true;
      }
    }
    if (panelFullscreenId !== null && !validPanelIds.has(panelFullscreenId)) {
      panelFullscreenId = null;
      changed = true;
    }
    if (panelFullscreenId !== null && panelHiddenIds.has(panelFullscreenId)) {
      panelHiddenIds.delete(panelFullscreenId);
      changed = true;
    }
    if (changed) savePanelLayout();
  }

  /**
   * Show or hide one panel. Hiding the fullscreened panel also exits
   * fullscreen mode, since a hidden panel cannot be fullscreened.
   * @param {string} panelId
   * @param {boolean} isHidden
   */
  function setPanelHidden(panelId, isHidden) {
    if (!panelId) return;
    if (isHidden) {
      panelHiddenIds.add(panelId);
      if (panelFullscreenId === panelId) panelFullscreenId = null;
    } else {
      panelHiddenIds.delete(panelId);
    }
    savePanelLayout();
    applyPanelLayout();
  }

  /**
   * Toggle fullscreen for one panel. A fullscreened panel is always shown:
   * hiding it would be invisible state.
   * @param {string} panelId
   */
  function setPanelFullscreen(panelId) {
    if (!panelId) return;
    panelFullscreenId = panelFullscreenId === panelId ? null : panelId;
    if (panelFullscreenId !== null) {
      panelHiddenIds.delete(panelFullscreenId);
    }
    savePanelLayout();
    applyPanelLayout();
  }

  /**
   * Leave fullscreen mode, if any panel is in it.
   */
  function exitPanelFullscreen() {
    if (panelFullscreenId === null) return;
    panelFullscreenId = null;
    savePanelLayout();
    applyPanelLayout();
  }

  /**
   * Rebuild the navbar dropdown: one row per panel with a visibility toggle
   * and a fullscreen toggle. Hidden panels render struck through.
   */
  function renderPanelsMenu() {
    if (!panelsMenuEl) return;
    panelsMenuEl.innerHTML = '';
    for (const panelEl of getDashboardPanelEls()) {
      const panelId = panelEl.dataset.panel;
      const isHidden = panelHiddenIds.has(panelId);
      const isFullscreen = panelFullscreenId === panelId;
      const rowEl = document.createElement('div');
      rowEl.className = isHidden ? 'panels-menu-row off' : 'panels-menu-row';

      const toggleBtn = document.createElement('button');
      toggleBtn.className = 'btn-icon';
      toggleBtn.type = 'button';
      const toggleIcon = document.createElement('span');
      toggleIcon.className = 'material-symbols-outlined';
      toggleIcon.setAttribute('aria-hidden', 'true');
      toggleIcon.textContent = isHidden ? 'visibility_off' : 'visibility';
      toggleBtn.appendChild(toggleIcon);
      setTooltipText(toggleBtn, isHidden ? 'Show panel' : 'Hide panel');
      toggleBtn.addEventListener('click', () => setPanelHidden(panelId, !isHidden));

      const nameEl = document.createElement('span');
      nameEl.className = 'panel-menu-name';
      nameEl.textContent = getPanelTitle(panelEl);

      const fullscreenBtn = document.createElement('button');
      fullscreenBtn.className = 'btn-icon';
      fullscreenBtn.type = 'button';
      const fullscreenIcon = document.createElement('span');
      fullscreenIcon.className = 'material-symbols-outlined';
      fullscreenIcon.setAttribute('aria-hidden', 'true');
      fullscreenIcon.textContent = isFullscreen ? 'close_fullscreen' : 'open_in_full';
      fullscreenBtn.appendChild(fullscreenIcon);
      setTooltipText(fullscreenBtn, isFullscreen ? 'Exit fullscreen' : 'Fullscreen panel');
      fullscreenBtn.addEventListener('click', () => {
        setPanelFullscreen(panelId);
        hidePanelsMenu();
      });

      rowEl.appendChild(toggleBtn);
      rowEl.appendChild(nameEl);
      rowEl.appendChild(fullscreenBtn);
      panelsMenuEl.appendChild(rowEl);
    }
  }

  /**
   * Open or close the navbar dropdown, refreshing rows on open.
   */
  function togglePanelsMenu() {
    if (!panelsMenuEl) return;
    const isClosed = panelsMenuEl.classList.contains('hidden');
    if (isClosed) renderPanelsMenu();
    panelsMenuEl.classList.toggle('hidden', !isClosed);
  }

  /**
   * Close the navbar dropdown.
   */
  function hidePanelsMenu() {
    if (panelsMenuEl) panelsMenuEl.classList.add('hidden');
  }

  /**
   * Wire everything up and restore any persisted layout. Call once, after
   * the DOM is ready.
   */
  function initPanelLayoutController() {
    const savedLayout = loadPanelLayout();
    if (savedLayout) {
      if (Array.isArray(savedLayout.hidden)) {
        panelHiddenIds = new Set(savedLayout.hidden.filter((id) => typeof id === 'string'));
      }
      panelFullscreenId = typeof savedLayout.fullscreen === 'string' ? savedLayout.fullscreen : null;
    }
    sanitizePanelLayout();

    // Delegate the per-panel header buttons; one listener covers all panels.
    if (dashboardGridEl) {
      dashboardGridEl.addEventListener('click', (clickEvent) => {
        const hideBtn = clickEvent.target.closest('.panel-hide-btn');
        if (hideBtn) {
          clickEvent.stopPropagation();
          const panelEl = hideBtn.closest('.panel');
          if (panelEl) setPanelHidden(panelEl.dataset.panel, !panelHiddenIds.has(panelEl.dataset.panel));
          return;
        }
        const fullscreenBtn = clickEvent.target.closest('.panel-fullscreen-btn');
        if (fullscreenBtn) {
          clickEvent.stopPropagation();
          const panelEl = fullscreenBtn.closest('.panel');
          if (panelEl) setPanelFullscreen(panelEl.dataset.panel);
        }
      });
    }

    if (panelsMenuBtnEl) {
      panelsMenuBtnEl.addEventListener('click', (clickEvent) => {
        clickEvent.stopPropagation();
        togglePanelsMenu();
      });
    }

    // Click anywhere outside the dropdown or slash menu closes it.
    document.addEventListener('click', (clickEvent) => {
      if (panelsMenuEl && !panelsMenuEl.classList.contains('hidden')) {
        const isInsideMenu = panelsMenuEl.contains(clickEvent.target) || clickEvent.target === panelsMenuBtnEl;
        if (!isInsideMenu) hidePanelsMenu();
      }
      if (chatSlashMenuEl && !chatSlashMenuEl.classList.contains('hidden')) {
        const isInsideSlash = chatSlashMenuEl.contains(clickEvent.target) || clickEvent.target === chatInputEl;
        if (!isInsideSlash) hideSlashMenu();
      }
    });

    // Single ordered Escape handler: popovers -> drawer -> topmost modal ->
    // focused chat interrupt -> fullscreen panel.
    document.addEventListener('keydown', (keyEvent) => {
      if (keyEvent.key === 'Escape') {
        if (chatSlashMenuEl && !chatSlashMenuEl.classList.contains('hidden')) {
          hideSlashMenu();
          return;
        }
        if (settingsModelPickerEl && !settingsModelPickerEl.classList.contains('hidden')) {
          closeSettingsModelPicker();
          return;
        }
        if (modelPickerEl && !modelPickerEl.classList.contains('hidden')) {
          closeModelPicker();
          return;
        }
        if (panelsMenuEl && !panelsMenuEl.classList.contains('hidden')) {
          hidePanelsMenu();
          return;
        }
        if (drawerEl && !drawerEl.classList.contains('hidden')) {
          closeInspectorDrawer();
          return;
        }
        if (hasOpenModal()) {
          closeAllModals();
          return;
        }
        if (chatInputEl && document.activeElement === chatInputEl) {
          if (chatStreaming) {
            keyEvent.preventDefault();
            interruptChatTurn();
          }
          return;
        }
        if (panelFullscreenId !== null) {
          exitPanelFullscreen();
        }
        return;
      }
      if (!keyEvent.ctrlKey || keyEvent.metaKey || keyEvent.altKey) return;
      const lowerKey = keyEvent.key.toLowerCase();
      if (lowerKey === 'l') {
        keyEvent.preventDefault();
        dispatchChatMessage('/clear', true, []);
      } else if (lowerKey === 'o') {
        keyEvent.preventDefault();
        openSessionPicker();
      } else if (lowerKey === 't') {
        keyEvent.preventDefault();
        openSettingsModal();
      } else if (lowerKey === 'm') {
        keyEvent.preventDefault();
        openMemoryViewer();
      } else if (lowerKey === 'e') {
        keyEvent.preventDefault();
        exportCurrentSession();
      } else if (lowerKey === 'd' && keyEvent.shiftKey) {
        keyEvent.preventDefault();
        openDebugLog();
      }
    });

    applyPanelLayout();
  }

  // ---- Memory Viewer, Primer Manager, Theme Picker, Debug Log, Export ----
  const memoryBtnEl = document.getElementById('memory-btn');
  const memoryModalEl = document.getElementById('memory-modal');
  const memoryViewerCountBadgeEl = document.getElementById('memory-viewer-count-badge');
  const memoryRefreshBtnEl = document.getElementById('memory-refresh-btn');
  const memoryListEl = document.getElementById('memory-list');
  const memoryDetailPaneEl = document.getElementById('memory-detail-pane');
  const memoryTagFiltersEl = document.getElementById('memory-tag-filters');
  const memorySortSelectEl = document.getElementById('memory-sort-select');
  const memoryLoadMoreWrapEl = document.getElementById('memory-load-more-wrap');
  const memoryLoadMoreBtnEl = document.getElementById('memory-load-more-btn');
  const memoryStatusEl = document.getElementById('memory-status');
  const memorySearchInputEl = document.getElementById('memory-search-input');
  const memorySearchClearBtnEl = document.getElementById('memory-search-clear-btn');
  const memoryCloseBtnEl = document.getElementById('memory-close-btn');

  const primerManageBtnEl = document.getElementById('primer-manage-btn');
  const primerModalEl = document.getElementById('primer-modal');
  const primerFileListEl = document.getElementById('primer-file-list');
  const primerAddInputEl = document.getElementById('primer-add-input');
  const primerAddBtnEl = document.getElementById('primer-add-btn');
  const primerStatusEl = document.getElementById('primer-status');
  const primerCloseBtnEl = document.getElementById('primer-close-btn');

  const themeBtnEl = document.getElementById('theme-btn');
  const themeStylesheetEl = document.getElementById('theme-stylesheet');
  const themeModalEl = document.getElementById('theme-modal');
  const themeListEl = document.getElementById('theme-list');
  const themeStatusEl = document.getElementById('theme-status');
  const themeOpenCustomBtnEl = document.getElementById('theme-open-custom-btn');
  const themeCloseBtnEl = document.getElementById('theme-close-btn');

  const debugBtnEl = document.getElementById('debug-btn');
  const debugModalEl = document.getElementById('debug-modal');
  const debugLogBodyEl = document.getElementById('debug-log-body');
  const debugRefreshBtnEl = document.getElementById('debug-refresh-btn');
  const debugCloseBtnEl = document.getElementById('debug-close-btn');
  const debugCountBadgeEl = document.getElementById('debug-count-badge');
  const debugExpandAllBtnEl = document.getElementById('debug-expand-all-btn');
  const debugTypeFiltersEl = document.getElementById('debug-type-filters');
  const debugSearchInputEl = document.getElementById('debug-search-input');

  let debugLogEvents = [];
  let debugActiveFilter = 'all';
  let debugSearchQuery = '';
  let debugAllExpanded = false;

  const exportBtnEl = document.getElementById('export-btn');

  const BUILTIN_FALLBACK_THEMES = [
    {
      id: 'obsidian',
      name: 'Obsidian Graphite (Default)',
      description: 'Balanced low-glare graphite canvas with cool blue and violet accents',
      swatches: ['#0a0a0c', '#111115', '#639bff', '#a78bfa'],
      source: 'builtin',
      href: '/api/themes/obsidian.css',
    },
    {
      id: 'dendrophis',
      name: 'Dendrophis Emerald',
      description: 'Deep forest obsidian paired with teal emerald and brushed gold',
      swatches: ['#07100e', '#0d1916', '#14b89a', '#d4ab55'],
      source: 'builtin',
      href: '/api/themes/dendrophis.css',
    },
    {
      id: 'monokai',
      name: 'Monokai Pro',
      description: 'Classic warm charcoal editor palette with cyan, lime, and magenta',
      swatches: ['#1e1f1c', '#272822', '#66d9ef', '#a6e22e'],
      source: 'builtin',
      href: '/api/themes/monokai.css',
    },
    {
      id: 'tokyo-night',
      name: 'Tokyo Night',
      description: 'Deep indigo twilight with crisp periwinkle blue and soft lavender',
      swatches: ['#16161e', '#1a1b26', '#7aa2f7', '#bb9af7'],
      source: 'builtin',
      href: '/api/themes/tokyo-night.css',
    },
    {
      id: 'amber-noir',
      name: 'Amber Noir',
      description: 'Smoked espresso background accented with warm amber and copper',
      swatches: ['#100d09', '#19140e', '#fbbf24', '#f59e0b'],
      source: 'builtin',
      href: '/api/themes/amber-noir.css',
    },
    {
      id: 'daylight',
      name: 'Daylight Light',
      description: 'Crisp high-contrast light canvas for bright workspaces',
      swatches: ['#f1f5f9', '#ffffff', '#2563eb', '#16a34a'],
      source: 'builtin',
      href: '/api/themes/daylight.css',
    },
  ];
  let availableWebThemes = BUILTIN_FALLBACK_THEMES.slice();
  let activeWebThemeId = 'obsidian';
  let pendingCustomColorSave = false;

  function getModalElements() {
    return [settingsModalEl, sessionModalEl, memoryModalEl, primerModalEl, themeModalEl, debugModalEl];
  }

  function hasOpenModal() {
    return getModalElements().some((modalEl) => modalEl && !modalEl.classList.contains('hidden'));
  }

  function hasAnyOverlayOpen() {
    return Boolean(
      (chatSlashMenuEl && !chatSlashMenuEl.classList.contains('hidden')) ||
        (settingsModelPickerEl && !settingsModelPickerEl.classList.contains('hidden')) ||
        (modelPickerEl && !modelPickerEl.classList.contains('hidden')) ||
        (panelsMenuEl && !panelsMenuEl.classList.contains('hidden')) ||
        (drawerEl && !drawerEl.classList.contains('hidden')) ||
        hasOpenModal()
    );
  }

  function closeOtherModals(exceptModalEl = null) {
    hideSlashMenu();
    closeSettingsModelPicker();
    closeModelPicker();
    hidePanelsMenu();
    if (chatInputEl && document.activeElement === chatInputEl) {
      chatInputEl.blur();
    }
    getModalElements().forEach((modalEl) => {
      if (!modalEl || modalEl === exceptModalEl || modalEl.classList.contains('hidden')) return;
      if (modalEl === settingsModalEl) {
        resetSettingsDraft();
        setSettingsEditorState('closed');
      }
      modalEl.classList.add('hidden');
    });
  }

  function closeAllModals() {
    closeSettingsModelPicker();
    resetSettingsDraft();
    setSettingsEditorState('closed');
    closeInspectorDrawer();
    getModalElements().forEach((modalEl) => {
      if (modalEl) modalEl.classList.add('hidden');
    });
  }

  let memorySearchSeq = 0;
  let memorySearchDebounceId = null;
  let memoryViewerItems = [];
  let memoryViewerSelectedId = '';
  let memoryViewerActiveTag = '';
  let memoryViewerSort = 'newest';
  let memoryViewerLimit = 50;
  let memoryViewerEditingId = '';
  let memoryViewerDeleteArmedId = '';
  let memoryViewerDeleteArmTimerId = null;
  let memoryViewerAvailable = true;
  let memoryViewerErrorText = '';

  function clearMemoryDeleteArm() {
    if (memoryViewerDeleteArmTimerId !== null) {
      clearTimeout(memoryViewerDeleteArmTimerId);
      memoryViewerDeleteArmTimerId = null;
    }
    memoryViewerDeleteArmedId = '';
  }

  function formatMemoryRelativeTime(isoString) {
    if (!isoString) return '';
    const parsedDate = new Date(isoString);
    if (Number.isNaN(parsedDate.getTime())) return String(isoString).slice(0, 10);
    const diffSeconds = Math.max(0, Math.floor((Date.now() - parsedDate.getTime()) / 1000));
    if (diffSeconds < 60) return 'just now';
    if (diffSeconds < 3600) return `${Math.floor(diffSeconds / 60)}m ago`;
    if (diffSeconds < 86400) return `${Math.floor(diffSeconds / 3600)}h ago`;
    if (diffSeconds < 86400 * 7) return `${Math.floor(diffSeconds / 86400)}d ago`;
    return parsedDate.toLocaleDateString(undefined, { month: 'short', day: 'numeric' });
  }

  function getFilteredSortedMemories() {
    const filteredItems = memoryViewerActiveTag
      ? memoryViewerItems.filter((entry) => Array.isArray(entry.tags) && entry.tags.includes(memoryViewerActiveTag))
      : memoryViewerItems.slice();
    const parseTimestamp = (entry) => {
      const timeVal = entry && entry.created_at ? Date.parse(entry.created_at) : 0;
      return Number.isFinite(timeVal) ? timeVal : 0;
    };
    if (memoryViewerSort === 'oldest') {
      filteredItems.sort((firstItem, secondItem) => parseTimestamp(firstItem) - parseTimestamp(secondItem));
    } else if (memoryViewerSort === 'relevance') {
      filteredItems.sort((firstItem, secondItem) => {
        const firstScore = typeof firstItem.score === 'number' ? firstItem.score : -1;
        const secondScore = typeof secondItem.score === 'number' ? secondItem.score : -1;
        if (secondScore !== firstScore) return secondScore - firstScore;
        return parseTimestamp(secondItem) - parseTimestamp(firstItem);
      });
    } else {
      filteredItems.sort((firstItem, secondItem) => parseTimestamp(secondItem) - parseTimestamp(firstItem));
    }
    return filteredItems;
  }

  function renderMemoryTagFilters() {
    if (!memoryTagFiltersEl) return;
    const tagCounts = new Map();
    memoryViewerItems.forEach((entry) => {
      (Array.isArray(entry.tags) ? entry.tags : []).forEach((tagName) => {
        if (!tagName) return;
        tagCounts.set(tagName, (tagCounts.get(tagName) || 0) + 1);
      });
    });
    if (tagCounts.size === 0) {
      memoryTagFiltersEl.innerHTML = '';
      memoryTagFiltersEl.classList.add('hidden');
      return;
    }
    const sortedTags = Array.from(tagCounts.entries())
      .sort((firstPair, secondPair) => secondPair[1] - firstPair[1] || firstPair[0].localeCompare(secondPair[0]))
      .slice(0, 12);
    memoryTagFiltersEl.innerHTML = '';
    const appendFilterPill = (labelText, tagValue, countValue) => {
      const pillBtn = document.createElement('button');
      pillBtn.type = 'button';
      pillBtn.className = 'memory-tag-filter-pill' + (memoryViewerActiveTag === tagValue ? ' active' : '');
      const textSpan = document.createElement('span');
      textSpan.textContent = labelText;
      pillBtn.appendChild(textSpan);
      if (typeof countValue === 'number') {
        const countSpan = document.createElement('span');
        countSpan.className = 'memory-tag-count';
        countSpan.textContent = String(countValue);
        pillBtn.appendChild(countSpan);
      }
      pillBtn.addEventListener('click', () => {
        memoryViewerActiveTag = memoryViewerActiveTag === tagValue ? '' : tagValue;
        clearMemoryDeleteArm();
        renderMemoryTagFilters();
        renderMemoryViewerWorkspace();
      });
      memoryTagFiltersEl.appendChild(pillBtn);
    };
    appendFilterPill('All', '', memoryViewerItems.length);
    sortedTags.forEach(([tagName, tagCount]) => appendFilterPill(tagName, tagName, tagCount));
    memoryTagFiltersEl.classList.remove('hidden');
  }

  function deleteMemoryById(memoryId) {
    fetch(`/api/memories/${encodeURIComponent(memoryId)}`, { method: 'DELETE' })
      .then((response) => {
        if (!response.ok) throw new Error(`HTTP ${response.status}`);
        clearMemoryDeleteArm();
        memoryFullCache.delete(memoryId);
        memoryNodesMap.delete(memoryId);
        memoryViewerItems = memoryViewerItems.filter((entry) => entry.id !== memoryId);
        if (memoryViewerSelectedId === memoryId) memoryViewerSelectedId = '';
        if (memoryViewerEditingId === memoryId) memoryViewerEditingId = '';
        renderMemoryInsights();
        renderD3MemoryNebula();
        if (activeInspectorMemoryId === memoryId) {
          closeInspectorDrawer();
        }
        renderMemoryTagFilters();
        renderMemoryViewerWorkspace();
        if (memoryStatusEl) memoryStatusEl.textContent = `Deleted ${memoryId.slice(0, 8)}`;
      })
      .catch((deleteError) => {
        clearMemoryDeleteArm();
        if (memoryStatusEl) memoryStatusEl.textContent = `Delete failed: ${deleteError.message}`;
        renderMemoryViewerDetail();
      });
  }

  function renderMemoryViewerDetail() {
    if (!memoryDetailPaneEl) return;
    const visibleItems = getFilteredSortedMemories();
    const selectedRecord = visibleItems.find((entry) => entry.id === memoryViewerSelectedId);
    memoryDetailPaneEl.innerHTML = '';
    if (!selectedRecord) {
      const emptyEl = document.createElement('div');
      emptyEl.className = 'empty-state';
      emptyEl.textContent = memoryViewerAvailable ? 'Select a memory to inspect or edit.' : 'Memory store unavailable.';
      memoryDetailPaneEl.appendChild(emptyEl);
      return;
    }

    if (memoryViewerEditingId === selectedRecord.id) {
      const editorWrap = document.createElement('div');
      editorWrap.className = 'memory-editor';
      const headerRow = document.createElement('div');
      headerRow.className = 'memory-detail-id';
      headerRow.textContent = `Editing ${selectedRecord.id}`;
      const contentLabel = document.createElement('label');
      contentLabel.className = 'memory-editor-label';
      contentLabel.textContent = 'Content';
      const contentTextarea = document.createElement('textarea');
      contentTextarea.className = 'memory-editor-textarea';
      contentTextarea.value = String(selectedRecord.content || '');
      contentLabel.appendChild(contentTextarea);

      const tagsLabel = document.createElement('label');
      tagsLabel.className = 'memory-editor-label';
      tagsLabel.textContent = 'Tags (comma-separated)';
      const tagsInput = document.createElement('input');
      tagsInput.type = 'text';
      tagsInput.className = 'memory-editor-tags-input';
      tagsInput.value = (Array.isArray(selectedRecord.tags) ? selectedRecord.tags : []).join(', ');
      tagsLabel.appendChild(tagsInput);

      const errorEl = document.createElement('div');
      errorEl.className = 'memory-editor-error hidden';

      const actionsEl = document.createElement('div');
      actionsEl.className = 'memory-editor-actions';
      const saveBtn = document.createElement('button');
      saveBtn.type = 'button';
      saveBtn.className = 'settings-save-btn';
      saveBtn.textContent = 'Save Changes';
      const cancelBtn = document.createElement('button');
      cancelBtn.type = 'button';
      cancelBtn.className = 'sidebar-mini-btn';
      cancelBtn.textContent = 'Cancel';
      cancelBtn.addEventListener('click', () => {
        memoryViewerEditingId = '';
        renderMemoryViewerDetail();
      });
      saveBtn.addEventListener('click', () => {
        const nextContent = contentTextarea.value.trim();
        if (!nextContent) {
          errorEl.textContent = 'Content cannot be empty.';
          errorEl.classList.remove('hidden');
          return;
        }
        const nextTags = tagsInput.value
          .split(',')
          .map((tagPart) => tagPart.trim())
          .filter(Boolean);
        saveBtn.disabled = true;
        errorEl.classList.add('hidden');
        fetch(`/api/memories/${encodeURIComponent(selectedRecord.id)}`, {
          method: 'PATCH',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ content: nextContent, tags: nextTags }),
        })
          .then(async (response) => {
            if (response.status === 404 || response.status === 405) {
              throw new Error('Inline editing requires restarting the Dendrophis web server.');
            }
            const responseBody = await response.json().catch(() => null);
            if (!response.ok) {
              throw new Error((responseBody && responseBody.error) || `HTTP ${response.status}`);
            }
            return responseBody && responseBody.memory ? responseBody.memory : null;
          })
          .then((updatedRecord) => {
            const mergedRecord = {
              ...selectedRecord,
              ...(updatedRecord || { content: nextContent, tags: nextTags }),
            };
            memoryViewerItems = memoryViewerItems.map((entry) =>
              entry.id === selectedRecord.id ? mergedRecord : entry
            );
            memoryFullCache.set(selectedRecord.id, mergedRecord);
            if (memoryNodesMap.has(selectedRecord.id)) {
              memoryNodesMap.set(selectedRecord.id, {
                ...memoryNodesMap.get(selectedRecord.id),
                content: mergedRecord.content,
                tags: mergedRecord.tags,
              });
              renderMemoryInsights();
              renderD3MemoryNebula();
            }
            memoryViewerEditingId = '';
            renderMemoryTagFilters();
            renderMemoryViewerWorkspace();
            if (memoryStatusEl) memoryStatusEl.textContent = `Saved ${selectedRecord.id.slice(0, 8)}`;
          })
          .catch((saveError) => {
            saveBtn.disabled = false;
            errorEl.textContent = saveError.message;
            errorEl.classList.remove('hidden');
          });
      });
      actionsEl.append(saveBtn, cancelBtn);
      editorWrap.append(headerRow, contentLabel, tagsLabel, errorEl, actionsEl);
      memoryDetailPaneEl.appendChild(editorWrap);
      contentTextarea.focus();
      return;
    }

    const headerEl = document.createElement('div');
    headerEl.className = 'memory-detail-header';
    const idGroupEl = document.createElement('div');
    idGroupEl.className = 'memory-detail-id-group';
    const idEl = document.createElement('div');
    idEl.className = 'memory-detail-id';
    idEl.textContent = selectedRecord.id;
    const metaEl = document.createElement('div');
    metaEl.className = 'memory-detail-meta';
    const addMetaPill = (pillText, extraClass) => {
      const pillEl = document.createElement('span');
      pillEl.className = 'drawer-meta-pill' + (extraClass ? ` ${extraClass}` : '');
      pillEl.textContent = pillText;
      metaEl.appendChild(pillEl);
    };
    if (typeof selectedRecord.score === 'number' && Number.isFinite(selectedRecord.score)) {
      const scorePct = Math.round(selectedRecord.score * 100);
      addMetaPill(`match: ${scorePct}%`, scorePct >= 80 ? 'meta-success' : scorePct >= 60 ? 'meta-running' : '');
    }
    if (selectedRecord.source) addMetaPill(`source: ${selectedRecord.source}`);
    if (selectedRecord.project_id) {
      const projectLabel =
        selectedRecord.project_id === 'global' ? 'global' : String(selectedRecord.project_id).slice(0, 24);
      addMetaPill(`project: ${projectLabel}`);
    }
    if (selectedRecord.created_at) {
      addMetaPill(`created: ${String(selectedRecord.created_at).slice(0, 19).replace('T', ' ')}`);
    }
    if (selectedRecord.updated_at && selectedRecord.updated_at !== selectedRecord.created_at) {
      addMetaPill(`updated: ${String(selectedRecord.updated_at).slice(0, 19).replace('T', ' ')}`);
    }
    idGroupEl.append(idEl, metaEl);

    const actionsEl = document.createElement('div');
    actionsEl.className = 'memory-detail-actions';
    const copyBtn = document.createElement('button');
    copyBtn.type = 'button';
    copyBtn.className = 'sidebar-mini-btn';
    copyBtn.textContent = 'Copy';
    copyBtn.addEventListener('click', () => {
      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard
          .writeText(String(selectedRecord.content || ''))
          .then(() => {
            copyBtn.textContent = 'Copied';
            setTimeout(() => {
              copyBtn.textContent = 'Copy';
            }, 1200);
          })
          .catch(() => {});
      }
    });
    const editBtn = document.createElement('button');
    editBtn.type = 'button';
    editBtn.className = 'sidebar-mini-btn';
    editBtn.textContent = 'Edit';
    editBtn.addEventListener('click', () => {
      clearMemoryDeleteArm();
      memoryViewerEditingId = selectedRecord.id;
      renderMemoryViewerDetail();
    });
    const isDeleteArmed = memoryViewerDeleteArmedId === selectedRecord.id;
    const deleteBtn = document.createElement('button');
    deleteBtn.type = 'button';
    deleteBtn.className = 'sidebar-mini-btn memory-delete-btn' + (isDeleteArmed ? ' armed' : '');
    deleteBtn.textContent = isDeleteArmed ? 'Confirm Delete?' : 'Delete';
    deleteBtn.addEventListener('click', () => {
      if (memoryViewerDeleteArmedId === selectedRecord.id) {
        deleteMemoryById(selectedRecord.id);
        return;
      }
      clearMemoryDeleteArm();
      memoryViewerDeleteArmedId = selectedRecord.id;
      memoryViewerDeleteArmTimerId = setTimeout(() => {
        memoryViewerDeleteArmTimerId = null;
        memoryViewerDeleteArmedId = '';
        renderMemoryViewerDetail();
      }, 4000);
      renderMemoryViewerDetail();
    });
    actionsEl.append(copyBtn, editBtn, deleteBtn);
    headerEl.append(idGroupEl, actionsEl);
    memoryDetailPaneEl.appendChild(headerEl);

    const bodyCardEl = document.createElement('div');
    bodyCardEl.className = 'memory-detail-body';
    const rawContent = String(selectedRecord.content || '');
    const parsedContent = tryParseJsonValue(rawContent);
    if (parsedContent.ok) {
      bodyCardEl.appendChild(createJsonTreeView(parsedContent.value, { defaultOpenDepth: 2 }));
    } else {
      const markdownEl = document.createElement('div');
      markdownEl.className = 'memory-detail-markdown';
      markdownEl.innerHTML = renderMarkdown(rawContent || '(empty)');
      bodyCardEl.appendChild(markdownEl);
    }
    memoryDetailPaneEl.appendChild(bodyCardEl);

    const recordTags = Array.isArray(selectedRecord.tags) ? selectedRecord.tags : [];
    if (recordTags.length > 0) {
      const tagsRowEl = document.createElement('div');
      tagsRowEl.className = 'memory-detail-tags';
      const tagsLabelEl = document.createElement('span');
      tagsLabelEl.className = 'memory-detail-tags-label';
      tagsLabelEl.textContent = 'Tags';
      tagsRowEl.appendChild(tagsLabelEl);
      recordTags.forEach((tagName) => {
        const chipEl = document.createElement('button');
        chipEl.type = 'button';
        chipEl.className = 'memory-tag-chip clickable';
        chipEl.textContent = tagName;
        chipEl.addEventListener('click', () => {
          memoryViewerActiveTag = memoryViewerActiveTag === tagName ? '' : tagName;
          clearMemoryDeleteArm();
          renderMemoryTagFilters();
          renderMemoryViewerWorkspace();
        });
        tagsRowEl.appendChild(chipEl);
      });
      memoryDetailPaneEl.appendChild(tagsRowEl);
    }
  }

  function renderMemoryViewerWorkspace() {
    if (!memoryListEl) return;
    const visibleItems = getFilteredSortedMemories();
    if (memoryViewerCountBadgeEl) {
      memoryViewerCountBadgeEl.textContent = memoryViewerActiveTag
        ? `${visibleItems.length}/${memoryViewerItems.length}`
        : String(memoryViewerItems.length);
    }
    if (!memoryViewerAvailable) {
      memoryListEl.innerHTML = '<div class="empty-state">Memory store unavailable.</div>';
      if (memoryStatusEl) memoryStatusEl.textContent = memoryViewerErrorText || 'Unavailable';
      if (memoryLoadMoreWrapEl) memoryLoadMoreWrapEl.classList.add('hidden');
      renderMemoryViewerDetail();
      return;
    }
    if (visibleItems.length === 0) {
      memoryViewerSelectedId = '';
      memoryListEl.innerHTML = '<div class="empty-state">No memories match the current filter.</div>';
      if (memoryStatusEl) memoryStatusEl.textContent = '0 memories shown';
      if (memoryLoadMoreWrapEl) memoryLoadMoreWrapEl.classList.add('hidden');
      renderMemoryViewerDetail();
      return;
    }
    if (!visibleItems.some((entry) => entry.id === memoryViewerSelectedId)) {
      memoryViewerSelectedId = visibleItems[0].id;
    }

    memoryListEl.innerHTML = '';
    visibleItems.forEach((memoryEntry) => {
      const cardBtn = document.createElement('button');
      cardBtn.type = 'button';
      cardBtn.className = 'memory-card' + (memoryEntry.id === memoryViewerSelectedId ? ' active' : '');
      cardBtn.dataset.memoryId = memoryEntry.id;
      cardBtn.addEventListener('click', () => {
        if (memoryViewerSelectedId !== memoryEntry.id) {
          clearMemoryDeleteArm();
          memoryViewerEditingId = '';
          memoryViewerSelectedId = memoryEntry.id;
          memoryListEl.querySelectorAll('.memory-card').forEach((existingCard) => {
            existingCard.classList.toggle('active', existingCard.dataset.memoryId === memoryEntry.id);
          });
          renderMemoryViewerDetail();
        }
      });

      const previewEl = document.createElement('div');
      previewEl.className = 'memory-card-preview';
      previewEl.textContent = String(memoryEntry.content || '(empty)');
      cardBtn.appendChild(previewEl);

      const entryTags = Array.isArray(memoryEntry.tags) ? memoryEntry.tags : [];
      if (entryTags.length > 0) {
        const tagsRowEl = document.createElement('div');
        tagsRowEl.className = 'memory-card-tags';
        entryTags.slice(0, 4).forEach((tagName) => {
          const tagSpan = document.createElement('span');
          tagSpan.className = 'memory-tag-chip clickable';
          tagSpan.textContent = tagName;
          tagSpan.addEventListener('click', (clickEvent) => {
            clickEvent.stopPropagation();
            memoryViewerActiveTag = memoryViewerActiveTag === tagName ? '' : tagName;
            clearMemoryDeleteArm();
            renderMemoryTagFilters();
            renderMemoryViewerWorkspace();
          });
          tagsRowEl.appendChild(tagSpan);
        });
        if (entryTags.length > 4) {
          const moreSpan = document.createElement('span');
          moreSpan.className = 'memory-tag-chip';
          moreSpan.textContent = `+${entryTags.length - 4}`;
          tagsRowEl.appendChild(moreSpan);
        }
        cardBtn.appendChild(tagsRowEl);
      }

      const metaEl = document.createElement('div');
      metaEl.className = 'memory-card-meta';
      const idSpan = document.createElement('span');
      idSpan.className = 'memory-id-pill';
      idSpan.textContent = String(memoryEntry.id || '').slice(0, 8);
      metaEl.appendChild(idSpan);
      if (typeof memoryEntry.score === 'number' && Number.isFinite(memoryEntry.score)) {
        const scoreSpan = document.createElement('span');
        scoreSpan.className = 'memory-score-pill';
        scoreSpan.textContent = `${Math.round(memoryEntry.score * 100)}%`;
        metaEl.appendChild(scoreSpan);
      }
      if (memoryEntry.created_at) {
        const timeSpan = document.createElement('span');
        timeSpan.className = 'memory-time-label';
        timeSpan.textContent = formatMemoryRelativeTime(memoryEntry.created_at);
        timeSpan.title = String(memoryEntry.created_at).slice(0, 19).replace('T', ' ');
        metaEl.appendChild(timeSpan);
      }
      cardBtn.appendChild(metaEl);
      memoryListEl.appendChild(cardBtn);
    });

    if (memoryLoadMoreWrapEl) {
      const canLoadMore = memoryViewerItems.length >= memoryViewerLimit && memoryViewerLimit < 500;
      memoryLoadMoreWrapEl.classList.toggle('hidden', !canLoadMore);
    }
    if (memoryStatusEl) {
      const tagSuffix = memoryViewerActiveTag ? ` · tag: ${memoryViewerActiveTag}` : '';
      memoryStatusEl.textContent = `${visibleItems.length} memory ${visibleItems.length === 1 ? 'entry' : 'entries'}${tagSuffix}`;
    }
    renderMemoryViewerDetail();
  }

  function fetchMemories(queryText) {
    if (!memoryListEl) return;
    const requestSeq = ++memorySearchSeq;
    if (memoryStatusEl) memoryStatusEl.textContent = 'Loading…';
    fetch(`/api/memories?query=${encodeURIComponent(queryText || '')}&limit=${memoryViewerLimit}`)
      .then((response) => response.json())
      .then((data) => {
        if (requestSeq !== memorySearchSeq) return;
        memoryViewerAvailable = Boolean(data && data.available);
        memoryViewerErrorText = data && data.error ? String(data.error) : '';
        memoryViewerItems = Array.isArray(data && data.memories) ? data.memories : [];
        if (
          memoryViewerActiveTag &&
          !memoryViewerItems.some(
            (entry) => Array.isArray(entry.tags) && entry.tags.includes(memoryViewerActiveTag)
          )
        ) {
          memoryViewerActiveTag = '';
        }
        renderMemoryTagFilters();
        renderMemoryViewerWorkspace();
      })
      .catch((fetchError) => {
        if (requestSeq === memorySearchSeq && memoryStatusEl) {
          memoryStatusEl.textContent = `Load failed: ${fetchError.message}`;
        }
      });
  }

  function openMemoryViewer() {
    if (!memoryModalEl) return;
    closeOtherModals(memoryModalEl);
    clearMemoryDeleteArm();
    memoryViewerEditingId = '';
    if (memorySortSelectEl) memorySortSelectEl.value = memoryViewerSort;
    if (memorySearchClearBtnEl && memorySearchInputEl) {
      memorySearchClearBtnEl.classList.toggle('hidden', !memorySearchInputEl.value);
    }
    memoryModalEl.classList.remove('hidden');
    fetchMemories(memorySearchInputEl ? memorySearchInputEl.value : '');
    if (memorySearchInputEl) memorySearchInputEl.focus();
  }

  function renderPrimerFilesList(primerData) {
    if (!primerFileListEl) return;
    const filesList = Array.isArray(primerData.files) ? primerData.files : [];
    primerFileListEl.innerHTML = '';
    if (filesList.length === 0) {
      primerFileListEl.innerHTML = '<div class="empty-state">No tracked primer files.</div>';
    }
    filesList.forEach((filePath) => {
      const rowEl = document.createElement('div');
      rowEl.className = 'session-row';
      const mainEl = document.createElement('div');
      mainEl.className = 'session-row-main';
      const previewEl = document.createElement('div');
      previewEl.className = 'session-row-preview';
      previewEl.textContent = filePath;
      mainEl.appendChild(previewEl);
      const actionsEl = document.createElement('div');
      actionsEl.className = 'session-row-actions';
      const untrackBtn = document.createElement('button');
      untrackBtn.type = 'button';
      untrackBtn.className = 'sidebar-mini-btn';
      untrackBtn.textContent = 'Untrack';
      untrackBtn.addEventListener('click', () => {
        fetch('/api/primer/untrack', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ path: filePath }),
        })
          .then((response) => response.json())
          .then((updatedData) => {
            if (updatedData.error) {
              if (primerStatusEl) primerStatusEl.textContent = updatedData.error;
              return;
            }
            renderPrimerFilesList(updatedData);
          });
      });
      actionsEl.appendChild(untrackBtn);
      rowEl.append(mainEl, actionsEl);
      primerFileListEl.appendChild(rowEl);
    });
    if (primerStatusEl) primerStatusEl.textContent = `${filesList.length} tracked file(s)`;
  }

  function openPrimerManager() {
    if (!primerModalEl) return;
    closeOtherModals(primerModalEl);
    primerModalEl.classList.remove('hidden');
    fetch('/api/primer')
      .then((response) => response.json())
      .then((primerData) => renderPrimerFilesList(primerData))
      .catch((fetchError) => {
        if (primerStatusEl) primerStatusEl.textContent = `Load failed: ${fetchError.message}`;
      });
  }

  function setThemeStylesheetHref(hrefValue) {
    if (!themeStylesheetEl) return;
    if (!hrefValue) {
      themeStylesheetEl.setAttribute('href', '');
      return;
    }
    const cacheBustedHref = hrefValue.includes('?') ? hrefValue : `${hrefValue}?v=2.0.28`;
    if (themeStylesheetEl.getAttribute('href') !== cacheBustedHref) {
      themeStylesheetEl.setAttribute('href', cacheBustedHref);
    }
  }

  function applyCssThemeById(themeId, options) {
    const shouldPersist = !options || options.persist !== false;
    const requestedId = String(themeId || 'obsidian').trim() || 'obsidian';
    if (requestedId === 'custom') {
      activeWebThemeId = 'custom';
      if (shouldPersist) {
        try {
          localStorage.setItem('dendrophis_web_theme', 'custom');
        } catch (_storageError) {
          // Ignore storage errors in restricted browsing modes.
        }
      }
      if (settingsPayload) {
        applyCustomColorsConfig(settingsPayload, { force: true });
      }
      return;
    }
    const matchedTheme =
      availableWebThemes.find((themeEntry) => themeEntry.id === requestedId) ||
      BUILTIN_FALLBACK_THEMES.find((themeEntry) => themeEntry.id === requestedId) ||
      availableWebThemes[0] ||
      BUILTIN_FALLBACK_THEMES[0];
    if (!matchedTheme) return;
    activeWebThemeId = matchedTheme.id;
    clearInlineThemeVars();
    setThemeStylesheetHref(matchedTheme.id === 'obsidian' ? '' : matchedTheme.href);
    if (shouldPersist) {
      try {
        localStorage.setItem('dendrophis_web_theme', matchedTheme.id);
      } catch (_storageError) {
        // Ignore storage errors in restricted browsing modes.
      }
    }
  }

  function buildCustomColorsSwatches() {
    if (!settingsPayload) return ['#14171c', '#d8dee9', '#3b82f6', '#8b5cf6'];
    const readSwatch = (widgetId, fallbackHex) => {
      const rawValue = findSettingsFieldValue(settingsPayload, widgetId);
      return rawValue ? normalizeHexColor(rawValue, fallbackHex) : fallbackHex;
    };
    return [
      readSwatch('ui_colors_surface', '#14171c'),
      readSwatch('ui_colors_text', '#d8dee9'),
      readSwatch('ui_colors_primary', '#3b82f6'),
      readSwatch('ui_colors_secondary', '#8b5cf6'),
    ];
  }

  function fetchAvailableWebThemes() {
    return fetch('/api/themes')
      .then((response) => {
        if (!response.ok) throw new Error(`HTTP ${response.status}`);
        return response.json();
      })
      .then((payload) => {
        if (payload && Array.isArray(payload.themes) && payload.themes.length > 0) {
          availableWebThemes = payload.themes;
        }
        return availableWebThemes;
      })
      .catch(() => availableWebThemes);
  }

  function renderThemePickerList() {
    if (!themeListEl) return;
    themeListEl.innerHTML = '';
    const renderThemeRow = (themeEntry) => {
      const rowEl = document.createElement('button');
      rowEl.type = 'button';
      rowEl.className = 'theme-row' + (activeWebThemeId === themeEntry.id ? ' active' : '');
      const swatchEl = document.createElement('span');
      swatchEl.className = 'theme-row-swatch';
      (themeEntry.swatches || []).forEach((colorValue) => {
        const dotEl = document.createElement('span');
        dotEl.style.background = colorValue;
        swatchEl.appendChild(dotEl);
      });
      const infoEl = document.createElement('span');
      infoEl.className = 'theme-row-info';
      const titleLineEl = document.createElement('span');
      titleLineEl.className = 'theme-row-title-line';
      const labelEl = document.createElement('span');
      labelEl.className = 'session-row-preview';
      labelEl.textContent = themeEntry.name;
      titleLineEl.appendChild(labelEl);
      if (themeEntry.source === 'user' || themeEntry.source === 'custom') {
        const badgeEl = document.createElement('span');
        badgeEl.className = 'theme-row-badge';
        badgeEl.textContent = themeEntry.source === 'user' ? 'User CSS' : 'Settings';
        titleLineEl.appendChild(badgeEl);
      }
      infoEl.appendChild(titleLineEl);
      if (themeEntry.description) {
        const descEl = document.createElement('span');
        descEl.className = 'theme-row-desc';
        descEl.textContent = themeEntry.description;
        infoEl.appendChild(descEl);
      }
      rowEl.append(swatchEl, infoEl);
      if (activeWebThemeId === themeEntry.id) {
        const activeTagEl = document.createElement('span');
        activeTagEl.className = 'theme-row-active-tag';
        activeTagEl.textContent = 'Active';
        rowEl.appendChild(activeTagEl);
      }
      rowEl.addEventListener('click', () => {
        applyCssThemeById(themeEntry.id, { persist: true });
        renderThemePickerList();
        if (themeStatusEl) themeStatusEl.textContent = `Active: ${themeEntry.name}`;
      });
      themeListEl.appendChild(rowEl);
    };

    availableWebThemes.forEach(renderThemeRow);
    renderThemeRow({
      id: 'custom',
      name: 'Custom Colors (ui.colors)',
      description: 'Use the palette configured in Settings → UI & Panels',
      swatches: buildCustomColorsSwatches(),
      source: 'custom',
    });
  }

  function openThemePicker() {
    if (!themeModalEl || !themeListEl) return;
    closeOtherModals(themeModalEl);
    renderThemePickerList();
    if (themeStatusEl) themeStatusEl.textContent = `${availableWebThemes.length} CSS themes available`;
    themeModalEl.classList.remove('hidden');
    fetchAvailableWebThemes().then(() => {
      if (!themeModalEl.classList.contains('hidden')) {
        renderThemePickerList();
        if (themeStatusEl) themeStatusEl.textContent = `${availableWebThemes.length} CSS themes available`;
      }
    });
  }

  function classifyDebugEvent(eventType) {
    const typeName = String(eventType || '');
    if (typeName === 'THOUGHT_LOG') return { filter: 'THOUGHT_LOG', cls: 'evt-thought' };
    if (typeName === 'TOOL_TIMELINE' || typeName === 'TOOL_CALL_DELTA' || typeName === 'TOOL_CALL_DONE') {
      return { filter: 'TOOL', cls: 'evt-tool' };
    }
    if (typeName === 'MEMORY_RETRIEVAL') return { filter: 'MEMORY_RETRIEVAL', cls: 'evt-memory' };
    if (typeName === 'SESSION_STATS') return { filter: 'SESSION_STATS', cls: 'evt-stats' };
    if (typeName === 'ERROR' || typeName === 'AUTH_FAILED') return { filter: 'ERROR', cls: 'evt-error' };
    if (
      typeName === 'SUBAGENT_STATE' ||
      typeName === 'FILESYSTEM_CHANGE' ||
      typeName === 'SETTINGS' ||
      typeName === 'SETTINGS_SCHEMA' ||
      typeName === 'MODELS' ||
      typeName === 'SKILLS' ||
      typeName === 'MCP_STATUS'
    ) {
      return { filter: 'STATE', cls: 'evt-state' };
    }
    return { filter: 'OTHER', cls: 'evt-other' };
  }

  function summarizeDebugEventPayload(eventEntry) {
    const payload = eventEntry.payload || {};
    const typeName = String(eventEntry.type || '');
    if (typeName === 'THOUGHT_LOG') {
      const levelText = payload.level ? `${payload.level}: ` : '';
      const rawBody = String(payload.text || payload.delta || '').replace(/\s+/g, ' ').trim();
      return `${levelText}${rawBody}`.slice(0, 120);
    }
    if (typeName === 'TOOL_TIMELINE') {
      if (payload.execution) {
        const execObj = payload.execution;
        const durPart = execObj.duration_seconds !== null && execObj.duration_seconds !== undefined
          ? ` (${execObj.duration_seconds}s)`
          : '';
        return `${execObj.name || 'tool'} · ${execObj.status || 'unknown'}${durPart}`;
      }
      const execList = Array.isArray(payload.executions) ? payload.executions : [];
      return `${payload.action || 'snapshot'} · ${execList.length} execution(s)`;
    }
    if (typeName === 'MEMORY_RETRIEVAL') {
      const scorePct = typeof payload.relevance === 'number' ? ` ${Math.round(payload.relevance * 100)}%` : '';
      const preview = String(payload.content || payload.id || '').replace(/\s+/g, ' ').trim();
      return `${payload.action || 'memory'}${scorePct} · ${preview}`.slice(0, 120);
    }
    if (typeName === 'SESSION_STATS') {
      const tpsVal = Number(payload.tokens_per_sec || 0).toFixed(1);
      const turnsVal = Number(payload.turn_count || 0);
      const ctxPct = Number(payload.context_pct || 0).toFixed(1);
      return `${payload.model || 'model'} · ${tpsVal} tok/s · ctx ${ctxPct}% · turns ${turnsVal}`;
    }
    if (typeName === 'SUBAGENT_STATE') {
      const agentsList = Array.isArray(payload.agents) ? payload.agents : [];
      return `${payload.action || 'update'} · ${agentsList.length} agent(s) · active: ${payload.active_agent || '—'}`;
    }
    if (typeName === 'FILESYSTEM_CHANGE') {
      if (payload.path) return `${payload.action || 'changed'} · ${payload.path}`;
      const filesCount = payload.files ? Object.keys(payload.files).length : 0;
      return `${payload.action || 'snapshot'} · ${filesCount} tracked file(s)`;
    }
    if (typeName === 'MODELS') {
      const modelsCount = Array.isArray(payload.models) ? payload.models.length : 0;
      return `${modelsCount} models · active: ${payload.active_model || '—'}`;
    }
    if (typeName === 'SKILLS') {
      const skillsCount = Array.isArray(payload.skills) ? payload.skills.length : 0;
      return `${skillsCount} skill(s)`;
    }
    return safeJsonStringify(payload, 0).slice(0, 120);
  }

  function formatDebugTimestamp(rawTimestamp) {
    if (!rawTimestamp) return '—';
    const parsedDate = new Date(rawTimestamp);
    if (Number.isNaN(parsedDate.getTime())) return String(rawTimestamp).slice(0, 19);
    const baseTime = parsedDate.toLocaleTimeString([], { hour12: false });
    const millis = String(parsedDate.getMilliseconds()).padStart(3, '0');
    return `${baseTime}.${millis}`;
  }

  function renderDebugLogList() {
    if (!debugLogBodyEl) return;
    const lowerQuery = debugSearchQuery.trim().toLowerCase();
    const filteredEvents = [...debugLogEvents].reverse().filter((eventEntry) => {
      const eventMeta = classifyDebugEvent(eventEntry.type);
      if (debugActiveFilter !== 'all' && eventMeta.filter !== debugActiveFilter) {
        return false;
      }
      if (!lowerQuery) return true;
      const haystack = `${eventEntry.type || ''} ${safeJsonStringify(eventEntry.payload, 0)}`.toLowerCase();
      return haystack.includes(lowerQuery);
    });

    if (debugCountBadgeEl) {
      debugCountBadgeEl.textContent =
        filteredEvents.length === debugLogEvents.length
          ? `${debugLogEvents.length} events`
          : `${filteredEvents.length} / ${debugLogEvents.length}`;
    }

    debugLogBodyEl.innerHTML = '';
    if (filteredEvents.length === 0) {
      debugLogBodyEl.innerHTML = '<div class="empty-state">No matching events.</div>';
      return;
    }

    filteredEvents.forEach((eventEntry) => {
      const eventMeta = classifyDebugEvent(eventEntry.type);
      const rowEl = document.createElement('details');
      rowEl.className = `debug-event-row ${eventMeta.cls}`;

      const summaryEl = document.createElement('summary');
      const caretEl = document.createElement('span');
      caretEl.className = 'debug-event-caret';
      caretEl.textContent = '▸';
      const timeEl = document.createElement('span');
      timeEl.className = 'debug-event-time';
      timeEl.textContent = formatDebugTimestamp(eventEntry.timestamp);
      const typeEl = document.createElement('span');
      typeEl.className = 'debug-type-badge';
      typeEl.textContent = eventEntry.type || 'EVENT';
      const previewEl = document.createElement('span');
      previewEl.className = 'debug-event-preview';
      previewEl.textContent = summarizeDebugEventPayload(eventEntry);

      summaryEl.append(caretEl, timeEl, typeEl, previewEl);

      const bodyEl = document.createElement('div');
      bodyEl.className = 'debug-event-body';
      let isMounted = false;
      const mountTree = () => {
        if (isMounted) return;
        isMounted = true;
        const parsedPayload = tryParseJsonValue(eventEntry.payload);
        if (parsedPayload.ok) {
          bodyEl.appendChild(createJsonTreeView(parsedPayload.value, { defaultOpenDepth: 2 }));
        } else {
          const preEl = document.createElement('pre');
          preEl.className = 'code-block';
          preEl.textContent = safeJsonStringify(eventEntry.payload, 2);
          bodyEl.appendChild(preEl);
        }
      };

      rowEl.addEventListener('toggle', () => {
        if (rowEl.open) mountTree();
      });

      rowEl.append(summaryEl, bodyEl);
      if (debugAllExpanded) {
        rowEl.open = true;
        mountTree();
      }
      debugLogBodyEl.appendChild(rowEl);
    });
  }

  function fetchDebugLog() {
    if (!debugLogBodyEl) return;
    fetch('/api/debug-log?limit=200')
      .then((response) => response.json())
      .then((data) => {
        debugLogEvents = Array.isArray(data.events) ? data.events : [];
        renderDebugLogList();
      })
      .catch((fetchError) => {
        debugLogBodyEl.innerHTML = '';
        const errDiv = document.createElement('div');
        errDiv.className = 'empty-state';
        errDiv.textContent = `Failed to load debug log: ${fetchError.message}`;
        debugLogBodyEl.appendChild(errDiv);
      });
  }

  if (debugTypeFiltersEl) {
    debugTypeFiltersEl.addEventListener('click', (clickEvent) => {
      const pillBtn = clickEvent.target.closest('.filter-pill');
      if (!pillBtn) return;
      debugTypeFiltersEl.querySelectorAll('.filter-pill').forEach((btn) => btn.classList.remove('active'));
      pillBtn.classList.add('active');
      debugActiveFilter = pillBtn.dataset.filter || 'all';
      renderDebugLogList();
    });
  }
  if (debugSearchInputEl) {
    debugSearchInputEl.addEventListener('input', () => {
      debugSearchQuery = debugSearchInputEl.value;
      renderDebugLogList();
    });
  }
  if (debugExpandAllBtnEl) {
    debugExpandAllBtnEl.addEventListener('click', () => {
      debugAllExpanded = !debugAllExpanded;
      debugExpandAllBtnEl.textContent = debugAllExpanded ? 'Collapse All' : 'Expand All';
      renderDebugLogList();
    });
  }

  function openDebugLog() {
    if (!debugModalEl) return;
    closeOtherModals(debugModalEl);
    debugModalEl.classList.remove('hidden');
    fetchDebugLog();
  }

  function exportCurrentSession() {
    fetch('/api/export')
      .then((response) => response.json())
      .then((data) => {
        const blob = new Blob([data.content || ''], { type: 'text/markdown;charset=utf-8' });
        const downloadUrl = URL.createObjectURL(blob);
        const anchorEl = document.createElement('a');
        anchorEl.href = downloadUrl;
        anchorEl.download = data.filename || 'dendrophis-session.md';
        document.body.appendChild(anchorEl);
        anchorEl.click();
        anchorEl.remove();
        URL.revokeObjectURL(downloadUrl);
        appendChatSystemLine('hint', `Exported session to ${anchorEl.download}`);
      })
      .catch((exportError) => {
        appendChatSystemLine('error', `Export failed: ${exportError.message}`);
      });
  }

  if (memoryBtnEl) memoryBtnEl.addEventListener('click', openMemoryViewer);
  if (memoryCloseBtnEl) {
    memoryCloseBtnEl.addEventListener('click', () => {
      clearMemoryDeleteArm();
      memoryViewerEditingId = '';
      if (memoryModalEl) memoryModalEl.classList.add('hidden');
    });
  }
  if (memoryRefreshBtnEl) {
    memoryRefreshBtnEl.addEventListener('click', () => {
      fetchMemories(memorySearchInputEl ? memorySearchInputEl.value : '');
    });
  }
  if (memorySortSelectEl) {
    memorySortSelectEl.addEventListener('change', () => {
      memoryViewerSort = memorySortSelectEl.value || 'newest';
      renderMemoryViewerWorkspace();
    });
  }
  if (memoryLoadMoreBtnEl) {
    memoryLoadMoreBtnEl.addEventListener('click', () => {
      if (memoryViewerLimit < 100) memoryViewerLimit = 100;
      else if (memoryViewerLimit < 200) memoryViewerLimit = 200;
      else memoryViewerLimit = 500;
      fetchMemories(memorySearchInputEl ? memorySearchInputEl.value : '');
    });
  }
  if (memorySearchClearBtnEl && memorySearchInputEl) {
    memorySearchClearBtnEl.addEventListener('click', () => {
      memorySearchInputEl.value = '';
      memorySearchClearBtnEl.classList.add('hidden');
      if (memoryViewerSort === 'relevance') {
        memoryViewerSort = 'newest';
        if (memorySortSelectEl) memorySortSelectEl.value = 'newest';
      }
      memoryViewerLimit = 50;
      fetchMemories('');
      memorySearchInputEl.focus();
    });
  }
  if (memorySearchInputEl) {
    memorySearchInputEl.addEventListener('input', () => {
      const hasQuery = Boolean(memorySearchInputEl.value.trim());
      if (memorySearchClearBtnEl) {
        memorySearchClearBtnEl.classList.toggle('hidden', !memorySearchInputEl.value);
      }
      if (hasQuery && memoryViewerSort !== 'relevance') {
        memoryViewerSort = 'relevance';
        if (memorySortSelectEl) memorySortSelectEl.value = 'relevance';
      } else if (!hasQuery && memoryViewerSort === 'relevance') {
        memoryViewerSort = 'newest';
        if (memorySortSelectEl) memorySortSelectEl.value = 'newest';
      }
      if (memorySearchDebounceId !== null) clearTimeout(memorySearchDebounceId);
      memorySearchDebounceId = setTimeout(() => {
        memorySearchDebounceId = null;
        fetchMemories(memorySearchInputEl.value);
      }, 150);
    });
  }
  document.addEventListener('keydown', (keyEvent) => {
    if (!memoryModalEl || memoryModalEl.classList.contains('hidden')) return;
    if (memoryViewerEditingId) return;
    const activeTag = document.activeElement ? document.activeElement.tagName.toLowerCase() : '';
    if (activeTag === 'textarea' || activeTag === 'select') return;
    if (keyEvent.key !== 'ArrowDown' && keyEvent.key !== 'ArrowUp') return;
    const visibleItems = getFilteredSortedMemories();
    if (!visibleItems.length) return;
    keyEvent.preventDefault();
    const currentIndex = visibleItems.findIndex((entry) => entry.id === memoryViewerSelectedId);
    const stepDelta = keyEvent.key === 'ArrowDown' ? 1 : -1;
    const nextIndex =
      currentIndex === -1
        ? 0
        : Math.max(0, Math.min(visibleItems.length - 1, currentIndex + stepDelta));
    const nextId = visibleItems[nextIndex].id;
    if (nextId !== memoryViewerSelectedId) {
      clearMemoryDeleteArm();
      memoryViewerSelectedId = nextId;
      renderMemoryViewerWorkspace();
      const activeCard = memoryListEl && memoryListEl.querySelector(`.memory-card[data-memory-id="${nextId}"]`);
      if (activeCard && typeof activeCard.scrollIntoView === 'function') {
        activeCard.scrollIntoView({ block: 'nearest' });
      }
    }
  });
  if (primerManageBtnEl) primerManageBtnEl.addEventListener('click', openPrimerManager);
  if (primerCloseBtnEl) primerCloseBtnEl.addEventListener('click', () => primerModalEl && primerModalEl.classList.add('hidden'));
  if (primerAddBtnEl) {
    primerAddBtnEl.addEventListener('click', () => {
      const targetPath = primerAddInputEl ? primerAddInputEl.value.trim() : '';
      if (!targetPath) return;
      fetch('/api/primer/track', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ path: targetPath }),
      })
        .then((response) => response.json())
        .then((updatedData) => {
          if (updatedData.error) {
            if (primerStatusEl) primerStatusEl.textContent = updatedData.error;
            return;
          }
          if (primerAddInputEl) primerAddInputEl.value = '';
          renderPrimerFilesList(updatedData);
        });
    });
  }
  if (themeBtnEl) themeBtnEl.addEventListener('click', openThemePicker);
  if (themeCloseBtnEl) themeCloseBtnEl.addEventListener('click', () => themeModalEl && themeModalEl.classList.add('hidden'));
  if (themeOpenCustomBtnEl) {
    themeOpenCustomBtnEl.addEventListener('click', () => {
      if (themeModalEl) themeModalEl.classList.add('hidden');
      settingsActiveTab = 'tab-ui';
      openSettingsModal();
    });
  }
  if (debugBtnEl) debugBtnEl.addEventListener('click', openDebugLog);
  if (debugRefreshBtnEl) debugRefreshBtnEl.addEventListener('click', fetchDebugLog);
  if (debugCloseBtnEl) debugCloseBtnEl.addEventListener('click', () => debugModalEl && debugModalEl.classList.add('hidden'));
  if (exportBtnEl) exportBtnEl.addEventListener('click', exportCurrentSession);

  try {
    const savedThemeId = localStorage.getItem('dendrophis_web_theme');
    if (savedThemeId) {
      applyCssThemeById(savedThemeId, { persist: false });
    }
  } catch (_storageError) {
    // Ignore storage errors.
  }
  fetchAvailableWebThemes();

  // Keep D3 visualizations fitted when viewport changes.
  let graphResizeTimerId = null;
  window.addEventListener('resize', () => {
    if (graphResizeTimerId !== null) clearTimeout(graphResizeTimerId);
    graphResizeTimerId = setTimeout(() => {
      graphResizeTimerId = null;
      renderD3MemoryNebula();
      if (subagentGraphViewEl && !subagentGraphViewEl.classList.contains('hidden')) {
        renderSubagentGraph();
      }
    }, 120);
  });

  // Floating custom tooltip controller for icon buttons and compact controls.
  const TOOLTIP_SELECTOR =
    '.btn-icon, .chat-send-btn, .chat-interrupt-btn, .model-picker-btn, .sidebar-mini-btn, [data-tooltip]';
  const SHORTCUT_SUFFIX_RE = /^(.+?)\s+\(([^)]+)\)$/;
  const SHORTCUT_KEY_RE = /^(Ctrl|Shift|Alt|Cmd|Meta|Enter|Esc|Escape|Tab|Space)(\+|$)/i;
  const uiTooltipEl = document.getElementById('ui-tooltip');
  let activeTooltipTarget = null;
  let tooltipShowTimerId = null;
  let tooltipLastHiddenAt = 0;

  function setTooltipText(targetEl, tooltipText) {
    if (!targetEl) return;
    targetEl.dataset.tooltip = tooltipText;
    targetEl.setAttribute('aria-label', tooltipText);
    targetEl.removeAttribute('title');
    if (targetEl === activeTooltipTarget && uiTooltipEl && !uiTooltipEl.classList.contains('hidden')) {
      renderTooltipContent(tooltipText);
      positionTooltip(targetEl);
    }
  }

  function readTooltipText(targetEl) {
    if (!targetEl) return '';
    const nativeTitle = targetEl.getAttribute('title');
    if (nativeTitle) {
      targetEl.dataset.tooltip = nativeTitle;
      targetEl.setAttribute('aria-label', nativeTitle);
      targetEl.removeAttribute('title');
    }
    return targetEl.dataset.tooltip || '';
  }

  function renderTooltipContent(rawText) {
    if (!uiTooltipEl) return;
    uiTooltipEl.innerHTML = '';
    const shortcutMatch = String(rawText).match(SHORTCUT_SUFFIX_RE);
    if (shortcutMatch && SHORTCUT_KEY_RE.test(shortcutMatch[2])) {
      const labelSpan = document.createElement('span');
      labelSpan.textContent = shortcutMatch[1];
      const kbdEl = document.createElement('kbd');
      kbdEl.className = 'ui-tooltip-kbd';
      kbdEl.textContent = shortcutMatch[2];
      uiTooltipEl.appendChild(labelSpan);
      uiTooltipEl.appendChild(kbdEl);
      return;
    }
    uiTooltipEl.textContent = rawText;
  }

  function positionTooltip(targetEl) {
    if (!uiTooltipEl || !targetEl || !targetEl.isConnected) {
      hideTooltip();
      return;
    }
    const targetRect = targetEl.getBoundingClientRect();
    uiTooltipEl.style.left = '0px';
    uiTooltipEl.style.top = '0px';
    uiTooltipEl.classList.remove('hidden');
    const tipRect = uiTooltipEl.getBoundingClientRect();
    const edgePadding = 8;
    const gapOffset = 7;

    let topPos = targetRect.bottom + gapOffset;
    if (topPos + tipRect.height > window.innerHeight - edgePadding) {
      topPos = Math.max(edgePadding, targetRect.top - tipRect.height - gapOffset);
    }
    let leftPos = targetRect.left + targetRect.width / 2 - tipRect.width / 2;
    leftPos = Math.max(edgePadding, Math.min(window.innerWidth - tipRect.width - edgePadding, leftPos));

    uiTooltipEl.style.left = `${Math.round(leftPos)}px`;
    uiTooltipEl.style.top = `${Math.round(topPos)}px`;
    uiTooltipEl.classList.add('visible');
  }

  function showTooltip(targetEl, delayMs) {
    if (!uiTooltipEl || !targetEl) return;
    const tooltipText = readTooltipText(targetEl);
    if (!tooltipText) {
      hideTooltip();
      return;
    }
    if (tooltipShowTimerId !== null) {
      clearTimeout(tooltipShowTimerId);
      tooltipShowTimerId = null;
    }
    activeTooltipTarget = targetEl;
    const effectiveDelay = Date.now() - tooltipLastHiddenAt < 200 ? 0 : delayMs;
    const revealAction = () => {
      tooltipShowTimerId = null;
      if (activeTooltipTarget !== targetEl || !targetEl.isConnected) {
        hideTooltip();
        return;
      }
      renderTooltipContent(readTooltipText(targetEl));
      positionTooltip(targetEl);
    };
    if (effectiveDelay <= 0) {
      revealAction();
    } else {
      tooltipShowTimerId = setTimeout(revealAction, effectiveDelay);
    }
  }

  function hideTooltip() {
    if (tooltipShowTimerId !== null) {
      clearTimeout(tooltipShowTimerId);
      tooltipShowTimerId = null;
    }
    if (uiTooltipEl && !uiTooltipEl.classList.contains('hidden')) {
      tooltipLastHiddenAt = Date.now();
      uiTooltipEl.classList.remove('visible');
      uiTooltipEl.classList.add('hidden');
    }
    activeTooltipTarget = null;
  }

  function initTooltipController() {
    if (!uiTooltipEl) return;
    document.addEventListener('pointerover', (pointerEvent) => {
      const targetEl = pointerEvent.target.closest(TOOLTIP_SELECTOR);
      if (!targetEl) return;
      if (targetEl === activeTooltipTarget) return;
      showTooltip(targetEl, 90);
    });
    document.addEventListener('pointerout', (pointerEvent) => {
      if (!activeTooltipTarget) return;
      const relatedEl = pointerEvent.relatedTarget;
      if (relatedEl && activeTooltipTarget.contains(relatedEl)) return;
      if (pointerEvent.target === activeTooltipTarget || activeTooltipTarget.contains(pointerEvent.target)) {
        hideTooltip();
      }
    });
    document.addEventListener('focusin', (focusEvent) => {
      const targetEl = focusEvent.target.closest(TOOLTIP_SELECTOR);
      if (!targetEl || !targetEl.matches(':focus-visible')) return;
      showTooltip(targetEl, 0);
    });
    document.addEventListener('focusout', () => hideTooltip());
    document.addEventListener('pointerdown', () => hideTooltip());
    document.addEventListener('keydown', () => hideTooltip());
    document.addEventListener('scroll', () => hideTooltip(), true);
    window.addEventListener('blur', () => hideTooltip());
  }

  // Collapsible right sidebar toggle (persisted in localStorage)
  const SIDEBAR_COLLAPSED_KEY = 'dendrophis.sidebarCollapsed.v1';
  let sidebarCollapsed = false;

  function applySidebarCollapsed() {
    if (dashboardGridEl) {
      dashboardGridEl.classList.toggle('sidebar-collapsed', sidebarCollapsed);
    }
    if (sidebarToggleBtn) {
      sidebarToggleBtn.classList.toggle('active', sidebarCollapsed);
      sidebarToggleBtn.setAttribute('aria-pressed', sidebarCollapsed ? 'true' : 'false');
      setTooltipText(sidebarToggleBtn, sidebarCollapsed ? 'Show sidebar' : 'Hide sidebar');
    }
    requestAnimationFrame(() => {
      renderD3MemoryNebula();
      if (subagentGraphViewEl && !subagentGraphViewEl.classList.contains('hidden')) {
        renderSubagentGraph();
      }
    });
  }

  function initSidebarToggle() {
    try {
      sidebarCollapsed = window.localStorage.getItem(SIDEBAR_COLLAPSED_KEY) === '1';
    } catch (_storageError) {
      sidebarCollapsed = false;
    }
    applySidebarCollapsed();
    if (sidebarToggleBtn) {
      sidebarToggleBtn.addEventListener('click', () => {
        sidebarCollapsed = !sidebarCollapsed;
        try {
          window.localStorage.setItem(SIDEBAR_COLLAPSED_KEY, sidebarCollapsed ? '1' : '0');
        } catch (_storageError) {
          // Ignore storage failures.
        }
        applySidebarCollapsed();
      });
    }
  }

  // Start WebSocket on Load
  window.addEventListener('DOMContentLoaded', () => {
    renderMemoryInsights();
    renderD3MemoryNebula();
    renderSubagentGraphEmptyState();
    renderSpeedSparkline(navbarSpeedSparklineEl, [], 18);
    renderSpeedSparkline(sidebarSpeedSparklineEl, [], MAX_TPS_SAMPLES);
    renderSpeedSparkline(sidebarCpuSparklineEl, [], MAX_SYSINFO_SAMPLES);
    renderSpeedSparkline(sidebarMemSparklineEl, [], MAX_SYSINFO_SAMPLES);
    connectWebSocket();
    autoResizeChatInput();
    initPanelLayoutController();
    initSidebarToggle();
    initTooltipController();
    pollSysInfo();
    sysinfoPollTimerId = setInterval(pollSysInfo, 5000);
    document.addEventListener('visibilitychange', () => {
      if (document.visibilityState === 'visible' && sysinfoEndpointSupported) {
        pollSysInfo();
      }
    });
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
