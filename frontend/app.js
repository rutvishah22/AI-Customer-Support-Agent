/* =========================================================
   NovaTech AI Voice Agent — Frontend Controller
   =========================================================
   Handles: Browser Speech Recognition (STT),
            WebSocket communication,
            UI updates (transcripts, citations, latency),
            Browser Speech Synthesis (TTS).
   ========================================================= */

(() => {
  "use strict";

  // ── DOM references ──────────────────────────────────────────────────
  const $ = (id) => document.getElementById(id);
  const transcriptArea  = $("transcriptArea");
  const emptyState      = $("emptyState");
  const interimBar      = $("interimBar");
  const interimText     = $("interimText");
  const btnStart        = $("btnStart");
  const btnEnd          = $("btnEnd");
  const statusDot       = $("statusDot");
  const statusLabel     = $("statusLabel");
  const intentValue     = $("intentValue");
  const confidenceBar   = $("confidenceBar");
  const confidenceValue = $("confidenceValue");
  const citationList    = $("citationList");
  const latencyGrid     = $("latencyGrid");
  const toolCard        = $("toolCard");
  const toolResult      = $("toolResult");
  const escalationBanner= $("escalationBanner");

  // ── State ───────────────────────────────────────────────────────────
  let ws           = null;   // WebSocket instance
  let recognition  = null;   // SpeechRecognition instance
  let isListening  = false;
  let currentAIBubble = null;  // reference to the streaming AI bubble
  let sttStartTime = 0;       // for STT latency measurement

  // ── Helpers ─────────────────────────────────────────────────────────
  function setStatus(state, label) {
    statusDot.className = `status-dot status-dot--${state}`;
    statusLabel.textContent = label;
  }

  function addBubble(type, text) {
    if (emptyState) emptyState.remove();
    const div = document.createElement("div");
    div.className = `bubble bubble--${type}`;
    div.textContent = text;
    transcriptArea.appendChild(div);
    transcriptArea.scrollTop = transcriptArea.scrollHeight;
    return div;
  }

  function resetSystemPanel() {
    intentValue.textContent = "—";
    confidenceBar.style.width = "0%";
    confidenceValue.textContent = "0.00";
    citationList.innerHTML = '<li class="citation-empty">No documents retrieved yet.</li>';
    latencyGrid.innerHTML = '<span class="latency-label">Waiting…</span>';
    toolCard.classList.add("hidden");
    escalationBanner.classList.add("hidden");
  }

  // ── WebSocket ───────────────────────────────────────────────────────
  function connectWS() {
    const proto = location.protocol === "https:" ? "wss" : "ws";
    ws = new WebSocket(`${proto}://${location.host}/ws`);

    ws.onopen = () => {
      console.log("[WS] Connected");
      setStatus("listening", "Listening");
      startRecognition();
    };

    ws.onmessage = (event) => {
      const msg = JSON.parse(event.data);
      handleServerMessage(msg);
    };

    ws.onerror = (err) => {
      console.error("[WS] Error", err);
      addBubble("system", "Connection error. Please try again.");
    };

    ws.onclose = () => {
      console.log("[WS] Disconnected");
      if (isListening) endCall();
    };
  }

  function sendMessage(text) {
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify({ type: "user_message", text }));
    }
  }

  // ── Server message router ──────────────────────────────────────────
  function handleServerMessage(msg) {
    switch (msg.type) {
      case "intent":
        intentValue.textContent = msg.intent.replace(/_/g, " ");
        break;

      case "retrieval":
        // Confidence
        const conf = msg.confidence || 0;
        confidenceBar.style.width = `${Math.round(conf * 100)}%`;
        confidenceValue.textContent = conf.toFixed(2);

        // Citations
        if (msg.documents && msg.documents.length > 0) {
          citationList.innerHTML = "";
          msg.documents.forEach((doc) => {
            const li = document.createElement("li");
            li.className = "citation-item";
            const truncated = doc.content.length > 150
              ? doc.content.slice(0, 150) + "…"
              : doc.content;
            li.innerHTML = `<span class="citation-source">${doc.source}</span><br/>${truncated}`;
            citationList.appendChild(li);
          });
        }
        break;

      case "response_chunk":
        setStatus("speaking", "AI Speaking");
        if (!currentAIBubble) {
          currentAIBubble = addBubble("ai", "");
        }
        currentAIBubble.textContent += msg.text;
        transcriptArea.scrollTop = transcriptArea.scrollHeight;
        break;

      case "response_end":
        // Build latency grid
        if (msg.latency) {
          renderLatency(msg.latency);
        }
        // Speak the full response
        if (msg.text) {
          speak(msg.text);
        }
        // If no chunks were streamed (e.g. escalation/blocked), show the full text
        if (!currentAIBubble && msg.text) {
          addBubble("ai", msg.text);
        }
        currentAIBubble = null;
        break;

      case "tool_result":
        toolCard.classList.remove("hidden");
        toolResult.textContent = JSON.stringify(msg.data, null, 2);
        break;

      case "escalation":
        escalationBanner.classList.remove("hidden");
        escalationBanner.textContent = `⚠️ ${msg.message}`;
        break;

      default:
        console.log("[WS] Unknown message type:", msg);
    }
  }

  // ── Latency rendering ──────────────────────────────────────────────
  function renderLatency(lat) {
    const labelMap = {
      stt:              "Speech → Text",
      guardrails:       "Guardrails",
      intent_detection: "Intent Detection",
      vector_retrieval: "Vector Retrieval",
      tool_call:        "Tool Call",
      llm_response:     "LLM Response",
    };
    latencyGrid.innerHTML = "";
    let total = 0;
    for (const [key, val] of Object.entries(lat)) {
      total += val;
      const row = document.createElement("div");
      row.className = "latency-row";
      row.innerHTML = `<span class="latency-label">${labelMap[key] || key}</span>
                        <span class="latency-value">${val.toFixed(3)}s</span>`;
      latencyGrid.appendChild(row);
    }

    // Add STT latency (measured client-side)
    if (sttStartTime > 0) {
      // STT time was already added by the caller; skip here if already in lat
    }

    // Total row
    const totalRow = document.createElement("div");
    totalRow.className = "latency-row";
    totalRow.innerHTML = `<span class="latency-label">Total</span>
                          <span class="latency-value">${total.toFixed(3)}s</span>`;
    latencyGrid.appendChild(totalRow);
  }

  // ── Speech Recognition (STT) ──────────────────────────────────────
  function startRecognition() {
    const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!SR) {
      addBubble("system", "Speech recognition is not supported in this browser. Please use Chrome or Edge.");
      return;
    }

    recognition = new SR();
    recognition.continuous  = true;
    recognition.interimResults = true;
    recognition.lang = "en-US";

    recognition.onstart = () => {
      isListening = true;
      interimBar.classList.add("active");
      setStatus("listening", "Listening");
    };

    recognition.onresult = (event) => {
      let interim = "";
      let finalTranscript = "";

      for (let i = event.resultIndex; i < event.results.length; i++) {
        const transcript = event.results[i][0].transcript;
        if (event.results[i].isFinal) {
          finalTranscript += transcript;
        } else {
          interim += transcript;
        }
      }

      // Show interim text
      if (interim) {
        interimText.textContent = interim;
      }

      // When we have a final result, send it
      if (finalTranscript.trim()) {
        interimText.textContent = "Processing…";
        setStatus("processing", "Processing");
        interimBar.classList.remove("active");

        // Show user bubble
        addBubble("user", finalTranscript.trim());
        resetSystemPanel();

        // Send to backend
        sendMessage(finalTranscript.trim());
      }
    };

    recognition.onerror = (event) => {
      console.warn("[STT] Error:", event.error);
      if (event.error === "not-allowed") {
        addBubble("system", "Microphone access denied. Please allow microphone permissions.");
        endCall();
      }
      // "no-speech" errors are normal — just restart
    };

    recognition.onend = () => {
      // Auto-restart if still in a call
      if (isListening) {
        try { recognition.start(); } catch (_) {}
      }
    };

    recognition.start();
  }

  function stopRecognition() {
    if (recognition) {
      isListening = false;
      try { recognition.stop(); } catch (_) {}
      recognition = null;
    }
  }

  // ── Speech Synthesis (TTS) ────────────────────────────────────────
  function speak(text) {
    if (!window.speechSynthesis) return;

    // Cancel any ongoing speech
    window.speechSynthesis.cancel();

    const utterance = new SpeechSynthesisUtterance(text);
    utterance.rate  = 1.05;
    utterance.pitch = 1;

    // Try to pick a nice voice
    const voices = window.speechSynthesis.getVoices();
    const preferred = voices.find(
      (v) => v.name.includes("Google") && v.lang.startsWith("en")
    ) || voices.find(
      (v) => v.lang.startsWith("en")
    );
    if (preferred) utterance.voice = preferred;

    utterance.onstart = () => setStatus("speaking", "AI Speaking");
    utterance.onend   = () => {
      if (isListening) {
        setStatus("listening", "Listening");
        interimBar.classList.add("active");
        interimText.textContent = "Listening…";
      }
    };

    window.speechSynthesis.speak(utterance);
  }

  // Preload voices (some browsers load async)
  if (window.speechSynthesis) {
    window.speechSynthesis.onvoiceschanged = () => window.speechSynthesis.getVoices();
  }

  // ── Call lifecycle ────────────────────────────────────────────────
  function startCall() {
    btnStart.classList.add("hidden");
    btnEnd.classList.remove("hidden");
    resetSystemPanel();
    setStatus("processing", "Connecting…");
    connectWS();
  }

  function endCall() {
    stopRecognition();
    if (ws) { ws.close(); ws = null; }
    window.speechSynthesis?.cancel();

    isListening = false;
    interimBar.classList.remove("active");
    btnEnd.classList.add("hidden");
    btnStart.classList.remove("hidden");
    currentAIBubble = null;
    setStatus("idle", "Idle");
    addBubble("system", "Call ended.");
  }

  // ── Event listeners ───────────────────────────────────────────────
  btnStart.addEventListener("click", startCall);
  btnEnd.addEventListener("click", endCall);
})();
