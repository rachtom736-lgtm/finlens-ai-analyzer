// FinLens - Financial Report Analyzer
// Vanilla TypeScript App

// Declare external PDF.js global
declare const pdfjsLib: any;

// Global Application State
interface ChatMessage {
  role: "user" | "assistant";
  text: string;
  sources?: { text: string; index: number; score: number }[];
}

const state = {
  activeProvider: "built-in-gemini" as "built-in-gemini" | "custom-anthropic" | "custom-gemini",
  apiKey: "",
  documentText: "",
  documentName: "",
  documentSize: "",
  pageCount: 0,
  chunks: [] as string[],
  activeMode: "chat" as "chat" | "extract",
  chatHistory: [] as ChatMessage[],
  isAnalyzing: false,
};

// Common stopwords to filter out for TF-IDF keyword indexing
const stopwords = new Set([
  "the", "a", "an", "and", "or", "but", "is", "are", "was", "were", "be", "been", "being",
  "in", "on", "at", "to", "for", "of", "with", "by", "about", "against", "between", "into",
  "through", "during", "before", "after", "above", "below", "to", "from", "up", "down",
  "in", "out", "on", "off", "over", "under", "again", "further", "then", "once", "here",
  "there", "when", "where", "why", "how", "all", "any", "both", "each", "few", "more",
  "most", "other", "some", "such", "no", "nor", "not", "only", "own", "same", "so", "than",
  "too", "very", "s", "t", "can", "will", "just", "don", "should", "now", "i", "you", "he",
  "she", "it", "we", "they", "them", "their", "his", "her", "us"
]);

// Tokenizer helper
function tokenize(text: string): string[] {
  return text
    .toLowerCase()
    .replace(/[^\w\s]/g, "")
    .split(/\s+/)
    .filter(word => word.length > 1 && !stopwords.has(word));
}

// Simulated Semantic Search using TF-IDF and Cosine-like scoring
function searchChunks(query: string, chunks: string[], topK = 4): { text: string; index: number; score: number }[] {
  const totalDocs = chunks.length;
  if (totalDocs === 0) return [];

  const tokenizedChunks = chunks.map(chunk => tokenize(chunk));
  const queryTokens = tokenize(query);

  // Fallback: If no query terms remain after stopword removal, do a simple search
  if (queryTokens.length === 0) {
    const lowerQuery = query.toLowerCase();
    return chunks
      .map((text, idx) => {
        const score = text.toLowerCase().includes(lowerQuery) ? 1.0 : 0.0;
        return { text, index: idx + 1, score };
      })
      .filter(item => item.score > 0)
      .slice(0, topK);
  }

  // Document Frequency map
  const dfMap: Record<string, number> = {};
  tokenizedChunks.forEach(tokens => {
    const uniqueTokens = new Set(tokens);
    uniqueTokens.forEach(token => {
      dfMap[token] = (dfMap[token] || 0) + 1;
    });
  });

  // Query IDF map
  const idfMap: Record<string, number> = {};
  queryTokens.forEach(token => {
    const df = dfMap[token] || 0;
    idfMap[token] = Math.log(1 + (totalDocs / (1 + df)));
  });

  // Score each chunk
  const scored = chunks.map((text, idx) => {
    const tokens = tokenizedChunks[idx];
    const tfMap: Record<string, number> = {};
    tokens.forEach(token => {
      tfMap[token] = (tfMap[token] || 0) + 1;
    });

    let score = 0;
    queryTokens.forEach(token => {
      const tf = tfMap[token] || 0;
      const idf = idfMap[token] || 0;
      score += tf * idf;
    });

    // Normalize by length to prevent favoring overly wordy chunks
    if (tokens.length > 0) {
      score = score / Math.sqrt(tokens.length);
    }

    return { text, index: idx + 1, score };
  });

  // Sort and filter non-zero scores
  const results = scored
    .filter(item => item.score > 0)
    .sort((a, b) => b.score - a.score);

  // Fallback if no matching keywords found: return top sequential/overlap chunks or first few chunks with tiny scores
  if (results.length === 0) {
    return chunks.slice(0, topK).map((text, idx) => ({ text, index: idx + 1, score: 0.05 }));
  }

  return results.slice(0, topK);
}

// Text overlapping chunker
function chunkText(text: string, size = 600, overlap = 100): string[] {
  const result: string[] = [];
  let index = 0;
  
  if (text.length <= size) {
    return [text];
  }

  while (index < text.length) {
    // Avoid starting chunk in the middle of a word if possible, but keep simple slicing as the core
    const chunk = text.slice(index, index + size);
    result.push(chunk.trim());
    index += (size - overlap);
  }
  return result.filter(c => c.length > 10);
}

// PDF Extraction
async function extractPDFText(arrayBuffer: ArrayBuffer): Promise<{ text: string; pageCount: number }> {
  // Set up the worker
  pdfjsLib.GlobalWorkerOptions.workerSrc = "https://cdnjs.cloudflare.com/ajax/libs/pdf.js/3.4.120/pdf.worker.min.js";
  
  const loadingTask = pdfjsLib.getDocument({ data: arrayBuffer });
  const pdf = await loadingTask.promise;
  let fullText = "";

  for (let i = 1; i <= pdf.numPages; i++) {
    const page = await pdf.getPage(i);
    const textContent = await page.getTextContent();
    const pageText = textContent.items.map((item: any) => item.str).join(" ");
    fullText += pageText + "\n";
  }

  return { text: fullText, pageCount: pdf.numPages };
}

// Helper to format file sizes
function formatBytes(bytes: number): string {
  if (bytes === 0) return "0 Bytes";
  const k = 1024;
  const sizes = ["Bytes", "KB", "MB", "GB"];
  const i = Math.floor(Math.log(bytes) / Math.log(k));
  return parseFloat((bytes / Math.pow(k, i)).toFixed(2)) + " " + sizes[i];
}

// Initialize UI Elements & Listeners
window.addEventListener("DOMContentLoaded", () => {
  const dropZone = document.getElementById("drop-zone")!;
  const fileInput = document.getElementById("file-input") as HTMLInputElement;
  const docDetails = document.getElementById("doc-details")!;
  const docNameEl = document.getElementById("doc-name")!;
  const docMetaEl = document.getElementById("doc-meta")!;
  const clearDocBtn = document.getElementById("clear-doc-btn")!;
  const excerptsList = document.getElementById("excerpts-list")!;
  const excerptCountEl = document.getElementById("excerpt-count")!;
  
  const settingsBtn = document.getElementById("settings-btn")!;
  const settingsModal = document.getElementById("settings-modal")!;
  const closeSettingsBtn = document.getElementById("close-settings")!;
  const saveSettingsBtn = document.getElementById("save-settings")!;
  const providerSelect = document.getElementById("provider-select") as HTMLSelectElement;
  const keyInputContainer = document.getElementById("key-input-container")!;
  const keyInput = document.getElementById("api-key-input") as HTMLInputElement;
  const warningText = document.getElementById("warning-text")!;
  const activeBadge = document.getElementById("active-badge")!;

  const chatTab = document.getElementById("tab-chat")!;
  const extractTab = document.getElementById("tab-extract")!;
  const chatView = document.getElementById("chat-view")!;
  const extractView = document.getElementById("extract-view")!;
  
  const chatContainer = document.getElementById("chat-container")!;
  const chatInput = document.getElementById("chat-input") as HTMLTextAreaElement;
  const sendBtn = document.getElementById("send-btn") as HTMLButtonElement;
  
  const extractBtn = document.getElementById("extract-btn")!;
  const extractResults = document.getElementById("extract-results")!;
  const extractCommentary = document.getElementById("extract-commentary")!;
  const extractLoading = document.getElementById("extract-loading")!;

  const helpHint = document.getElementById("help-hint")!;

  // Load Settings from State on Modal Open
  function openSettings() {
    providerSelect.value = state.activeProvider;
    keyInput.value = state.apiKey;
    toggleKeyInputVisibility();
    settingsModal.classList.remove("hidden");
    settingsModal.classList.add("flex");
  }

  function closeSettings() {
    settingsModal.classList.remove("flex");
    settingsModal.classList.add("hidden");
  }

  function toggleKeyInputVisibility() {
    const val = providerSelect.value;
    if (val === "built-in-gemini") {
      keyInputContainer.classList.add("hidden");
      warningText.classList.add("hidden");
    } else {
      keyInputContainer.classList.remove("hidden");
      warningText.classList.remove("hidden");
      if (val === "custom-anthropic") {
        warningText.textContent = "Anthropic key is stored in memory only and cleared on refresh.";
        keyInput.placeholder = "sk-ant-api03-...";
      } else {
        warningText.textContent = "Gemini key is stored in memory only and cleared on refresh.";
        keyInput.placeholder = "AIzaSy...";
      }
    }
  }

  providerSelect.addEventListener("change", toggleKeyInputVisibility);
  settingsBtn.addEventListener("click", openSettings);
  closeSettingsBtn.addEventListener("click", closeSettings);
  
  saveSettingsBtn.addEventListener("click", () => {
    state.activeProvider = providerSelect.value as any;
    state.apiKey = keyInput.value.trim();
    
    // Update active provider badge
    if (state.activeProvider === "built-in-gemini") {
      activeBadge.textContent = "Built-in Gemini Active";
      activeBadge.className = "text-xs font-medium px-2.5 py-1 rounded-full bg-blue-50 text-blue-700 border border-blue-100";
    } else if (state.activeProvider === "custom-anthropic") {
      activeBadge.textContent = "Claude Sonnet Active";
      activeBadge.className = "text-xs font-medium px-2.5 py-1 rounded-full bg-amber-50 text-amber-700 border border-amber-100";
    } else {
      activeBadge.textContent = "Custom Gemini Active";
      activeBadge.className = "text-xs font-medium px-2.5 py-1 rounded-full bg-emerald-50 text-emerald-700 border border-emerald-100";
    }
    
    closeSettings();
  });

  // Drag and Drop PDF uploads
  dropZone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropZone.classList.add("border-blue-500", "bg-blue-50/20");
  });

  dropZone.addEventListener("dragleave", () => {
    dropZone.classList.remove("border-blue-500", "bg-blue-50/20");
  });

  dropZone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropZone.classList.remove("border-blue-500", "bg-blue-50/20");
    const files = e.dataTransfer?.files;
    if (files && files.length > 0) {
      handleUploadedFile(files[0]);
    }
  });

  dropZone.addEventListener("click", () => {
    fileInput.click();
  });

  fileInput.addEventListener("change", () => {
    if (fileInput.files && fileInput.files.length > 0) {
      handleUploadedFile(fileInput.files[0]);
    }
  });

  // Handle uploaded PDF
  async function handleUploadedFile(file: File) {
    if (file.type !== "application/pdf" && !file.name.endsWith(".pdf")) {
      alert("Invalid file format. Please upload a PDF financial report.");
      return;
    }

    try {
      // Show loading state
      dropZone.innerHTML = `
        <div class="flex flex-col items-center justify-center space-y-3 py-6">
          <svg class="animate-spin h-8 w-8 text-blue-600" fill="none" viewBox="0 0 24 24">
            <circle class="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" stroke-width="4"></circle>
            <path class="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4zm2 5.291A7.962 7.962 0 014 12H0c0 3.042 1.135 5.824 3 7.938l3-2.647z"></path>
          </svg>
          <p class="text-sm font-medium text-gray-700">Extracting document text...</p>
          <p class="text-xs text-gray-400">PDF.js client-side text processing active</p>
        </div>
      `;

      state.documentName = file.name;
      state.documentSize = formatBytes(file.size);

      const arrayBuffer = await file.arrayBuffer();
      const extracted = await extractPDFText(arrayBuffer);
      
      state.documentText = extracted.text;
      state.pageCount = extracted.pageCount;
      
      // Perform text chunking
      state.chunks = chunkText(extracted.text);

      // Render Excerpts List
      renderExcerptsList();

      // Show Doc Details and hide Upload Dropzone
      dropZone.classList.add("hidden");
      docDetails.classList.remove("hidden");
      docNameEl.textContent = state.documentName;
      docMetaEl.textContent = `${state.pageCount} pages • ${state.documentSize} • ${state.chunks.length} segments`;

      // Reset chat and UI state
      state.chatHistory = [
        {
          role: "assistant",
          text: `Document **${state.documentName}** uploaded successfully! I have parsed the report and indexed it into **${state.chunks.length} overlapping text excerpts** for semantic keyword similarity queries. Ask me any question about the financial figures, or switch to **Auto-Extract** mode for high-level KPIs.`,
        },
      ];
      renderChat();
      helpHint.classList.add("hidden");

    } catch (err: any) {
      console.error(err);
      alert("Error parsing PDF: " + err.message);
      resetDocumentState();
    }
  }

  function renderExcerptsList() {
    excerptsList.innerHTML = "";
    excerptCountEl.textContent = `${state.chunks.length} total`;

    state.chunks.forEach((chunk, i) => {
      const card = document.createElement("div");
      card.className = "p-3 bg-white border border-gray-100 rounded-lg text-xs space-y-2 hover:border-blue-200 transition-all cursor-pointer custom-shadow";
      
      // Setup HTML content with safety
      const title = document.createElement("div");
      title.className = "flex justify-between items-center text-[10px] font-mono text-gray-400";
      title.innerHTML = `<span>Segment ${i + 1}</span><span>${chunk.length} chars</span>`;
      
      const snippet = document.createElement("div");
      snippet.className = "text-gray-600 leading-relaxed font-sans line-clamp-3";
      snippet.textContent = chunk;

      card.appendChild(title);
      card.appendChild(snippet);

      // Expand Segment modal or full text inline on click
      card.addEventListener("click", () => {
        showSegmentDetailModal(i + 1, chunk);
      });

      excerptsList.appendChild(card);
    });
  }

  function showSegmentDetailModal(index: number, text: string) {
    const modal = document.createElement("div");
    modal.className = "fixed inset-0 z-50 flex items-center justify-center p-4 bg-gray-900/40 backdrop-blur-xs animate-fade-in";
    modal.innerHTML = `
      <div class="bg-white rounded-xl shadow-xl border border-gray-100 max-w-2xl w-full p-6 space-y-4 max-h-[85vh] flex flex-col">
        <div class="flex justify-between items-center border-b border-gray-100 pb-3">
          <h4 class="text-sm font-semibold text-gray-900 font-mono">Document Segment ${index}</h4>
          <button class="text-gray-400 hover:text-gray-600 text-lg cursor-pointer" id="close-segment-modal">&times;</button>
        </div>
        <div class="overflow-y-auto text-sm leading-relaxed text-gray-700 font-sans whitespace-pre-line flex-1 pr-2">
          ${escapeHtml(text)}
        </div>
        <div class="pt-3 border-t border-gray-100 flex justify-end">
          <button class="px-4 py-2 bg-gray-100 hover:bg-gray-200 text-gray-700 rounded-lg text-xs font-medium cursor-pointer" id="close-segment-modal-btn">Close Segment</button>
        </div>
      </div>
    `;

    document.body.appendChild(modal);

    const close = () => {
      modal.remove();
    };

    modal.querySelector("#close-segment-modal")!.addEventListener("click", close);
    modal.querySelector("#close-segment-modal-btn")!.addEventListener("click", close);
  }

  function escapeHtml(unsafe: string) {
    return unsafe
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#039;");
  }

  function resetDocumentState() {
    state.documentText = "";
    state.documentName = "";
    state.documentSize = "";
    state.pageCount = 0;
    state.chunks = [];
    
    docDetails.classList.add("hidden");
    dropZone.classList.remove("hidden");
    dropZone.innerHTML = `
      <div class="flex flex-col items-center justify-center space-y-3 py-10">
        <div class="p-3 bg-blue-50 text-blue-600 rounded-full">
          <svg class="h-6 w-6" fill="none" stroke="currentColor" stroke-width="2" viewBox="0 0 24 24">
            <path stroke-linecap="round" stroke-linejoin="round" d="M12 16.5V9.75m0 0l3 3m-3-3l-3 3M6.75 19.5h10.5a2.25 2.25 0 002.25-2.25V6.75A2.25 2.25 0 0016.5 4.5H6.75A2.25 2.25 0 004.5 6.75v10.5a2.25 2.25 0 002.25 2.25z" />
          </svg>
        </div>
        <div class="text-center">
          <p class="text-sm font-semibold text-gray-700">Drag & drop report or click to upload</p>
          <p class="text-xs text-gray-400 mt-1">Accepts financial releases, 10-K, or earnings PDFs</p>
        </div>
      </div>
    `;
    
    excerptsList.innerHTML = `
      <div class="text-center py-10 text-gray-400 text-xs">
        Upload a document to view segmented chunks.
      </div>
    `;
    excerptCountEl.textContent = "0 total";
    
    state.chatHistory = [];
    chatContainer.innerHTML = `
      <div class="text-center py-20 text-gray-400 text-sm" id="help-hint">
        Please upload a financial document on the left panel to begin analysis.
      </div>
    `;
    helpHint.classList.remove("hidden");
  }

  clearDocBtn.addEventListener("click", resetDocumentState);

  // Tab Navigation between Q&A and Auto-Extract
  chatTab.addEventListener("click", () => {
    state.activeMode = "chat";
    chatTab.className = "px-5 py-1.5 text-xs font-semibold rounded-md bg-white text-gray-800 shadow-xs cursor-pointer transition-all";
    extractTab.className = "px-5 py-1.5 text-xs font-medium rounded-md text-gray-500 hover:text-gray-700 cursor-pointer transition-all";
    chatView.classList.remove("hidden");
    extractView.classList.add("hidden");
  });

  extractTab.addEventListener("click", () => {
    state.activeMode = "extract";
    extractTab.className = "px-5 py-1.5 text-xs font-semibold rounded-md bg-white text-gray-800 shadow-xs cursor-pointer transition-all";
    chatTab.className = "px-5 py-1.5 text-xs font-medium rounded-md text-gray-500 hover:text-gray-700 cursor-pointer transition-all";
    extractView.classList.remove("hidden");
    chatView.classList.add("hidden");
  });

  // Render Chat
  function renderChat() {
    chatContainer.innerHTML = "";
    if (state.chatHistory.length === 0) {
      chatContainer.innerHTML = `
        <div class="text-center py-20 text-gray-400 text-sm" id="help-hint">
          Please upload a financial document on the left panel to begin analysis.
        </div>
      `;
      return;
    }

    state.chatHistory.forEach((msg, msgIdx) => {
      const isUser = msg.role === "user";
      const messageDiv = document.createElement("div");
      messageDiv.className = `flex ${isUser ? "justify-end" : "justify-start"} mb-4 max-w-3xl ${isUser ? "ml-auto" : "mr-auto"}`;

      const bubble = document.createElement("div");
      bubble.className = `text-xs md:text-sm leading-relaxed shadow-xs ${
        isUser
          ? "bg-blue-600 text-white p-4 rounded-2xl rounded-tr-none"
          : "bg-gray-50 border border-gray-100 text-gray-800 p-5 rounded-2xl rounded-tl-none"
      }`;
      
      // Simple custom renderer for bold strings in text (handles **bold**)
      const textSpan = document.createElement("span");
      textSpan.className = "whitespace-pre-wrap font-sans";
      
      // Support basic markdown **bold** and formatting
      let formattedText = escapeHtml(msg.text);
      formattedText = formattedText.replace(/\*\*(.*?)\*\*/g, "<strong>$1</strong>");
      formattedText = formattedText.replace(/`([^`]+)`/g, "<code class='bg-gray-100 text-red-500 px-1 py-0.5 rounded text-[11px] font-mono'>$1</code>");
      
      textSpan.innerHTML = formattedText;
      bubble.appendChild(textSpan);

      // Add Sources section if available on assistant message
      if (!isUser && msg.sources && msg.sources.length > 0) {
        const sourcesId = `sources-${msgIdx}`;
        const container = document.createElement("div");
        container.className = "mt-3 pt-2.5 border-t border-gray-100/70";
        
        const toggleBtn = document.createElement("button");
        toggleBtn.className = "flex items-center text-[10px] font-mono text-gray-400 hover:text-blue-500 transition-colors cursor-pointer focus:outline-hidden";
        toggleBtn.innerHTML = `
          <svg class="h-3 w-3 mr-1 transition-transform transform duration-150" id="icon-${sourcesId}" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="2">
            <path stroke-linecap="round" stroke-linejoin="round" d="M19.5 8.25l-7.5 7.5-7.5-7.5" />
          </svg>
          Show Sources (${msg.sources.length} Excerpts)
        `;

        const detailsDiv = document.createElement("div");
        detailsDiv.id = sourcesId;
        detailsDiv.className = "hidden mt-2 space-y-2 max-h-48 overflow-y-auto pr-1";

        msg.sources.forEach(src => {
          const srcCard = document.createElement("div");
          srcCard.className = "p-2 bg-white border border-gray-100 rounded-md text-[10px] text-gray-500 leading-normal";
          srcCard.innerHTML = `
            <div class="flex justify-between items-center text-[9px] font-mono text-gray-400 mb-1">
              <span>Segment ${src.index} (Match Score: ${src.score.toFixed(2)})</span>
            </div>
            <div class="font-sans italic text-gray-600 line-clamp-3">${escapeHtml(src.text)}</div>
          `;
          detailsDiv.appendChild(srcCard);
        });

        toggleBtn.addEventListener("click", () => {
          const isHidden = detailsDiv.classList.contains("hidden");
          const icon = toggleBtn.querySelector(`#icon-${sourcesId}`)!;
          if (isHidden) {
            detailsDiv.classList.remove("hidden");
            icon.classList.add("rotate-180");
          } else {
            detailsDiv.classList.add("hidden");
            icon.classList.remove("rotate-180");
          }
        });

        container.appendChild(toggleBtn);
        container.appendChild(detailsDiv);
        bubble.appendChild(container);
      }

      messageDiv.appendChild(bubble);
      chatContainer.appendChild(messageDiv);
    });

    // Auto-scroll to bottom of chat
    chatContainer.scrollTop = chatContainer.scrollHeight;
  }

  // Handle Q&A send action
  async function handleSend() {
    const question = chatInput.value.trim();
    if (!question || state.isAnalyzing || !state.documentText) return;

    state.isAnalyzing = true;
    chatInput.value = "";
    chatInput.disabled = true;
    sendBtn.disabled = true;

    // Push User message
    state.chatHistory.push({ role: "user", text: question });
    renderChat();

    // Perform Local Similarity Search
    const topChunks = searchChunks(question, state.chunks, 4);

    // Build LLM prompts
    const systemPrompt = `You are a financial analyst assistant. Answer questions strictly based on the provided document excerpts. Always cite which excerpt your answer comes from (e.g. [Excerpt 2]). If information isn't in the excerpts, say so explicitly. For financial metrics, return structured JSON when asked.`;

    let prompt = "Document Excerpts:\n\n";
    topChunks.forEach(chunk => {
      prompt += `[Excerpt ${chunk.index}]\n---\n${chunk.text}\n---\n\n`;
    });
    prompt += `User Question: ${question}\n\nStrictly answer based ONLY on the excerpts above. Refer to them as [Excerpt X] in your answer.`;

    // Push placeholder Assistant message
    const assistantMsgIdx = state.chatHistory.length;
    state.chatHistory.push({
      role: "assistant",
      text: "Analyzing document relevance and streaming response...",
      sources: topChunks,
    });
    renderChat();

    try {
      // Consume Stream
      const response = await fetch("/api/analyze", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          provider: state.activeProvider,
          apiKey: state.apiKey,
          prompt: prompt,
          systemPrompt: systemPrompt,
        }),
      });

      if (!response.ok) {
        const errorText = await response.text();
        state.chatHistory[assistantMsgIdx].text = `Error: ${errorText}`;
        renderChat();
        return;
      }

      const reader = response.body?.getReader();
      if (!reader) {
        state.chatHistory[assistantMsgIdx].text = "Error: Stream reader not initialized.";
        renderChat();
        return;
      }

      const decoder = new TextDecoder();
      state.chatHistory[assistantMsgIdx].text = ""; // clear loading text

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;

        const decoded = decoder.decode(value, { stream: true });
        state.chatHistory[assistantMsgIdx].text += decoded;
        
        // Render incrementally
        renderChat();
      }

    } catch (err: any) {
      console.error(err);
      state.chatHistory[assistantMsgIdx].text = `Error analyzing query: ${err.message || err}`;
      renderChat();
    } finally {
      state.isAnalyzing = false;
      chatInput.disabled = false;
      sendBtn.disabled = false;
      chatInput.focus();
    }
  }

  sendBtn.addEventListener("click", handleSend);
  chatInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      handleSend();
    }
  });

  // Handle Auto-Extraction Action
  extractBtn.addEventListener("click", async () => {
    if (state.isAnalyzing || !state.documentText) return;

    state.isAnalyzing = true;
    extractLoading.classList.remove("hidden");
    extractResults.classList.add("hidden");
    extractBtn.classList.add("hidden");

    // Perform Similarity Search against core financial KPI terms to fetch relevant chunks
    const extractionQuery = "revenue, net income, eps, earnings per share, gross margin, profitability, YoY growth, income statement highlights";
    const topChunks = searchChunks(extractionQuery, state.chunks, 5);

    const systemPrompt = `You are a financial analyst assistant. Extract the following financial metrics strictly based on the provided document excerpts: Revenue, Net Income, EPS, Gross Margin, and YoY growth. Always cite which excerpt your answer comes from (e.g. [Excerpt 2]). If information isn't in the excerpts, say so explicitly. Your response MUST include a clear JSON block containing these extracted metrics, as well as a short professional commentary. Ensure the JSON conforms exactly to this structure:

{
  "metrics": {
    "revenue": { "value": "$XX.X Billion", "excerpt": "Excerpt X", "growth": "+XX% YoY" },
    "netIncome": { "value": "$X.X Billion", "excerpt": "Excerpt Y" },
    "eps": { "value": "$X.XX", "excerpt": "Excerpt Z" },
    "grossMargin": { "value": "XX.X%", "excerpt": "Excerpt W" },
    "yoyGrowth": { "value": "XX.X%", "excerpt": "Excerpt V" }
  },
  "commentary": "Short summary analyst commentary based on these extracted values..."
}`;

    let prompt = "Document Excerpts:\n\n";
    topChunks.forEach(chunk => {
      prompt += `[Excerpt ${chunk.index}]\n---\n${chunk.text}\n---\n\n`;
    });
    prompt += `Run metrics extraction on the excerpts above. Ensure to output the exact structured JSON and commentary.`;

    try {
      const response = await fetch("/api/analyze", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          provider: state.activeProvider,
          apiKey: state.apiKey,
          prompt: prompt,
          systemPrompt: systemPrompt,
        }),
      });

      if (!response.ok) {
        const errorText = await response.text();
        throw new Error(errorText);
      }

      const reader = response.body?.getReader();
      if (!reader) {
        throw new Error("Failed to initialize response stream reader.");
      }

      const decoder = new TextDecoder();
      let fullResponseText = "";

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        fullResponseText += decoder.decode(value, { stream: true });
      }

      // Parse JSON from LLM response
      parseAndRenderExtraction(fullResponseText, topChunks);

    } catch (err: any) {
      console.error(err);
      alert("Error running auto-extraction: " + err.message);
      extractBtn.classList.remove("hidden");
    } finally {
      state.isAnalyzing = false;
      extractLoading.classList.add("hidden");
    }
  });

  // Parse structured metrics response
  function parseAndRenderExtraction(responseText: string, sources: any[]) {
    // Attempt to extract JSON Block
    let parsed: any = null;
    const jsonMatch = responseText.match(/\{[\s\S]*\}/);
    
    if (jsonMatch) {
      try {
        parsed = JSON.parse(jsonMatch[0]);
      } catch (err) {
        console.warn("Could not parse JSON block inside text response", err);
      }
    }

    if (!parsed) {
      // Fallback: build artificial metrics or present raw text commentary
      parsed = {
        metrics: {
          revenue: { value: "Refer to commentary", excerpt: "N/A", growth: "N/A" },
          netIncome: { value: "Refer to commentary", excerpt: "N/A" },
          eps: { value: "Refer to commentary", excerpt: "N/A" },
          grossMargin: { value: "Refer to commentary", excerpt: "N/A" },
          yoyGrowth: { value: "Refer to commentary", excerpt: "N/A" }
        },
        commentary: responseText
      };
    }

    // Render Metrics Bento Grid
    const m = parsed.metrics;
    
    const updateCard = (id: string, metricObj: any) => {
      const card = document.getElementById(id)!;
      const valEl = card.querySelector(".metric-value")!;
      const badgeEl = card.querySelector(".metric-badge")!;
      
      valEl.textContent = metricObj?.value || "Not Found";
      
      if (metricObj?.excerpt && metricObj.excerpt !== "N/A") {
        badgeEl.textContent = metricObj.excerpt;
        badgeEl.classList.remove("hidden");
      } else {
        badgeEl.classList.add("hidden");
      }

      // Special sub-growth text for revenue
      if (id === "m-rev" && metricObj?.growth && metricObj.growth !== "N/A") {
        const subText = card.querySelector(".metric-growth")!;
        subText.textContent = metricObj.growth;
        subText.classList.remove("hidden");
      }
    };

    updateCard("m-rev", m?.revenue);
    updateCard("m-income", m?.netIncome);
    updateCard("m-eps", m?.eps);
    updateCard("m-margin", m?.grossMargin);
    updateCard("m-growth", m?.yoyGrowth);

    // commentary text
    extractCommentary.innerHTML = `<p class="whitespace-pre-wrap">${escapeHtml(parsed.commentary)}</p>`;

    // Render Sources section below extraction dashboard
    const sourcesContainer = document.getElementById("extract-sources")!;
    sourcesContainer.innerHTML = "";
    
    const wrapper = document.createElement("div");
    wrapper.className = "border-t border-gray-100 pt-4 mt-6";
    
    const toggleBtn = document.createElement("button");
    toggleBtn.className = "flex items-center text-[10px] font-mono text-gray-400 hover:text-blue-500 transition-colors cursor-pointer focus:outline-hidden";
    toggleBtn.innerHTML = `
      <svg class="h-3 w-3 mr-1 transition-transform transform duration-150" id="icon-extract-src" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="2">
        <path stroke-linecap="round" stroke-linejoin="round" d="M19.5 8.25l-7.5 7.5-7.5-7.5" />
      </svg>
      Show Extract Sources (${sources.length} Excerpts matched)
    `;

    const detailsDiv = document.createElement("div");
    detailsDiv.id = "extract-src-details";
    detailsDiv.className = "hidden mt-2 space-y-2 max-h-48 overflow-y-auto pr-1";

    sources.forEach(src => {
      const srcCard = document.createElement("div");
      srcCard.className = "p-2.5 bg-white border border-gray-100 rounded-md text-[10px] text-gray-500 leading-normal";
      srcCard.innerHTML = `
        <div class="flex justify-between items-center text-[9px] font-mono text-gray-400 mb-1">
          <span>Segment ${src.index} (Match Score: ${src.score.toFixed(2)})</span>
        </div>
        <div class="font-sans italic text-gray-600">${escapeHtml(src.text)}</div>
      `;
      detailsDiv.appendChild(srcCard);
    });

    toggleBtn.addEventListener("click", () => {
      const isHidden = detailsDiv.classList.contains("hidden");
      const icon = toggleBtn.querySelector("#icon-extract-src")!;
      if (isHidden) {
        detailsDiv.classList.remove("hidden");
        icon.classList.add("rotate-180");
      } else {
        detailsDiv.classList.add("hidden");
        icon.classList.remove("rotate-180");
      }
    });

    wrapper.appendChild(toggleBtn);
    wrapper.appendChild(detailsDiv);
    sourcesContainer.appendChild(wrapper);

    extractResults.classList.remove("hidden");
    extractBtn.classList.remove("hidden");
    extractBtn.textContent = "Run Re-Extraction";
  }
});
