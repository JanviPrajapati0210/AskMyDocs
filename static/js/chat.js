
/* ================================================================
   RAG Chatbot — chat.js
   Handles:
   - File upload
   - Existing document loading
   - Document list and chunk counts
   - Chat and citations
   - Conversation memory
   ================================================================ */

'use strict';

// ── State ────────────────────────────────────────────────────────

let selectedFiles = [];
let isLoading = false;


// ════════════════════════════════════════════════════════════════
// INITIALIZATION
// ════════════════════════════════════════════════════════════════

document.addEventListener('DOMContentLoaded', () => {
    loadDocuments();
});


// ════════════════════════════════════════════════════════════════
// DOCUMENT MANAGEMENT
// ════════════════════════════════════════════════════════════════

/**
 * Loads existing documents from ChromaDB through Flask.
 */
async function loadDocuments() {

    try {

        const response = await fetch('/documents');

        const data = await response.json();

        if (!response.ok) {
            throw new Error(
                data.error || 'Unable to load documents.'
            );
        }

        renderDocuments(data);

    } catch (error) {

        console.error(
            'Document loading failed:',
            error
        );

    }
}


/**
 * Displays existing documents in the upload sidebar.
 */
function renderDocuments(data) {

    const fileList = document.getElementById('file-list');

    if (!fileList) return;

    const documents = data.documents || [];

    if (documents.length === 0) {

        fileList.innerHTML = '';

        showEmptyState();

        return;
    }

    removeEmptyState();
    const messages = document.getElementById('messages');

    if (messages && messages.children.length === 0) {
        addBotMessage(
            'Your documents are ready! 📚<br><br>' +
            'I have loaded your documents successfully. ' +
            'You can now ask questions, request summaries, ' +
            'or explore important information from your files.',
            []
        );
    }
    fileList.innerHTML = `
        <div class="document-summary">
            <strong>${data.total_documents} Documents</strong>
            <span>${data.total_chunks} Chunks</span>
        </div>

        ${documents.map(doc => `
            <div class="file-badge">
                <span>📄 ${escHtml(doc.filename)}</span>
                <span class="document-chunks">
                    ${doc.chunks} chunks
                </span>
            </div>
        `).join('')}
    `;

}


/**
 * Shows the initial empty state.
 */
function showEmptyState() {

    const messages = document.getElementById('messages');

    if (!messages) return;

    if (document.getElementById('empty-state')) return;

    if (messages.children.length > 0) return;

    messages.innerHTML = `
        <div class="empty-state" id="empty-state">
            <div class="empty-icon">📄</div>
            <p class="empty-title">No documents loaded</p>
            <p class="empty-hint">
                Upload a PDF, DOCX, or TXT file to get started
            </p>
        </div>
    `;

}


// ════════════════════════════════════════════════════════════════
// FILE UPLOAD
// ════════════════════════════════════════════════════════════════

function handleFiles(files) {

    selectedFiles = Array.from(files);

    renderFileBadges();

}


function handleDragOver(event) {

    event.preventDefault();

    document.getElementById('upload-area')
        .classList.add('drag-over');

}


function handleDrop(event) {

    event.preventDefault();

    document.getElementById('upload-area')
        .classList.remove('drag-over');

    selectedFiles = Array.from(
        event.dataTransfer.files
    );

    renderFileBadges();

}


function renderFileBadges() {

    const selectedList = document.getElementById(
        'selected-file-list'
    );

    if (!selectedList) return;

    selectedList.innerHTML = selectedFiles
        .map((file, index) => `
            <div class="file-badge">
                <span>📄 ${escHtml(file.name)}</span>
                <button type="button"
                        class="remove-selected-file"
                        aria-label="Remove ${escHtml(file.name)}"
                        onclick="removeSelectedFile(${index})">×</button>
            </div>
        `)
        .join('');


}


function removeSelectedFile(index) {

    if (index < 0 || index >= selectedFiles.length) return;

    selectedFiles.splice(index, 1);
    renderFileBadges();

}


/**
 * Uploads selected files and refreshes the
 * existing document list after processing.
 */
async function uploadFiles() {

    if (!selectedFiles.length) {

        showUploadError(
            'Please select at least one file first.'
        );

        return;
    }

    const btn = document.getElementById('upload-btn');

    const progress = document.getElementById(
        'upload-progress'
    );

    const bar = document.getElementById(
        'upload-bar'
    );

    const errorEl = document.getElementById(
        'upload-error'
    );

    const statusEl = document.getElementById(
        'upload-status'
    );

    errorEl.style.display = 'none';

    statusEl.textContent = '';

    statusEl.className = 'upload-status';

    btn.disabled = true;

    btn.textContent = 'Processing...';

    progress.style.display = 'block';

    bar.style.width = '10%';

    const formData = new FormData();

    selectedFiles.forEach(file => {
        formData.append('file', file);
    });

    try {

        bar.style.width = '40%';

        const response = await fetch('/upload', {
            method: 'POST',
            body: formData
        });

        bar.style.width = '80%';

        const data = await response.json();

        if (!response.ok || data.error) {

            throw new Error(
                data.error || 'Upload failed.'
            );

        }

        bar.style.width = '100%';

        setUploadStatus(
            data.message,
            'ok'
        );

        removeEmptyState();

        addBotMessage(
            `Documents ready! I've processed
            <strong>${escHtml(data.files.join(', '))}</strong>
            into <strong>${data.chunks}</strong>
            searchable chunks. Ask me anything!`,
            []
        );

        // Refresh saved documents from ChromaDB.
        await loadDocuments();

        selectedFiles = [];

        renderFileBadges();

        setTimeout(() => {

            progress.style.display = 'none';

            bar.style.width = '0%';

        }, 900);

    } catch (error) {

        console.error(error);

        showUploadError(error.message);

        bar.style.width = '0%';

        progress.style.display = 'none';

    } finally {

        btn.disabled = false;

        btn.textContent = 'Upload & Process';

    }

}


function showUploadError(message) {

    const element = document.getElementById(
        'upload-error'
    );

    element.textContent = message;

    element.style.display = 'block';

}


function setUploadStatus(message, type) {

    const element = document.getElementById(
        'upload-status'
    );

    element.textContent = message;

    element.className = `upload-status ${type}`;

}


// ════════════════════════════════════════════════════════════════
// CHAT
// ════════════════════════════════════════════════════════════════

async function sendMessage() {

    const input = document.getElementById('question');

    const sendBtn = document.getElementById('send-btn');

    const question = input.value.trim();

    if (!question || isLoading) return;

    isLoading = true;

    input.value = '';

    input.style.height = 'auto';

    sendBtn.disabled = true;

    sendBtn.innerHTML = '<div class="spinner"></div>';

    removeEmptyState();

    addUserMessage(question);

    try {

        const response = await fetch('/chat', {

            method: 'POST',

            headers: {
                'Content-Type': 'application/json'
            },

            body: JSON.stringify({
                question: question
            })

        });

        const data = await response.json();

        if (!response.ok) {

            throw new Error(
                data.error || 'Server error'
            );

        }

        addBotMessage(
            data.answer,
            data.sources || []
        );

    } catch (error) {

        console.error(error);

        addErrorMessage(
            error.message || 'Connection error'
        );

    } finally {

        isLoading = false;

        sendBtn.disabled = false;

        sendBtn.innerHTML = '➤';

        input.focus();

    }

}


// ════════════════════════════════════════════════════════════════
// CONVERSATION MEMORY
// ════════════════════════════════════════════════════════════════

async function newChat() {

    try {

        const response = await fetch('/new-chat', {
            method: 'POST'
        });

        if (!response.ok) {
            throw new Error('Unable to clear conversation.');
        }

        const messages = document.getElementById(
            'messages'
        );

        messages.innerHTML = '';

        addBotMessage(
            'New conversation started! Your documents are still loaded — ask me anything.',
            []
        );

    } catch (error) {

        console.error(
            'Failed to start new chat:',
            error
        );

    }

}


/**
 * Clears all documents and conversation data.
 */
async function resetAll() {

    if (!confirm(
        'This will delete all uploaded documents and clear the chat. Continue?'
    )) return;

    try {

        const response = await fetch('/reset', {
            method: 'POST'
        });

        const data = await response.json();

        if (!response.ok) {

            throw new Error(
                data.error || 'Reset failed.'
            );

        }

        const messages = document.getElementById(
            'messages'
        );

        messages.innerHTML = '';

        document.getElementById(
            'file-list'
        ).innerHTML = '';

        selectedFiles = [];

        renderFileBadges();

        showEmptyState();

        setUploadStatus(
            'All documents cleared.',
            'ok'
        );

        await loadDocuments();

    } catch (error) {

        console.error(
            'Reset failed:',
            error
        );

        showUploadError(error.message);

    }

}


// ════════════════════════════════════════════════════════════════
// MESSAGE HELPERS
// ════════════════════════════════════════════════════════════════

function addUserMessage(text) {

    const messages = document.getElementById(
        'messages'
    );

    const element = document.createElement('div');

    element.className = 'msg user';

    element.innerHTML = `
        <div class="avatar">J</div>
        <div class="bubble">${escHtml(text)}</div>
    `;

    messages.appendChild(element);

    scrollToBottom();

}


function addBotMessage(html, sources) {

    const messages = document.getElementById(
        'messages'
    );

    const element = document.createElement('div');

    element.className = 'msg bot';

    const citationsHtml = buildCitationsHtml(
        sources
    );

    element.innerHTML = `
        <div class="avatar">🤖</div>
        <div>
            <div class="bubble">${html}</div>
            ${citationsHtml}
        </div>
    `;

    messages.appendChild(element);

    scrollToBottom();

}


function addErrorMessage(text) {

    const messages = document.getElementById(
        'messages'
    );

    const element = document.createElement('div');

    element.className = 'msg bot';

    element.innerHTML = `
        <div class="avatar" style="background:#FEE2E2;">
            ⚠️
        </div>
        <div class="bubble error">
            ${escHtml(text)}
        </div>
    `;

    messages.appendChild(element);

    scrollToBottom();

}


function createStreamBubble(msgId) {

    const messages = document.getElementById(
        'messages'
    );

    const element = document.createElement('div');

    element.className = 'msg bot';

    element.id = msgId;

    element.innerHTML = `
        <div class="avatar">🤖</div>
        <div>
            <div class="bubble" id="${msgId}-text">
                <span class="cursor"></span>
            </div>
        </div>
    `;

    messages.appendChild(element);

    scrollToBottom();

}


function updateStreamBubble(msgId, text, done) {

    const element = document.getElementById(
        `${msgId}-text`
    );

    if (!element) return;

    if (done) {

        element.innerHTML = escHtml(text);

    } else {

        element.innerHTML =
            escHtml(text) +
            '<span class="cursor"></span>';

    }

    scrollToBottom();

}


function appendCitations(msgId, sources) {

    const message = document.getElementById(msgId);

    if (!message) return;

    const innerDiv = message.querySelector(
        'div:last-child'
    );

    if (!innerDiv) return;

    innerDiv.insertAdjacentHTML(
        'beforeend',
        buildCitationsHtml(sources)
    );

    scrollToBottom();

}


function buildCitationsHtml(sources) {

    if (!sources || sources.length === 0) {
        return '';
    }

    const cards = sources.map(source => {

        if (typeof source === 'string') {

            return `
                <div class="citation-card">
                    <div class="citation-top">
                        <span class="citation-filename">
                            📄 ${escHtml(source)}
                        </span>
                    </div>
                </div>
            `;

        }

        const pageBadge = source.page
            ? `<span class="citation-page">
                Page ${escHtml(String(source.page))}
               </span>`
            : '';

        const excerpt = source.excerpt
            ? `<div class="citation-excerpt">
                "${escHtml(source.excerpt)}"
               </div>`
            : '';

        return `
            <div class="citation-card">
                <div class="citation-top">
                    <span class="citation-filename">
                        📄 ${escHtml(source.filename)}
                    </span>
                    ${pageBadge}
                </div>
                ${excerpt}
            </div>
        `;

    }).join('');

    return `
        <div class="citations">
            <div class="citations-label">Sources</div>
            ${cards}
        </div>
    `;

}


// ════════════════════════════════════════════════════════════════
// GENERAL UI HELPERS
// ════════════════════════════════════════════════════════════════

function setQuestion(text) {

    const input = document.getElementById(
        'question'
    );

    input.value = text;

    input.focus();

    autoResize(input);

}


function handleKey(event) {

    if (
        event.key === 'Enter' &&
        !event.shiftKey
    ) {

        event.preventDefault();

        sendMessage();

    }

}


function autoResize(element) {

    element.style.height = 'auto';

    element.style.height =
        Math.min(element.scrollHeight, 120) + 'px';

}


function scrollToBottom() {

    const messages = document.getElementById(
        'messages'
    );

    if (!messages) return;

    messages.scrollTop = messages.scrollHeight;

}


function removeEmptyState() {

    document.getElementById(
        'empty-state'
    )?.remove();

}


/**
 * Escapes HTML special characters.
 */
function escHtml(str) {

    if (typeof str !== 'string') return '';

    return str
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;')
        .replace(/"/g, '&quot;')
        .replace(/'/g, '&#39;')
        .replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>')
        .replace(/\n/g, '<br>');

}
