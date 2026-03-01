import { useState, useRef, useEffect } from 'react';
import ReactMarkdown from 'react-markdown';
import './App.css';

function App() {
    const [file, setFile] = useState(null);
    const [uploadStatus, setUploadStatus] = useState('');
    const [question, setQuestion] = useState('');
    const [messages, setMessages] = useState([]);
    const [loading, setLoading] = useState(false);
    const chatEndRef = useRef(null);

    const scrollToBottom = () => {
        chatEndRef.current?.scrollIntoView({ behavior: "smooth" });
    };

    useEffect(() => {
        scrollToBottom();
    }, [messages]);

    const handleFileChange = (e) => {
        setFile(e.target.files[0]);
        setUploadStatus('');
    };

    const handleUpload = async () => {
        if (!file) {
            setUploadStatus('Please select a file first.');
            return;
        }

        setUploadStatus('Uploading...');
        const formData = new FormData();
        formData.append('file', file);

        try {
            const response = await fetch('http://localhost:8000/upload', {
                method: 'POST',
                body: formData,
            });
            const data = await response.json();
            if (response.ok) {
                setUploadStatus(`Success: ${data.message}`);
            } else {
                setUploadStatus(`Error: ${data.detail}`);
            }
        } catch (error) {
            setUploadStatus(`Error: ${error.message}`);
        }
    };

    const handleAsk = async (e) => {
        e.preventDefault();
        if (!question.trim()) return;

        const userMsg = { role: 'user', text: question };
        setMessages([...messages, userMsg]);
        setQuestion('');
        setLoading(true);

        try {
            const response = await fetch('http://localhost:8000/ask', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ text: question }),
            });
            const data = await response.json();
            if (response.ok) {
                setMessages((prev) => [...prev, {
                    role: 'assistant',
                    text: data.answer,
                    sources: data.sources
                }]);
            } else {
                setMessages((prev) => [...prev, {
                    role: 'assistant',
                    text: `Error: ${data.detail}`
                }]);
            }
        } catch (error) {
            setMessages((prev) => [...prev, {
                role: 'assistant',
                text: `Error: ${error.message}`
            }]);
        } finally {
            setLoading(false);
        }
    };

    return (
        <div className="app-container">
            <header className="app-header">
                <h1>RAG Assistant <span>Beta</span></h1>
                <p>Chat with your documents using Llama 3.1 & Groq</p>
            </header>

            <main className="app-main">
                <section className="upload-section card">
                    <h3>Ingest Document</h3>
                    <div className="upload-controls">
                        <input type="file" accept=".pdf" onChange={handleFileChange} id="file-upload" />
                        <label htmlFor="file-upload" className="file-label">
                            {file ? file.name : 'Choose a PDF file...'}
                        </label>
                        <button onClick={handleUpload} className="btn-primary">Upload & Process</button>
                    </div>
                    {uploadStatus && <p className={`status-msg ${uploadStatus.includes('Error') ? 'error' : 'success'}`}>{uploadStatus}</p>}
                </section>

                <section className="chat-section card">
                    <div className="chat-window">
                        {messages.length === 0 && (
                            <div className="empty-chat">
                                <p>Hello! Upload a PDF to start asking questions.</p>
                            </div>
                        )}
                        {messages.map((msg, idx) => (
                            <div key={idx} className={`message ${msg.role}`}>
                                <div className="msg-content">
                                    {msg.role === 'assistant' ? (
                                        <ReactMarkdown>{msg.text}</ReactMarkdown>
                                    ) : (
                                        msg.text
                                    )}
                                    {msg.sources && msg.sources.length > 0 && (
                                        <div className="sources">
                                            <strong>Sources:</strong>
                                            <ul>
                                                {msg.sources.map((src, sIdx) => (
                                                    <li key={sIdx}>{src.split('\\').pop().split('/').pop()}</li>
                                                ))}
                                            </ul>
                                        </div>
                                    )}
                                </div>
                            </div>
                        ))}
                        {loading && (
                            <div className="message assistant loading">
                                <div className="msg-content">Thinking...</div>
                            </div>
                        )}
                        <div ref={chatEndRef} />
                    </div>

                    <form onSubmit={handleAsk} className="chat-input-area">
                        <input
                            type="text"
                            value={question}
                            onChange={(e) => setQuestion(e.target.value)}
                            placeholder="Ask a question about your documents..."
                            disabled={loading}
                        />
                        <button type="submit" disabled={loading || !question.trim()} className="btn-send">
                            Send
                        </button>
                    </form>
                </section>
            </main>
        </div>
    );
}

export default App;
