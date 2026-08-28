const thread_id = "user_session_" + Math.random().toString(36).substring(2, 9);
let rawReportText = "";

document.addEventListener("DOMContentLoaded", () => {
    document.getElementById("thread-display").innerText = thread_id;
});

function setStatus(text, color = "#334155") {
    const statusEl = document.getElementById("status");
    statusEl.innerText = text;
    statusEl.style.backgroundColor = color;
}

function setButtonsDisabled(disabled) {
    document.getElementById("btn-start").disabled = disabled;
    document.getElementById("btn-resume").disabled = disabled;
}

async function startResearch() {
    const topic = document.getElementById("topic").value.trim();
    if (!topic) {
        alert("Please enter a research topic.");
        return;
    }

    rawReportText = "";
    document.getElementById("btn-download").disabled = true;
    document.getElementById("output").innerHTML = "Starting initial agent graph execution...";
    setButtonsDisabled(true);
    setStatus("Executing Agent Workflow...", "#0284c7");

    try {
        const response = await fetch('/api/v1/research/stream', {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({topic, thread_id})
        });

        if (!response.ok) throw new Error(`HTTP Error: ${response.status}`);

        const reader = response.body.getReader();
        const decoder = new TextDecoder();

        while (true) {
            const {value, done} = await reader.read();
            if (done) break;
            
            const chunk = decoder.decode(value);
            rawReportText += chunk;
            document.getElementById("output").innerHTML = marked.parse(rawReportText);
        }

        setStatus("Awaiting Human Approval (Interrupted)", "#eab308");
    } catch (err) {
        document.getElementById("output").innerText = `Error: ${err.message}`;
        setStatus("Execution Error", "#ef4444");
    } finally {
        setButtonsDisabled(false);
    }
}

async function resumeResearch() {
    const feedback = document.getElementById("feedback").value.trim();
    setButtonsDisabled(true);
    setStatus("Resuming Final Synthesis...", "#16a34a");

    try {
        const response = await fetch('/api/v1/research/resume', {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({
                thread_id: thread_id,
                feedback: feedback || null
            })
        });

        if (!response.ok) throw new Error(`HTTP Error: ${response.status}`);

        const reader = response.body.getReader();
        const decoder = new TextDecoder();

        while (true) {
            const {value, done} = await reader.read();
            if (done) break;
            
            const chunk = decoder.decode(value);
            rawReportText += chunk;
            document.getElementById("output").innerHTML = marked.parse(rawReportText);
        }

        setStatus("Research Completed", "#22c55e");
        document.getElementById("btn-download").disabled = false;
    } catch (err) {
        document.getElementById("output").innerText += `\nError on Resume: ${err.message}`;
        setStatus("Resume Error", "#ef4444");
    } finally {
        setButtonsDisabled(false);
    }
}

function downloadReport() {
    if (!rawReportText) return;
    const blob = new Blob([rawReportText], { type: 'text/markdown' });
    const url = window.URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `Research_Report_${Date.now()}.md`;
    a.click();
    window.URL.revokeObjectURL(url);
}