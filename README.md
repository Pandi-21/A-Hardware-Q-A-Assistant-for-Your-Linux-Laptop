# Hardware Q&A Assistant for Linux Laptops

A secure, read-only AI assistant that answers natural-language questions about your laptop's hardware (RAM slots/upgradeability, NVMe SSDs, CPU, GPU, and battery) by dynamically invoking allow-listed system inspection tools.

Includes both a **`rich` terminal CLI** (`main.py`) and a **ChatGPT-style Web UI** (`server.py` + `static/index.html`).

---

## Architecture

1. **Security & Execution Layer (`system_tools.py`)**
   - Strict **allow-list** (`ALLOWED_COMMANDS`) mapping exact read-only commands to fixed `argv` tuples:
     - `lscpu`
     - `free -h`
     - `lsblk -o NAME,SIZE,TYPE,FSTYPE,MOUNTPOINT`
     - `lspci -nnk`
     - `dmidecode -t memory`
     - `cat /proc/meminfo`
     - `upower -i /org/freedesktop/UPower/devices/battery_BAT0`
   - Blocks shell operators (`;`, `&&`, `||`, `|`, `>`, `<`, `` ` ``, `$(`, `${`, newlines) before tokenization.
   - Executes via `subprocess.run(..., shell=False, timeout=10)`.
   - Handles unprivileged `dmidecode` cleanly (`[PERMISSION_DENIED]` by default, or optional `HARDWARE_QA_MOCK_SUDO=1` for demos).
   - On Windows (`os.name == "nt"`), maps the same 7 allow-listed queries to read-only `Get-CimInstance` queries for local testing with real hardware data.

2. **Output Parser & Normalizer (`parser.py`)**
   - Strips ANSI escape sequences, control chars, and boilerplate (`strip_noise`).
   - Bounds output length (`truncate_output`, `normalize_output`) to prevent context overflow.
   - Extracts structured JSON fields (`parse_structured_output`, `build_tool_response`) for RAM slots, NVMe detection, CPU, memory, and battery.

3. **LLM Tool-Calling Agent (`agent.py`)**
   - **Default (`LLM_PROVIDER=gemini`):** Uses `google-genai` (`gemini-3.5-flash-lite`) with an `enum`-constrained tool schema and multi-turn `history`.
   - **Offline/Private (`LLM_PROVIDER=ollama`):** Optional local inference via Ollama `/api/chat` (`OLLAMA_MODEL=llama3.1`, `OLLAMA_BASE_URL=http://127.0.0.1:11434`) so zero hardware telemetry leaves the machine.

4. **Interfaces**
   - **Web UI (`server.py` + `static/index.html`):** ChatGPT-style dark interface with Markdown rendering, sidebar quick checks, and clickable `⚙ <command>` badges to inspect raw tool output.
   - **Terminal CLI (`main.py`):** `rich`-formatted chat supporting `help`, `clear`, and `exit`.

---

## Quickstart

### 1. Install Dependencies
```bash
python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows (cmd):
.venv\Scripts\activate.bat

pip install -r requirements.txt
```

### 2. Configure Environment (`.env`)
For **Google Gemini** (default):
```env
GEMINI_API_KEY=your-gemini-api-key
HARDWARE_QA_MOCK_SUDO=0
```

For **100% Local / Offline Ollama** (optional):
```env
LLM_PROVIDER=ollama
OLLAMA_MODEL=llama3.1
OLLAMA_BASE_URL=http://127.0.0.1:11434
```

### 3. Run
- **Web Chatbot UI:**
  ```bash
  python server.py
  ```
  Open **http://127.0.0.1:8000** in your browser.

- **Terminal CLI:**
  ```bash
  python main.py
  ```

### 4. Run Unit Tests
```bash
pytest -v
```
