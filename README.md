# WorkAtom

## What is this project?

WorkAtom is an AI-powered tool that helps you understand an existing codebase without reading every line of code manually.

It scans your repository, understands the connections between files, and explains how the project works. You can select a specific function and break it down into small, easy-to-understand steps called Atomic Work Units.

It currently supports Python, JavaScript, and TypeScript.

## What you will get from this project

- An overview of how the entire project works.
- A list of discovered files and their dependencies.
- Groups of related files and their responsibilities.
- A step-by-step explanation of a selected function in simple English.
- Information about how one step affects other steps.
- A Mermaid flowchart to visualize the function's logic.
- AI-based and local validation of the generated steps.
- Local caching to reduce repeated AI requests.
- A report of token usage, retries, and cache hits.

## What you will not get from this project

- A web interface or graphical user interface.
- Automatic code writing or bug fixing.
- Automatic modification of your existing codebase.
- Support for all programming languages.
- A guarantee that every AI-generated explanation is correct.
- A complete breakdown of very large functions, as only the first two code chunks are currently processed.
- Complete security or vulnerability analysis.
- Fully offline execution.

Although repository scanning happens locally, some code and repository information are sent to Groq for AI processing. Avoid analyzing code containing sensitive information.

## How to run locally

### 1. Requirements

- Python 3.11 or above
- Git
- Groq API key
- Internet connection

### 2. Clone the repository

Download or clone this repository and open its folder in your terminal.

### 3. Create a virtual environment

```
python -m venv .venv
```

Activate it on Windows (PowerShell):

```
.venv\Scripts\Activate.ps1
```

For Linux or macOS:

```
source .venv/bin/activate
```

### 4. Install dependencies

```
pip install -r requirements.txt
```

### 5. Set your Groq API key

Get your API key from [https://console.groq.com/keys](https://console.groq.com/keys)

For Windows (PowerShell):

```
$env:GROQ_API_KEY="your_api_key"
```

For Linux or macOS:

```
export GROQ_API_KEY="your_api_key"
```

### 6. Run the project

```
python cli_orchestrator.py "path/to/your/repository"
```

To analyze the current repository:

```
python cli_orchestrator.py .
```

### 7. Select a file and function

Once the repository analysis is complete:

- Enter the number of the file you want to understand.
- Enter the name of the function you want to analyze.
- The tool will break down the function into small steps and validate them.
- If validation passes, it will generate a Mermaid flowchart.

### 8. View the flowchart

Copy the generated Mermaid code from the terminal and paste it into [https://mermaid.live](https://mermaid.live) to view the flowchart.