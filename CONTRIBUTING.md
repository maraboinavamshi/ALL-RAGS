# Contributing to ALL RAGS

Thank you for your interest in contributing to the ALL RAGS repository! This document provides guidelines and instructions for contributors.

## How to Contribute

### Reporting Issues

If you find a bug or have a feature request, please open an issue on GitHub with:
- A clear description of the problem or feature
- Steps to reproduce the issue (if applicable)
- Expected behavior vs. actual behavior
- Screenshots or error messages (if applicable)

### Pull Requests

1. Fork the repository
2. Create a new branch for your feature or fix:
   ```bash
   git checkout -b feature/your-feature-name
   ```
3. Make your changes
4. Commit your changes with a clear message:
   ```bash
   git commit -m "Add your descriptive commit message"
   ```
5. Push to your fork:
   ```bash
   git push origin feature/your-feature-name
   ```
6. Open a pull request on GitHub

### Code Style

- Follow PEP 8 for Python code
- Use descriptive variable and function names
- Add comments for complex logic
- Update documentation as needed

### Testing

- Test your changes before submitting
- Ensure the code runs without errors
- Verify that existing functionality is not broken

## Development Setup

1. Fork and clone the repository:
   ```bash
   git clone https://github.com/your-username/ALL-RAGS.git
   cd ALL-RAGS
   ```

2. Create a virtual environment:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

4. Make your changes and test:
   ```bash
   python3.11 "naive rag/naive_rag_without_llm.py"
   python3.11 "hybrid rag/hybrid_rag_without_llm.py"
   ```

## Project Structure

```
ALL RAGS/
├── naive rag/                    # Naive RAG implementation
├── hybrid rag/                   # Hybrid RAG implementation
├── docs/                        # PDF documents for processing
├── requirements.txt             # Python dependencies
├── .gitignore                   # Git ignore rules
├── README.md                    # Main documentation
├── LICENSE                      # MIT License
└── CONTRIBUTING.md              # This file
```

## Questions?

If you have any questions, feel free to open an issue on GitHub.
