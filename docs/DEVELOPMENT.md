# Development

This document provides guidelines for developing the ML Performance Optimizer.

## Getting Started

1.  **Clone the repository:**
    ```bash
    git clone <repository-url>
    cd macos_optimizer
    ```
2.  **Create a virtual environment:**
    ```bash
    python -m venv venv
    source venv/bin/activate
    ```
3.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```
4.  **Install pre-commit hooks:**
    ```bash
    pre-commit install
    ```

## Code Style

This project uses [Black](https://github.com/psf/black) for code formatting and [Flake8](https://flake8.pycqa.org/en/latest/) for linting. The pre-commit hooks will automatically format and lint your code when you make a commit.

You can also run the formatter and linter manually:

```bash
black .
flake8 .
```

## Running Tests

To run the tests, use the following command:

```bash
pytest
```

## Debugging

You can run the agent in the foreground for debugging purposes:

```bash
python macos_optimizer/cli.py
```

This will print log messages to the console and allow you to see what the agent is doing in real-time.

## Adding New Features

When adding a new feature, please ensure that you:

*   Add or update tests for the new feature.
*   Update the documentation to reflect the changes.
*   Follow the existing code style and patterns.
*   Open a pull request to the `main` branch.
