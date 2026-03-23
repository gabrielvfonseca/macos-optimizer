# Testing

This document provides instructions for testing the ML Performance Optimizer.

## Running Tests

To run the tests, use the following command:

```bash
pytest
```

This will discover and run all the tests in the `tests/` directory.

## Writing Tests

When writing tests, please adhere to the following guidelines:

*   Use the `pytest` framework for writing tests.
*   Place your tests in the `tests/` directory.
*   Name your test files `test_*.py` or `*_test.py`.
*   Name your test functions `test_*`.
*   Use fixtures to set up and tear down test resources.
*   Use mocks to isolate your tests from external dependencies.

## Test Coverage

To check the test coverage, use the following command:

```bash
pytest --cov=macos_optimizer
```

This will generate a report showing the percentage of code that is covered by tests.

## Continuous Integration

This project uses GitHub Actions for continuous integration. The CI pipeline is defined in the `.github/workflows/ci.yml` file.

The CI pipeline runs the tests and checks the test coverage on every push and pull request to the `main` branch.
