# Release Process

This document outlines the process for releasing a new version of the ML Performance Optimizer.

## 1. Prepare the Release

*   Ensure that all changes for the release are merged into the `main` branch.
*   Update the `CHANGELOG.md` file to reflect the changes in the new version.
*   Increment the version number in `pyproject.toml` according to [Semantic Versioning](https://semver.org/).

## 2. Create a Release Branch

Create a new branch for the release, for example:

```bash
git checkout -b release/v0.2.0
```

## 3. Tag the Release

Create a new git tag for the version:

```bash
git tag -a v0.2.0 -m "Version 0.2.0"
```

## 4. Push the Release

Push the new branch and the tag to the remote repository:

```bash
git push origin release/v0.2.0
git push origin v0.2.0
```

## 5. Create a GitHub Release

*   Go to the "Releases" page in the GitHub repository.
*   Click "Draft a new release".
*   Select the tag you just created.
*   Copy the changelog for the new version into the release description.
*   Publish the release.
