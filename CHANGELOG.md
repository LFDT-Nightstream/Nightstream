<!-- SPDX-License-Identifier: Apache-2.0 -->

# Changelog

This file records notable changes. It follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Versions will follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html) from the first stable release.

## [Unreleased]

- Moved the ProtogaLattice v1 implementation, its Lean specification, and its test vectors into this repository. The earlier Nightstream code base is now called SuperNeo and lives in `LFDT-Nightstream/SuperNeo-deprecated`.
- Added the LF Decentralized Trust governance documents.
- Changed `PackageError::Batch` to carry the batch's first column and a new `BatchError` that names the loader rule it breaks.

Tagged releases will appear on the [GitHub releases page](https://github.com/LFDT-Nightstream/Nightstream/releases).
