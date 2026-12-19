<!-- SPDX-License-Identifier: Apache-2.0 -->

# Changelog

This file records notable changes. It follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Versions will follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html) from the first stable release.

## [Unreleased]

- Moved the ProtogaLattice v1 implementation, its Lean specification, and its test vectors into this repository. The earlier Nightstream code base is now called SuperNeo and lives in `LFDT-Nightstream/SuperNeo-deprecated`.
- Added the LF Decentralized Trust governance documents.
- Added the expected first column `start` and the failing loader rule `rule: BatchError` to `PackageError::Batch`. Callers matching only the index must now use `PackageError::Batch { batch, .. }`.

Tagged releases will appear on the [GitHub releases page](https://github.com/LFDT-Nightstream/Nightstream/releases).
