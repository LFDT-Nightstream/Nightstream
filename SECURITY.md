<!-- SPDX-License-Identifier: Apache-2.0 -->

# Security policy

Nightstream follows the LF Decentralized Trust (LFDT) security vulnerability disclosure policy. This file says how the project applies that policy, so reporters, users, and maintainers know what to expect.

Nightstream is research code and has had no independent audit. [AUDIT.md](AUDIT.md) sets out the audit scope and threat model. [TRUST.md](TRUST.md) lists the assumptions behind each guarantee.

## Report a vulnerability

Do not open a public issue for a security problem. Use one of these channels:

- Open a private security advisory at <https://github.com/LFDT-Nightstream/Nightstream/security/advisories/new>.
- Email the LFDT security desk at [security@linuxfoundation.org](mailto:security@linuxfoundation.org). Name the project, describe the impact, and give the steps to reproduce and the affected commit. Suggest a fix if you have one.

If neither channel works for you, contact a member of the response team to agree on another secure channel.

The response team acknowledges each report within two business days. It sends status updates during triage and while it prepares the fix. Public disclosure follows no later than 48 hours after a patched release, unless the reporter and the team agree on another date within LFDT's 90-day embargo limit.

## Response team

| Name | Contact | Area |
| --- | --- | --- |
| Nicolas Arqueros | [@nicarq](https://github.com/nicarq) | Lattice commitments, folding, the Lean specification |
| Sebastien Guillemot | [@SebastienGllmt](https://github.com/SebastienGllmt) | Protocol integration, product security |
| LFDT security desk | [security@linuxfoundation.org](mailto:security@linuxfoundation.org) | Escalation, CVE coordination |
| LFDT community architects | [community-architects@linuxfoundation.org](mailto:community-architects@linuxfoundation.org) | Process support, policy oversight |

The team discusses each open report in its private GitHub advisory. If the team needs to talk in real time, it can ask LFDT for a temporary private channel on the LFDT Discord with only the people involved.

The project wants more maintainers with security experience. If you want to join the response team, email the LFDT community architects.

## Disclosure and fix process

1. **Triage.** The team confirms the report, collects the details to reproduce it, rates its severity, and finds the affected components.
2. **Assessment.** The team works with the reporter to understand the impact. If the report is not a vulnerability, the team explains why and moves it to the normal bug process.
3. **Plan.** The team scopes the fix, checks for a workaround, and agrees on an embargo of at most 90 days.
4. **Fix.** The team writes the patch in a draft security advisory or a private fork. A second maintainer or an LFDT security engineer reviews it when possible. If the fix needs CI on external machines, the team works with LFDT staff so the test does not disclose the problem early.
5. **Release preparation.** The team requests a CVE through GitHub, updates the tests and documentation, and writes the release notes.
6. **Disclosure.** The team publishes the fix and the advisory, tells the reporter and affected users, and announces the resolution within 48 hours.

## Supported versions

Security fixes land on the `main` branch. Nightstream has no tagged releases yet. After the first release, fixes also go to the most recent release.

## CVEs

Nightstream uses GitHub as its CVE Numbering Authority (CNA). For a confirmed vulnerability, the team opens a GitHub advisory and requests a CVE ID through it. The published advisory gives the CVSS score, the fixing commits, and the mitigations. If another CNA is needed, for example at the request of a downstream platform, the team works with the LFDT security desk.

## Embargo list

Nightstream keeps no embargo list. It has no known operators who need advance notice to deploy a fix. The team will review this as adoption grows. If you think you qualify for advance notice, email the LFDT security desk with your reasons.

## Advisories

Each confirmed vulnerability gets an advisory at <https://github.com/LFDT-Nightstream/Nightstream/security/advisories>. The advisory names the fix, the CVE, and the release that contains the fix. To get notified, watch the repository's security alerts.

## Questions

For a security question that is not sensitive, open an issue. If you are not sure whether it is sensitive, use the reporting channels above.
