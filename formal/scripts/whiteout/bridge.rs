use super::*;
use jolt_zk::masking::{AffineRow, PadIndex, ProductOperand, ResidualRelation, ResidualVar};
use std::io::Write;
use std::process::{Command, Stdio};

pub(super) struct Registration(Vec<u8>);

fn count(buf: &mut Vec<u8>, n: usize) {
    buf.extend((n as u64).to_le_bytes());
}

fn value(buf: &mut Vec<u8>, v: F) {
    buf.extend(v.re.get().to_le_bytes());
    buf.extend(v.im.get().to_le_bytes());
}

pub(super) fn registration(key: &[u8], runs: &[Vec<Fq>]) -> Registration {
    let mut buf = Vec::new();
    count(&mut buf, key.len());
    buf.extend(key);
    for r in runs {
        count(&mut buf, r.len() * 8);
        for x in r {
            buf.extend(x.get().to_le_bytes());
        }
    }
    Registration(buf)
}

fn row(buf: &mut Vec<u8>, a: &AffineRow<E>) -> Result<(), ZkError> {
    value(buf, field(a.constant));
    count(buf, a.terms.len());
    for &(v, c) in &a.terms {
        let ResidualVar::Pad(PadIndex(i)) = v else {
            return Err(ZkError::TranscriptRejected);
        };
        count(buf, i);
        value(buf, field(c));
    }
    Ok(())
}

fn execute(bytes: &[u8]) -> Result<Vec<u8>, std::io::Error> {
    let command = std::env::var_os("WHITEOUT_LEAN")
        .ok_or_else(|| std::io::Error::other("WHITEOUT_LEAN is required"))?;
    let mut child = Command::new(command)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()?;
    let sent = child
        .stdin
        .take()
        .ok_or_else(|| std::io::Error::other("stdin"))?
        .write_all(bytes);
    let result = child.wait_with_output()?;
    sent?;
    if !result.status.success() {
        return Err(std::io::Error::other("Lean rejected application"));
    }
    Ok(result.stdout)
}

pub(super) struct Context<'a> {
    pub registration: Registration,
    pub domain: &'a [u8],
    pub hash: &'a [u8],
    pub commitment: &'a [u8],
    pub pad_bytes: Vec<u8>,
    pub trace: &'a Trace,
    pub public: &'a Public,
}

impl Context<'_> {
    pub fn rows(
        self,
        rel: &mut ResidualRelation<E>,
        slot: AffineRow<E>,
    ) -> Result<Comparison, ZkError> {
        let t = self.trace;
        let p = self.public;
        if slot != AffineRow::masked(slot.constant, PadIndex(APP_PADS))
            || !rel.affine.is_empty()
            || !rel.products.is_empty()
        {
            return Err(ZkError::TranscriptRejected);
        }
        let mut input = self.registration.0;
        for &x in p
            .offsets
            .iter()
            .flatten()
            .chain(&p.lane)
            .chain(&p.eq)
            .chain([&p.g])
        {
            value(&mut input, x);
        }
        input.extend(self.commitment);
        input.extend(self.pad_bytes);
        for &x in &t.masked {
            value(&mut input, x);
        }
        value(&mut input, field(slot.constant));
        relation::append(rel, t, p, slot)?;
        let mut expected = self.domain.to_vec();
        expected.extend(self.hash);
        let d = &t.draws;
        for b in 0..2 {
            for &x in d.alpha[b]
                .iter()
                .chain([&d.gamma[b], &d.beta[b]])
                .chain(&d.points[b])
            {
                value(&mut expected, x);
            }
        }
        for &x in [&d.omega, &d.mu].into_iter().chain(&d.rho) {
            value(&mut expected, x);
        }
        let [affine] = rel.affine.as_slice() else {
            return Err(ZkError::TranscriptRejected);
        };
        row(&mut expected, affine)?;
        count(&mut expected, rel.products.len());
        for q in &rel.products {
            count(&mut expected, q.rest.len() + 1);
            for pair in std::iter::once(&q.first).chain(&q.rest) {
                let ProductOperand::Masked(m) = &pair.x else {
                    return Err(ZkError::TranscriptRejected);
                };
                value(&mut expected, field(m.masked));
                count(&mut expected, m.pad.0);
                row(&mut expected, &pair.y)?;
            }
            row(&mut expected, &q.z)?;
        }
        if input.len() != 9771 || expected.len() != 12504 {
            return Err(ZkError::TranscriptRejected);
        }
        Ok(Comparison { input, expected })
    }
}

pub(super) struct Comparison {
    input: Vec<u8>,
    expected: Vec<u8>,
}

impl Comparison {
    pub fn prover(mut self) -> Result<(), ZkError> {
        self.input.insert(0, 0);
        self.check("prover")
    }

    pub fn verifier(mut self, challenges: Vec<u8>, payload: &[u8]) -> Result<(), ZkError> {
        if challenges.len() != 241 * 16 {
            return Err(ZkError::TranscriptRejected);
        }
        self.input.insert(0, 1);
        self.input.extend(challenges);
        self.input.extend(payload);
        self.check("verifier")
    }

    fn check(self, phase: &str) -> Result<(), ZkError> {
        let Self { input, expected } = self;
        let actual = execute(&input).map_err(|e| {
            eprintln!("Lean bridge: {e}");
            ZkError::TranscriptRejected
        })?;
        if actual != expected {
            eprintln!(
                "Lean mismatch at byte {} ({} vs {} bytes)",
                actual
                    .iter()
                    .zip(&expected)
                    .take_while(|(a, b)| a == b)
                    .count(),
                actual.len(),
                expected.len()
            );
            return Err(ZkError::TranscriptRejected);
        }
        eprintln!("WHITEOUT_LEAN phase={phase} checked_bytes={}", actual.len());
        Ok(())
    }
}
