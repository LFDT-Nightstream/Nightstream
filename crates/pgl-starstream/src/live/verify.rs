use std::time::Instant;

use protogalattice::joint;

use super::{LiveError, Order, RunStart, TransactionProof, TransactionVerifier, VerifyTimings};

/// Independently authenticated programs and starts in Starstream coroutine order.
pub struct Statement<'a> {
    wasm: &'a [(u32, RunStart)],
    interleaving: &'a RunStart,
}

impl<'a> Statement<'a> {
    /// The caller must check terminal words, token and method bindings against
    /// the ledger before accepting the execution proof.
    pub fn new(wasm: &'a [(u32, RunStart)], interleaving: &'a RunStart) -> Self {
        Self { wasm, interleaving }
    }

    fn order(&self, verifier: &TransactionVerifier) -> Result<Order, LiveError> {
        verifier.order(self.wasm.iter().map(|(role, start)| (*role, start)))
    }

    fn starts(
        &self,
        verifier: &TransactionVerifier,
        order: &Order,
    ) -> Result<Vec<joint::Start>, LiveError> {
        if !self
            .wasm
            .iter()
            .map(|p| p.0)
            .eq(order.roles.iter().copied())
        {
            return Err(LiveError::Input("a lane changed program or role"));
        }
        let starts = self.wasm.iter().map(|(_, s)| s).chain([self.interleaving]);
        order
            .programs
            .iter()
            .zip(starts)
            .map(|(&index, start)| {
                verifier.check_program(index, start)?;
                Ok(joint::Start {
                    ram: start.ram.clone(),
                    initial: start.initial.clone(),
                })
            })
            .collect()
    }
}

impl TransactionVerifier {
    /// Registered operation slots, private application input width and ROM, with interleaving last.
    pub fn layouts(&self) -> Vec<(usize, usize, &[u32])> {
        self.programs
            .iter()
            .enumerate()
            .map(|(index, program)| {
                let shape = self.shape(index);
                (program.b_ops, shape.application_input_width(), shape.rom())
            })
            .collect()
    }

    /// Parameter digests in execution order for independently checking the registered circuits.
    pub fn parameters(&self, statement: &Statement<'_>) -> Result<Vec<[u64; 4]>, LiveError> {
        Ok(statement
            .order(self)?
            .programs
            .into_iter()
            .map(|index| {
                let key = self.inner.key(index).expect("registered circuit");
                key.lane_key().pp().words().map(|x| x.get())
            })
            .collect())
    }

    /// Verify one complete prefix in order. Supply independently authenticated starts
    /// and the same programs and roles for every execution. The caller must check
    /// external identities and enforce application rules for native statements.
    pub fn verify(
        &self,
        statements: &[Statement<'_>],
        proof: &TransactionProof,
    ) -> Result<VerifyTimings, LiveError> {
        let start = Instant::now();
        let first = statements
            .first()
            .ok_or(LiveError::Input("missing transaction"))?;
        let order = first.order(self)?;
        let lanes = order.programs.len();
        if statements.len().checked_mul(lanes) != Some(proof.runs.len()) {
            return Err(LiveError::Input(
                "the claim count differs from the number of runs",
            ));
        }
        let mut starts = Vec::with_capacity(statements.len());
        let mut claims = Vec::with_capacity(statements.len());
        for (statement, runs) in statements.iter().zip(proof.runs.chunks_exact(lanes)) {
            starts.push(statement.starts(self, &order)?);
            claims.push(
                runs.iter()
                    .map(|run| joint::Claim {
                        steps: run.steps,
                        final_state: run.final_state.clone(),
                        ram_commitment: run.memory,
                    })
                    .collect(),
            );
        }
        let starts: Vec<_> = starts.iter().map(Vec::as_slice).collect();
        let argument = joint::Proof {
            claims,
            compressed: proof.joint.clone(),
        };
        self.inner
            .verify(&order.programs, &starts, &argument)
            .map_err(LiveError::joint)?;
        Ok(VerifyTimings {
            joint: start.elapsed(),
        })
    }
}
