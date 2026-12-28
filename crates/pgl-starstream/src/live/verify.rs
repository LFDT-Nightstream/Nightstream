use std::time::Instant;

use protogalattice::joint;

use super::{
    Boundaries, Coroutine, LiveError, Order, RunClaim, RunStart, TransactionProof,
    TransactionStatement, TransactionVerifier, VerifyTimings, check_boundaries,
};

/// Independently authenticated programs and starts, in the same coroutine order as the transaction.
pub struct Statement<'a> {
    wasm: Vec<(Option<u32>, &'a RunStart)>,
    interleaving: &'a RunStart,
    transaction: Option<&'a TransactionStatement>,
}

impl<'a> Statement<'a> {
    /// Native Starstream checks the terminal words against its ledger, including token and method bindings.
    /// The caller must perform those checks before accepting this proof of the registered executions.
    pub fn new(wasm: &'a [(u32, RunStart)], interleaving: &'a RunStart) -> Self {
        Self {
            wasm: wasm.iter().map(|(id, start)| (Some(*id), start)).collect(),
            interleaving,
            transaction: None,
        }
    }

    /// Public benchmark statement with the ledger's initial images and transaction commitment inputs.
    pub fn public(
        transaction: &'a TransactionStatement,
        wasm: &'a [(Coroutine, RunStart)],
        interleaving: &'a RunStart,
    ) -> Self {
        Self {
            wasm: wasm
                .iter()
                .map(|(role, start)| (role.packed(), start))
                .collect(),
            interleaving,
            transaction: Some(transaction),
        }
    }

    fn order(&self, verifier: &TransactionVerifier) -> Result<Order, LiveError> {
        verifier.order(
            self.wasm
                .iter()
                .map(|(role, start)| (*role, start.geometry, start.rom.as_slice())),
        )
    }

    fn starts(
        &self,
        verifier: &TransactionVerifier,
        order: &Order,
        claims: &[RunClaim],
    ) -> Result<Vec<joint::Start>, LiveError> {
        if !self
            .wasm
            .iter()
            .map(|p| p.0)
            .eq(order.roles.iter().copied().map(Some))
        {
            return Err(LiveError::Input("a lane changed program or role"));
        }
        let starts = self.wasm.iter().map(|(_, s)| *s).chain([self.interleaving]);
        let mut inputs = Vec::with_capacity(claims.len());
        let mut boundaries = Vec::with_capacity(claims.len());
        for ((&index, start), claim) in order.programs.iter().zip(starts).zip(claims) {
            verifier.check_program(index, start)?;
            inputs.push(joint::Start {
                ram: start.ram.clone(),
                initial: start.initial.clone(),
            });
            boundaries.push(Boundaries {
                names: &verifier.programs[index].names,
                initial: &start.initial,
                terminal: &claim.final_state,
            });
        }
        if let Some(tx) = self.transaction {
            let (il, wasm) = boundaries.split_last().expect("interleaving lane");
            check_boundaries(
                tx,
                order
                    .roles
                    .iter()
                    .zip(wasm)
                    .map(|(&role, &run)| (Coroutine::from_packed(role), run)),
                *il,
            )
            .map_err(LiveError::Transaction)?;
        }
        Ok(inputs)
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
                (
                    program.geometry.b_ops,
                    shape.application_input_width(),
                    shape.rom(),
                )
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
            starts.push(statement.starts(self, &order, runs)?);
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
