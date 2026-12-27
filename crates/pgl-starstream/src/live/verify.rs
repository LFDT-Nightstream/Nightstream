use super::{
    Boundaries, Coroutine, JointMemoryShape, JointTransition, LiveError, Registered, RunClaim,
    RunStart, TransactionProof, TransactionReject, TransactionStatement, TransactionVerifier,
    VerifyTimings, ZERO, check_boundaries, check_joint_kind, digest_words,
    verify_lane_ivc_compressed,
};
use std::collections::BTreeSet;
use std::time::Instant;

/// Independently authenticated programs and starts, in the same coroutine order as the transaction.
pub struct Statement<'a> {
    wasm: Vec<(Option<u32>, &'a RunStart)>,
    interleaving: &'a RunStart,
    transaction: Option<&'a TransactionStatement>,
    digest: Option<&'a [u8; 32]>,
}

impl<'a> Statement<'a> {
    fn transition(&self) -> JointTransition {
        match (self.digest, self.transaction) {
            (Some(_), _) => JointTransition::History,
            (_, Some(_)) => JointTransition::Boundary,
            (_, None) => JointTransition::CommittedBoundary,
        }
    }

    /// Native Starstream checks the terminal words against its ledger, including token and method bindings.
    /// The caller must perform those checks before accepting this proof of the registered executions.
    pub fn new(wasm: &'a [(u32, RunStart)], interleaving: &'a RunStart) -> Self {
        Self {
            wasm: wasm.iter().map(|(id, start)| (Some(*id), start)).collect(),
            interleaving,
            transaction: None,
            digest: None,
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
            digest: None,
        }
    }

    /// The ledger must compute the digest from its own transaction and check the spent outputs.
    pub fn history(
        digest: &'a [u8; 32],
        transaction: &'a TransactionStatement,
        wasm: &'a [(Coroutine, RunStart)],
        interleaving: &'a RunStart,
    ) -> Self {
        Self {
            digest: Some(digest),
            ..Self::public(transaction, wasm, interleaving)
        }
    }
}

impl TransactionVerifier {
    /// Registered operation slots, private application input width and ROM, with interleaving last.
    pub fn layouts(&self) -> Vec<(usize, usize, &[u32])> {
        self.wasm
            .iter()
            .chain([&self.interleaving])
            .map(|c| {
                (
                    c.geometry.b_ops,
                    c.shape.application_input_width(),
                    c.shape.rom(),
                )
            })
            .collect()
    }

    /// Parameter digests in execution order for independently checking the registered history circuits.
    pub fn parameters(&self, statement: &Statement<'_>) -> Result<Vec<[u64; 4]>, LiveError> {
        self.programs(statement)?
            .into_iter()
            .map(|i| {
                Ok(self
                    .circuit(i)?
                    .key
                    .lane_key()
                    .pp()
                    .words()
                    .map(|x| x.get()))
            })
            .collect()
    }

    fn programs(&self, statement: &Statement<'_>) -> Result<Vec<usize>, LiveError> {
        let mut seen = BTreeSet::new();
        let mut programs = Vec::with_capacity(statement.wasm.len() + 1);
        for (run, (role, start)) in statement.wasm.iter().enumerate() {
            if !role.is_some_and(|id| seen.insert(id)) {
                return Err(LiveError::Transaction(TransactionReject::Coroutine { run }));
            }
            programs.push(self.wasm_index(&start.geometry, &start.rom)?);
        }
        programs.push(self.wasm.len());
        Ok(programs)
    }

    fn register<'a>(
        &'a self,
        statement: &Statement<'a>,
        programs: &[usize],
        claims: &'a [RunClaim],
    ) -> Result<Vec<Registered<'a>>, LiveError> {
        let starts = statement
            .wasm
            .iter()
            .map(|(_, s)| *s)
            .chain([statement.interleaving]);
        let mut runs = Vec::with_capacity(claims.len());
        for ((&index, start), claim) in programs.iter().zip(starts).zip(claims) {
            let circuit = self.circuit(index)?;
            circuit.check_program(start)?;
            circuit.check_count(claim.steps as usize)?;
            if statement.digest.is_some() && claim.steps != 1 {
                return Err(LiveError::Input("history requires a one-step opening"));
            }
            runs.push(Registered {
                key: &circuit.key,
                steps: claim.steps,
                initial: circuit.initial(self.transition, &start.ram, &start.initial)?,
                terminal: circuit.terminal(self.transition, claim)?,
                boundaries: Boundaries {
                    names: &circuit.names,
                    initial: &start.initial,
                    terminal: &claim.final_state,
                },
            });
        }
        if let Some(tx) = statement.transaction {
            let (il, wasm) = runs.split_last().unwrap();
            check_boundaries(
                tx,
                statement.wasm.iter().zip(wasm).map(|((role, _), run)| {
                    (Coroutine::from_packed(role.unwrap()), run.boundaries)
                }),
                il.boundaries,
            )
            .map_err(LiveError::Transaction)?;
        }
        Ok(runs)
    }

    /// Verify a joint proof against authenticated starts and, for histories, ordered transaction digests.
    /// A native statement additionally requires the caller's Starstream ledger checks.
    pub fn verify(
        &self,
        statements: &[Statement<'_>],
        proof: &TransactionProof,
    ) -> Result<VerifyTimings, LiveError> {
        let start = Instant::now();
        let first = statements
            .first()
            .ok_or(LiveError::Input("missing transaction"))?;
        let history = self.transition == JointTransition::History;
        if !history && statements.len() != 1 {
            return Err(LiveError::Input("expected one transaction"));
        }
        let programs = self.programs(first)?;
        if statements.len().checked_mul(programs.len()) != Some(proof.runs.len()) {
            return Err(LiveError::Input(
                "the claim count differs from the number of runs",
            ));
        }
        let mut histories = vec![ZERO; programs.len()];
        let mut registered = Vec::new();
        for (statement, claims) in statements
            .iter()
            .zip(proof.runs.chunks_exact(programs.len()))
        {
            if statement.transition() != self.transition {
                return Err(LiveError::Input(
                    "statement differs from registered circuit",
                ));
            }
            if self.programs(statement)? != programs
                || !statement
                    .wasm
                    .iter()
                    .map(|p| p.0)
                    .eq(first.wasm.iter().map(|p| p.0))
            {
                return Err(LiveError::Input("a lane changed program or role"));
            }
            registered = self.register(statement, &programs, claims)?;
            if let Some(id) = statement.digest {
                for (current, run) in histories.iter_mut().zip(&mut registered) {
                    *current = JointMemoryShape::advance_history(
                        *current,
                        digest_words(id),
                        run.initial,
                        run.terminal,
                    );
                    run.initial = ZERO;
                    run.terminal = *current;
                    run.steps = u32::try_from(statements.len())
                        .map_err(|_| LiveError::Input("invalid history length"))?;
                }
            }
        }
        check_joint_kind(registered.iter().map(|run| run.steps), &proof.joint)?;
        let statements = registered
            .iter()
            .map(Registered::statement)
            .collect::<Vec<_>>();
        verify_lane_ivc_compressed(&self.pinned, &statements, &proof.joint)
            .map_err(|err| LiveError::Transaction(TransactionReject::Proof(err)))?;
        Ok(VerifyTimings {
            joint: start.elapsed(),
        })
    }
}
